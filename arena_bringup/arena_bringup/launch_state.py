"""What a running launch looks like on its ROS topics, read once a second for the overview of `arena launch`."""

from __future__ import annotations

import collections
import dataclasses
import re
import time

import rclpy
import rclpy.context
import rclpy.executors
import rclpy.node
import rclpy.qos
import rclpy.task
from arena_runtime_msgs.msg import EnvRegistry, EpisodeRecord, LockstepStatus, RobotFleet, SimState
from rcl_interfaces.srv import GetParameters
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool

LATCHED = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
EPISODES = rclpy.qos.QoSProfile(depth=20, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
NEWEST = rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT)
CONTROLLER_PLUGIN = "FollowPath.plugin"
RTF_WINDOW = 6
RESULT_COLUMNS = 28
SHORT = {"dwb_core": "dwb", "nav2_regulated_pure_pursuit_controller": "rpp"}


def planner_name(plugin: str) -> str:
    """The short name of a Nav2 controller plugin."""
    package = plugin.partition("::")[0]
    return SHORT.get(package) or re.sub(r"^nav2(py)?_|_(controller|local_planner)$", "", package)


@dataclasses.dataclass
class EnvState:
    env_id: int
    fqn: str
    ready: bool = False
    world: str = ""
    robots: list[str] = dataclasses.field(default_factory=list)
    planner: str = ""
    controller: str = ""
    episode: int = 0
    running: bool = False
    resetting: bool = False
    since: float | None = None
    result: str = ""

    @property
    def state(self) -> str:
        if self.resetting:
            return "Resetting"
        if self.running:
            return "Running"
        return "Waiting" if self.episode else "Starting"


class LaunchState:
    """Subscriptions on a node of their own, handled only inside `poll`."""

    def __init__(self, context: rclpy.context.Context) -> None:
        self._node = rclpy.create_node("arena_launch_overview", context=context)
        self._executor = rclpy.executors.SingleThreadedExecutor(context=context)
        self._executor.add_node(self._node)
        self._handled = 0
        self.attached = False
        self._others: set[int] | None = None
        self.envs: dict[int, EnvState] = {}
        self.nodes: list[str] = []
        self.sim_alive = False
        self.now: float | None = None
        self.paused = False
        self.finished = 0
        self._lockstep = False
        self._times: collections.deque[tuple[float, float]] = collections.deque(maxlen=RTF_WINDOW)
        self._subscriptions: dict[int, list[rclpy.node.Subscription]] = {}
        self._clock: rclpy.node.Subscription | None = None
        self._asked: dict[int, tuple[rclpy.node.Client, rclpy.task.Future | None]] = {}
        self._node.create_subscription(SimState, "/arena/state/sim", self._on_sim, LATCHED)
        self._node.create_subscription(EnvRegistry, "/arena/state/envs", self._on_envs, LATCHED)
        self._node.create_subscription(LockstepStatus, "/arena/state/lockstep", self._on_lockstep, LATCHED)

    @property
    def rtf(self) -> float | None:
        if len(self._times) < 2:
            return None
        (wall, sim), (wall_now, sim_now) = self._times[0], self._times[-1]
        return max(0.0, sim_now - sim) / (wall_now - wall)

    def own_envs(self) -> list[EnvState]:
        """The envs this launch started, all of them unless it attached to a runtime."""
        others = self._others or set() if self.attached else set()
        return [env for env_id, env in self.envs.items() if env_id not in others]

    def poll(self, nodes: bool) -> None:
        """Handle what came in since the last call, and read the names of the nodes when asked."""
        for _ in range(20 + 30 * len(self.envs)):
            before = self._handled
            self._executor.spin_once(timeout_sec=0)
            if self._handled == before:
                break
        if self.now is not None:
            self._times.append((time.monotonic(), self.now))
        if not self._lockstep and self.sim_alive and self._clock is None:
            self._clock = self._node.create_subscription(Clock, "/clock", self._on_clock, NEWEST)
        elif self._lockstep and self._clock is not None:
            self._node.destroy_subscription(self._clock)
            self._clock = None
        for env in self.envs.values():
            self._ask_planner(env)
        if nodes:
            self.nodes = [f"{namespace.rstrip('/')}/{name}" for name, namespace in self._node.get_node_names_and_namespaces()]

    def close(self) -> None:
        self._executor.shutdown(timeout_sec=0)
        self._node.destroy_node()

    def _on_sim(self, msg: SimState) -> None:
        self._handled += 1
        self.sim_alive = msg.alive

    def _on_lockstep(self, msg: LockstepStatus) -> None:
        self._handled += 1
        self._lockstep = msg.active and not msg.ungated
        self.paused = msg.active and msg.paused
        tick = msg.tick.sec + msg.tick.nanosec / 1e9
        if self._lockstep and tick:
            self.now = tick

    def _on_clock(self, msg: Clock) -> None:
        self._handled += 1
        self.now = msg.clock.sec + msg.clock.nanosec / 1e9

    def _on_envs(self, msg: EnvRegistry) -> None:
        self._handled += 1
        if self._others is None:
            self._others = {record.env_id for record in msg.envs}
        listed = {record.env_id for record in msg.envs}
        for env_id in self.envs.keys() - listed:
            del self.envs[env_id]
            for subscription in self._subscriptions.pop(env_id):
                self._node.destroy_subscription(subscription)
        for record in msg.envs:
            env = self.envs.get(record.env_id)
            if env is None:
                env = self.envs[record.env_id] = EnvState(record.env_id, record.fqn)
                self._subscribe(env)
            env.ready = record.ready

    def _subscribe(self, env: EnvState) -> None:
        def on_fleet(msg: RobotFleet) -> None:
            self._handled += 1
            env.robots = [robot.descriptor.model for robot in msg.robots]
            driven = [(robot.descriptor.ns, cap.adapter) for robot in msg.robots for cap in robot.caps if cap.cap == "mobile"]
            if driven and not env.planner:
                env.planner = driven[0][1]
            env.controller = next((f"{ns.rstrip('/')}/controller_server" for ns, adapter in driven if adapter == "nav2"), "")

        def on_resetting(msg: Bool) -> None:
            self._handled += 1
            env.resetting = msg.data

        def on_episode(msg: EpisodeRecord) -> None:
            self._handled += 1
            self._episode(env, msg)

        self._subscriptions[env.env_id] = [
            self._node.create_subscription(RobotFleet, f"{env.fqn}/state/robots", on_fleet, LATCHED),
            self._node.create_subscription(Bool, f"{env.fqn}/state/resetting", on_resetting, LATCHED),
            self._node.create_subscription(EpisodeRecord, f"{env.fqn}/state/episode", on_episode, EPISODES),
        ]

    def _episode(self, env: EnvState, msg: EpisodeRecord) -> None:
        started = msg.start_time.sec + msg.start_time.nanosec / 1e9
        if msg.outcome_state == EpisodeRecord.RUNNING:
            env.episode, env.running, env.world, env.since = msg.episode_id, True, msg.world, started
            return
        if msg.outcome_state == EpisodeRecord.QUEUED or not env.running or msg.episode_id != env.episode:
            return
        env.running = False
        env.since = None
        self.finished += 1
        lasted = max(0, int(self.now - started)) if self.now is not None else 0
        name = {EpisodeRecord.SUCCESS: "Success", EpisodeRecord.SKIPPED: "Skipped"}.get(msg.outcome_state, "Failed")
        detail = f"{lasted // 60}:{lasted % 60:02d}" if name == "Success" else msg.outcome_info.partition("\n")[0]
        env.result = f"{name}, {detail}"[:RESULT_COLUMNS] if detail else name

    def _ask_planner(self, env: EnvState) -> None:
        """Ask the env's first Nav2 controller server once which plugin it runs."""
        if not env.controller or not env.episode:
            return
        client, future = self._asked.get(env.env_id) or (self._node.create_client(GetParameters, f"{env.controller}/get_parameters"), None)
        if future is None and client.service_is_ready():
            future = client.call_async(GetParameters.Request(names=[CONTROLLER_PLUGIN]))
        self._asked[env.env_id] = (client, future)
        if future is None or not future.done():
            return
        answer = future.result()
        plugin = answer.values[0].string_value if answer is not None and answer.values else ""
        env.planner = planner_name(plugin) or env.planner
        env.controller = ""
        self._node.destroy_client(client)
        del self._asked[env.env_id]
