from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import os
import signal
import threading
import time
import typing
import uuid
from collections.abc import AsyncIterator, Callable, Collection, Mapping
from pathlib import Path

import attrs
import rclpy.action
import rclpy.lifecycle
import rclpy.node
import rclpy.signals
from arena_rclpy_mixins.params import Param, declare

from arena_runtime.env.node import EnvNode
from arena_runtime.env.task_layer import EpisodeRecord, ResetPlan, TaskContext, TaskModeOverrides, TaskModes, validate_modes

MULTI_AXES = ("modules",)

if typing.TYPE_CHECKING:
    import rclpy.executors
    import rclpy.task
    from arena_rclpy_mixins.ROSParamServer import ROSParamServer

    from arena_runtime.arena_runtime_node import ArenaRuntimeNode
    from arena_runtime.env.episode_node import EpisodeNode
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.env.robot_manager.task_runner import PhaseState
    from arena_runtime.env.world_manager.world_manager_ros import WorldManagerROS as WorldManager
    from arena_runtime.humans import BaseHumanSimulator
    from arena_runtime.sim import BaseSim


def release_node(node: rclpy.node.Node) -> None:
    """Destroy a node with the action endpoints and the lifecycle state machine that would keep it in the ROS graph."""
    for waitable in list(node.waitables):
        if isinstance(waitable, (rclpy.action.ActionClient, rclpy.action.ActionServer)):
            waitable.destroy()
    node.destroy_node()
    if isinstance(node, rclpy.lifecycle.LifecycleNode):
        node._state_machine.destroy_when_not_in_use()


async def stop_executor(executor: rclpy.executors.Executor, spin: asyncio.Future[None]) -> None:
    """Stop a spinning executor and release every node still on it."""
    nodes = [node for node in executor.get_nodes() if isinstance(node, rclpy.node.Node)]
    executor.shutdown()
    await spin
    for node in nodes:
        release_node(node)


class ManagerHost(EnvNode):
    """An env node that takes the managers a test built in place of the ones `setup` builds."""

    def host(self, *, realizer: Realizer | None = None, simulator: BaseSim | None = None, human_simulator: BaseHumanSimulator | None = None, world_manager: WorldManager | None = None) -> None:
        if realizer is not None:
            self._realizer = realizer
        if simulator is not None:
            self._simulator = simulator
        if human_simulator is not None:
            self._human_simulator = human_simulator
        if world_manager is not None:
            self._world_manager = world_manager


class EnvHost(ManagerHost):
    """An env node without a task layer, for tests that need a live node to host managers."""

    def __init__(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        super().__init__(*args, **kwargs)
        self.failures: list[tuple[str, bool]] = []

    async def _set_up_task(self) -> None:
        pass

    def fail_episode(self, reason: str, *, fatal: bool = False) -> None:
        self.failures.append((reason, fatal))


def env_host(name: str = "env_host", namespace: str | None = None) -> EnvHost:
    return EnvHost(name, namespace=namespace, automatically_declare_parameters_from_overrides=True)


def register_as_ros_future(ros_future: rclpy.task.Future) -> concurrent.futures.Future:
    out: concurrent.futures.Future = concurrent.futures.Future()
    ros_future.add_done_callback(lambda done: out.set_result(done.result()))
    return out


class NodeLog:
    """The lines `node` logs from now on as `probe` receives them on /rosout, complete up to the last `settle`."""

    def __init__(self, probe: rclpy.node.Node, node: rclpy.node.Node) -> None:
        import rclpy.qos
        from rcl_interfaces.msg import Log

        self._node = node
        self._since = time.time()
        self._received: list[Log] = []
        self._markers: set[str] = set()
        qos = rclpy.qos.QoSProfile(depth=1000, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
        probe.create_subscription(Log, "/rosout", self._received.append, qos)

    def lines(self, level: int = 0) -> list[str]:
        name = self._node.get_logger().name
        return [log.msg for log in list(self._received) if log.name == name and log.level >= level and log.stamp.sec + log.stamp.nanosec * 1e-9 >= self._since and log.msg not in self._markers]

    async def settle(self, timeout: float = 30.0) -> None:
        """Return once every line the node logged before the call has arrived."""
        marker = uuid.uuid4().hex
        self._markers.add(marker)
        self._node.get_logger().info(marker)
        async with asyncio.timeout(timeout):
            while not any(log.msg == marker for log in list(self._received)):
                await asyncio.sleep(0.02)


class FakeTask:
    """A bound task without modes, done once `finished` is set."""

    def __init__(self) -> None:
        self.finished = False
        self.scenario_assets: Path | None = None
        self.ticks: list[tuple[dict[str, PhaseState], set[str]]] = []

    @property
    async def done(self) -> bool:
        return self.finished

    async def reset_robots(self, record: EpisodeRecord) -> ResetPlan:
        del record
        if self.scenario_assets is not None:
            from arena_simulation_setup.tree.World import point_scenario_assets

            point_scenario_assets(self.scenario_assets)
        return ResetPlan()

    async def reset_obstacles(self, plan: ResetPlan, record: EpisodeRecord) -> None:
        del plan, record

    async def fleet_for(self, record: EpisodeRecord, params: Mapping[str, str]) -> None:
        del record, params

    async def tick(self, ended: Mapping[str, PhaseState], assigned: Collection[str]) -> None:
        self.ticks.append((dict(ended), set(assigned)))

    def after_reset(self) -> None:
        pass

    async def teardown(self) -> None:
        pass


class FakeTaskParams:
    """A mode selection that records what select was given."""

    def __init__(self) -> None:
        self.modes: TaskModes = {"robots": ["fake_robots"], "obstacles": ["fake_obstacles"], "modules": ["fake_module"]}
        self.always_on: list[str] = []
        self.selected: list[TaskModes] = []

    def resolve(self, modes: TaskModes) -> TaskModes:
        resolved = dict(self.modes)
        for axis, names in modes.items():
            if axis == "modules":
                resolved[axis] = [*names, *(name for name in self.always_on if name not in names)]
            elif names:
                resolved[axis] = names
        return resolved

    def select(self, modes: TaskModes) -> None:
        self.selected.append(modes)
        self.modes = self.resolve(modes)


class FakeTaskLayer:
    """A task layer with a few modes that records the context it was given and the records it was asked about, `choose` deciding what the next episode changes and `gate` holding the answer back while set."""

    NAMESPACES: typing.ClassVar[dict[str, dict[str, str]]] = {
        "robots": {"fake_robots": "task.fake_robots", "fake_other": "task.fake_other"},
        "obstacles": {"fake_obstacles": "task.fake_obstacles"},
        "modules": {"fake_module": "task.fake_module"},
    }

    def __init__(self) -> None:
        self.ctx: TaskContext | None = None
        self.task = FakeTask()
        self.params = FakeTaskParams()
        self.previous: list[EpisodeRecord] = []
        self.gate: asyncio.Event | None = None
        self.choose: Callable[[EpisodeRecord, TaskModeOverrides], TaskModeOverrides] = lambda previous, queued: queued

    def declare_task_params(self, node: object) -> FakeTaskParams:
        del node
        return self.params

    def declare_mode_schema(self, node: ROSParamServer, axis: str, mode: str) -> None:
        name = f"{self.NAMESPACES[axis][mode]}.level"
        declare(node, Param[int](name, 1, "Level of the fake task mode."))

    async def create_task(self, *, node: object, ctx: TaskContext, params: object) -> FakeTask:
        del node, params
        self.ctx = ctx
        return self.task

    def validate_modes(self, modes: TaskModes) -> TaskModes:
        return validate_modes(modes, {axis: list(names) for axis, names in self.NAMESPACES.items()}, MULTI_AXES)

    def multi_axes(self) -> Collection[str]:
        return MULTI_AXES

    def mode_namespaces(self) -> dict[str, dict[str, str]]:
        return self.NAMESPACES

    def fleet_only_robots(self) -> list[str]:
        return []

    async def next_episode(self, *, previous: EpisodeRecord, queued: TaskModeOverrides) -> TaskModeOverrides:
        self.previous.append(attrs.evolve(previous))
        if self.gate is not None:
            await self.gate.wait()
        return self.choose(previous, queued)


def _descendants() -> list[int]:
    """Every live process below this one."""
    parents: dict[int, int] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError, ValueError, IndexError):
            fields = stat.read_text().rsplit(")", 1)[1].split()
            if fields[0] != "Z":
                parents[int(stat.parent.name)] = int(fields[1])
    found: list[int] = []
    frontier = [os.getpid()]
    while frontier:
        children = [pid for pid, ppid in parents.items() if ppid == frontier[-1]]
        frontier.pop()
        found += children
        frontier += children
    return found


def _reap_descendants(grace: float = 3.0) -> None:
    """SIGINT every process below this one, SIGKILL what outlives the grace."""
    for signum in (signal.SIGINT, signal.SIGKILL):
        for pid in _descendants():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signum)
        deadline = time.monotonic() + grace
        while _descendants() and time.monotonic() < deadline:
            time.sleep(0.1)


@contextlib.contextmanager
def _signals_unwind() -> typing.Iterator[None]:
    """A first SIGINT or SIGTERM cancels the current task so the rig tears down, reaps what it started and ends the process with the signal, a second ends it at once."""
    task = asyncio.current_task()
    if task is None or threading.current_thread() is not threading.main_thread():
        yield
        return
    loop = task.get_loop()
    received: list[int] = []

    def stop(signum: int, _frame: object) -> None:
        if received:
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)
        received.append(signum)
        loop.call_soon_threadsafe(task.cancel)

    options = rclpy.signals.get_current_signal_handlers_options()
    rclpy.signals.uninstall_signal_handlers()
    previous = {signum: signal.signal(signum, stop) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        rclpy.signals.install_signal_handlers(options)
        if received:
            _reap_descendants()
            signal.signal(received[0], signal.SIG_DFL)
            signal.raise_signal(received[0])


class ArenaRig(typing.NamedTuple):
    executor: rclpy.executors.Executor
    arena: ArenaRuntimeNode
    probe: rclpy.node.Node
    env_id: int
    namespace: str


@contextlib.asynccontextmanager
async def arena_on_dummy(on_taken: Callable[[str], object] | None = None) -> AsyncIterator[ArenaRig]:
    """A real ArenaRuntimeNode on the dummy sim with one registered env slot, spun on one executor, on_taken told when another runtime holds the domain."""
    with _signals_unwind():
        async with _arena_rig(on_taken) as rig:
            yield rig


@contextlib.asynccontextmanager
async def _arena_rig(on_taken: Callable[[str], object] | None) -> AsyncIterator[ArenaRig]:
    from arena_rclpy_mixins.spin import create_executor
    from arena_runtime_msgs.srv import RegisterEnv

    from arena_runtime.arena_runtime_node import ArenaRuntimeNode
    from arena_runtime.runtime_params import RuntimeParams

    loop = asyncio.get_running_loop()
    executor = create_executor()
    arena = ArenaRuntimeNode()
    declare(arena, RuntimeParams.DT).value = 0.02
    declare(arena, RuntimeParams.HEARTBEAT_TIMEOUT).value = 600.0
    executor.add_node(arena)
    spin = loop.run_in_executor(None, executor.spin)
    probe = rclpy.create_node("arena_rig_probe")
    executor.add_node(probe)
    try:
        try:
            await arena.setup()
        except RuntimeError as exc:
            if on_taken is not None and "already running" in str(exc):
                on_taken(str(exc))
            raise
        register = probe.create_client(RegisterEnv, "/arena/register_env")
        assert await asyncio.to_thread(register.wait_for_service, 10.0)
        registered = await asyncio.wrap_future(register_as_ros_future(register.call_async(RegisterEnv.Request(caller_id="/arena_rig", env_id=0xFFFF, ns=""))))
        assert registered.success, registered.error_msg
        yield ArenaRig(executor, arena, probe, int(registered.env_id), registered.ns)
    finally:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(arena.teardown(), timeout=5.0)
        if arena._clock_task is not None:
            arena._clock_task.cancel()
            await asyncio.gather(arena._clock_task, return_exceptions=True)
        await stop_executor(executor, spin)


@contextlib.asynccontextmanager
async def episode_on_dummy(overrides: Mapping[str, object] | None = None, *, on_taken: Callable[[str], object] | None = None, timeout: float = 60.0) -> AsyncIterator[tuple[EpisodeNode, ArenaRig]]:
    """A set up and activated EpisodeNode on arena_on_dummy, `overrides` replacing or adding its parameters."""
    import rclpy.parameter

    from arena_runtime.env.episode_node import EpisodeNode

    params: dict[str, object] = {"world": "map_empty", "sim": "dummy", "human": "dummy", "acoustics": "none", "task.episode.auto_reset": False, **(overrides or {})}
    async with arena_on_dummy(on_taken=on_taken) as rig:
        parameters = [rclpy.parameter.Parameter("env_id", value=rig.env_id), *(rclpy.parameter.Parameter(name, value=value) for name, value in params.items())]
        env = EpisodeNode(namespace=f"/{rig.namespace}", parameter_overrides=parameters)
        rig.executor.add_node(env)
        try:
            await asyncio.wait_for(env.setup(), timeout)
            env.trigger_activate()
            try:
                yield env, rig
            finally:
                await asyncio.wait_for(env.teardown(), timeout)
        finally:
            rig.executor.remove_node(env)
            release_node(env)


async def spawn_robot(env: EpisodeNode, rig: ArenaRig, model: str, name: str, args: Mapping[str, str] | None = None) -> RobotManager:
    """Queue a robot, set its manager up and return it, its navstack not launched."""
    from arena_runtime_msgs.srv import SpawnRobot
    from diagnostic_msgs.msg import KeyValue

    client = rig.probe.create_client(SpawnRobot, f"{env.get_fully_qualified_name()}/runtime/spawn_robot")
    assert await asyncio.to_thread(client.wait_for_service, 10.0)
    response = await asyncio.wrap_future(register_as_ros_future(client.call_async(SpawnRobot.Request(model=model, name=name, args=[KeyValue(key=key, value=value) for key, value in (args or {}).items()]))))
    assert response.success, response.error_msg
    await env.robots_manager.set_up()
    return env.robots_manager.managers[name]
