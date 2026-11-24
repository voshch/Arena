from __future__ import annotations

import asyncio
import json
import math
import threading
from pathlib import Path

import attrs
import rclpy
import rclpy.qos
import tf2_ros
from arena_people_msgs.msg import PedestrianFrame
from arena_rclpy_mixins.params import Choices, Param, Range, declare
from arena_rclpy_mixins.spin import spin_node
from arena_rclpy_mixins.Time import TimeNode
from arena_robots.lockstep_beat import LockstepBeat
from arena_runtime_msgs.msg import RobotFleet, SemanticSnapshot
from arena_simulation_setup.shared.judge import Sample, WallGrid, Zones
from arena_simulation_setup.shared.ref import CAPS, ArmRef, MobileRef, Ref, SetpointRef
from geometry_msgs.msg import PoseStamped, Quaternion
from rclpy.parameter import Parameter as RosParameter
from rclpy.time import Time
from std_msgs.msg import String

from arena_script.arm import ArmDefault
from arena_script.controller import Limits
from arena_script.realizers import REALIZERS, Phase, Realizer, Settings
from arena_script.semantics import Semantics, authored_name

LATCHED = rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
GOAL_POSITION_EPS_M = 0.01
GOAL_YAW_EPS_RAD = math.radians(1.0)
MAX_DT_S = 0.5
STATUS_PERIOD_S = 0.5
IDLE, ACTIVE, DONE, FAILED = "idle", "active", "done", "failed"


@attrs.frozen
class LoadedWorld:
    name: str
    path: Path | None
    zones: Zones
    walls: WallGrid | None
    level_ids: frozenset[str]
    occluder_height: float | None = None


def _yaw_of(q: Quaternion) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _load_world(state: str, occluder_height: float | None) -> LoadedWorld:
    from arena_simulation_setup.shared.judge import zone_polygons
    from arena_simulation_setup.tree.World import WorldIdentifier

    bare, level_filter = WorldIdentifier.split_filter(state)
    view = asyncio.run(WorldIdentifier(bare).resolve())
    world = view.load(level_filter=level_filter)
    origins = view.level_origins() or dict.fromkeys(world.level_ids, (0.0, 0.0))
    level = world.compact_world(origins=origins)
    return LoadedWorld(state, view.path, zone_polygons(level), WallGrid.of_level(level, occluder_height=occluder_height), frozenset(world.level_ids), occluder_height)


def _world_path(name: str) -> Path:
    from arena_simulation_setup.tree.World import WorldIdentifier

    bare, _ = WorldIdentifier.split_filter(name)
    return asyncio.run(WorldIdentifier(bare).resolve()).path


class ScriptDriver(TimeNode):
    """Realizes the ref block of the active task phase for one scripted cap instance, in the robot's scenario frame."""

    def __init__(self) -> None:
        super().__init__("arena_script_driver", parameter_overrides=[RosParameter("use_sim_time", value=True)])
        self._cap = declare(self, Param[str]("cap", "mobile", "Cap this driver realizes.", constraint=Choices(*CAPS))).value
        self._instance = declare(self, Param[str]("instance", "", "Mount name of the cap instance, empty for the only one.")).value
        self._mount = declare(self, Param[str]("mount", "", "Mount name of the cap instance, also when it is the only one.")).value
        self._mounts = tuple(declare(self, Param[list[str]]("mounts", [], "Mount names of every instance of the cap.", type_=RosParameter.Type.STRING_ARRAY)).value)
        ref_topic = declare(self, Param[str]("ref_topic", "", "Absolute topic of the JSON std_msgs/String ref messages of the robot.")).value
        status_topic = declare(self, Param[str]("status_topic", "", "Absolute topic the JSON std_msgs/String status goes to.")).value
        command_topic = declare(self, Param[str]("command_topic", "", "Absolute topic the cap's commands go to.")).value
        task_pose_topic = declare(self, Param[str]("task_pose_topic", "", "Absolute topic of the robot's geometry_msgs/PoseStamped in the scenario frame.")).value
        peds_topic = declare(self, Param[str]("peds_topic", "", "Absolute topic of arena_people_msgs/PedestrianFrame in the global map frame.")).value
        env_node = declare(self, Param[str]("env_node", "", "Fully qualified env node name serving state/semantics and state/robots.")).value
        declare(self, Param[str]("env_namespace", "", "Env namespace of the robot."))
        self._base_frame = declare(self, Param[str]("base_frame", "", "Robot base TF frame, frame prefix included.")).value
        self._world_dir = declare(self, Param[str]("world_dir", "", "World directory holding scenarios/, empty resolves it from the world the env reports.")).value
        rate_hz = declare(self, Param[float]("rate_hz", 20.0, "Control loop rate in Hz of sim time.", constraint=Range(lo=0.0, lo_open=True))).value
        limits = Limits(
            v_max=declare(self, Param[float]("v_max", 1.0, "Maximum linear speed in m/s, mobile only.")).value,
            w_max=declare(self, Param[float]("w_max", 1.0, "Maximum angular speed in rad/s, mobile only.")).value,
            a_max=declare(self, Param[float]("a_max", 1.0, "Maximum linear acceleration in m/s^2, mobile only.")).value,
            alpha_max=declare(self, Param[float]("alpha_max", 2.0, "Maximum angular acceleration in rad/s^2, mobile only.")).value,
            holonomic=declare(self, Param[bool]("holonomic", False, "Whether the robot can drive sideways, mobile only.")).value,
            vy_max=declare(self, Param[float]("vy_max", 0.0, "Maximum lateral speed in m/s, holonomic robots only.")).value,
        )
        joint_states_topic = declare(self, Param[str]("joint_states_topic", "", "Absolute topic of sensor_msgs/JointState, arm only.")).value
        chain = declare(self, Param[list[str]]("chain", [], "Joint names of the arm chain in order, arm only.", type_=RosParameter.Type.STRING_ARRAY)).value
        named_poses = declare(self, Param[str]("named_poses", "{}", "JSON object mapping a pose name to its joint positions, arm only.")).value
        open_position = declare(self, Param[float]("open_position", 0.0, "Gripper position of set: open.")).value
        close_position = declare(self, Param[float]("close_position", 0.0, "Gripper position of set: close.")).value
        max_effort = declare(self, Param[float]("max_effort", 0.0, "Gripper effort limit sent with every command.")).value
        gestures = declare(self, Param[str]("gestures", "{}", "JSON object mapping a gesture name to the arm's override with keyframes of pose and t, arm only.")).value

        settings = Settings(command_topic, rate_hz, limits, joint_states_topic, tuple(chain), json.loads(named_poses), open_position, close_position, max_effort, json.loads(gestures))
        self._limits = limits
        self._realizer: Realizer = REALIZERS[self._cap](self, settings)

        self._world = LoadedWorld("", None, {}, None, frozenset())
        self._world_lock = threading.Lock()
        self._world_paths: dict[str, Path] = {}
        self._key: tuple[int, int] = (-1, -1)
        self._state = IDLE
        self._error = ""
        self._block: MobileRef | ArmRef | SetpointRef | ArmDefault | None = None
        self._default = False
        self._ref: Ref | None = None
        self._kind = ""
        self._task: dict[str, object] = {}
        self._goal: tuple[float, float, float] | None = None
        self._world_name = ""
        self._scenario = ""
        self._pending = False
        self._begun = False
        self._pose: tuple[float, float, float] | None = None
        self._pose_stamp = -math.inf
        self._pose_floor = -math.inf
        self._offset: tuple[float, float] | None = None
        self._peds_map: list[tuple[str, float, float]] = []
        self._clips: dict[str, frozenset[str]] = {}
        self._semantics = Semantics()
        self._fleet: dict[str, str] = {}
        self._known: set[str] = set()
        self._warned: set[str] = set()
        self._occluder_height: float | None = None
        self._loading: tuple[str, float | None] = ("", None)
        self._logged = 0
        self._last_tick: float | None = None
        self._last_status = -math.inf
        self._beat = LockstepBeat(self, f"script/{self._cap}" + (f"/{self._instance}" if self._instance else ""))
        self._beat_on = False
        self._beat_busy = False
        self._period = 1.0 / rate_hz

        self._buffer = tf2_ros.Buffer()
        self._listener = tf2_ros.TransformListener(self._buffer, self)
        self._status_pub = self.create_publisher(String, status_topic, LATCHED)
        self.create_subscription(String, ref_topic, self._on_ref, LATCHED)
        self.create_subscription(SemanticSnapshot, f"{env_node}/state/semantics", self._semantics.update, LATCHED)
        self.create_subscription(RobotFleet, f"{env_node}/state/robots", self._on_robots, LATCHED)
        self.create_subscription(PoseStamped, task_pose_topic, self._on_task_pose, 10)
        self.create_subscription(PedestrianFrame, peds_topic, self._on_peds, rclpy.qos.qos_profile_sensor_data)
        self.create_timer(self._period, self._tick)
        self._publish_status()

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_robots(self, msg: RobotFleet) -> None:
        self._fleet = {robot.descriptor.name: robot.descriptor.base_frame for robot in msg.robots}

    def _want_world(self, state: str, occluder_height: float | None) -> None:
        if state and (state, occluder_height) != self._loading:
            self._loading = (state, occluder_height)
            threading.Thread(target=self._load_world, args=(state, occluder_height), daemon=True).start()

    def _world_ready(self) -> bool:
        with self._world_lock:
            return not self._world_name or (self._world.name, self._world.occluder_height) == (self._world_name, self._occluder_height)

    def _load_world(self, state: str, occluder_height: float | None) -> None:
        try:
            loaded = _load_world(state, occluder_height)
        except Exception as error:
            self.get_logger().error(f"world {state!r} could not be loaded, refs see no zones and no walls until the next world: {error}")
            loaded = LoadedWorld(state, None, {}, None, frozenset(), occluder_height)
        with self._world_lock:
            if (state, occluder_height) != self._loading:
                return
            self._world = loaded
        self.get_logger().info(f"world {state!r} loaded: {len(loaded.zones)} zones")

    def _track_path(self, name: str) -> Path:
        if not self._scenario:
            raise ValueError(f"track {name!r} resolves against the scenario directory, the episode has no task.scenario.file")
        if self._world_dir:
            base = Path(self._world_dir)
        else:
            with self._world_lock:
                loaded = self._world
            bare = self._world_name.split("[", 1)[0]
            if loaded.path is not None and loaded.name.split("[", 1)[0] == bare:
                base = loaded.path
            else:
                if bare not in self._world_paths:
                    self._world_paths[bare] = _world_path(self._world_name)
                base = self._world_paths[bare]
        return base / "scenarios" / self._scenario / name

    def _status(self) -> dict[str, object]:
        realizer = self._realizer
        live = self._begun
        return {
            "cap": self._cap,
            "instance": self._instance,
            "episode": self._key[0],
            "phase": self._key[1],
            "state": self._state,
            "default": self._default,
            "progress": round(1.0 if self._state == DONE else realizer.progress if live else 0.0, 4),
            "clock": round(realizer.clock if live else 0.0, 4),
            "fired": [{"t": round(f.t, 4), "index": f.index, "text": f.text} for f in (realizer.fired if live else ())],
            "unresolved": list(realizer.unresolved if live else ()),
            "error": self._error,
        }

    def _publish_status(self) -> None:
        self._last_status = self._now()
        self._status_pub.publish(String(data=json.dumps(self._status())))

    def _set_state(self, state: str, error: str = "") -> None:
        self._state = state
        self._error = error
        self._sync_beat()
        self._publish_status()

    def _sync_beat(self) -> None:
        if self._beat_busy:
            return
        wanted = self._state == ACTIVE and self._begun
        if wanted == self._beat_on:
            return
        executor = self.executor
        assert executor is not None
        self._beat_busy = True
        executor.create_task(self._run_beat, wanted)

    async def _run_beat(self, wanted: bool) -> None:
        try:
            if wanted:
                await self._beat.acquire(self._period)
            else:
                await self._beat.release()
            self._beat_on = wanted
        finally:
            self._beat_busy = False
        self._sync_beat()

    def _fail(self, error: str) -> None:
        self.get_logger().error(f"{self._cap} ref of episode {self._key[0]} phase {self._key[1]} failed: {error}")
        self._pending = False
        self._realizer.release()
        self._begun = False
        self._set_state(FAILED, error)

    def _clear(self) -> None:
        self._realizer.release()
        self._block = None
        self._default = False
        self._pending = False
        self._begun = False
        self._logged = 0
        self._last_tick = None
        self._warned.clear()

    def _on_ref(self, msg: String) -> None:
        data = json.loads(msg.data)
        key = (int(data["episode"]), int(data["phase"]))
        goal = (float(data["goal"][0]), float(data["goal"][1]), float(data["goal"][2])) if data.get("goal") else None
        if key == self._key and key[1] >= 0:
            self._on_goal(goal)
            return
        if key[0] != self._key[0]:
            self._pose_floor = self._pose_stamp
            self._known.clear()
        self._clear()
        self._key = key
        self._goal = goal
        self._world_name = str(data.get("world") or "")
        self._scenario = str(data.get("scenario") or "")
        height = data.get("occluder_height")
        self._occluder_height = None if height is None else float(height)
        self._kind = str(data.get("kind") or "")
        self._task = dict(data.get("task") or {})
        self._ref = None
        self._want_world(self._world_name, self._occluder_height)
        if key[1] < 0:
            self._set_state(IDLE)
            return
        try:
            self._ref = Ref.parse(data["ref"]) if data.get("ref") else None
        except ValueError as error:
            self._set_state(FAILED, str(error))
            self.get_logger().error(f"ref of episode {key[0]} phase {key[1]} does not parse: {error}")
            return
        self._start()

    def _select(self) -> tuple[MobileRef | ArmRef | SetpointRef | ArmDefault, bool] | None:
        """The block this driver realizes and whether it is the default, None when the phase asks nothing of it."""
        cap, ref = self._cap, self._ref
        block = None if ref is None else ref.block(cap, self._mount)
        if ref is not None:
            for listed in ref.blocks(cap):
                if isinstance(listed, ArmRef | SetpointRef) and listed.instance and listed.instance not in self._mounts:
                    raise ValueError(f"ref.{cap}.instance {listed.instance!r} is none of {sorted(self._mounts)}")
        if block is not None:
            if isinstance(block, ArmRef | SetpointRef) and not block.instance and len(self._mounts) > 1:
                raise ValueError(f"ref.{cap}.instance is required, several exist: {sorted(self._mounts)}")
            return block, False
        if cap == "mobile":
            if "follow" in self._task:
                return MobileRef(speed=self._limits.v_max), True
            return (MobileRef(), True) if self._goal is not None else None
        if cap == "arm":
            default = self._arm_default()
            return None if default is None else (default, True)
        return None

    def _awaits_target(self, block: MobileRef | ArmRef | SetpointRef | ArmDefault) -> bool:
        """Whether the base follows a pedestrian it has no goal for yet."""
        return isinstance(block, MobileRef) and "follow" in self._task and self._goal is None and not block.routed

    def _arm_default(self) -> ArmDefault | None:
        target = str(self._task.get("instance") or "")
        if (target and target != self._mount) or (not target and len(self._mounts) > 1):
            return None
        if self._kind == "reach_pose":
            named = self._task.get("named")
            if not isinstance(named, str) or not named:
                raise ValueError("a Cartesian reach under robot.arm:=scripted needs ref.arm")
            return ArmDefault(named=named)
        if self._kind == "play_gesture":
            gesture = self._task.get("gesture")
            if not isinstance(gesture, str) or not gesture:
                raise ValueError("a random gesture under robot.arm:=scripted needs ref.arm")
            return ArmDefault(gesture=gesture)
        return None

    def _start(self) -> None:
        try:
            selected = self._select()
        except ValueError as error:
            self._fail(str(error))
            return
        if selected is None or self._awaits_target(selected[0]):
            self._set_state(IDLE)
            return
        self._block, self._default = selected
        self._pending = True
        self._set_state(ACTIVE)
        self._try_begin()

    def _on_goal(self, goal: tuple[float, float, float] | None) -> None:
        previous = self._goal
        if goal is None or (previous is not None and math.hypot(goal[0] - previous[0], goal[1] - previous[1]) < GOAL_POSITION_EPS_M and abs(_wrap(goal[2] - previous[2])) < GOAL_YAW_EPS_RAD):
            return
        self._goal = goal
        if self._block is None:
            if self._state == IDLE and self._key[1] >= 0 and self._cap == "mobile":
                self._start()
            return
        if self._begun and self._state in (ACTIVE, DONE):
            if self._realizer.retarget(goal):
                self._set_state(ACTIVE)
        elif self._state == FAILED and not self._begun:
            self._pending = True
            self._set_state(ACTIVE)
            self._try_begin()

    def _on_task_pose(self, msg: PoseStamped) -> None:
        self._pose = (msg.pose.position.x, msg.pose.position.y, _yaw_of(msg.pose.orientation))
        self._pose_stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        stamps = [Time.from_msg(msg.header.stamp)] if self._offset is not None else [Time.from_msg(msg.header.stamp), Time()]
        for stamp in stamps:
            try:
                transform = self._buffer.lookup_transform("map", self._base_frame, stamp)
            except tf2_ros.TransformException:
                continue
            self._offset = (transform.transform.translation.x - self._pose[0], transform.transform.translation.y - self._pose[1])
            break
        self._try_begin()

    def _try_begin(self) -> None:
        if not self._pending or self._block is None or self._pose is None or self._offset is None or self._pose_stamp <= self._pose_floor or not self._world_ready():
            return
        phase = Phase(self._now(), self._pose, self._goal, self._track_path, self._task)
        try:
            self._realizer.begin(self._block, phase)
        except (ValueError, OSError) as error:
            self._fail(str(error))
            return
        self._pending = False
        self._begun = True
        self._last_tick = None
        self._logged = 0
        self.get_logger().info(f"{self._cap} ref started for episode {self._key[0]} phase {self._key[1]}")
        self._set_state(ACTIVE)

    def _on_peds(self, msg: PedestrianFrame) -> None:
        names = list(msg.name)
        self._peds_map = list(zip(names, msg.position[0::3], msg.position[1::3], strict=True))
        clips: dict[str, set[str]] = {name: set() for name in names}
        for row, clip in zip(msg.gesture_ped, msg.gesture_clip, strict=True):
            clips[names[row]].add(clip)
        self._clips = {name: frozenset(playing) for name, playing in clips.items()}

    def _robots(self, pose: tuple[float, float, float], offset: tuple[float, float]) -> dict[str, tuple[float, float, float]]:
        """Poses of the env's robots in the scenario frame, this one also as `robot`."""
        robots = {"robot": pose}
        for name, frame in self._fleet.items():
            if frame == self._base_frame:
                robots[name] = pose
                continue
            try:
                transform = self._buffer.lookup_transform("map", frame, Time()).transform
            except tf2_ros.TransformException:
                continue
            robots[name] = (transform.translation.x - offset[0], transform.translation.y - offset[1], _yaw_of(transform.rotation))
        return robots

    def _entities(self) -> dict[str, str]:
        """Entity names of the env's robots by sample name, this one also as `robot`."""
        entities = {name: name for name in self._fleet}
        own = next((name for name, frame in self._fleet.items() if frame == self._base_frame), None)
        if own is not None:
            entities["robot"] = own
        return entities

    def _sample(self, now: float, pose: tuple[float, float, float], offset: tuple[float, float], world: LoadedWorld) -> Sample:
        levels = world.level_ids
        peds = {authored_name(name, levels): (x - offset[0], y - offset[1]) for name, x, y in self._peds_map}
        robots = self._robots(pose, offset)
        self._known.update(peds)
        self._known.update(robots)
        return Sample(
            t=now,
            robots=robots,
            peds=peds,
            field=lambda entity, field: self._semantics.field(entity, field, levels),
            known=frozenset(self._known),
            clips={authored_name(name, levels): playing for name, playing in self._clips.items()},
            walls=world.walls,
            family=lambda entity, family: self._semantics.family(entity, family, levels),
            holding=self._semantics.holding(self._entities(), levels),
        )

    def _tick(self) -> None:
        if self._pending:
            self._try_begin()
        if self._state != ACTIVE or not self._begun or self._pose is None or self._offset is None:
            return
        now = self._now()
        dt = self._period if self._last_tick is None else min(max(now - self._last_tick, 0.0), MAX_DT_S)
        self._last_tick = now
        with self._world_lock:
            world = self._world
        sample = self._sample(now, self._pose, self._offset, world)
        try:
            self._realizer.tick(sample, world.zones, dt)
        except (ValueError, OSError) as error:
            self._fail(str(error))
            return
        self._beat.pulse()
        fired = self._realizer.fired
        for event in fired[self._logged :]:
            self.get_logger().info(f"{self._cap} event {event.index} at t={event.t:.2f}: {event.text}")
        for text in self._realizer.unresolved:
            if text not in self._warned:
                self._warned.add(text)
                self.get_logger().warning(f"{self._cap} ref of episode {self._key[0]} phase {self._key[1]}: {text!r} names something the env does not publish, it cannot hold until it does")
        changed = len(fired) != self._logged
        self._logged = len(fired)
        if self._realizer.done:
            self._realizer.release()
            self._set_state(DONE)
        elif changed or now - self._last_status >= STATUS_PERIOD_S:
            self._publish_status()


def main() -> None:
    rclpy.init()
    spin_node(ScriptDriver())
