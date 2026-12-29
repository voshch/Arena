from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import time
import typing

import ament_index_python
import arena_bringup.extensions.NodeLogLevelExtension as NodeLogLevelExtension
import arena_runtime_msgs.msg
import attrs
import geometry_msgs.msg
import launch
import launch.launch_description_sources
import launch_ros
import rclpy
import rclpy.logging
import rclpy.node
import rclpy.publisher
import rclpy.qos
import rclpy.time
import sensor_msgs.msg
import shapely
import shapely.affinity
import std_msgs.msg
import tf2_ros
from arena_rclpy_mixins.Async import LaunchHandle, ProcessCrash, ProcessCrashed
from arena_rclpy_mixins.params import declare
from arena_rclpy_mixins.shared import FrameNamespace, Namespace
from arena_rclpy_mixins.Time import Time
from arena_robots.bringup import task_server
from arena_robots.caps import BodySpec, MobileSpec, typed_fields
from arena_robots.champ import served_champ_files
from arena_robots.helpers import helper_actions
from arena_robots.policies import POLICY_CONTROLLER
from arena_robots.Robot import RobotView
from arena_runtime_msgs.msg import PhaseObject
from arena_simulation_setup.shared.conditions import render_until
from arena_simulation_setup.shared.task import condition_entities

from arena_runtime._node import NodeInterface
from arena_runtime.env.constants import Constants
from arena_runtime.env.environment_manager import EnvironmentManager
from arena_runtime.env.node_watch import NodePinger
from arena_runtime.env.robot_manager.controller_manager_client import ControllerManagerClient
from arena_runtime.env.robot_manager.controller_transitions import next_transition
from arena_runtime.env.robot_manager.follow_goal import GOAL_ROTATION_RAD, FollowObserver
from arena_runtime.env.robot_manager.task_runner import PhaseState, TaskRunner, Transition, phase_object_names, standoff_pose
from arena_runtime.env.stream_watch import EnvFault, Now, PoseWatch
from arena_runtime.humans import MAX_ROBOT_SPEED
from arena_runtime.lockstep import drop_channels
from arena_runtime.node_params import NodeParams
from arena_runtime.shared import Orientation, Pose, Position, PositionRadius, Robot, footprint_radius
from arena_runtime.sim._interface import SimUnavailable
from arena_runtime.sim.policy_io import exchange_dt

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from arena_robots.caps import RobotCaps
    from arena_simulation_setup.shared.conditions import EpisodeCondition
    from arena_simulation_setup.shared.judge import Sample, Zones

    from arena_runtime.env.adapters import Adapter, Drive, ResetContext
    from arena_runtime.env.adapters.mobile import MobileAdapter
    from arena_runtime.env.request import ElevatorRidePhase, FollowPhase, GoToPhase, TaskKind, TaskPhase, TaskRequest
    from arena_runtime.env.robot_manager.fall_tracker import FallTrackerNode


_DEPRECATED_WARNED: set[tuple[str, str, str]] = set()

_NAV2_QUIET_NODES = (
    'behavior_server',
    'bt_navigator',
    'controller_server',
    'lifecycle_manager_navigation',
    'nav2_container',
    'planner_server',
    'smoother_server',
    'velocity_smoother',
    'waypoint_follower',
)
_NAV2_QUIET_RULES = '+[' + ', '.join(f'**/{n}:error' for n in _NAV2_QUIET_NODES) + ']'

_MOVEIT_QUIET_RULES = '+[**/moveit/**:error]'

_COLLISION_MONITOR_RULES = '+[**/collision_monitor:info]'

_CONTROLLER_POLL = 0.2
_POLICY_TIMEOUT = 120.0
_REPLACED_TIMEOUT = 60.0
_REPLACED_PING = 1.0
_CM_CALL_TIMEOUT = 10.0
_CM_REFUSAL_GRACE_S = 20.0
_CM_SWITCH_TIMEOUT = 60.0
_CM_SWITCH_TIMED_OUT = "timed out"
_ZONE_TARGET_MARGINS = (0.3, 0.15, 0.0)

_JUMP_WINDOW_NS = 1_000_000

_TELEPORT_TOLERANCE = 0.3
_TELEPORT_SETTLE_TIMEOUT = 2.0
_TELEPORT_POLL = 0.02
_TELEPORT_ATTEMPTS = 3
_TELEPORT_TICK_CAP = 5
_TELEPORT_TICK_WAIT = 0.5
_REST_SPEED = 0.01
_REST_TURN = 0.05
_SWAY = 0.15
_REST_TIME = 0.35
_REST_MARGIN = 1.0
_REST_SAMPLES = 8


def reject_cap_field_overlay(cap: str, keys: Iterable[str], fields: Collection[str]) -> None:
    """Raises on a `robot.<cap>.<key>` launch key whose first segment is a field of the cap file, which only a per-instance override can change."""
    for key in keys:
        field = key.partition('.')[0]
        if field in fields:
            raise ValueError(f"robot.{cap}.{key} names the cap field {field!r}, which `robot.{cap}.<key>` cannot set (it only passes adapter arguments). Override it per robot instance with robot:=<model>[{cap}.{key}=<value>] or `{cap}.{key}: <value>` in the setup file, `{cap}.{key}=*<factor>` scales it.")


def cap_file_fields(cap: str, cap_raw: dict[str, typing.Any], adapter_kinds: Collection[str]) -> frozenset[str]:
    """Top-level fields of the mobile cap file (its non-adapter keys plus the typed fields), empty for instance caps keyed by instance."""
    if cap != 'mobile':
        return frozenset()
    return frozenset({key for key in cap_raw if key not in adapter_kinds} | typed_fields(MobileSpec))


def bound_kind_overlay(overlay: Mapping[str, typing.Any], kind: str, kinds: Collection[str]) -> tuple[dict[str, typing.Any], list[str]]:
    """The flat keys of a `robot.<cap>.<key>` overlay with the `<kind>.<key>` entries of the bound kind over them, and the keys that name another kind."""
    flat: dict[str, typing.Any] = {}
    own: dict[str, typing.Any] = {}
    foreign: list[str] = []
    for key, value in overlay.items():
        head, _, rest = key.partition('.')
        if not rest or head not in kinds:
            flat[key] = value
        elif head == kind:
            own[rest] = value
        else:
            foreign.append(key)
    return flat | own, foreign


def log_level_actions(spec: str) -> list[NodeLogLevelExtension.SetGlobalLogLevelAction]:
    """Rule set for a robot launch: ``spec`` with nav2 and moveit quieted wherever it names no node."""
    return [
        NodeLogLevelExtension.SetGlobalLogLevelAction(spec),
        NodeLogLevelExtension.SetGlobalLogLevelAction(_NAV2_QUIET_RULES, fallback=True),
        NodeLogLevelExtension.SetGlobalLogLevelAction(_MOVEIT_QUIET_RULES, fallback=True),
        NodeLogLevelExtension.SetGlobalLogLevelAction(_COLLISION_MONITOR_RULES, fallback=True),
    ]


class RobotManager(NodeInterface):
    """Manages the goal and start position of a robot for all task modes."""

    _namespace: Namespace
    _environment_manager: EnvironmentManager
    _start_pos: Pose
    _goal_pos: Pose
    _robot_radius: float
    _climbs: frozenset[str]
    _robot: Robot
    _move_base_pub: rclpy.publisher.Publisher
    _goal_pub: rclpy.publisher.Publisher
    _config: RobotView
    _adapters: dict[TaskKind, Adapter]
    _adapter_instances: list[Adapter]
    _cap_adapters: dict[str, str]
    _runner: TaskRunner
    _unsupported_kinds_logged: set[TaskKind]
    _dropped_kinds_logged: set[str]
    _abort_episode: Callable[[str], None] | None
    _on_collision: Callable[[], None] | None
    _on_fall: Callable[[], None] | None
    _fleet: Callable[[], Iterable[RobotManager]]
    _fall_tracker: FallTrackerNode | None
    floor_z: float
    _phase_failure: tuple[int, str] | None
    _adapterless_holds: set[int]
    _launch_handle: LaunchHandle | None
    _follow_observer: FollowObserver | None = None
    _judge_epoch: int = 0
    _stopping: bool = False
    _judged_pose: Pose | None = None

    @property
    def robot(self) -> Robot:
        return self._robot

    @property
    def robot_view(self) -> RobotView:
        return self._config

    @property
    def body(self) -> BodySpec:
        """This instance's effective body facts."""
        return self._caps.body

    @property
    def caps(self) -> RobotCaps:
        """This instance's effective caps: parts, frames and cap overrides."""
        return self._caps

    @property
    def tf_buffer(self) -> tf2_ros.Buffer:
        return self.node.tf_buffer

    @property
    def start_pos(self) -> Pose:
        return self._start_pos

    @property
    def goal_pos(self) -> Pose:
        return self._goal_pos

    @property
    def controls_orientation(self) -> bool:
        from arena_runtime.env.adapters.mobile import MobileAdapter

        return self._adapter.controls_orientation if isinstance(self._adapter, MobileAdapter) else True

    @property
    def is_drone(self) -> bool:
        return 'drone' in self._caps.available

    def _rest_height(self, position: Position) -> float:
        return self._config.model_params.z_offset + self._environment_manager.footing(position)

    def rest_altitude(self, local: Pose) -> float:
        """Return the height of the drone above its landed position at this local pose."""
        return local.position.z - self._rest_height(local.position)

    def altitude_band(self, position: Position) -> tuple[float, float]:
        """Return the absolute map-height limits over an env-local position."""
        band = self._caps.drone.altitude
        rest = self._rest_height(position)
        return rest + band.min, rest + band.max

    def to_map_pose(self, local: Pose) -> Pose:
        """Realize a task goal, adding the landed height for drones."""
        if self.is_drone:
            position = attrs.evolve(local.position, z=local.position.z + self._rest_height(local.position))
            local = attrs.evolve(local, position=position)
        return self._environment_manager.realize(local)

    def _base_transform(self) -> geometry_msgs.msg.TransformStamped | None:
        try:
            return self.node.tf_buffer.lookup_transform('map', self.base_frame, rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None

    @property
    def base_height(self) -> float | None:
        """Current height of the base frame above the floor plane of the robot's level (None during reset/respawn windows)."""
        t = self._base_transform()
        return None if t is None else t.transform.translation.z

    @property
    def pose_stamped(self) -> tuple[Pose, rclpy.time.Time] | None:
        """Current map-frame pose with its TF stamp (None during reset/respawn windows)."""
        t = self._base_transform()
        if t is None:
            return None
        tr = t.transform.translation
        pose = Pose(
            Position(tr.x, tr.y, tr.z if self.is_drone else 0.0),
            Orientation.from_msg(t.transform.rotation),
        )
        return pose, rclpy.time.Time.from_msg(t.header.stamp)

    def pose_at(self, at_ns: int) -> Pose | None:
        """Map-frame pose TF holds for the sim time `at_ns`, the latest one when TF has none that late, the one returned last while the robot jumps between two samples."""
        stamped = self.pose_stamped
        if stamped is None:
            return None
        newest, newest_ns = stamped[0], stamped[1].nanoseconds
        after_ns = min(at_ns + _JUMP_WINDOW_NS, newest_ns)
        if at_ns >= after_ns:
            self._judged_pose = newest
            return newest
        try:
            pose, after = self._interpolated_pose(at_ns), self._interpolated_pose(after_ns)
        except tf2_ros.TransformException:
            return newest
        step = math.hypot(after.position.x - pose.position.x, after.position.y - pose.position.y)
        if step > MAX_ROBOT_SPEED * (after_ns - at_ns) / 1e9:
            return newest if self._judged_pose is None else self._judged_pose
        self._judged_pose = pose
        return pose

    def _interpolated_pose(self, at_ns: int) -> Pose:
        t = self.node.tf_buffer.lookup_transform('map', self.base_frame, rclpy.time.Time(nanoseconds=at_ns)).transform
        tr = t.translation
        return Pose(Position(tr.x, tr.y, tr.z if self.is_drone else 0.0), Orientation.from_msg(t.rotation))

    @property
    def pose(self) -> Pose | None:
        """Current robot pose in the map frame (None during reset/respawn windows)."""
        stamped = self.pose_stamped
        return None if stamped is None else stamped[0]

    @property
    def goal(self) -> Pose | None:
        """Map-frame pose of the active GoToPhase, None without one or for a judge-only goto."""
        from arena_runtime.env.request import GoToPhase

        state = self._runner.active_state
        if state is None or not isinstance(state.phase, GoToPhase) or state.phase.pose is None or not state.phase.dispatch:
            return None
        return self.to_map_pose(state.phase.pose)

    @property
    def runner(self) -> TaskRunner:
        return self._runner

    @property
    def waiting(self) -> bool:
        """The active phase has arrived and is holding for its park time or `until` atom."""
        return self._runner.waiting

    def __init__(
        self,
        *args: object,
        namespace: Namespace,
        environment_manager: EnvironmentManager,
        robot: Robot,
        **kwargs: object,
    ):
        super().__init__(*args, **kwargs)

        self._config = robot.model.resolve_sync()
        self._caps = robot.caps_of(self._config)
        self._base_link: str | None = None

        self._namespace = namespace
        self._environment_manager = environment_manager

        self._start_pos = Pose()
        self._goal_pos = Pose()
        self._robot_radius = footprint_radius(self._caps, robot.model.name)
        self._rest_speed, self._rest_turn = (_SWAY, _SWAY) if self.walks else (_REST_SPEED, _REST_TURN)
        self._climbs = self._caps.mobile.climbs if 'mobile' in self._caps.available else frozenset()
        for warning in self._caps.warnings(self.node.physics.value):
            self._logger.warning(f"robot {robot.name!r}: {warning}")

        self._robot = robot
        self._robot.sim_path = self._environment_manager.realize(robot.name)
        self._robot.extra.setdefault('namespace', self.namespace)

        self._publish_goal_task: asyncio.Task | None = None
        self._send: tuple[PhaseState, asyncio.Task[None]] | None = None
        self._watchers: list[Callable[[RobotManager], None]] = []
        self._launch_handle = None
        self._task_phase_pub = self.node.create_publisher(
            arena_runtime_msgs.msg.TaskPhase,
            str(self.namespace("task_phase")),
            rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self._task_phase_key: tuple | None = None
        self._task_phase: arena_runtime_msgs.msg.TaskPhase | None = None
        self._publishers = [self._task_phase_pub]

        # Deferred to break the import cycle between this module and the adapters.
        from arena_runtime.env.adapters import ADAPTERS
        from arena_runtime.env.request import TaskKind

        caps_available = self._caps.available
        caps_to_kind: dict[str, str] = {}
        for cap in caps_available:
            if cap == 'drone':
                continue
            if cap == 'mobile' and not self._caps.mobile.drive:
                continue
            override = self._robot.adapters.get(cap)
            if override is not None:
                caps_to_kind[cap] = override
                continue
            param_name = f"robot.{cap}_adapter"
            default_kind = self.node.rosparam[str].get_unsafe(param_name, None)
            if default_kind is None:
                self._logger.warning(f"robot {self._robot.name!r} advertises cap {cap!r} but no default adapter is configured (param {param_name!r}); cap will be unbound.")
                continue
            caps_to_kind[cap] = default_kind

        self._adapters = {}
        self._adapter_instances = []
        self._pose_watch = PoseWatch()
        self._cap_adapters = {}

        for cap, kind in caps_to_kind.items():
            if cap not in ADAPTERS:
                raise AssertionError(f"robot {self._robot.name!r}: no adapter registry for cap {cap!r} (registered caps: {sorted(ADAPTERS)})")
            adapter_cls = ADAPTERS[cap].get(kind)
            declared_cap = adapter_cls._meta().cap
            if declared_cap != cap:
                raise AssertionError(f"adapter {kind!r} declares cap {declared_cap!r} but was selected for cap {cap!r} on robot {self._robot.name!r}")

            adapter_kwargs = self._adapter_kwargs_for(cap, kind)
            try:
                adapter = adapter_cls(robot_manager=self, **adapter_kwargs)
            except TypeError as exc:
                raise AssertionError(f"adapter {kind!r} rejected kwargs {sorted(adapter_kwargs)} for robot {self._robot.name!r}: {exc}") from exc

            missing = adapter.requires - caps_available
            if missing:
                raise AssertionError(f"adapter {kind!r} for robot {self._robot.name!r} missing caps {sorted(missing)}; robot declares {sorted(caps_available)}")

            for tk in adapter.accepts:
                if tk in self._adapters:
                    raise AssertionError(f"robot {self._robot.name!r}: TaskKind {tk!r} claimed by both {self._adapters[tk].kind!r} and {kind!r}")
                self._adapters[tk] = adapter
            self._adapter_instances.append(adapter)
            self._cap_adapters[cap] = kind

        self._adapter = next(
            (a for a in self._adapter_instances if TaskKind.GOTO_POSE in a.accepts),
            self._adapter_instances[0] if self._adapter_instances else None,
        )

        self._runner = TaskRunner(self._robot.name)
        self._placed = False
        self._unsupported_kinds_logged = set()
        self._dropped_kinds_logged = set()
        self._abort_episode = None
        self._on_collision = None
        self._on_fall = None
        self._fleet = tuple
        self._fall_tracker = None
        self.floor_z = 0.0
        self._phase_failure = None
        self._cabin_to_clear = ""
        self._adapterless_holds = set()

    def bind_abort(self, fn: Callable[[str], None]) -> None:
        self._abort_episode = fn

    def bind_collision(self, fn: Callable[[], None]) -> None:
        self._on_collision = fn

    def bind_fall(self, fn: Callable[[], None]) -> None:
        self._on_fall = fn

    def bind_fleet(self, fn: Callable[[], Iterable[RobotManager]]) -> None:
        self._fleet = fn

    def neighbors(self) -> list[shapely.Polygon]:
        """Ground outlines of the other robots on this robot's floor whose pose is known."""
        return [outline for other in self._fleet() if other is not self and math.isclose(other.floor_z, self.floor_z, abs_tol=1e-3) and (outline := other.outline()) is not None]

    def outline(self) -> shapely.Polygon | None:
        """The footprint at the current map pose, a disc of the robot's radius without one, None while the pose is unknown."""
        pose = self.pose
        if pose is None:
            return None
        x, y, yaw = pose.to_2d()
        if not all(map(math.isfinite, (x, y, yaw))):
            return None
        footprint = self._caps.mobile.footprint if 'mobile' in self._caps.available else None
        if footprint is None or len(footprint) < 3:
            return shapely.Point(x, y).buffer(self._robot_radius)
        return shapely.affinity.translate(shapely.affinity.rotate(shapely.Polygon(footprint), yaw, origin=(0, 0), use_radians=True), xoff=x, yoff=y)

    def report_fall(self) -> None:
        if self._on_fall is not None:
            self._on_fall()

    def report_collision(self) -> None:
        if self._on_collision is not None:
            self._on_collision()

    def _adapter_kwargs_for(self, cap: str, kind: str) -> dict[str, typing.Any]:
        try:
            cap_raw = self._caps.cap_section(cap)
        except FileNotFoundError:
            cap_raw = {}  # allocation-derived cap, no static caps.yaml section
        from arena_runtime.env.adapters import ADAPTERS

        bringup = ADAPTERS[cap].get(kind)._meta().bringup
        sub = cap_raw.get(kind, {})
        kwargs, deprecated = bringup.canonical(sub if isinstance(sub, dict) else {})
        # CLI overrides land as `robot.<cap>.<key>` ROS params; they overlay the
        # cap-file YAML so the bound adapter sees flag-level user intent.
        overlay = {key: param.value for key, param in self.node.get_parameters_by_prefix(f"robot.{cap}").items()}
        reject_cap_field_overlay(cap, overlay, cap_file_fields(cap, cap_raw, ADAPTERS[cap].keys()))
        own, foreign = bound_kind_overlay(overlay, kind, ADAPTERS[cap].keys())
        for key in foreign:
            self._logger.warning(f"robot {self._robot.name!r}: robot.{cap}.{key} has no effect, its {cap} adapter is {kind!r}")
        own, deprecated_own = bringup.canonical(own)
        for key in dict.fromkeys([*deprecated, *deprecated_own]):
            if (cap, kind, key) not in _DEPRECATED_WARNED:
                _DEPRECATED_WARNED.add((cap, kind, key))
                self._logger.warning(f"{kind} setting {key!r} is deprecated, use robot.{cap}.{kind}.{bringup.renamed[key]} (or {bringup.renamed[key]!r} in the caps file)")
        for key in bringup.unknown_settings(own):
            self._logger.warning(f"robot {self._robot.name!r}: robot.{cap}.{key} is no setting of its {kind!r} adapter and has no effect")
        kwargs.update(own)
        if cap == 'mobile':
            kwargs.setdefault('train_mode', declare(self.node, NodeParams.ROBOT_TRAIN).value)
            kwargs.setdefault('headless', declare(self.node, NodeParams.HEADLESS).value)
        return kwargs

    async def set_up_robot(self):
        self.floor_z = self._environment_manager.footing(self._robot.pose.position)
        self._robot.pose.position.z += self._config.model_params.z_offset + self.floor_z
        self._robot = (await self._environment_manager.spawn_robot((self._robot,)))[0]
        await self._environment_manager.spawn_robot_lights(self.name, [attrs.evolve(light, name=f'{self.name}_{light.name}', frame=self.frame.tf(light.frame)) for light in self._config.model_params.lights])

        _gen_goal_topic = self.namespace("goal_pose")

        self._stop_pub = self.node.create_publisher(geometry_msgs.msg.Twist, str(self.namespace("cmd_vel")), 1)
        self._teleport_pub = self.node.create_publisher(std_msgs.msg.Header, str(self.namespace("teleport")), 10)
        self._task_pose_pub = self.node.create_publisher(geometry_msgs.msg.PoseStamped, str(self.namespace("task_pose")), 10)
        self._goal_pub = self.node.create_publisher(
            geometry_msgs.msg.PoseStamped,
            _gen_goal_topic,
            10,
        )
        self._publishers += (self._stop_pub, self._teleport_pub, self._task_pose_pub, self._goal_pub)

    async def launch(self, node_names: set[str]):
        """Bring up the robot's navstack. Split from set_up_robot so callers can sequence the
        LaunchService run after spawn_world_obstacles (which it would otherwise starve)."""
        await self._launch_robot(node_names)

    @property
    def radius(self) -> float:
        return self._robot_radius

    @property
    def safe_distance(self) -> float:
        return self._robot_radius + self.node.conf.Robot.SPAWN_ROBOT_SAFE_DIST.value

    @property
    def model_name(self) -> str:
        return self._robot.model.name

    @property
    def name(self) -> str:
        return self._robot.name

    @property
    def frame(self) -> FrameNamespace:
        return self._robot.frame

    @property
    def base_frame(self) -> str:
        if self._base_link is None:
            self._base_link = self.body.base_frame
        return self.frame(self._base_link).raw()

    @property
    def environment_manager(self) -> EnvironmentManager:
        return self._environment_manager

    @property
    def accepts(self) -> frozenset[TaskKind]:
        """Task kinds this robot's bound adapters can dispatch."""
        return frozenset(self._adapters.keys())

    @property
    def cap_adapters(self) -> dict[str, str]:
        """Cap -> bound adapter kind, resolved at construction time."""
        return dict(self._cap_adapters)

    @property
    def namespace(self) -> Namespace:
        return self._namespace(self._robot.name)

    def _stop_current_task(self) -> None:
        self._runner.stop()
        self._cancel_send()
        self._follow_observer = None
        self._phase_failure = None
        if self._publish_goal_task is not None:
            self._publish_goal_task.cancel()
            self._publish_goal_task = None

    def stop_task(self) -> None:
        """Drop the unfinished phases and cancel every in-flight adapter goal, the stop half of reassigning the robot with `submit_task`."""
        self._stop_current_task()
        for adapter in self._adapter_instances:
            adapter.cancel_goals()
        self.node.on_task_submitted(self)

    def _outcome_for_phase(self, phase: TaskPhase) -> tuple[int | None, str | None]:
        """Return (status, reason) for the phase that just completed."""
        from arena_runtime.env.request import kind_of

        kind = kind_of(phase)
        adapter = self._adapters.get(kind)
        if adapter is None:
            from arena_robots_msgs.action import GotoPose, PlayGesture, ReachPose

            from arena_runtime.env.request import TaskKind

            _UNSUPPORTED_CAP: dict[TaskKind, int] = {
                TaskKind.GOTO_POSE: GotoPose.Result.STATUS_UNSUPPORTED_CAP,
                TaskKind.REACH_POSE: ReachPose.Result.STATUS_UNSUPPORTED_CAP,
                TaskKind.PLAY_GESTURE: PlayGesture.Result.STATUS_UNSUPPORTED_CAP,
            }
            status = _UNSUPPORTED_CAP.get(kind)
            reason = f"no adapter for {kind.name} on robot {self.name}"
            return status, reason
        status = adapter.client_for(kind).status
        reason = adapter.client_for(kind).reason
        return status, reason

    def fail_phase(self, reason: str) -> None:
        """Fail the active phase with `reason` on the next tick, for an adapter that finds its goal unreachable."""
        if self._runner.active is not None:
            self._phase_failure = (self._runner.active, reason)

    def begin_episode(self) -> None:
        self._judge_epoch += 1
        self._cancel_send()
        self._stopping = False
        self._judged_pose = None
        self._runner.begin_episode()
        self._follow_observer = None
        self._task_phase_key = None
        self._publish_task_phase(None)
        self._placed = False
        self._phase_failure = None
        self._cabin_to_clear = ""
        self._adapterless_holds = set()

    @property
    def goal_in_flight(self) -> bool:
        """Whether the goal of a phase the tick dispatched is still being sent."""
        return self._send is not None and not self._send[1].done()

    @property
    def placed(self) -> bool:
        """Whether this episode's reset has landed the robot, before that its pose is the previous one."""
        return self._placed

    def map_pose_stamped(self, pose: Pose) -> geometry_msgs.msg.PoseStamped:
        """`pose` in the map frame, stamped with the current sim time, at least that of the robot pose seen last."""
        msg = geometry_msgs.msg.PoseStamped()
        msg.header.frame_id = "map"
        seen = self.pose_stamped
        msg.header.stamp = (self.node.sim_time if seen is None else max(self.node.sim_time, Time.from_rclpy(seen[1]))).to_msg()
        msg.pose = pose.to_msg()
        return msg

    def publish_goal(self, goal: Pose) -> None:
        """Make the map-frame `goal` the robot's goal and publish it once on `<ns>/goal_pose`."""
        self._goal_pos = goal
        self._goal_pub.publish(self.map_pose_stamped(goal))

    def publish_task_pose(self, pose: Pose, at_ns: int) -> None:
        """Pose the judge sees on its tick of sim time `at_ns`, in the env-local `<prefix>/map` frame, recorded so replay judges the same pose."""
        msg = geometry_msgs.msg.PoseStamped()
        msg.header.frame_id = self._environment_manager.realize("map")
        msg.header.stamp = Time.from_nanoseconds(at_ns).to_msg()
        msg.pose = pose.to_msg()
        self._task_pose_pub.publish(msg)

    def set_episode_conditions(self, conditions: Sequence[EpisodeCondition]) -> None:
        self._judge_epoch += 1
        self._runner.set_episode_conditions(conditions)
        self._environment_manager.frame_objects({name for condition in conditions for name in condition_entities(condition)})

    def finish_episode(self) -> str | None:
        return self._runner.finish_episode()

    def _dispatch_pose(self, phase: GoToPhase) -> Pose | None:
        """Pose a goto without one dispatches to: the robot's own for a hold, a standoff next to the pedestrian for a ped target, None while either is unknown or the reset has not landed the robot."""
        pose = self.pose if self._placed else None
        if pose is None:
            return None
        here = self._environment_manager.ezilear(pose)
        if phase.hold:
            if self.is_drone:
                here.position.z = self.rest_altitude(here)
            return here
        ped = self.node._sample.peds.get(phase.target)
        if ped is None:
            return None
        goal = standoff_pose((here.position.x, here.position.y), ped)
        if self.is_drone:
            goal.position.z = self.rest_altitude(here)
        return goal

    @staticmethod
    def _driver_hints(phase: TaskPhase) -> tuple[str, str, float]:
        """The target, instance and yaw tolerance of a phase's TaskPhase message, NaN when the judge checks no heading."""
        from arena_runtime.env.request import FollowPhase, GoToPhase, PlayGesturePhase, ReachPhase

        if isinstance(phase, FollowPhase):
            return phase.target, "", GOAL_ROTATION_RAD
        if isinstance(phase, GoToPhase):
            angle = phase.tolerance_angle
            judged = phase.pose is not None and phase.target is None and angle is not None and angle > 0.0
            return "", "", float(angle) if judged and angle is not None else math.nan
        if isinstance(phase, ReachPhase):
            return phase.named_target or "", phase.instance, math.nan
        if isinstance(phase, PlayGesturePhase):
            return phase.gesture or "", phase.instance, math.nan
        return "", "", math.nan

    def publish_follow_goal(self, goal: Pose) -> None:
        """Give the scripted drivers the map-frame standoff `goal` of the active follow phase."""
        if self._follow_observer is not None:
            self._follow_observer.goal = self._environment_manager.ezilear(goal)
            self._publish_task_phase(self._runner.active_state)

    def _phase_objects(self, state: PhaseState) -> list[PhaseObject]:
        """The spawned objects the phase and the conditions over it address, each with its TF frame."""
        environment = self._environment_manager
        conditions = [scoped.condition for scoped in self._runner.scoped if scoped.covers(state.index)]
        return [PhaseObject(key=key, name=name, link=link, frame=environment.object_frame(f"{name}/{link}" if link and environment.has_link(name, link) else name)) for key, name, link in phase_object_names(state, conditions) if environment.has_object(name)]

    def _publish_task_phase(self, state: PhaseState | None) -> None:
        """Publish the active phase on `<ns>/task_phase` once per phase and goal, again with the last goal when its objects change, the idle message for no phase."""
        from arena_runtime.env.request import FollowPhase, GoToPhase

        episode = self.node.episode_id
        pose = None
        if state is not None and isinstance(state.phase, GoToPhase):
            phase = state.phase
            pose = phase.pose if phase.pose is not None or phase.hold else self._dispatch_pose(phase)
        elif state is not None and isinstance(state.phase, FollowPhase) and self._follow_observer is not None:
            pose = self._follow_observer.goal
        key = (episode, -1 if state is None else state.index, None if pose is None else tuple(round(v, 1) for v in pose.to_2d()))
        objects = [] if state is None else self._phase_objects(state)
        last = self._task_phase
        if last is not None and key == self._task_phase_key:
            if objects == list(last.objects):
                return
            message = copy.copy(last)
            message.header = std_msgs.msg.Header()
        else:
            message = arena_runtime_msgs.msg.TaskPhase(
                episode=str(episode),
                phase=-1,
                yaw_tolerance=math.nan,
                has_goal=pose is not None,
                world=self.node._episodes.current.world,
                scenario=self.node.rosparam[str].get_unsafe("task.scenario.file", None) or "",
                occluder_height=math.nan if self.node._occluder_height is None else self.node._occluder_height,
            )
            if state is not None:
                phase = state.phase
                message.phase = state.index
                message.kind = "hold" if isinstance(phase, GoToPhase) and phase.hold else phase.kind
                message.task = state.task
                message.target, message.instance, message.yaw_tolerance = self._driver_hints(phase)
                message.ref = "" if phase.ref is None else json.dumps(phase.ref.serialize())
            if pose is not None:
                message.goal = pose.to_msg()
        message.objects = objects
        message.header.stamp = self.node.sim_time.to_msg()
        message.header.frame_id = "map"
        self._task_phase_key = key
        self._task_phase = message
        self._task_phase_pub.publish(message)

    async def _dispatch(self, state_index: int) -> None:
        """Dispatch one phase to its adapter and wait until its goal is sent."""
        goal = self._begin_dispatch(state_index)
        if goal is not None:
            await self._send_goal(*goal)

    def _dispatch_in_background(self, state_index: int) -> None:
        """Dispatch one phase to its adapter, sending its goal in a task the tick does not wait for."""
        goal = self._begin_dispatch(state_index)
        if goal is not None:
            self._send = (goal[0], asyncio.ensure_future(self._send_goal_warning(*goal)))

    async def _send_goal_warning(self, state: PhaseState, adapter: Adapter, dispatched: TaskPhase) -> None:
        from arena_runtime.env.request import kind_of

        try:
            await self._send_goal(state, adapter, dispatched)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            kind = kind_of(state.phase)
            self._logger.warning(f"robot {self.name!r}: sending its {kind.name} goal to {adapter.client_for(kind).action_endpoint()} failed: {exc!r}")

    def _cancel_send(self) -> None:
        """Stop waiting for the goal of a phase that is no longer active, a goal its server accepts later is canceled."""
        if self._send is not None:
            self._send[1].cancel()
            self._send = None

    def _sending(self, state: PhaseState) -> bool:
        """Whether the goal of `state` is still being sent, dropping a send whose phase is no longer the active one."""
        if self._send is None:
            return False
        sent, task = self._send
        if sent is not state:
            self._cancel_send()
            return False
        if not task.done():
            return True
        self._send = None
        return False

    def _begin_dispatch(self, state_index: int) -> tuple[PhaseState, Adapter, TaskPhase] | None:
        """Mark one phase dispatched, a hold or ped-target phase taking its pose from the live state, and return what its goal is sent with if it has one."""
        from arena_runtime.env.request import ElevatorRidePhase, GoToPhase, kind_of

        self._cancel_send()
        state = self._runner.phases[state_index]
        phase = state.phase
        self._follow_observer = None
        self._publish_task_phase(state)
        if self.is_drone and isinstance(phase, GoToPhase) and phase.dispatch and phase.pose is not None:
            altitude = phase.pose.position.z
            band = self._caps.drone.altitude
            if altitude != 0.0 and not band.min <= altitude <= band.max:
                state.dispatched = True
                self.fail_phase(f"goal altitude {altitude:g} m is outside the drone flight band [{band.min:g}, {band.max:g}] m")
                return None
        if isinstance(phase, GoToPhase) and phase.hold and kind_of(phase) not in self._adapters:
            self._adapterless_holds.add(state_index)
        if isinstance(phase, GoToPhase) and phase.pose is None and (phase.dispatch or phase.hold):
            pose = self._dispatch_pose(phase)
            if pose is None:
                return None
            phase = attrs.evolve(phase, pose=pose)
            state.phase = phase
            state.monitor.phase = phase
            self.node.on_task_submitted(self)
            self._publish_task_phase(state)
        state.dispatched = True
        if isinstance(phase, GoToPhase) and not phase.dispatch:
            return None
        if isinstance(phase, ElevatorRidePhase):
            self._set_elevator_target(phase)
        kind = kind_of(phase)
        adapter = self._adapters.get(kind)
        if adapter is None:
            if state_index in self._adapterless_holds:
                return None
            if kind not in self._unsupported_kinds_logged:
                self._unsupported_kinds_logged.add(kind)
                self._logger.warning(f"robot {self.name!r} has no adapter for phase kind {kind.name!r}; synthesizing UNSUPPORTED_CAP failure on next tick")
            return None
        dispatched = attrs.evolve(phase, pose=self.to_map_pose(phase.pose)) if isinstance(phase, GoToPhase) and phase.pose is not None else phase
        return state, adapter, dispatched

    async def _send_goal(self, state: PhaseState, adapter: Adapter, dispatched: TaskPhase) -> None:
        """Send the goal of `state` through its adapter, cancel it if the phase stopped being active meanwhile."""
        from arena_runtime.env.adapters.mobile import MobileAdapter
        from arena_runtime.env.request import FollowPhase

        await adapter.dispatch_phase(dispatched, self)
        if self._runner.active_state is not state:
            adapter.cancel_goals()
            return
        if self._publish_goal_task is not None:
            self._publish_goal_task.cancel()
            self._publish_goal_task = None
        self._note_goal_inputs(state)
        if isinstance(adapter, MobileAdapter) and not isinstance(dispatched, FollowPhase):
            self._publish_goal_task = asyncio.create_task(adapter.publish_goal_loop())

    async def _tick_follow(self, phase: FollowPhase, state: PhaseState, sample: Sample, adapter: MobileAdapter) -> None:
        if self._follow_observer is None:
            self._follow_observer = FollowObserver(phase.target, phase.noise, phase.delay, self.node.conf.General.RNG.stream("follow", self.name, state.index))
        observed = self._follow_observer.observe(sample, state.monitor.seen is not False)
        if observed is not None:
            await adapter.update_follow_goal(phase, self._environment_manager.realize(Position(*observed)), self)

    def _note_goal_inputs(self, state: PhaseState) -> None:
        """Record what the mobile adapter gave its planner for `state` and republish the episode record."""
        from arena_runtime.env.adapters.mobile import MobileAdapter
        from arena_runtime.env.request import kind_of

        adapter = self._adapters.get(kind_of(state.phase))
        if isinstance(adapter, MobileAdapter):
            self._runner.goal_inputs = adapter.goal_inputs
            state.instruction = adapter.instruction
            self.node.on_task_submitted(self)

    async def tick(self, sample: Sample, zones: Zones) -> Transition:
        """Judge the active phase on one tick, applying its outcome and dispatching the next phase."""
        from arena_runtime.env.adapters.mobile import MobileAdapter
        from arena_runtime.env.request import ElevatorRidePhase, FollowPhase, GoToPhase, kind_of

        state = self._runner.active_state
        if not self._placed:
            return Transition()
        epoch = self._judge_epoch
        await self._clear_on_cabin_open()
        if self._judge_epoch != epoch:
            return Transition()
        if state is None:
            self._publish_task_phase(None)
            return await self._settle(self._runner.step(sample, zones, None, (None, None)))
        self._publish_task_phase(state)
        if not state.dispatched:
            self._dispatch_in_background(state.index)
            state = self._runner.active_state
            if self._judge_epoch != epoch or state is None or not state.dispatched:
                return Transition()
        sending = self._sending(state)
        kind = kind_of(state.phase)
        adapter = self._adapters.get(kind)
        failure, self._phase_failure = self._phase_failure, None
        if failure is not None and failure[0] == state.index:
            transition = self._runner.fail_active(failure[1])
        elif adapter is None and state.index in self._adapterless_holds:
            transition = self._runner.step(sample, zones, None, (None, None))
        elif adapter is None:
            transition = self._runner.fail_active(self._outcome_for_phase(state.phase)[1] or "")
        elif isinstance(state.phase, FollowPhase):
            transition = self._runner.step(sample, zones, None, (None, None))
            if not sending and not transition.stop and transition.ended is None and isinstance(adapter, MobileAdapter):
                await self._tick_follow(state.phase, state, sample, adapter)
        else:
            action_done = None if isinstance(state.phase, GoToPhase) else not sending and bool(adapter.client_for(kind).is_done())
            dispatched = None if sending else self.active_dispatch_phase()
            if dispatched is not None:
                adapter.on_phase_tick(dispatched, self)
            ride = state.phase if isinstance(state.phase, ElevatorRidePhase) else None
            boarded = state.monitor.held
            unjudged = sending or ride is not None or (isinstance(state.phase, GoToPhase) and not state.phase.dispatch)
            transition = self._runner.step(sample, zones, action_done, (None, None) if unjudged else self._outcome_for_phase(state.phase), None if sending else adapter.signal)
            if ride is not None and transition.ended is state:
                self._set_elevator_target(ride, release=True)
                if state.outcome == "met":
                    self._cabin_to_clear = ride.exit_cabin
            elif ride is not None and state.monitor.held and not boarded:
                self._set_elevator_target(ride)
        return await self._settle(transition)

    async def _settle(self, transition: Transition) -> Transition:
        ended = transition.ended
        if ended is not None:
            self._follow_observer = None
            if self._send is not None and self._send[0] is ended:
                self._cancel_send()
        if ended is not None and ended.outcome == "failed":
            self._logger.info(f"robot {self.name!r} phase {ended.index} ({ended.phase.kind}) failed ({ended.reason})")
        elif ended is not None and ended.outcome == "dropped" and ended.loop is not None:
            until = ended.loop.phase.until_node
            self._logger.info(f"robot {self.name!r} left its loop at phase {ended.index} ({None if until is None else render_until(until)})")
        for scoped in transition.violated:
            self._logger.info(f"robot {self.name!r} condition {scoped.id} violated: {render_until(scoped.condition.p_node)}")
        if transition.stop:
            self._stop_current_task()
            self._stopping = True
            try:
                await asyncio.gather(*(adapter.cancel_and_wait() for adapter in self._adapter_instances))
            finally:
                if self._stopping:
                    self._stopping = False
                    if transition.abort is not None and self._abort_episode is not None:
                        self._abort_episode(transition.abort)
            return transition
        if ended is not None:
            await self._cancel_ended(ended)
        state = self._runner.active_state
        if ended is not None:
            self._release_adapter(ended, state)
        if state is not None and not state.dispatched:
            self._dispatch_in_background(state.index)
        return transition

    async def _cancel_ended(self, ended: PhaseState) -> None:
        """Cancel the action of a phase that ended before its server finished, a goto that arrived keeps its planner goal."""
        from arena_runtime.env.request import FollowPhase, TaskKind, kind_of

        kind = kind_of(ended.phase)
        adapter = self._adapters.get(kind)
        if adapter is not None and (kind is not TaskKind.GOTO_POSE or isinstance(ended.phase, FollowPhase) or ended.outcome == "dropped"):
            await adapter.cancel_and_wait((kind,))

    def _release_adapter(self, ended: PhaseState, following: PhaseState | None) -> None:
        """Stop what the adapter of an ended phase still drives unless the following phase runs on it, so a met goto does not keep turning the robot."""
        from arena_runtime.env.adapters.mobile import MobileAdapter
        from arena_runtime.env.request import kind_of

        adapter = self._adapters.get(kind_of(ended.phase))
        if adapter is None or (following is not None and self._adapters.get(kind_of(following.phase)) is adapter):
            return
        adapter.cancel_goals()
        if isinstance(adapter, MobileAdapter) and self._publish_goal_task is not None:
            self._publish_goal_task.cancel()
            self._publish_goal_task = None

    async def _clear_on_cabin_open(self) -> None:
        """Run the adapters' `on_cabin_open` once the cabin that delivered the robot reports its door open."""
        if not self._cabin_to_clear or self.node._semantic_value(self._cabin_to_clear, "cabin_door") != "open":
            return
        self._cabin_to_clear = ""
        results = await asyncio.gather(*(a.on_cabin_open(self) for a in self._adapter_instances), return_exceptions=True)
        for adapter, result in zip(self._adapter_instances, results, strict=True):
            if isinstance(result, BaseException):
                self._logger.error(f"adapter {adapter.kind!r} on_cabin_open failed: {result!r}")

    def _set_elevator_target(self, phase: ElevatorRidePhase, *, release: bool = False) -> None:
        """Point a multi-destination boarding elevator at the ride's destination, `release` writes '' to hand it back."""
        if not phase.destination or not phase.target:
            return
        value = '' if release else phase.destination
        if self.node._set_semantic(phase.target, 'target', value):
            self._logger.debug(f"robot {self.name!r}: elevator {phase.target!r} target -> {value!r}")

    async def hold_start(self) -> None:
        """Keep each adapter from moving the robot until `on_start`."""
        for adapter in dict.fromkeys(self._adapters.values()):
            await adapter.hold_start()

    async def come_to_rest(self, pose: Pose) -> None:
        """Stop the robot and let it come to rest before a teleport to `pose`."""
        await asyncio.gather(*(a.before_move(pose, self) for a in self._adapter_instances))
        self._stop_pub.publish(geometry_msgs.msg.Twist())
        await self._await_rest()

    async def before_start(self) -> None:
        """Let each adapter act last in the reset, before the episode's start time is taken."""
        for adapter in dict.fromkeys(self._adapters.values()):
            await adapter.before_start()

    async def on_start(self) -> None:
        """Let each adapter move the robot from the episode's start time on."""
        for adapter in dict.fromkeys(self._adapters.values()):
            await adapter.on_start()

    @property
    async def is_done(self) -> bool:
        """Whether every submitted phase has ended and a stopped task has cancelled its goals."""
        return self._runner.done and not self._stopping

    def active_dispatch_phase(self) -> TaskPhase | None:
        """The active phase as its adapter received it, goto poses in the map frame, None for a judge-only goto."""
        from arena_runtime.env.request import GoToPhase

        state = self._runner.active_state
        if state is None or not state.dispatched:
            return None
        phase = state.phase
        if isinstance(phase, GoToPhase) and not phase.dispatch:
            return None
        if isinstance(phase, GoToPhase) and phase.pose is not None:
            return attrs.evolve(phase, pose=self.to_map_pose(phase.pose))
        return phase

    def _resolve_target(self, phase: GoToPhase) -> GoToPhase:
        """Give a named zone, door or elevator target its dispatch pose unless it carries one, a ped target keeps following the ped."""
        world = self.node._world_manager.world_compacted()
        corners = world.lookup_zone_polygon(phase.target) if phase.target is not None and phase.pose is None else None
        if corners is None:
            return phase
        if any(zone.name == phase.target for zone in world.zones):
            others = [PositionRadius(pose.position.x, pose.position.y, radius=manager.radius) for name, manager in self.node._robots_manager.managers.items() if name != self.name and (pose := manager.pose) is not None]
            zone = shapely.Polygon([(corner.x, corner.y) for corner in corners])
            position = None
            for margin in _ZONE_TARGET_MARGINS:
                inner = zone.buffer(-margin) if margin else zone
                if inner.is_empty:
                    continue
                try:
                    position = self.node._world_manager.get_position_on_map(self.safe_distance, others, forbid=False, polygon=inner)
                except RuntimeError:
                    continue
                break
            if position is None:
                raise ValueError(f"robot {self.name!r}: goto target {phase.target!r} has no free cell with {self.safe_distance:.2f} m clearance")
        else:
            position = world.point_resolver(self.node.conf.General.RNG.stream("robots", "target", self.name)).resolve(phase.target)
        return attrs.evolve(phase, pose=Pose(position=position, orientation=Orientation.identity()))

    def supports(self, phase: TaskPhase) -> bool:
        """Whether one of the robot's bound adapters accepts the phase's kind, or the phase is a hold the judge ends without one."""
        from arena_runtime.env.request import GoToPhase, kind_of

        return kind_of(phase) in self._adapters or (isinstance(phase, GoToPhase) and phase.hold)

    def supported(self, request: TaskRequest) -> TaskRequest | None:
        """The request without the phases the robot does not support, loops keeping their supported phases, None when no phase is left."""
        from arena_runtime.env.request import LoopPhase

        def keep(phases: Iterable[TaskPhase]) -> list[TaskPhase]:
            kept: list[TaskPhase] = []
            for phase in phases:
                if isinstance(phase, LoopPhase):
                    if inner := keep(phase.phases):
                        kept.append(attrs.evolve(phase, phases=inner))
                elif self.supports(phase):
                    kept.append(phase)
                elif phase.kind not in self._dropped_kinds_logged:
                    self._dropped_kinds_logged.add(phase.kind)
                    self._logger.info(f"robot {self.name!r} has no adapter for phase kind {phase.kind!r}, its task modes leave those phases out")
            return kept

        phases = keep(request.phases)
        return attrs.evolve(request, phases=phases) if phases else None

    async def submit_task(self, request: TaskRequest, start: Pose | None = None, pedestrians: Iterable[str] = ()) -> None:
        """Resolve a typed TaskRequest and append it to this episode's phases, dropping the unfinished ones of the previous request: with `stop_task` the way to reassign the robot. Phase poses are abstract until dispatch. `start` is the abstract pose the robot begins from, its current pose when omitted, `pedestrians` names the episode's declared pedestrians that are not spawned yet."""
        from arena_runtime.env.request import FollowPhase, GoToPhase, LoopPhase, TaskKind, kind_of, leaf_phases
        from arena_runtime.env.robot_manager.elevator_routing import route_phases

        if not request.phases:
            raise ValueError(f"TaskRequest has no phases; nothing to dispatch (robot={self.name!r})")
        self._environment_manager.frame_objects(request.entities())

        world_manager = self.node._world_manager
        if start is None:
            observed = self.pose
            start = self._environment_manager.ezilear(observed) if observed is not None else self._start_pos

        def resolve(phase: TaskPhase) -> TaskPhase:
            if isinstance(phase, LoopPhase):
                return attrs.evolve(phase, phases=[resolve(inner) for inner in phase.phases])
            return self._resolve_target(phase) if isinstance(phase, GoToPhase) else phase

        mobile = self._adapters.get(TaskKind.GOTO_POSE)
        walks = self._climbs if mobile is not None and mobile.routes_levels else frozenset()
        routed_phases = route_phases(
            [resolve(phase) for phase in request.phases],
            start.position,
            world_manager,
            robot_radius=self.radius,
            goal_tolerance=float(self.node.conf.Robot.GOAL_TOLERANCE_RADIUS.value),
            climbs=self._climbs - walks,
            walks=walks,
        )

        self.node._known_subjects.update(pedestrians)
        known_pedestrians = set(pedestrians) | set(self.node.ped_names())
        phases = [self._with_defaults(phase) for phase in routed_phases]
        for phase in leaf_phases(phases):
            if isinstance(phase, GoToPhase) and phase.signal:
                adapter = self._adapters.get(kind_of(phase))
                if adapter is None:
                    raise ValueError(f"robot {self.name!r}: goto phase expects signal {phase.signal!r}, but the robot has no {phase.kind} adapter to send it")
                signals = adapter.signals
                if phase.signal not in signals:
                    raise ValueError(f"robot {self.name!r}: goto phase expects signal {phase.signal!r}, its {phase.kind} adapter can send {sorted(signals)}")
            if isinstance(phase, GoToPhase) and phase.target is not None:
                known = set(world_manager.world_compacted().zone_ref_names()) | known_pedestrians
                if phase.target not in known:
                    raise ValueError(f"robot {self.name!r}: goto target {phase.target!r} is neither a zone, door, elevator nor a pedestrian")
            if isinstance(phase, FollowPhase):
                if phase.target not in known_pedestrians:
                    raise ValueError(f"robot {self.name!r}: follow target {phase.target!r} is not a known pedestrian")
            if not self.supports(phase) and kind_of(phase) not in self._unsupported_kinds_logged:
                self._logger.warning(f"robot {self.name!r} has no adapter for phase kind {phase.kind!r}, the phase will fail as UNSUPPORTED_CAP")

        states = self._runner.submit(phases, request.conditions, request.task)
        self.node.on_task_submitted(self)
        if states:
            await self._dispatch(states[0].index)

    def _with_defaults(self, phase: TaskPhase) -> TaskPhase:
        """Fill unset goto tolerances, hold time and signal from the launch parameters, zero angle for robots without heading control."""
        from arena_runtime.env.request import GoToPhase, LoopPhase

        if isinstance(phase, LoopPhase):
            return attrs.evolve(phase, phases=[self._with_defaults(inner) for inner in phase.phases])
        if not isinstance(phase, GoToPhase):
            return phase
        conf = self.node.conf.Robot
        if phase.tolerance_angle is not None:
            angle = float(phase.tolerance_angle)
        elif self.controls_orientation:
            angle = float(conf.GOAL_TOLERANCE_ANGLE.value)
        else:
            angle = 0.0
        return attrs.evolve(
            phase,
            tolerance_radius=float(conf.GOAL_TOLERANCE_RADIUS.value if phase.tolerance_radius is None else phase.tolerance_radius),
            tolerance_angle=angle,
            tolerance_height=0.1 if self.is_drone and phase.tolerance_height is None else phase.tolerance_height,
            hold_time=float(conf.GOAL_HOLD_TIME.value if phase.hold_time is None else phase.hold_time),
            signal=(str(conf.GOAL_SIGNAL.value) or None) if phase.signal is None else (phase.signal or None),
        )

    async def reset(self, ctx: ResetContext) -> dict[str, BaseException | None]:
        """Place a robot no mobile adapter places, fan out adapter on_reset hooks concurrently, return per-kind outcomes."""
        if ctx.start_pose is not None and "mobile" not in self._cap_adapters:
            await self.move(ctx.start_pose, stand=True)
        results = await asyncio.gather(
            *(a.on_reset(self, ctx) for a in self._adapter_instances),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, SimUnavailable):
                raise result
        outcomes: dict[str, BaseException | None] = {}
        for adapter, result in zip(self._adapter_instances, results, strict=True):
            if isinstance(result, BaseException):
                self._logger.error(f"adapter {adapter.kind!r} on_reset failed: {result!r}")
                outcomes[adapter.kind] = result
            else:
                outcomes[adapter.kind] = None
        self._placed = True
        state = self._runner.active_state
        if state is not None and state.dispatched:
            self._note_goal_inputs(state)
        return outcomes

    def _pose_stamp(self) -> rclpy.time.Time | None:
        """TF stamp of the robot's latest observed map pose, or None if TF has none."""
        stamped = self.pose_stamped
        return None if stamped is None else stamped[1]

    def _pose_error(self, target: Pose) -> tuple[float, rclpy.time.Time] | None:
        """Distance to the teleport target with its TF stamp, including height for drones."""
        stamped = self.pose_stamped
        if stamped is None:
            return None
        observed, stamp = stamped
        dz = observed.position.z - target.position.z if self.is_drone else 0.0
        return math.hypot(observed.position.x - target.position.x, observed.position.y - target.position.y, dz), stamp

    async def _await_teleport_landed(self, target: Pose, since: rclpy.time.Time | None) -> tuple[bool, float | None]:
        """Poll TF for a sample stamped after ``since`` within tolerance of ``target``, as ``(landed, last_error)``."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _TELEPORT_SETTLE_TIMEOUT
        last_error: float | None = None
        while True:
            sample = self._pose_error(target)
            if sample is not None:
                error, stamp = sample
                if since is None or stamp > since:
                    last_error = error
                    if error <= _TELEPORT_TOLERANCE:
                        return True, error
            if loop.time() >= deadline:
                return False, last_error
            await asyncio.sleep(_TELEPORT_POLL)

    async def _await_pose_after(self, target: Pose, seen: rclpy.time.Time | None) -> float | None:
        """Planar error of the first TF sample stamped after ``seen``, None if none arrives within a tick wait."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _TELEPORT_TICK_WAIT
        while True:
            sample = self._pose_error(target)
            if sample is not None and (seen is None or sample[1] > seen):
                return sample[0]
            if loop.time() >= deadline:
                return None
            await asyncio.sleep(_TELEPORT_POLL)

    async def _send_teleport(self, *, stand: bool) -> None:
        results = await self._environment_manager.move_robot((self.robot,), stand=stand)
        if not results or not all(results):
            raise RuntimeError(f"simulator rejected teleport of robot {self.name!r} (move_robot -> {tuple(results)})")

    def _teleport_unverifiable(self, wait: str) -> None:
        """Warn that no pose followed the teleport, raise when a caller drives the episodes."""
        base = self.base_frame
        detail = f"no map -> {base} transform" if self.pose_stamped is None else f"no map -> {base} sample newer than the teleport"
        reason = f"teleport of robot {self.name!r} is unverifiable within {wait}: {detail}"
        if self._environment_manager.moves_robots and not self.node.runs_own_episodes:
            raise EnvFault(reason)
        self._logger.warning(reason)

    def _teleport_never_landed(self, target: Pose, last_error: float | None) -> RuntimeError:
        observed = "unknown" if last_error is None else f"{last_error:.2f}m"
        return RuntimeError(f"teleport of robot {self.name!r} never landed: after {_TELEPORT_ATTEMPTS} attempts the robot is {observed} from target ({target.position.x:.2f}, {target.position.y:.2f}), tolerance {_TELEPORT_TOLERANCE}m")

    async def _teleport_stepped(self, target: Pose, *, stand: bool) -> bool:
        """Teleport on the held sim one physics step at a time, False when arena_runtime_node refuses or misses a step."""
        last_error: float | None = None
        for attempt in range(1, _TELEPORT_ATTEMPTS + 1):
            await self._send_teleport(stand=stand)
            for _ in range(_TELEPORT_TICK_CAP):
                seen = self._pose_stamp()
                if await self.node.step_tick() is None:
                    return False
                error = await self._await_pose_after(target, seen)
                if error is None:
                    continue
                last_error = error
                if error <= _TELEPORT_TOLERANCE:
                    return True
            if last_error is None:
                self._teleport_unverifiable(f"{_TELEPORT_TICK_CAP} steps")
                return True
            self._logger.warning(f"teleport of robot {self.name!r} did not land within {_TELEPORT_TICK_CAP} steps (attempt {attempt}/{_TELEPORT_ATTEMPTS}): observed {last_error:.2f}m from target ({target.position.x:.2f}, {target.position.y:.2f}), tolerance {_TELEPORT_TOLERANCE}m; retrying")
        raise self._teleport_never_landed(target, last_error)

    async def _teleport_windowed(self, target: Pose, *, stand: bool) -> None:
        """Teleport inside an unpause window, polling TF until the robot lands."""
        async with self.node.unpause_window():
            since = self._pose_stamp()
            last_error: float | None = None
            for attempt in range(1, _TELEPORT_ATTEMPTS + 1):
                await self._send_teleport(stand=stand)
                await self.node.await_sim_step(_TELEPORT_SETTLE_TIMEOUT)
                landed, last_error = await self._await_teleport_landed(target, since)
                if landed:
                    return
                if last_error is None:
                    self._teleport_unverifiable(f"{_TELEPORT_SETTLE_TIMEOUT}s")
                    return
                self._logger.warning(f"teleport of robot {self.name!r} did not land (attempt {attempt}/{_TELEPORT_ATTEMPTS}): observed {last_error:.2f}m from target ({target.position.x:.2f}, {target.position.y:.2f}), tolerance {_TELEPORT_TOLERANCE}m; retrying")
                since = self._pose_stamp()
            raise self._teleport_never_landed(target, last_error)

    async def _await_rest(self) -> None:
        """Run the sim, stopping the robot at each step, until for `_REST_TIME` it has stood still and neither its odometry nor a command said it drives, at most `_rest_limit` sim seconds."""
        if self._rested() and self._undriven():
            return
        last = self.pose_stamped
        deadline = self.node.sim_time + Time.from_float(self._rest_limit())
        rest = moved = turned = 0.0
        while last is not None and self.node.sim_time < deadline:
            since = self._pose_stamp()
            self._stop_pub.publish(geometry_msgs.msg.Twist())
            if not await self.node.step_seen(_TELEPORT_TICK_WAIT):
                return
            seen = await self._pose_after(since)
            if seen is None or seen[1] <= last[1]:
                continue
            elapsed = (seen[1] - last[1]).nanoseconds * 1e-9
            moved = math.hypot(seen[0].position.x - last[0].position.x, seen[0].position.y - last[0].position.y) / elapsed
            turned = abs(math.remainder(seen[0].orientation.to_yaw() - last[0].orientation.to_yaw(), math.tau)) / elapsed
            rest = rest + elapsed if moved <= self._rest_speed and turned <= self._rest_turn else 0.0
            if (self._rested() if self.walks else rest >= _REST_TIME) and self._undriven():
                return
            last = seen
        if last is not None:
            drives = " and ".join(f"was last driven at {drive.speed:.2f}, {self.node.sim_time.to_seconds() - drive.at:.2f} s ago" for drive in self._last_drives())
            self.node.get_logger().warning(f"robot {self.name!r} did not come to rest within {self._rest_limit():.2f} s of sim time before its start: it moves at {moved:.3f} m/s and turns at {turned:.3f} rad/s" + (f" and {drives}" if drives else ""))

    @property
    def walks(self) -> bool:
        """Whether the robot moves on legs, so that it sways while it stands."""
        return self._caps.walks

    def _rest_limit(self) -> float:
        """Sim seconds the robot gets to come to rest from top speed."""
        return max((adapter.braking_time for adapter in self._adapter_instances), default=0.0) + _REST_TIME + _REST_MARGIN

    def _last_drives(self) -> list[Drive]:
        return [drive for adapter in self._adapter_instances if (drive := adapter.last_drive) is not None]

    def _undriven(self) -> bool:
        now = self.node.sim_time.to_seconds()
        return all(now - drive.at >= _REST_TIME for drive in self._last_drives())

    def _rested(self) -> bool:
        """Whether TF shows the robot standing still over the last `_REST_TIME` before its latest pose."""
        last = self.pose_stamped
        if last is None:
            return False
        latest = last[1].nanoseconds
        for i in range(1, _REST_SAMPLES + 1):
            at = rclpy.time.Time(nanoseconds=latest - round(i * _REST_TIME * 1e9 / _REST_SAMPLES))
            try:
                t = self.node.tf_buffer.lookup_transform('map', self.base_frame, at).transform
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
                return False
            turned = abs(math.remainder(Orientation.from_msg(t.rotation).to_yaw() - last[0].orientation.to_yaw(), math.tau))
            if math.hypot(t.translation.x - last[0].position.x, t.translation.y - last[0].position.y) > self._rest_speed * _REST_TIME or turned > self._rest_turn * _REST_TIME:
                return False
        return True

    async def _pose_after(self, since: rclpy.time.Time | None) -> tuple[Pose, rclpy.time.Time] | None:
        """The first pose stamped after `since`, None when none comes within `_TELEPORT_TICK_WAIT`."""
        deadline = self.node.event_loop.time() + _TELEPORT_TICK_WAIT
        while self.node.event_loop.time() < deadline:
            seen = self.pose_stamped
            if seen is not None and (since is None or seen[1] > since):
                return seen
            await asyncio.sleep(_TELEPORT_POLL / 4)
        return None

    async def _apply_pose(self, pose: Pose, *, stand: bool = False):
        self.floor_z = self._environment_manager.footing(pose.position)
        pose.position.z += self._config.model_params.z_offset + self.floor_z
        self.robot.pose = pose

        # TF reports the realized map frame, pose is env-local
        target = self._environment_manager.realize(pose)
        if not stand:
            await self.come_to_rest(pose)
        self._teleport_pub.publish(std_msgs.msg.Header(stamp=self.node.sim_time.to_msg()))
        if not await self._teleport_stepped(target, stand=stand):
            await self._teleport_windowed(target, stand=stand)

        await asyncio.gather(*(a.on_move(pose, self) for a in self._adapter_instances))

    async def move(self, pose: Pose, *, stand: bool = False) -> None:
        """Teleport the robot to ``pose``, stand puts its joints at their initial positions and takes the robot as resting. Positioning only, no task dispatch."""
        self._start_pos = pose
        await self._apply_pose(pose, stand=stand)
        self._notify()

    def watch(self, fn: Callable[[RobotManager], None]) -> None:
        """Calls fn after every teleport and every dispatched task."""
        self._watchers.append(fn)

    def restart_watch(self) -> None:
        """Start `fault` over at the start of an episode."""
        now = Now.of(self.node)
        self._pose_watch.restart(now)
        for adapter in self._adapter_instances:
            adapter.restart_watch(now)

    def fault(self, limit: float, *, ended: bool = False) -> str | None:
        """What cuts the robot off from its env for over `limit` sim seconds, None while nothing does."""
        if not self._environment_manager.moves_robots:
            return None
        now = Now.of(self.node)
        if 'mobile' in self._caps.available:
            stamped = self.pose_stamped
            stamp = None if stamped is None else stamped[1].nanoseconds
            if stamp != 0 and (stale := self._pose_watch.fault(stamp, now, limit)) is not None:
                return stale
        return next((fault for adapter in self._adapter_instances if (fault := adapter.fault(now, limit, ended=ended)) is not None), None)

    def missed_inputs(self) -> str | None:
        """The inputs a planner of the robot ticked without in this episode, None when every tick had them."""
        return next((missed for adapter in self._adapter_instances if (missed := adapter.missed_inputs()) is not None), None)

    def stale_plan(self) -> str | None:
        """What a planner of the robot drives without at the end of an episode, None while its plans keep coming."""
        if not self._environment_manager.moves_robots:
            return None
        now = Now.of(self.node)
        return next((stale for adapter in self._adapter_instances if (stale := adapter.stale_plan(now)) is not None), None)

    def _notify(self) -> None:
        for fn in self._watchers:
            fn(self)

    async def _launch_robot(self, node_paths: set[str]):
        """Launch the robot's navstack via the bound adapters."""
        await asyncio.gather(*(a.ensure_services() for a in self._adapter_instances))
        launch_description = launch.LaunchDescription()
        current_log_level = rclpy.logging.get_logger_effective_level(self.node.get_logger().name).name.lower()
        for action in log_level_actions(self.node.conf.General.LOG_LEVEL.value or current_log_level):
            launch_description.add_action(action)

        launch_arguments = {
            'robot': self.model_name,
            'arena_env_node': self.node.get_fully_qualified_name(),
            'namespace': self.namespace,
            'frame': self._robot.frame.tf(),
            'use_sim_time': 'True',
        }

        launch_description.add_action(
            launch.actions.IncludeLaunchDescription(
                launch.launch_description_sources.PythonLaunchDescriptionSource(os.path.join(ament_index_python.packages.get_package_share_directory('arena_simulation_setup'), 'launch/robot.launch.py')),
                launch_arguments=launch_arguments.items(),
            )
        )

        from arena_runtime.env.adapters import AdapterCtx

        adapter_ctx = AdapterCtx(
            namespace=self.namespace,
            robot_name=self.model_name,
            frame=self._robot.frame.tf(),
            arena_env_node=self.node.get_fully_qualified_name(),
            env_namespace=self.node.get_namespace(),
            use_sim_time=True,
            base_frame=self.body.base_frame,
            odom_frame=self._robot.odom_frame(self._config),
            sensors=self._config.effective_sensors(self._robot.resolved_request, frames=self._robot.frames),
            tf_buffer=None,
            node_handle=self.node,
        )
        adapter_actions: list[launch.Action] = [
            launch_ros.actions.PushRosNamespace(str(self.namespace)),
            *(a.launch_description(adapter_ctx) for a in self._adapter_instances),
        ]
        if self._adapter_instances:
            adapter_actions.append(task_server([a.bringup for a in self._adapter_instances], frame=adapter_ctx.frame, use_sim_time=adapter_ctx.use_sim_time))
        bringup = self._config.bringup_launch
        if bringup is not None:
            bringup_arguments = {
                'base_frame': self._robot.frame.tf(self.body.base_frame),
                'odom_frame': self._robot.frame.tf(self._robot.odom_frame(self._config)),
                'use_sim_time': 'True',
                'urdf_path': str(self.caps.served_urdf().path),
                **(
                    {
                        'policy': self.caps.policy_spec.name,
                        'run_policy': str(self._runs_policy),
                        'contract_path': str(self.caps.policy_spec.contract_path),
                        'sim_tick_s': str(
                            exchange_dt(
                                self.node.physics.value,
                                declare(self.node, NodeParams.SIM_DT_PHYSICS).value,
                                declare(self.node, NodeParams.SIM_DT_ROS).value,
                            )
                        ),
                    }
                    if self.caps.policy_spec is not None
                    else {}
                ),
                **{name: str(path) for name, path in served_champ_files(self.caps).items()},
            }
            adapter_actions.append(
                launch.actions.IncludeLaunchDescription(
                    launch.launch_description_sources.PythonLaunchDescriptionSource(str(bringup)),
                    launch_arguments=bringup_arguments.items(),
                )
            )

        helpers = [*self._environment_manager.robot_helpers(self._robot), *(helper for a in self._adapter_instances for helper in a.helpers(adapter_ctx))]
        if self._adapter_instances:
            try:
                helpers.extend(self._adapter_instances[0].bringup.telemetry_helpers(acoustics=self._publishes_acoustics))
            except (OSError, ValueError, RuntimeError) as e:
                self.node.get_logger().error(f"Failed to add the telemetry publishers of robot {self.model_name!r}: {e!r}")
        adapter_actions.extend(helper_actions(helpers, str(self.namespace)))

        fall_limits = self._caps.mobile.fall if 'mobile' in self._caps.available else None
        if fall_limits is not None and self._fall_tracker is None:
            from arena_runtime.env.robot_manager.fall_tracker import FallTrackerNode

            self._fall_tracker = FallTrackerNode(self, fall_limits)

        launch_description.add_action(launch.actions.GroupAction(adapter_actions))

        async with self.node.unpause_window():
            await self.node.await_sim_step()
            pinger = NodePinger(self.node, str(self.namespace), 1)
            listed, servers = pinger.present(), pinger.action_servers()
            handle = await self.node.do_launch_tracked(launch_description)
            self._launch_handle = handle
            try:
                await handle.unless_crashed(self._await_launched(node_paths, pinger, listed, servers))
            except ProcessCrashed as crash:
                adapters = ", ".join(f"{cap} {kind}" for cap, kind in self._cap_adapters.items())
                raise ProcessCrashed(f"robot {self.name!r} ({adapters}) failed to start, the env itself is up: {crash}") from None

    async def _await_launched(self, node_paths: set[str], pinger: NodePinger, listed: set[str], servers: dict[str, set[bytes]]) -> None:
        """Wait until the launched adapters, controllers and policy are ready."""
        ready_timeout = self.node.conf.Robot.READY_TIMEOUT.value
        await asyncio.gather(*(a.await_ready(self, node_paths, ready_timeout) for a in self._adapter_instances))
        await self.bring_up_controllers()
        if self._runs_policy:
            await self._await_policy(min(ready_timeout, _POLICY_TIMEOUT))
        await self._await_replaced(pinger, listed, servers, min(ready_timeout, _REPLACED_TIMEOUT))
        for adapter in self._adapter_instances:
            await adapter.on_controllers_active(self)

    @property
    def crashes(self) -> tuple[ProcessCrash, ...]:
        """The processes of the robot's launch that crashed since it was set up."""
        return () if self._launch_handle is None else self._launch_handle.crashes

    async def _await_replaced(self, pinger: NodePinger, listed: set[str], servers: dict[str, set[bytes]], timeout: float) -> None:
        """Wait until the nodes and action servers listed before the launch, left by an earlier robot of this name, are the launched ones or gone."""
        try:
            async with asyncio.timeout(timeout):
                await pinger.replaced(listed, servers, _REPLACED_PING)
        except TimeoutError:
            self._logger.warning(f"robot {self.name!r}: not all of {sorted(listed)} are replaced after {timeout:.0f}s")
        finally:
            pinger.close()

    @property
    def _publishes_acoustics(self) -> bool:
        """Whether the robot's ego-noise level is published: the env has an acoustics backend or a recording directory."""
        arena = self.node.conf.Arena
        return arena.ACOUSTICS.value is not Constants.AcousticsSimulator.NONE or bool(arena.RECORD_DIR.value)

    @property
    def _runs_policy(self) -> bool:
        """Whether the simulator gives the robot's policy the joints to drive."""
        return POLICY_CONTROLLER in self._environment_manager.robot_controllers(self._robot)

    async def _await_policy(self, timeout: float) -> None:
        """Wait for the first action of the robot's policy."""
        acted = asyncio.Event()
        loop = asyncio.get_running_loop()
        sub = self.node.create_subscription(sensor_msgs.msg.JointState, str(self.namespace("legged", "action")), lambda _msg: loop.call_soon_threadsafe(acted.set), 1)
        try:
            await asyncio.wait_for(acted.wait(), timeout)
        except TimeoutError:
            raise RuntimeError(f"robot {self.name!r}: no policy action within {timeout:.0f}s") from None
        finally:
            self.node.destroy_subscription(sub)

    async def bring_up_controllers(self) -> None:
        """Drive this robot's controllers to active inside the caller's unpause window, raising only on a refusal that outlasts the manager's startup grace."""
        expected = self._environment_manager.robot_controllers(self._robot)
        if not expected:
            return
        cm = ControllerManagerClient(self.node, str(self.namespace("controller_manager")), call_timeout=_CM_CALL_TIMEOUT)
        started = time.monotonic()
        try:
            await cm.ensure()
            while True:
                states = await cm.states()
                if states is None:
                    await asyncio.sleep(_CONTROLLER_POLL)
                    continue
                step = next_transition(expected, states)
                if step is None:
                    return
                action, names = step
                match action:
                    case "fail":
                        raise RuntimeError(f"robot {self.name!r}: controllers finalized, cannot recover: {names}")
                    case "load":
                        ok = await cm.load(names[0])
                        detail = ""
                    case "configure":
                        ok = await cm.configure(names[0])
                        detail = ""
                    case "activate":
                        result = await cm.activate(names, switch_timeout_sec=_CM_SWITCH_TIMEOUT, timeout_sec=_CM_SWITCH_TIMEOUT + 1.0)
                        ok = None if result is None else result[0]
                        detail = "" if result is None else result[1]
                        if ok is False and _CM_SWITCH_TIMED_OUT in detail:
                            self._logger.warning(f"switch_controller {names} on {self.name!r}: {detail}, retrying")
                            ok = None
                    case _:
                        ok = None
                        detail = ""
                if ok is False and action in ("load", "configure") and time.monotonic() - started < _CM_REFUSAL_GRACE_S:
                    self._logger.warning(f"controller_manager refused {action} {names} on {self.name!r} while still starting, retrying")
                    ok = None
                if ok is False:
                    raise RuntimeError(f"robot {self.name!r}: controller_manager refused {action} {names}: {detail}")
                if ok is None:
                    self._logger.info(f"controller transition {action} {names} on {self.name!r} pending, re-reading")
                    await asyncio.sleep(_CONTROLLER_POLL)
        finally:
            cm.close()

    def _release(self) -> None:
        while self._publishers:
            self.node.destroy_publisher(self._publishers.pop())

    async def end_goals(self) -> None:
        self._cancel_send()
        await asyncio.gather(*(a.end_goals() for a in self._adapter_instances), return_exceptions=True)

    async def destroy(self):
        self._cancel_send()
        if self._publish_goal_task is not None:
            self._publish_goal_task.cancel()
            self._publish_goal_task = None
        if self._fall_tracker is not None:
            self._fall_tracker.destroy()
            self._fall_tracker = None
        await self.end_goals()
        results = await asyncio.gather(
            *(a.teardown() for a in self._adapter_instances),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, SimUnavailable):
                raise result
        for adapter, result in zip(self._adapter_instances, results, strict=True):
            if isinstance(result, Exception):
                self._logger.warning(f"adapter {adapter.kind!r} teardown failed: {result!r}")
        if self._launch_handle is not None:
            await self._launch_handle.shutdown()
        self._launch_handle = None
        await drop_channels(self.node, str(self.namespace))
        await self._environment_manager.remove_robot((self.robot,))
        await self._environment_manager.remove_robot_lights(self.name)
        await self.node.on_executor(self._release)
