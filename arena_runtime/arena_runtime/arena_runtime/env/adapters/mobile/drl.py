"""DRL planner adapter: spawns a venv-isolated planner subprocess via arena_planners bridge."""

from __future__ import annotations

import copy
import math
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from arena_robots.bringup.mobile.drl import DrlBringup, load_detector
from arena_robots.clients.goto_pose import GotoPoseClient
from arena_robots.task_kinds import TaskKind
from arena_robots_msgs.action import GotoPose
from arena_viz.kinds import DisplayKind
from launch.actions import GroupAction

from arena_runtime.env.adapters import MISSED_INPUTS_PREFIX, AdapterCtx, AdapterDisplayHint, AdapterMeta
from arena_runtime.env.adapters.mobile import MobileAdapter
from arena_runtime.env.request import FollowPhase, GoToPhase, TaskPhase

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Callable, Iterable

    import geometry_msgs.msg
    from arena_planners.bridge.edge_node import PlannerEdgeNode
    from arena_robots.caps import MobileSpec
    from rclpy.impl.rcutils_logger import RcutilsLogger

    from arena_runtime.env.adapters import ResetContext
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.env.stream_watch import Now
    from arena_runtime.shared import Pose, Position

_BEAT_STEPS = 20
_BEAT_STEP_TIMEOUT_S = 0.5


PEDS_CHOICES = ("truth", "perceived")
PEDESTRIANS_TYPE = "arena_people_msgs/PedestrianFrame"
_PERCEPTION_START_S = 120.0
_PLAN_SERVER = "planner_server"
_PLAN_SERVER_TIMEOUT = 120.0
_FIRST_PEOPLE_S = 2.0


def perceived_peds_topic(namespace: str) -> str:
    """The robot's absolute perceived_peds topic."""
    # Absolute, because the pedestrian collector resolves relative topics at the env namespace, not the robot's.
    return "/" + namespace.strip("/") + "/perceived_peds"


def use_perceived_peds(manifest: dict, namespace: str, period_s: float | None = None) -> list[str]:
    """Point the manifest's pedestrian datasources at the robot's perceived_peds topic, a message every `period_s`, and return their names."""
    topic = perceived_peds_topic(namespace)
    datasources = manifest.get("observations", {}).get("datasources", {})
    changed = []
    for name, source in datasources.items():
        if source.get("type") == PEDESTRIANS_TYPE:
            params = source.get("params") or {}
            source["params"] = {**params, "topic": topic, "period_s": period_s, "lag_s": 0.0, "first_within_s": _FIRST_PEOPLE_S}
            changed.append(name)
    return changed


@AdapterMeta.attach(
    accepts={TaskKind.GOTO_POSE},
    bringup=DrlBringup,
    client=GotoPoseClient,
    cap="mobile",
)
class DrlAdapter(MobileAdapter):
    cap_displays: ClassVar[tuple[AdapterDisplayHint, ...]] = (
        *MobileAdapter.cap_displays,
        AdapterDisplayHint(
            name="Perceived pedestrians",
            topic="{ns}/perceived_peds/markers",
            topic_type="visualization_msgs/MarkerArray",
            kind=DisplayKind.MARKER_ARRAY,
            topic_must_exist=True,  # only with robot.mobile.peds:=perceived
        ),
    )

    kind: ClassVar[str] = "drl"
    bringup: DrlBringup

    @property
    def controls_orientation(self) -> bool:
        return self._controls_orientation

    def __init__(
        self,
        robot_manager: RobotManager,
        *,
        planner: str,
        observations: dict | None = None,
        rate: float | None = None,
        deadline: float | None = None,
        config: dict | None = None,
        peds: str = "truth",
        detector: str = "dr_spaam",
        **bringup_kwargs: object,
    ) -> None:
        if peds not in PEDS_CHOICES:
            raise ValueError(f"robot.mobile.peds must be one of {PEDS_CHOICES}, got {peds!r}")
        self._peds = peds
        self._detector = detector
        if peds == "perceived":
            _require_perception(detector)
        config_override: dict = dict(config) if config else {}
        for key in [k for k in bringup_kwargs if k.startswith("config.")]:
            config_override[key.removeprefix("config.")] = bringup_kwargs.pop(key)
        super().__init__(robot_manager, **bringup_kwargs)

        package_name, sub_path = self._registry_planner(planner)

        self._planner_name = planner
        self._observations_override: dict = dict(observations) if observations else {}

        planner_script = sub_path / "planner.py"
        self._planner_command: list[str] = ["ros2", "run", package_name, "python", str(planner_script)]

        import yaml  # noqa: PLC0415

        manifest_path = sub_path / "planner.yaml"
        with open(manifest_path) as fh:
            manifest_dict: dict = yaml.safe_load(fh) or {}

        if self._observations_override:
            manifest_dict.setdefault("observations", {})
            _deep_merge(manifest_dict["observations"], self._observations_override)
        if config_override:
            manifest_dict.setdefault("config", {})
            _deep_merge(manifest_dict["config"], config_override)
        manifest_dict = self._adapt_manifest(manifest_dict)
        self._manifest: dict = manifest_dict
        self._rate: float = float(rate if rate is not None else manifest_dict.get("rate_hz", 10.0))
        self._deadline_s: float = float(deadline) if deadline is not None else 0.0

        depends = manifest_dict.get("depends") or {}
        self._depends_global_plan: bool = bool(depends.get("global_plan", False))
        self._controls_orientation: bool = bool(manifest_dict.get("controls_orientation", False))
        self._signals: frozenset[str] = frozenset(str(s) for s in manifest_dict.get("signals") or ())
        self._global_planner: str = str(bringup_kwargs.get("global_planner", "nav2/navfn"))

        self._handler_metadata: dict = {}
        if self._needs_global_plan():
            from arena_planners.resolver import (  # noqa: PLC0415
                ResolverError,
                resolve_global_planner,
                split_global_planner,
            )

            try:
                parsed = split_global_planner(self._global_planner)
            except ValueError as exc:
                raise ResolverError(f"DrlAdapter: invalid mobile.global_planner: {exc}") from exc
            assert parsed is not None  # _needs_global_plan checked
            family, _kind = parsed
            _launch_path, self._handler_metadata = resolve_global_planner(family)

        if self._needs_global_plan():
            from arena_robots.goal_to_plan_bridge import PLAN_REFUSED_TOPIC  # noqa: PLC0415

            self._watch_plans(replans=True, refusals=PLAN_REFUSED_TOPIC)
        self._edge_node: PlannerEdgeNode | None = None
        self._moved = False
        self._run_loop_task: asyncio.Task | None = None
        self._current_phase: TaskPhase | None = None
        self._parked = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _registry_planner(self, planner: str) -> tuple[str, Path]:
        """Package name and directory of the registry planner `planner`."""
        from arena_planners.resolver import ResolverError, planner_dir, resolve  # noqa: PLC0415

        resolved = resolve(planner)
        if resolved.source != "registry":
            raise ResolverError(f"DrlAdapter requires a registry planner; '{planner}' resolved as source={resolved.source!r}. Use robot.mobile:=rosnav_rl or robot.mobile:=nav2 for that planner.")
        if not resolved.package_name:
            raise ResolverError(f"DrlAdapter: planner '{planner}' has no package.xml <name> entry; cannot resolve ros2 run target.")
        return resolved.package_name, planner_dir(planner)

    def _adapt_manifest(self, manifest: dict) -> dict:
        """Planner manifest as the edge receives it."""
        from arena_planners import goal  # noqa: PLC0415
        from arena_planners.resolver import ResolverError  # noqa: PLC0415

        if goal.declared(manifest) is not None:
            raise ResolverError(f"DrlAdapter: planner {self._planner_name!r} declares goal_inputs, run it with robot.mobile:=vla")
        return manifest

    def _initial_state(self, phase: GoToPhase) -> dict:
        """Reset payload announcing `phase` to the planner."""
        assert phase.pose is not None
        x, y, theta = phase.pose.to_2d()
        return {"goal_pose": {"x": x, "y": y, "theta": theta}}

    def _reset_payload(self, phase: GoToPhase) -> dict:
        """`_initial_state` plus the signal `phase` expects, if any."""
        state = self._initial_state(phase)
        if phase.signal:
            state["signal"] = phase.signal
        return state

    def fault(self, now: Now, limit: float, *, ended: bool = False) -> str | None:
        if self._edge_node is not None and self._edge_node.lost_inputs:
            return f"its planner gets no {', '.join(sorted(self._edge_node.lost_inputs))} samples any more"
        return super().fault(now, limit, ended=ended)

    def missed_inputs(self) -> str | None:
        if self._edge_node is None or not self._edge_node.missed_inputs:
            return None
        counts = ", ".join(f"{name} {count}" for name, count in sorted(self._edge_node.missed_inputs.items()))
        return f"{MISSED_INPUTS_PREFIX}{counts}"

    @property
    def _planner_label(self) -> str:
        return f"its planner {self._planner_name!r}"

    def _needs_global_plan(self) -> bool:
        return self._depends_global_plan and self._global_planner != "none"

    def _needs_goal(self) -> bool:
        """Whether the planner drives to a goal, False for one whose manifest reads none."""
        observations = self._manifest.get("observations") or {}
        named = {*(observations.get("datasources") or {}), *(observations.get("aliases") or {})}
        return self._depends_global_plan or "goal_pose" in named or bool(self._manifest.get("goal_inputs"))

    def _command_topic(self, robot: RobotManager) -> str:
        """The stamped topic the robot's controller reads commands from, empty when it reads cmd_vel itself."""
        topic = str(robot.namespace(robot.body.cmd_vel_topic))
        return "" if topic == str(self.bringup.cmd_vel_topic) else topic

    def _bind_sensor_topics(self, sensors: list, namespace: str, logger: RcutilsLogger, *, urdf: Callable[[], str], base_frame: str, scan_period: float = 0.0) -> dict:
        """Resolve datasources declaring `sensor: <SensorType>` to that sensor's topic on this robot, a laserscan one, or one naming a scanner's topic, with the scanner's mount in `urdf`."""
        from arena_robots.Sensor import SensorType, resolve_topic  # noqa: PLC0415
        from arena_robots.urdf_facts import own_arcs, planar_mount  # noqa: PLC0415

        manifest = copy.deepcopy(self._manifest)
        observations = manifest.get("observations") or {}
        datasources = observations.get("datasources") or {}
        by_type: dict[str, list] = {}
        for spec in sensors:
            by_type.setdefault(str(spec.type), []).append(spec)

        def bind_scanner(name: str, params: dict, frame: str) -> None:
            if scan_period:
                params.setdefault("period_s", scan_period)
            mount = planar_mount(urdf(), base_frame, frame)
            if mount is None:
                logger.warn(f"arena: planner={self._planner_name!r} datasource {name!r}: scanner frame {frame!r} is not below {base_frame!r}, its beams are taken as aligned with the robot")
            elif mount != (0.0, False, 0.0, 0.0):
                params["mount"] = {"base": base_frame, "yaw": mount[0], "flipped": mount[1], "x": mount[2], "y": mount[3]}
            if mount is not None and (own := own_arcs(urdf(), frame)):
                params["own"] = own

        dropped: set[str] = set()
        for name in list(datasources):
            params = datasources[name].get("params") or {}
            wanted = params.pop("sensor", None)
            if wanted is None:
                if datasources[name].get("type") == "sensor_msgs/LaserScan" and "topic" in params:
                    topic = str(params["topic"])
                    absolute = topic if topic.startswith("/") else f"{namespace.rstrip('/')}/{topic}"
                    named = [spec for spec in by_type.get(SensorType.LASERSCAN.value, []) if resolve_topic(spec, namespace) == absolute]
                    if named:
                        bind_scanner(name, params, named[0].frame)
                    else:
                        logger.warn(f"arena: planner={self._planner_name!r} datasource {name!r}: no laserscan sensor of the robot publishes {topic!r}, its beams are taken as aligned with the robot")
                continue
            matches = by_type.get(str(wanted)) or []
            if not matches:
                logger.warn(f"arena: planner={self._planner_name!r} datasource {name!r} wants sensor {wanted!r}, robot has {sorted(by_type)}; dropping it")
                del datasources[name]
                dropped.add(name)
                continue
            if len(matches) > 1:
                logger.warn(f"arena: planner={self._planner_name!r} datasource {name!r} matches {len(matches)} {wanted!r} sensors; using {matches[0].name!r}")
            params["topic"] = resolve_topic(matches[0], namespace)
            if str(wanted) == SensorType.LASERSCAN.value:
                bind_scanner(name, params, matches[0].frame)
            datasources[name]["params"] = params

        aliases = observations.get("aliases") or {}
        for alias, target in list(aliases.items()):
            if target in dropped:
                del aliases[alias]
        return manifest

    def launch_description(self, ctx: AdapterCtx) -> GroupAction:
        kwargs = dict(self._bringup_kwargs)
        kwargs.pop("global_planner", None)
        actions = list(
            self.bringup._launch_actions(
                use_sim_time=ctx.use_sim_time,
                frame=ctx.frame,
                arena_env_node=ctx.arena_env_node,
                global_planner=self._global_planner if self._depends_global_plan else "none",
                **kwargs,
            )
        )
        if self._peds == "perceived":
            actions.append(self.bringup.perception_action(use_sim_time=ctx.use_sim_time, sensors=ctx.sensors, detector=self._detector))
        return GroupAction(actions)

    async def ensure_services(self) -> None:
        await super().ensure_services()
        logger = self.rm.node.get_logger()
        if self._depends_global_plan and self._global_planner == "none":
            logger.warning(f"DRL planner {self._planner_name!r} declares depends.global_plan=true but mobile.global_planner=none; planner will block on empty /plan")
        elif not self._depends_global_plan and self._global_planner != "none":
            logger.debug(f"DRL planner {self._planner_name!r} doesn't need a global plan; skipping global_planner launch")
        if self._needs_global_plan() and self._handler_metadata.get("requires_map_server", False):
            await self.rm.node._world_manager.require_map_server()

    async def wait_until_ready(
        self,
        robot: RobotManager,
        node_paths: set[str],
    ) -> None:
        import asyncio  # noqa: PLC0415

        import rclpy  # noqa: PLC0415
        from arena_planners.bridge.edge_node import PlannerEdgeNode  # noqa: PLC0415
        from arena_rclpy_mixins import tf_remaps  # noqa: PLC0415

        node_name = "edge_node"
        ns = str(robot.namespace)
        base_frame = robot.body.base_frame
        source_frame = robot.frame.tf(base_frame)

        mobile_cap = robot.caps.mobile if "mobile" in robot.caps.available else None
        is_holonomic = bool(mobile_cap.is_holonomic) if mobile_cap is not None else False

        _limits: dict[str, tuple[float, float]] = {}
        _vel = mobile_cap.velocity_limits if mobile_cap is not None else None
        if _vel is None:
            robot.node.get_logger().warn(f"arena: robot={robot.robot.name!r} declares no velocity_limits; planner output will not be clamped")
        else:
            _limits["linear"] = (_vel.linear.min, _vel.linear.max)
            _limits["angular"] = (_vel.angular.min, _vel.angular.max)
            _limits["lateral"] = (_vel.lateral.min, _vel.lateral.max) if _vel.lateral is not None else (0.0, 0.0)

        from arena_planners.resolver import load_manifest  # noqa: PLC0415

        _manifest = load_manifest(self._planner_name)
        _action_type: str | None = _manifest.get("action_type")
        _sensor_needs: list[str] = _manifest.get("sensor_needs") or []
        if _action_type is not None and is_holonomic != (_action_type == "omnidirectional"):
            robot.node.get_logger().warn(f"arena: planner={self._planner_name!r} (action_type={_action_type}) but robot={robot.robot.name!r} is_holonomic={is_holonomic}; bridge will apply projection")
        _sensors = robot._config.effective_sensors(robot._robot.resolved_request, frames=robot._robot.frames)
        _available = {s.type for s in _sensors}
        for _need in _sensor_needs:
            if _need not in _available:
                robot.node.get_logger().warn(f"arena: planner={self._planner_name!r} needs sensor {_need!r} but robot={robot.robot.name!r} sensors={sorted(_available)}; planner will receive empty data")
        _laser = mobile_cap.laser if mobile_cap is not None else None
        _scan_period = 1.0 / _laser.update_rate if _laser is not None and _laser.update_rate > 0 else 0.0
        _manifest = self._bind_sensor_topics(_sensors, ns, robot.node.get_logger(), urdf=robot.caps.rendered_urdf, base_frame=base_frame, scan_period=_scan_period)
        if self._peds == "perceived":
            _wanted = str(load_detector(self._detector)[1]["sensor"])
            _read = [s.name for s in _sensors if str(s.type) == _wanted]
            if len(_read) > 1:
                robot.node.get_logger().warn(f"arena: robot.mobile.detector:={self._detector} reads only {_read[0]!r} of the {_wanted!r} sensors {_read}; people only the others see are missed")
            changed = use_perceived_peds(_manifest, ns, _scan_period or None if _wanted == "laserscan" else None)
            if changed:
                robot.node.get_logger().info(f"arena: planner={self._planner_name!r} reads pedestrians {changed} from perceived_peds")
            else:
                robot.node.get_logger().warn(f"arena: planner={self._planner_name!r} reads no pedestrians, robot.mobile.peds:=perceived changes nothing")
        if self._needs_global_plan():
            _bind_plan(_manifest)
        _bind_roster(_manifest, robot.node._human_simulator.roster_lag_s)
        _bind_footprint(_manifest, mobile_cap)

        robot.node.get_logger().info(f"DRL edge for robot={robot.robot.name!r} planner={self._planner_name!r} ns={ns} holonomic={is_holonomic}")

        edge_node = PlannerEdgeNode(
            node_name=node_name,
            manifest=_manifest,
            planner_command=self._planner_command,
            namespace=ns,
            source_frame=source_frame,
            target_frame="map",
            cmd_vel_topic=self.bringup.cmd_vel_topic,
            command_topic=self._command_topic(robot),
            is_holonomic=is_holonomic,
            simulation_namespace=robot.node.get_namespace(),
            velocity_limits=_limits,
            deadline_s=self._deadline_s,
            parameter_overrides=[rclpy.Parameter("planner_rate_hz", value=float(self._rate))],
            cli_args=["--ros-args", *(arg for src, dst in tf_remaps(robot.node) for arg in ("-r", f"{src}:={dst}"))],
        )
        robot.node.executor.add_node(edge_node)

        try:
            await edge_node.setup()
        except BaseException as exc:
            robot.node.get_logger().error(f"DRL edge setup failed for {robot.robot.name!r}: {exc!r}")
            try:
                await edge_node.teardown()
            except BaseException as teardown_exc:
                robot.node.get_logger().error(f"DRL edge teardown after setup failure also failed: {teardown_exc!r}")
            await robot.node.on_executor(lambda: _leave_graph(edge_node))
            raise

        self._edge_node = edge_node
        self._run_loop_task = asyncio.ensure_future(edge_node.run_loop())

        def _on_run_loop_done(task: asyncio.Task) -> None:
            if task.cancelled():
                return
            exc = task.exception()
            if exc is None:
                return
            import traceback  # noqa: PLC0415

            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            robot.node.get_logger().error(f"DRL run_loop for {robot.robot.name!r} crashed:\n{tb}")

        self._run_loop_task.add_done_callback(_on_run_loop_done)

        await super().wait_until_ready(robot, node_paths)
        if self._peds == "perceived":
            await self._await_perception(robot, ns)

    async def on_controllers_active(self, robot: RobotManager) -> None:
        await super().on_controllers_active(robot)
        if self._needs_global_plan():
            await self._await_plan_server(robot)

    async def _await_plan_server(self, robot: RobotManager) -> None:
        """Wait until the server the plan bridge asks is active, it takes no request before that."""
        import lifecycle_msgs.msg  # noqa: PLC0415

        server = str(robot.namespace(_PLAN_SERVER))
        timeout = min(robot.node.conf.Robot.READY_TIMEOUT.value, _PLAN_SERVER_TIMEOUT)
        if not await robot.node.wait_for_lifecycle_state_async(server, lifecycle_msgs.msg.State.PRIMARY_STATE_ACTIVE, check_interval=0.1, timeout=timeout):
            raise RuntimeError(f"robot {robot.name!r}: the global planner {server} of its planner {self._planner_name!r} is not active after {timeout:.0f}s")

    async def _await_perception(self, robot: RobotManager, namespace: str) -> None:
        """Wait for the first message of the robot's own people perception."""
        import asyncio  # noqa: PLC0415

        from arena_people_msgs.msg import PedestrianFrame  # noqa: PLC0415

        topic = perceived_peds_topic(namespace)
        try:
            async with asyncio.timeout(_PERCEPTION_START_S):
                await robot.node.arrives(topic, PedestrianFrame)
        except TimeoutError:
            raise RuntimeError(f"nothing on {topic} after {_PERCEPTION_START_S:.0f}s, the detector {self._detector!r} or the perception node of robot {robot.name!r} does not run, see their logs") from None

    async def teardown(self) -> None:
        import asyncio  # noqa: PLC0415

        if self._run_loop_task is not None:
            self._run_loop_task.cancel()
            try:
                await self._run_loop_task
            except (asyncio.CancelledError, Exception):
                pass
            self._run_loop_task = None

        edge_node, self._edge_node = self._edge_node, None
        try:
            if edge_node is not None:
                try:
                    await edge_node.teardown()
                finally:
                    await self.rm.node.on_executor(lambda: _leave_graph(edge_node))
        finally:
            await super().teardown()

    @property
    def streams_commands(self) -> bool:
        return True

    # ------------------------------------------------------------------
    # Phase dispatch
    # ------------------------------------------------------------------

    async def dispatch_phase(
        self,
        phase: TaskPhase,
        robot: RobotManager,
    ) -> None:
        if isinstance(phase, FollowPhase):
            await self._begin_follow_phase(phase)
            return
        assert isinstance(phase, GoToPhase), f"DrlAdapter only accepts GOTO_POSE phases; got {type(phase).__name__} (kind={phase.kind!r})"
        assert phase.pose is not None
        robot._goal_pos = phase.pose  # pylint: disable=protected-access
        self._current_phase = phase
        self._parked = False

        task = self._run_loop_task
        if task is not None and task.done() and not task.cancelled():
            raise RuntimeError(f"DRL run_loop for {robot.robot.name!r} is dead: {task.exception()!r}")

        if self._edge_node is not None:
            if self._moved:
                self._moved = False
                await self._await_beat(self._edge_node)
            await self._edge_node.request_reset(
                episode_id=str(id(phase)),
                initial_state=self._reset_payload(phase),
                at=robot.node.sim_time,
                seed=robot.node.episode_seed,
            )

        if self.client.is_done() is False:
            self.client.cancel()
        goal = GotoPose.Goal()
        goal.target = self._phase_to_pose_stamped(phase, robot)
        goal.pose_tolerance, goal.yaw_tolerance = self._resolve_tolerances(phase, robot)
        goal.height_tolerance = float(phase.tolerance_height or 0.0)
        await self.client.send_goal(goal)

    async def hold_start(self) -> None:
        if self._edge_node is not None:
            self._edge_node.hold_ticks()

    async def before_start(self) -> None:
        if self._edge_node is not None and self._current_phase is not None:
            await self._await_beat(self._edge_node)

    async def on_start(self) -> None:
        if self._edge_node is not None:
            await self._edge_node.restart_ticks(self.rm.node.sim_time)

    async def _await_beat(self, edge: PlannerEdgeNode) -> None:
        """Run the sim to the next sample of the sensor the planner ticks with, at most `_BEAT_STEPS` steps."""
        node = self.rm.node
        for _ in range(_BEAT_STEPS):
            if await edge.on_beat(node.sim_time) or not await node.step_seen(_BEAT_STEP_TIMEOUT_S):
                return

    def _follow_initial_state(self, phase: FollowPhase) -> dict | None:
        """Reset payload of a follow phase."""
        return None

    async def _begin_follow_phase(self, phase: FollowPhase) -> None:
        """Reset the edge once for a follow phase, whose goals arrive on `<ns>/goal_pose`."""
        self._start_follow()
        self._current_phase = phase
        self._parked = False
        task = self._run_loop_task
        if task is not None and task.done() and not task.cancelled():
            raise RuntimeError(f"DRL run_loop for {self.rm.robot.name!r} is dead: {task.exception()!r}")
        if self._edge_node is not None:
            await self._edge_node.request_reset(episode_id=str(id(phase)), initial_state=self._follow_initial_state(phase), seed=self.rm.node.episode_seed)

    async def update_follow_goal(self, phase: FollowPhase, target: Position, robot: RobotManager) -> None:
        goal = self.standoff_goal(phase, target, robot)
        if goal is not None:
            robot.publish_goal(goal)

    def cancel_goals(self) -> None:
        super().cancel_goals()
        if isinstance(self._current_phase, FollowPhase):
            self._current_phase = None
            if self._edge_node is not None:
                self.rm.node.event_loop.create_task(self._edge_node.request_cancel())

    async def cancel_and_wait(self, kinds: Iterable[TaskKind] | None = None) -> None:
        kinds = None if kinds is None else tuple(kinds)
        await super().cancel_and_wait(kinds)
        if isinstance(self._current_phase, FollowPhase) and (kinds is None or TaskKind.GOTO_POSE in kinds):
            self._current_phase = None
            if self._edge_node is not None:
                await self._edge_node.request_cancel()

    def on_phase_tick(self, phase: TaskPhase, robot: RobotManager) -> None:
        """Zero the planner's commands while the phase holds at its goal, redispatch if the robot leaves the tolerance."""
        if self._edge_node is None or robot.waiting == self._parked:
            return
        self._parked = robot.waiting
        robot.node.event_loop.create_task(self._edge_node.request_cancel() if self._parked else self.dispatch_phase(phase, robot))

    def _phase_to_pose_stamped(
        self,
        phase: GoToPhase,
        robot: RobotManager,
    ) -> geometry_msgs.msg.PoseStamped:
        assert phase.pose is not None
        return robot.map_pose_stamped(phase.pose)

    @property
    def signals(self) -> frozenset[str]:
        return self._signals

    @property
    def signal(self) -> str | None:
        return None if self._edge_node is None else (self._edge_node.signal or None)

    # ------------------------------------------------------------------
    # Reset / move (mirrors Nav2Adapter pattern)
    # ------------------------------------------------------------------

    async def on_reset(self, robot: RobotManager, ctx: ResetContext) -> None:
        if self.client.is_done() is False:
            self.client.cancel()
        await super().on_reset(robot, ctx)
        self._parked = False
        if self._edge_node is None:
            return
        phase = robot.active_dispatch_phase()
        if isinstance(phase, GoToPhase):
            await self.dispatch_phase(phase, robot)
            return
        if isinstance(phase, FollowPhase):
            await self._edge_node.request_reset(episode_id=uuid.uuid4().hex, initial_state=self._follow_initial_state(phase), seed=self.rm.node.episode_seed)
            self._standoff.force()
            return
        await self._edge_node.request_reset(episode_id=uuid.uuid4().hex, initial_state=None, seed=self.rm.node.episode_seed)
        if not self._needs_goal():
            return
        await self._edge_node.request_cancel()
        state = robot.runner.active_state
        if state is not None and isinstance(state.phase, GoToPhase) and not state.phase.dispatch:
            robot.node.get_logger().warning(f"robot {robot.name!r}: its planner {self._planner_name!r} stands still, the active phase sends it no goal")

    async def before_move(
        self,
        pose: Pose,
        robot: RobotManager,
    ) -> None:
        self._moved = True
        if self._edge_node is not None:
            await self._edge_node.request_cancel()

    async def on_move(
        self,
        pose: Pose,
        robot: RobotManager,
    ) -> None:
        phase = robot.active_dispatch_phase()
        if isinstance(phase, GoToPhase):
            await self.dispatch_phase(phase, robot)
        elif isinstance(phase, FollowPhase):
            await self._begin_follow_phase(phase)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _require_perception(detector: str) -> None:
    """Refuse robot.mobile.peds:=perceived while the detector, its weights or the tracker is not installed."""
    import importlib.util  # noqa: PLC0415

    from arena_planners import registry, weights  # noqa: PLC0415

    load_detector(detector)
    directory = registry.detector_dir(detector, registry.workspace_root())
    gaps = weights.missing(directory) if directory is not None else []
    if gaps:
        raise RuntimeError(f"robot.mobile.detector:={detector} lacks its weights {', '.join(gaps)}: run 'python3 -m arena_planners fetch {detector}'")
    if importlib.util.find_spec("trackers") is None:
        raise RuntimeError("robot.mobile.peds:=perceived needs the perception extra: run 'uv pip install --python /opt/venv/bin/python -r arena_planners/arena_planners/pyproject.toml --extra perception' from the Arena root")


def _bind_plan(manifest: dict) -> None:
    """Pair the plan and costmap datasources with the plan bridge: a plan every replan period and the costmap it was made on."""
    from arena_robots.goal_to_plan_bridge import PLAN_REFUSED_TOPIC, REPLAN_PERIOD_S  # noqa: PLC0415

    for source in ((manifest.get("observations") or {}).get("datasources") or {}).values():
        params = source.get("params") or {}
        if source["type"] == "nav_msgs/Path":
            source["params"] = {"period_s": REPLAN_PERIOD_S, "refusals": PLAN_REFUSED_TOPIC, **params}
        elif source["type"] == "nav_msgs/OccupancyGrid" and str(params.get("topic", "")).endswith("global_costmap/costmap"):
            source["params"] = {"period_s": REPLAN_PERIOD_S, "refusals": PLAN_REFUSED_TOPIC, **params, "topic": params["topic"].replace("global_costmap/costmap", "plan_costmap")}


def _bind_roster(manifest: dict, lag_s: float | None) -> None:
    """Tell the pedestrian datasources how far arena_peds is stamped behind the clock, nothing when that varies."""
    if lag_s is None:
        return
    for source in ((manifest.get("observations") or {}).get("datasources") or {}).values():
        if source["type"] == "arena_people_msgs/PedestrianFrame":
            source["params"] = {"period_s": 0.0, "lag_s": lag_s, **(source.get("params") or {})}


def _bind_footprint(manifest: dict, mobile: MobileSpec | None) -> None:
    """Give the subgoal datasources the robot's circumradius."""
    if mobile is None:
        return
    radius = max(math.hypot(x, y) for x, y in mobile.footprint) if mobile.footprint else mobile.radius
    if not radius:
        return
    for source in ((manifest.get("observations") or {}).get("datasources") or {}).values():
        if source["type"] == "SubgoalGenerator":
            source["params"] = {"robot_radius": radius, **(source.get("params") or {})}


def _leave_graph(node: PlannerEdgeNode) -> None:
    if node.executor is not None:
        node.executor.remove_node(node)
    node.destroy_node()


def _deep_merge(base: dict, override: dict) -> None:
    for key, val in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val


__all__ = ["DrlAdapter"]
