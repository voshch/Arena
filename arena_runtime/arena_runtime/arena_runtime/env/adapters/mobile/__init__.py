from __future__ import annotations

import asyncio
import functools
import math
from typing import TYPE_CHECKING, ClassVar

import action_msgs.msg
import builtin_interfaces.msg
import geometry_msgs.msg
import nav_msgs.msg
import rclpy.qos
from arena_rclpy_mixins.qos import best_effort
from arena_robots_msgs.action import GotoPose
from arena_viz.kinds import DisplayKind
from arena_viz.style import StyleSpec

from arena_runtime.env.adapters import ADAPTERS, Adapter, AdapterDisplayHint, Drive
from arena_runtime.env.robot_manager.collision_tracker import CollisionTrackerNode
from arena_runtime.env.robot_manager.follow_goal import StandoffGoals
from arena_runtime.env.stream_watch import PLAN_STALE, DriveWatch, Now, PlanWatch, Silence

if TYPE_CHECKING:
    from collections.abc import Iterable

    from arena_robots.task_kinds import TaskKind
    from arena_simulation_setup.utils.geometry import Pose, Position
    from rclpy.subscription import Subscription

    from arena_runtime.env.adapters import ResetContext
    from arena_runtime.env.request import FollowPhase, GoToPhase
    from arena_runtime.env.robot_manager.robot_manager import RobotManager

_FOLLOW_IDLE_RESEND_S = 1.0
_FOLLOW_RESEND_MIN_S = 0.5
_CROWDED_M = 0.3
_PLAN_ACTIONS = ("compute_path_to_pose", "compute_path_through_poses")
_TRAIL_STEP = 0.05
_TRAIL_POINTS = 2000
_DRIVING_SPEED = 0.05
_TRAIL_QOS = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)


class MobileAdapter(Adapter):
    mappings: ClassVar[frozenset[str]] = frozenset({"static"})

    def __init__(self, robot_manager: RobotManager, **kwargs: object):
        mapping = kwargs.get("mapping", "static")
        if mapping not in self.mappings:
            raise ValueError(f"{robot_manager.namespace}: robot.mobile.mapping:={mapping} is not supported by the {self.kind} adapter, which maps {sorted(self.mappings)}")
        super().__init__(robot_manager, **kwargs)
        self._trail = nav_msgs.msg.Path()
        self._trail.header.frame_id = "map"
        self._trail_start = self.rm.start_pos
        self._trail_dirty = False
        self._torn_down = False
        self._last_drive: Drive | None = None
        self._trail_pub = self.rm.node.create_publisher(nav_msgs.msg.Path, str(self.rm.namespace("trail")), _TRAIL_QOS)
        self._trail_sub = self.rm.node.create_subscription(nav_msgs.msg.Odometry, str(self.rm.namespace("odom")), self._on_odom, best_effort(1))
        self.rm.watch(self._restart_trail)
        self._command_silence = Silence()
        self._drive_watch = DriveWatch()
        self._plan_watch: PlanWatch | None = None
        self._plan_subs: list[Subscription] = []
        self._refused: dict[str, set[bytes]] = {}
        self._refusals_named = False
        self._plan_request_failed = False
        self._command_sub = self.rm.node.create_subscription(geometry_msgs.msg.Twist, str(self.rm.namespace("cmd_vel")), self._on_command, best_effort(10))
        self._standoff = StandoffGoals()
        self._idle_forced = -math.inf
        self._follow_send: asyncio.Task | None = None
        self._follow_sent = -math.inf
        self._follow_epoch = 0
        self._collision: CollisionTrackerNode | None = None
        mobile = self.rm.caps.mobile
        polys = mobile.polygons_dict
        footprint = mobile.footprint
        if footprint is None:
            self.rm.node.get_logger().warning(f'{self.rm.namespace}: the URDF has no ground collision outline and no footprint is set, collisions are not tracked')
        if not polys and footprint is None:
            return
        self._collision = CollisionTrackerNode(self.rm, polys or {}, footprint=footprint)
        self.rm.node.executor.add_node(self._collision)

    @property
    def controls_orientation(self) -> bool:
        return True

    @property
    def goal_inputs(self) -> tuple[str, ...]:
        """Goal inputs the planner receives, `pose` and/or `instruction`."""
        return ("pose",)

    @property
    def instruction(self) -> dict[str, str] | None:
        """`source` and `text` of the instruction given for the current phase, None without one."""
        return None

    def _start_follow(self) -> None:
        """Cancel the previous phase's goal and send the next standoff goal at once."""
        if self.client.is_done() is False:
            self.client.cancel()
        self._standoff.force()

    def _force_if_idle(self, robot: RobotManager) -> None:
        """Send the next standoff goal at once, at most once a second, while the planner runs no goal and has not arrived."""
        client = self.client
        now = robot.node.sim_time.to_seconds()
        if client.is_done() is not False and client.status != GotoPose.Result.STATUS_SUCCEEDED and now - self._idle_forced >= _FOLLOW_IDLE_RESEND_S:
            self._idle_forced = now
            self._standoff.force()

    def _resend_due(self, robot: RobotManager) -> bool:
        """Whether a replacing follow goal may go out: none in flight, and the last one `_FOLLOW_RESEND_MIN_S` ago or the planner idles."""
        if self._follow_send is not None and not self._follow_send.done():
            return False
        idle_forced = self._idle_forced
        self._force_if_idle(robot)
        return self._idle_forced != idle_forced or robot.node.sim_time.to_seconds() - self._follow_sent >= _FOLLOW_RESEND_MIN_S

    def _resend_follow(self, goal: GotoPose.Goal, robot: RobotManager) -> None:
        """Replace the running goal with `goal` without the tick waiting for the server."""
        self._follow_sent = robot.node.sim_time.to_seconds()
        self._follow_send = robot.node.event_loop.create_task(self._replace_goal(goal, robot, self._follow_epoch))

    async def _replace_goal(self, goal: GotoPose.Goal, robot: RobotManager, epoch: int) -> None:
        """Cancel the running goal and send `goal`, cancelling it again when its follow ended meanwhile."""
        if self.client.is_done() is False:
            self.client.cancel()
        try:
            await self.client.send_goal(goal)
        except RuntimeError as exc:
            robot.node.get_logger().warning(f"robot {robot.name!r}: follow goal not sent ({exc})")
            self._standoff.force()
            return
        if epoch != self._follow_epoch:
            self.client.cancel()

    def cancel_goals(self) -> None:
        self._follow_epoch += 1
        super().cancel_goals()

    async def cancel_and_wait(self, kinds: Iterable[TaskKind] | None = None) -> None:
        self._follow_epoch += 1
        await super().cancel_and_wait(kinds)

    def standoff_goal(self, phase: FollowPhase, target: Position, robot: RobotManager) -> Pose | None:
        """The next map-frame standoff goal toward `target`, None below the update thresholds or without a robot pose."""
        pose = robot.pose
        if pose is None:
            return None
        return self._standoff.next((pose.position.x, pose.position.y), (target.x, target.y), phase.distance)

    async def update_follow_goal(self, phase: FollowPhase, target: Position, robot: RobotManager) -> None:
        """Take the map-frame observed position of the followed pedestrian on each tick it is seen, nothing by default."""
        return

    cap_displays: ClassVar[tuple[AdapterDisplayHint, ...]] = (
        *Adapter.cap_displays,
        AdapterDisplayHint(
            name="Collisions",
            topic="{ns}/collision_markers",
            topic_type="visualization_msgs/MarkerArray",
            kind=DisplayKind.MARKER_ARRAY,
        ),
        AdapterDisplayHint(
            name="Goal Pose",
            topic="{ns}/goal_pose",
            topic_type="geometry_msgs/PoseStamped",
            kind=DisplayKind.POSE,
        ),
        AdapterDisplayHint(
            name="Plan",
            topic="{ns}/plan",
            topic_type="nav_msgs/Path",
            kind=DisplayKind.PATH,
            style_json=StyleSpec(alpha=0.5, line_width=0.03).to_json(),
            topic_must_exist=True,
            robot_colored=True,
        ),
        AdapterDisplayHint(
            name="Trail",
            topic="{ns}/trail",
            topic_type="nav_msgs/Path",
            kind=DisplayKind.PATH,
            style_json=StyleSpec(line_width=0.04).to_json(),
            robot_colored=True,
        ),
    )

    @property
    def last_drive(self) -> Drive | None:
        return self._last_drive

    @property
    def braking_time(self) -> float:
        return self.rm.caps.mobile.braking_time

    async def _on_odom(self, msg: nav_msgs.msg.Odometry) -> None:
        if self._torn_down:
            return
        if not self.rm.walks:
            self._note_drive(msg.twist.twist)
        self._extend_trail()

    def _note_drive(self, twist: geometry_msgs.msg.Twist) -> None:
        speed = max(math.hypot(twist.linear.x, twist.linear.y), abs(twist.angular.z))
        if speed > _DRIVING_SPEED:
            self._last_drive = Drive(self.rm.node.sim_time.to_seconds(), speed)

    def _extend_trail(self) -> None:
        pose = self.rm.pose
        if pose is None:
            return
        poses = self._trail.poses
        assert isinstance(poses, list)
        if poses and math.hypot(pose.position.x - poses[-1].pose.position.x, pose.position.y - poses[-1].pose.position.y) < _TRAIL_STEP:
            if self._trail_dirty:
                self._publish_trail()
            return
        point = geometry_msgs.msg.PoseStamped()
        point.header.frame_id = "map"
        point.pose = pose.to_msg()
        poses.append(point)
        del poses[:-_TRAIL_POINTS]
        self._publish_trail()

    def _restart_trail(self, robot: RobotManager) -> None:
        if robot.start_pos is self._trail_start:
            return
        self._trail_start = robot.start_pos
        self._trail.poses = []
        self._publish_trail()

    def _publish_trail(self) -> None:
        if self._trail_pub.get_subscription_count() == 0:
            self._trail_dirty = True
            return
        self._trail_dirty = False
        self._trail.header.stamp = self.rm.node.sim_time.to_msg()
        self._trail_pub.publish(self._trail)

    def _on_command(self, msg: geometry_msgs.msg.Twist) -> None:
        self._note_drive(msg)
        lateral = msg.linear.y if self.rm.caps.mobile.is_holonomic else 0.0
        now = Now.of(self.rm.node)
        self._command_silence.heard(now)
        self._drive_watch.command((msg.linear.x, lateral), now.sim)

    def _watch_plans(self, *, replans: bool, refusals: str | None = None) -> None:
        """Expect a global plan to each goal, and with `replans` a stream of them. Requests that find no path arrive on `refusals`, without it every aborted one counts."""
        node, namespace = self.rm.node, self.rm.namespace
        self._plan_watch = PlanWatch(replans=replans)
        self._plan_subs.append(node.create_subscription(nav_msgs.msg.Path, str(namespace("plan")), self._on_plan, 1))
        self._refusals_named = refusals is not None
        if refusals is not None:
            self._plan_subs.append(node.create_subscription(builtin_interfaces.msg.Time, str(namespace(refusals)), self._on_plan_refused, 10))
        for action in _PLAN_ACTIONS:
            topic = str(namespace(action, "_action", "status"))
            self._plan_subs.append(node.create_subscription(action_msgs.msg.GoalStatusArray, topic, functools.partial(self._on_plan_status, action), rclpy.qos.qos_profile_action_status_default))

    def _on_plan(self, msg: nav_msgs.msg.Path) -> None:
        if msg.poses and self._plan_watch is not None:
            end = list(msg.poses)[-1].pose.position
            self._plan_watch.plan((end.x, end.y), Now.of(self.rm.node))

    def _on_plan_status(self, action: str, msg: action_msgs.msg.GoalStatusArray) -> None:
        refused = {bytes(status.goal_info.goal_id.uuid) for status in msg.status_list if status.status == status.STATUS_ABORTED}
        if self._plan_watch is not None and not self._refusals_named and refused - self._refused.get(action, set()):
            self._plan_watch.refused(Now.of(self.rm.node))
        self._refused[action] = refused
        if msg.status_list:
            self._plan_request_failed = list(msg.status_list)[-1].status == action_msgs.msg.GoalStatus.STATUS_ABORTED

    def _on_plan_refused(self, msg: builtin_interfaces.msg.Time) -> None:
        del msg
        if self._plan_watch is not None:
            self._plan_watch.refused(Now.of(self.rm.node))

    @property
    def _planner_label(self) -> str:
        return "its planner"

    def stale_plan(self, now: Now) -> str | None:
        if self._plan_watch is None or (age := self._plan_watch.stale(now, PLAN_STALE)) is None:
            return None
        last = "failed" if self._plan_request_failed else "has no answer"
        return f"{self._planner_label} got no global plan in the last {age:.0f} sim s, its last plan request {last}"

    @property
    def streams_commands(self) -> bool:
        """Whether the planner sends a command every tick while it has a goal, a standstill included."""
        return False

    def restart_watch(self, now: Now) -> None:
        super().restart_watch(now)
        self._command_silence.heard(now)
        self._drive_watch.restart(now)
        if self._plan_watch is not None:
            self._plan_watch.restart(now)

    def fault(self, now: Now, limit: float, *, ended: bool = False) -> str | None:
        goal = self.rm.goal
        if self._plan_watch is not None:
            if not ended:
                self._plan_watch.aim(None if goal is None else (goal.position.x, goal.position.y), now)
                if self.rm.waiting:
                    self._plan_watch.arrived()
            if (silent := self._plan_watch.fault(now, limit, ended=ended)) is not None:
                return silent
        if goal is None or self.rm.waiting:
            self._command_silence.heard(now)
        elif self.streams_commands and self._command_silence.over(now, limit):
            return f"its planner has sent no command for {limit:.0f} sim s"
        pose = self.rm.pose
        if pose is None:
            return None
        return self._drive_watch.fault(pose.to_2d(), now, limit, blocked=lambda: self._collision is None or self._collision.crowded(_CROWDED_M))

    async def teardown(self) -> None:
        self._torn_down = True
        await super().teardown()

    def release(self) -> None:
        super().release()
        self.rm.node.destroy_subscription(self._command_sub)
        while self._plan_subs:
            self.rm.node.destroy_subscription(self._plan_subs.pop())
        self.rm.node.destroy_subscription(self._trail_sub)
        self.rm.node.destroy_publisher(self._trail_pub)
        if self._collision is not None:
            self._collision.shutdown()
            self._collision = None

    async def on_reset(self, robot: RobotManager, ctx: ResetContext) -> None:
        self._follow_epoch += 1
        if ctx.start_pose is not None:
            await robot.move(ctx.start_pose, stand=True)

    def _resolve_tolerances(self, phase: GoToPhase, robot: RobotManager) -> tuple[float, float]:
        """Effective (distance, yaw) tolerances, resolved exactly as the tier-3
        completion check resolves them."""
        assert phase.tolerance_radius is not None and phase.tolerance_angle is not None
        return phase.tolerance_radius, phase.tolerance_angle if self.controls_orientation else 0.0

    async def publish_goal_loop(self) -> None:
        """Republish `<ns>/goal_pose` at 1Hz until the goal object changes. Override to noop if the adapter has its own goal transport."""
        rm = self.rm
        target = rm._goal_pos  # noqa: SLF001

        def publish() -> None:
            msg = geometry_msgs.msg.PoseStamped()
            msg.header.frame_id = "map"
            msg.header.stamp = rm.node.sim_time.to_msg()
            msg.pose = target.to_msg()
            rm._goal_pub.publish(msg)  # noqa: SLF001

        publish()
        with rm.node.sim_time_rate(1.0, 60, catch_up=False) as (done, rate):
            while not done.is_set():
                await rate.get()
                if rm._goal_pos is not target:  # noqa: SLF001
                    break
                publish()


@ADAPTERS["mobile"].register("nav2")
def _load_nav2() -> type[Adapter]:
    from .nav2 import Nav2Adapter

    return Nav2Adapter


@ADAPTERS["mobile"].register("meshnav")
def _load_meshnav() -> type[Adapter]:
    from .meshnav import MeshNavAdapter

    return MeshNavAdapter


@ADAPTERS["mobile"].register("external")
def _load_external() -> type[Adapter]:
    from .external import ExternalAdapter

    return ExternalAdapter


@ADAPTERS["mobile"].register("scripted")
def _load_scripted() -> type[Adapter]:
    from .scripted import ScriptedAdapter

    return ScriptedAdapter


@ADAPTERS["mobile"].register("manual")
def _load_manual() -> type[Adapter]:
    from .manual import ManualAdapter

    return ManualAdapter


@ADAPTERS["mobile"].register("rosnav_rl")
def _load_rosnav_rl() -> type[Adapter]:
    from .rosnav_rl import RosnavRlAdapter

    return RosnavRlAdapter


@ADAPTERS["mobile"].register("drl")
def _load_drl() -> type[Adapter]:
    from .drl import DrlAdapter

    return DrlAdapter


@ADAPTERS["mobile"].register("vla")
def _load_vla() -> type[Adapter]:
    from .vla import VlaAdapter

    return VlaAdapter


@ADAPTERS["mobile"].register("none")
def _load_none() -> type[Adapter]:
    from .none import NoneAdapter

    return NoneAdapter


@ADAPTERS["mobile"].register("test-collision")
def _load_test_collision() -> type[Adapter]:
    from .test_collision import TestCollisionAdapter

    return TestCollisionAdapter
