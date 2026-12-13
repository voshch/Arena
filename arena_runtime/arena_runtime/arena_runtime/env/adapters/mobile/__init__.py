from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar

import geometry_msgs.msg
import nav_msgs.msg
import rclpy.qos
from arena_rclpy_mixins.qos import best_effort
from arena_robots_msgs.action import GotoPose
from arena_viz.kinds import DisplayKind
from arena_viz.style import StyleSpec

from arena_runtime.env.adapters import ADAPTERS, Adapter, AdapterDisplayHint
from arena_runtime.env.robot_manager.collision_tracker import CollisionTrackerNode

if TYPE_CHECKING:
    from collections.abc import Iterable

    from arena_robots.task_kinds import TaskKind
    from arena_simulation_setup.utils.geometry import Pose

    from arena_runtime.env.adapters import ResetContext
    from arena_runtime.env.request import FollowPhase, GoToPhase
    from arena_runtime.env.robot_manager.robot_manager import RobotManager

_TRAIL_STEP = 0.05
_TRAIL_POINTS = 2000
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
        self._trail_pub = self.rm.node.create_publisher(nav_msgs.msg.Path, str(self.rm.namespace("trail")), _TRAIL_QOS)
        self._trail_sub = self.rm.node.create_subscription(nav_msgs.msg.Odometry, str(self.rm.namespace("odom")), self._extend_trail, best_effort(1))
        self.rm.watch(self._restart_trail)
        self._follow_active = False
        self.follow_method = "none"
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

    def begin_follow(self) -> None:
        """Start a follow: drop the goal of the previous phase and wait for `update_follow_goal`."""
        if self.client.is_done() is False:
            self.client.cancel()
        self._follow_active = True

    def cancel_goals(self) -> None:
        self._follow_active = False
        super().cancel_goals()

    async def cancel_and_wait(self, kinds: Iterable[TaskKind] | None = None) -> None:
        self._follow_active = False
        await super().cancel_and_wait(kinds)

    def follow_target(self, goal: Pose) -> geometry_msgs.msg.PoseStamped:
        """`goal` as a map-frame PoseStamped stamped with the current sim time."""
        msg = geometry_msgs.msg.PoseStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.rm.node.sim_time.to_msg()
        msg.pose = goal.to_msg()
        return msg

    def publish_follow_goal(self, goal: Pose) -> None:
        """Publish `goal` on `<ns>/goal_pose`, where topic-driven planners read their goal."""
        if not self._follow_active:
            return
        self.rm._goal_pos = goal  # pylint: disable=protected-access
        self.rm._goal_pub.publish(self.follow_target(goal))  # pylint: disable=protected-access
        self.follow_method = "update"

    def follow_goal_missing(self) -> bool:
        """A follow is active and its last goal was never sent or ended without arriving."""
        client = self.client
        return self._follow_active and client.is_done() is not False and client.status != GotoPose.Result.STATUS_SUCCEEDED

    def follow_idle(self) -> bool:
        """Whether a follow is active but its planner runs no goal, so the next follow goal is due at once."""
        return False

    async def update_follow_goal(self, phase: FollowPhase, goal: Pose, robot: RobotManager) -> None:
        """Receive a new map-frame follow goal; judged-only adapters send no command."""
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

    async def _extend_trail(self, msg: nav_msgs.msg.Odometry) -> None:
        del msg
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

    async def teardown(self) -> None:
        self.rm.node.destroy_subscription(self._trail_sub)
        self.rm.node.destroy_publisher(self._trail_pub)
        await super().teardown()

    async def on_reset(self, robot: RobotManager, ctx: ResetContext) -> None:
        if ctx.start_pose is not None:
            await robot.move(ctx.start_pose)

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
        with rm.node.sim_time_rate(1.0, 60) as (done, rate):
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
