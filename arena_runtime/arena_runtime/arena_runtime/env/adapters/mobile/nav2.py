"""Nav2 adapter: thin composer of Nav2Bringup + GotoPoseClient."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, ClassVar, Literal

import lifecycle_msgs.msg
from arena_rclpy_mixins.params import declare
from arena_robots.bringup.mobile.nav2 import Nav2Bringup
from arena_robots.clients.goto_pose import GotoPoseClient
from arena_robots.task_kinds import TaskKind
from arena_robots_msgs.action import GotoPose
from arena_viz.kinds import DisplayKind
from arena_viz.style import StyleSpec
from nav2_msgs.srv import ClearCostmapAroundRobot, ClearEntireCostmap

from arena_runtime.env.adapters import AdapterDisplayHint, AdapterMeta
from arena_runtime.env.adapters.mobile import MobileAdapter
from arena_runtime.env.request import FollowPhase, GoToPhase, TaskPhase
from arena_runtime.env.world_manager.shims import requires_map_server
from arena_runtime.node_params import NodeParams

if TYPE_CHECKING:
    import geometry_msgs.msg
    import rclpy.publisher
    from arena_rclpy_mixins.Async import ClientWrapper

    from arena_runtime.env.adapters import ResetContext
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.shared import Pose

_COSTMAP_TIMEOUT_S = 20.0
_SLAM_NODE = "slam_toolbox"
_REDISPATCH_MIN_S = 2.0
FOLLOW_INTER_PLANNER = "follow_point"
FOLLOW_TOLERANCE = -1.0
GOAL_UPDATE_TOPIC = "goal_update"


@AdapterMeta.attach(
    accepts={TaskKind.GOTO_POSE},
    bringup=Nav2Bringup,
    client=GotoPoseClient,
    cap="mobile",
    displays=[
        AdapterDisplayHint(
            name="Local Costmap",
            topic="{ns}/local_costmap/costmap",
            topic_type="nav_msgs/OccupancyGrid",
            kind=DisplayKind.MAP,
            style_json=StyleSpec(alpha=0.7, extra={"rviz": {"Color Scheme": "costmap"}}).to_json(),
        ),
        AdapterDisplayHint(
            name="Global Costmap",
            topic="{ns}/global_costmap/costmap",
            topic_type="nav_msgs/OccupancyGrid",
            kind=DisplayKind.MAP,
            style_json=StyleSpec(alpha=0.7, enabled=False, extra={"rviz": {"Color Scheme": "costmap"}}).to_json(),
        ),
        AdapterDisplayHint(
            name="Local Plan",
            topic="{ns}/local_plan",
            topic_type="nav_msgs/Path",
            kind=DisplayKind.PATH,
            style_json=StyleSpec(color=(255, 0, 0), line_width=0.05).to_json(),
        ),
        AdapterDisplayHint(
            name="Robot Footprint",
            topic="{ns}/local_costmap/published_footprint",
            topic_type="geometry_msgs/PolygonStamped",
            kind=DisplayKind.POLYGON,
            style_json=StyleSpec(alpha=1.0).to_json(),
        ),
    ],
)
@requires_map_server
class Nav2Adapter(MobileAdapter):
    kind: ClassVar[str] = "nav2"
    mappings: ClassVar[frozenset[str]] = frozenset({"static", "slam"})

    def __init__(self, robot_manager: RobotManager, **kwargs: object):
        super().__init__(robot_manager, **kwargs)
        self._service_clients: dict[str, ClientWrapper] = {}
        self._last_redispatch: float = -_REDISPATCH_MIN_S
        self._goal_update_pub: rclpy.publisher.Publisher | None = None
        self.follow_goal_updates = 0
        self.follow_action_goals = 0

    async def teardown(self) -> None:
        for cli in self._service_clients.values():
            self.rm.node.destroy_client(cli.client)
        self._service_clients.clear()
        if self._goal_update_pub is not None:
            self.rm.node.destroy_publisher(self._goal_update_pub)
            self._goal_update_pub = None
        await super().teardown()

    async def publish_goal_loop(self) -> None:
        # nav2 uses navigate_to_pose action; no topic republish.
        return

    async def dispatch_phase(
        self,
        phase: TaskPhase,
        robot: RobotManager,
    ) -> None:
        if isinstance(phase, FollowPhase):
            self.begin_follow()
            return
        self._follow_active = False
        assert isinstance(phase, GoToPhase), f"Nav2Adapter only accepts GOTO_POSE phases; got {type(phase).__name__} (kind={phase.kind!r})"
        assert phase.pose is not None
        robot._goal_pos = phase.pose  # pylint: disable=protected-access
        if self.client.is_done() is False:
            self.client.cancel()
        goal = GotoPose.Goal()
        goal.target = self._phase_to_pose_stamped(phase, robot)
        goal.pose_tolerance = float(phase.tolerance_radius or 0.0)
        goal.yaw_tolerance = float(phase.tolerance_angle or 0.0)
        await self.client.send_goal(goal)

    def follow_idle(self) -> bool:
        return self.follow_goal_missing()

    async def update_follow_goal(self, phase: FollowPhase, goal: Pose, robot: RobotManager) -> None:
        """Move the follow goal through the BT's GoalUpdater under `follow_point`, else preempt with a new NavigateToPose goal."""
        if not self._follow_active:
            return
        robot._goal_pos = goal  # pylint: disable=protected-access
        running = self.client.is_done() is False
        if running and self._bringup_kwargs.get("inter_planner") == FOLLOW_INTER_PLANNER:
            publisher = self._goal_update_pub
            if publisher is None:
                import geometry_msgs.msg

                publisher = self._goal_update_pub = robot.node.create_publisher(geometry_msgs.msg.PoseStamped, str(robot.namespace(GOAL_UPDATE_TOPIC)), 10)
            publisher.publish(self.follow_target(goal))
            self.follow_goal_updates += 1
            self.follow_method = "update"
            robot.node.get_logger().debug(f"robot {robot.name!r} follow goal via {GOAL_UPDATE_TOPIC} (#{self.follow_goal_updates})")
            return
        if running:
            self.client.cancel()
        message = GotoPose.Goal()
        message.target = self.follow_target(goal)
        message.pose_tolerance = FOLLOW_TOLERANCE
        message.yaw_tolerance = FOLLOW_TOLERANCE
        self.follow_action_goals += 1
        self.follow_method = "resend"
        robot.node.get_logger().debug(f"robot {robot.name!r} follow goal via navigate_to_pose (#{self.follow_action_goals})")
        await self.client.send_goal(message)

    def _phase_to_pose_stamped(
        self,
        phase: GoToPhase,
        robot: RobotManager,
    ) -> geometry_msgs.msg.PoseStamped:
        import geometry_msgs.msg

        msg = geometry_msgs.msg.PoseStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = robot.node.sim_time.to_msg()
        assert phase.pose is not None
        msg.pose = phase.pose.to_msg()
        return msg

    def on_phase_tick(self, phase: TaskPhase, robot: RobotManager) -> None:
        if robot.waiting or not self.client.is_done():
            return
        now = robot.node.sim_time.to_seconds()
        if now - self._last_redispatch >= _REDISPATCH_MIN_S:
            self._last_redispatch = now
            robot.node.event_loop.create_task(self.dispatch_phase(phase, robot))

    async def wait_until_ready(
        self,
        robot: RobotManager,
        node_paths: set[str],
    ) -> None:
        # TMP: remove once rosnavrl decoupled from nav
        if declare(robot.node, NodeParams.ROBOT_TRAIN).value:
            await super().wait_until_ready(robot, node_paths)
            return
        bt_node_path = str(robot.namespace("bt_navigator"))
        await robot.node.poll(lambda: bt_node_path in node_paths, f"node {bt_node_path}", interval=0.01)
        await super().wait_until_ready(robot, node_paths)

    async def on_reset(self, robot: RobotManager, ctx: ResetContext) -> None:
        if self.client.is_done() is False:
            self.client.cancel()
        await super().on_reset(robot, ctx)
        await self._clear_costmap(robot, "local")
        await self.reset_map(robot)

    async def reset_map(self, robot: RobotManager) -> bool:
        """Under robot.mobile.mapping:=slam, empty slam_toolbox's map and the global costmap built on it."""
        if self._bringup_kwargs.get("mapping") != "slam":
            return False
        from slam_toolbox.srv import Reset  # noqa: PLC0415  # only slam mapping needs slam_toolbox

        node_name = robot.namespace(_SLAM_NODE)
        try:
            if not await self._call_active(robot, node_name, Reset, os.path.abspath(node_name("reset")), Reset.Request()):
                return False
            return await self._clear_costmap(robot, "global")
        except TimeoutError as exc:
            robot.node.get_logger().warning(f"{robot.namespace}: slam map not reset, the navigation stack is still coming up ({exc})")
            return False

    async def before_move(
        self,
        pose: Pose,
        robot: RobotManager,
    ) -> None:
        if self.client.is_done() is False:
            self.client.cancel()

    async def on_move(
        self,
        pose: Pose,
        robot: RobotManager,
    ) -> None:
        await self._clear_costmap(robot, "local")

        phase = robot.active_dispatch_phase()
        if isinstance(phase, GoToPhase):
            await self.dispatch_phase(phase, robot)
        elif isinstance(phase, FollowPhase):
            robot.force_follow_goal()

    async def on_cabin_open(self, robot: RobotManager) -> None:
        await self._clear_costmap(robot, "local")

    async def _clear_costmap(
        self,
        robot: RobotManager,
        which: Literal["local", "global"] = "local",
        reset_distance: float = -1.0,
    ) -> bool:
        node_name = robot.namespace(f"{which}_costmap/{which}_costmap")

        if reset_distance < 0:
            srv_name = os.path.abspath(node_name(f"../clear_entirely_{which}_costmap"))
            srv_type = ClearEntireCostmap
            req = ClearEntireCostmap.Request()
        else:
            srv_name = os.path.abspath(node_name(f"../clear_around_{which}_costmap"))
            srv_type = ClearCostmapAroundRobot
            req = ClearCostmapAroundRobot.Request()
            req.reset_distance = reset_distance

        return await self._call_active(robot, node_name, srv_type, srv_name, req)

    async def _call_active(self, robot: RobotManager, node_name: str, srv_type: type, srv_name: str, req: object) -> bool:
        """Call a service of a lifecycle node, False while the node is not active or when the call fails."""
        state = await robot.node.get_lifecycle_state_async(node_name, timeout=_COSTMAP_TIMEOUT_S)
        if state.id != lifecycle_msgs.msg.State.PRIMARY_STATE_ACTIVE:
            return False

        cli = self._service_clients.get(srv_name)
        if cli is None:
            cli = robot.node.create_client_wrapper(srv_type, srv_name)
            self._service_clients[srv_name] = cli
        if not await cli.ensure(timeout_sec=_COSTMAP_TIMEOUT_S):
            raise TimeoutError(f"{srv_name} not available after {_COSTMAP_TIMEOUT_S}s")

        result = await cli.call_timeout(req, timeout_sec=_COSTMAP_TIMEOUT_S)
        if result is None:
            robot.node.get_logger().error(f"service call failed for {srv_name}")
            return False
        return True
