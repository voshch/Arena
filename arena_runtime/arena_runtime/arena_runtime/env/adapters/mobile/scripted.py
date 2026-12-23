"""Scripted mobile adapter (mobile: scripted): the arena_script driver realizes the phase ref as cmd_vel, every episode it drives is marked compromised."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from arena_robots.bringup.mobile.scripted import ScriptedBringup
from arena_robots.clients.goto_pose import GotoPoseClient
from arena_robots.task_kinds import TaskKind
from arena_robots_msgs.action import GotoPose

from arena_runtime.env.adapters import INTEGRITY_REASON, AdapterMeta, scripted_recorded_topics
from arena_runtime.env.adapters.mobile import MobileAdapter
from arena_runtime.env.request import FollowPhase, GoToPhase, TaskPhase

if TYPE_CHECKING:
    import geometry_msgs.msg
    from arena_runtime_msgs.msg import RecordedTopic

    from arena_runtime.env.adapters import ResetContext
    from arena_runtime.env.robot_manager.robot_manager import RobotManager
    from arena_runtime.shared import Position


@AdapterMeta.attach(
    accepts={TaskKind.GOTO_POSE},
    bringup=ScriptedBringup,
    client=GotoPoseClient,
    cap="mobile",
)
class ScriptedAdapter(MobileAdapter):
    kind: ClassVar[str] = "scripted"

    async def dispatch_phase(
        self,
        phase: TaskPhase,
        robot: RobotManager,
    ) -> None:
        if isinstance(phase, FollowPhase):
            self._start_follow()
            return
        assert isinstance(phase, GoToPhase), f"ScriptedAdapter only accepts GOTO_POSE phases, got {type(phase).__name__} (kind={phase.kind!r})"
        assert phase.pose is not None
        robot._goal_pos = phase.pose
        if self.client.is_done() is False:
            self.client.cancel()
        await self._send_goal(phase, robot)

    def recorded_topics(self) -> tuple[RecordedTopic, ...]:
        return scripted_recorded_topics("mobile", ("",))

    async def on_reset(self, robot: RobotManager, ctx: ResetContext) -> None:
        robot.node._compromise(INTEGRITY_REASON)
        if self.client.is_done() is False:
            self.client.cancel()
        await super().on_reset(robot, ctx)
        phase = robot.active_dispatch_phase()
        if isinstance(phase, GoToPhase):
            await self._send_goal(phase, robot)
        elif isinstance(phase, FollowPhase):
            self._standoff.force()

    async def update_follow_goal(self, phase: FollowPhase, target: Position, robot: RobotManager) -> None:
        """Drive the standoff goals, a path or track of the phase's ref instead of them."""
        block = None if phase.ref is None else phase.ref.mobile
        if block is not None and block.routed:
            return
        goal = self.standoff_goal(phase, target, robot)
        if goal is not None:
            robot.publish_goal(goal)
            robot.publish_follow_goal(goal)

    async def _send_goal(self, phase: GoToPhase, robot: RobotManager) -> None:
        goal = GotoPose.Goal()
        goal.target = self._phase_to_pose_stamped(phase, robot)
        goal.pose_tolerance, goal.yaw_tolerance = self._resolve_tolerances(phase, robot)
        goal.height_tolerance = float(phase.tolerance_height or 0.0)
        await self.client.send_goal(goal)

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


__all__ = ["ScriptedAdapter"]
