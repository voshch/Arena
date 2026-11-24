"""Scripted arm adapter (arm: scripted): the arena_script driver realizes the phase ref, every episode it drives is marked compromised."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from arena_robots.bringup.arm.scripted import ScriptedArmBringup
from arena_robots.clients.play_gesture import PlayGestureClient
from arena_robots.clients.reach_pose import ReachPoseClient
from arena_robots.task_kinds import TaskKind
from arena_robots_msgs.action import PlayGesture, ReachPose

from arena_runtime.env.adapters import INTEGRITY_REASON, Adapter, AdapterMeta, scripted_recorded_topics
from arena_runtime.env.adapters._reach_sampling import reach_frame
from arena_runtime.env.adapters.arm import park_arms
from arena_runtime.env.request import PlayGesturePhase, ReachPhase

if TYPE_CHECKING:
    from arena_runtime_msgs.msg import RecordedTopic

    from arena_runtime.env.adapters import ResetContext
    from arena_runtime.env.request import TaskPhase
    from arena_runtime.env.robot_manager.robot_manager import RobotManager


@AdapterMeta.attach(
    accepts={TaskKind.REACH_POSE, TaskKind.PLAY_GESTURE},
    bringup=ScriptedArmBringup,
    clients={TaskKind.REACH_POSE: ReachPoseClient, TaskKind.PLAY_GESTURE: PlayGestureClient},
    cap="arm",
)
class ScriptedArmAdapter(Adapter):
    kind: ClassVar[str] = "scripted"

    async def dispatch_phase(self, phase: TaskPhase, robot: RobotManager) -> None:
        if isinstance(phase, ReachPhase):
            client = self.client_for(TaskKind.REACH_POSE)
            assert isinstance(client, ReachPoseClient)
            if client.is_done() is False:
                client.cancel()
            goal = ReachPose.Goal()
            goal.instance = phase.instance
            goal.motion = phase.motion
            goal.speed = float(phase.speed or 0.0)
            goal.relative = phase.relative
            if phase.target is not None:
                goal.target.header.frame_id = reach_frame(phase.frame or robot.base_frame, robot.frame)
                goal.target.header.stamp = robot.node.sim_time.to_msg()
                goal.target.pose = phase.target.to_msg()
            elif phase.named_target is not None:
                goal.named_target = phase.named_target
            goal.position_tolerance = float(phase.position_tolerance or 0.0)
            goal.orientation_tolerance = float(phase.orientation_tolerance or 0.0)
            goal.planning_time = float(phase.planning_time or 0.0)
            await client.send_goal(goal)
        elif isinstance(phase, PlayGesturePhase):
            client = self.client_for(TaskKind.PLAY_GESTURE)
            if client.is_done() is False:
                client.cancel()
            await client.send_goal(PlayGesture.Goal(gesture=phase.gesture or "", instance=phase.instance))
        else:
            raise TypeError(f"ScriptedArmAdapter: unsupported phase type {type(phase).__name__} (kind={phase.kind!r})")

    def recorded_topics(self) -> tuple[RecordedTopic, ...]:
        assert isinstance(self.bringup, ScriptedArmBringup)
        return scripted_recorded_topics("arm", (self.bringup.instance_name(mount) for mount in self.bringup.arms()))

    async def on_reset(self, robot: RobotManager, ctx: ResetContext) -> None:
        robot.node._compromise(INTEGRITY_REASON)

    async def on_controllers_active(self, robot: RobotManager) -> None:
        self._park_pubs = await park_arms(robot)


__all__ = ["ScriptedArmAdapter"]
