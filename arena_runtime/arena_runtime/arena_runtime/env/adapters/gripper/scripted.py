"""Scripted gripper adapter (gripper: scripted): the arena_script driver commands the gripper from the phase ref, every episode it drives is marked compromised."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from arena_robots.bringup.gripper.scripted import ScriptedGripperBringup

from arena_runtime.env.adapters import INTEGRITY_REASON, AdapterMeta, scripted_recorded_topics
from arena_runtime.env.adapters.gripper.direct import DirectGripperAdapter

if TYPE_CHECKING:
    from arena_runtime_msgs.msg import RecordedTopic

    from arena_runtime.env.adapters import ResetContext
    from arena_runtime.env.robot_manager.robot_manager import RobotManager


@AdapterMeta.attach(accepts=(), bringup=ScriptedGripperBringup, clients={}, cap="gripper")
class ScriptedGripperAdapter(DirectGripperAdapter):
    kind: ClassVar[str] = "scripted"

    def recorded_topics(self) -> tuple[RecordedTopic, ...]:
        assert isinstance(self.bringup, ScriptedGripperBringup)
        return scripted_recorded_topics("gripper", (self.bringup.instance_name(mount) for mount in self.bringup.caps.gripper or {}))

    async def on_reset(self, robot: RobotManager, ctx: ResetContext) -> None:
        robot.node._compromise(INTEGRITY_REASON)


__all__ = ["ScriptedGripperAdapter"]
