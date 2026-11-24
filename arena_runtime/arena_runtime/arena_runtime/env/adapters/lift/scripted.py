"""Scripted lift adapter (lift: scripted): the arena_script driver commands the lift from the phase ref, every episode it drives is marked compromised."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from arena_robots.bringup.lift.scripted import ScriptedLiftBringup

from arena_runtime.env.adapters import INTEGRITY_REASON, AdapterMeta, scripted_recorded_topics
from arena_runtime.env.adapters.lift.direct import DirectLiftAdapter

if TYPE_CHECKING:
    from arena_runtime_msgs.msg import RecordedTopic

    from arena_runtime.env.adapters import ResetContext
    from arena_runtime.env.robot_manager.robot_manager import RobotManager


@AdapterMeta.attach(accepts=(), bringup=ScriptedLiftBringup, clients={}, cap="lift")
class ScriptedLiftAdapter(DirectLiftAdapter):
    kind: ClassVar[str] = "scripted"

    def recorded_topics(self) -> tuple[RecordedTopic, ...]:
        assert isinstance(self.bringup, ScriptedLiftBringup)
        return scripted_recorded_topics("lift", (self.bringup.instance_name(mount) for mount in self.bringup.caps.lift or {}))

    async def on_reset(self, robot: RobotManager, ctx: ResetContext) -> None:
        robot.node._compromise(INTEGRITY_REASON)


__all__ = ["ScriptedLiftAdapter"]
