import asyncio
from collections.abc import Collection, Mapping, Sequence

from arena_runtime.env.task_api import GoToPhase, PhaseState, RobotManager, TaskRequest
from arena_runtime.env.task_layer import FleetEntry, ResetPlan, TaskContext
from arena_runtime.shared import Pose

from task_generator.tasks.mode import TaskMode

from . import characterization, demo, explore, guided, random, scenario, search, stationary


async def submit_supported(robot: RobotManager, request: TaskRequest, start: Pose | None = None) -> None:
    """Submit the phases of the request the robot supports, nothing when it supports none of them."""
    if (supported := robot.supported(request)) is not None:
        await robot.submit_task(supported, start)


class TM_Robots(TaskMode):
    """
    Task mode for controlling one or multiple robots.

    Attributes:
        _ctx (TaskContext): Shared task context.
    """

    @classmethod
    async def fleet_for(cls, ctx: TaskContext, scenario_file: str) -> Sequence[FleetEntry] | None:
        """The robots this mode wants live on the loaded world given the scenario file, None when it has no opinion."""
        del ctx, scenario_file
        return None

    async def reset(self) -> ResetPlan:
        """The starts and tasks this mode wants for the next episode, computed with the sim paused."""
        return ResetPlan()

    async def tick(self, ended: Mapping[str, PhaseState], assigned: Collection[str]) -> None:
        """Runs every sim tick of a running episode, ended maps a robot to the phase that ended on this tick and assigned holds the robots given a task from outside since the last tick."""

    async def teardown(self) -> None:
        """Release everything this mode drives; called when the mode is replaced or the task ends."""

    def goal_editing_robots(self) -> frozenset[str]:
        """Names of robots whose goals this mode already exposes an editor for."""
        return frozenset()

    async def set_position(self, pose: Pose):
        """Handle an external pose-estimate override for the robots in this mode.

        Default: teleport only the most recently added robot in scope to ``pose``.
        """
        robots = self._ctx.robots
        if robots:
            await next(reversed(robots.values())).move(pose)

    async def set_goal(self, pose: Pose):
        """Dispatch a single-phase GOTO request targeting ``pose`` on every robot."""
        for robot_manager in self._ctx.robots.values():
            await submit_supported(robot_manager, TaskRequest(phases=[GoToPhase(pose=pose)]))

    @property
    async def done(self) -> bool:
        if not self._ctx.robots:
            return False
        if not all(await asyncio.gather(*(robot_manager.is_done for robot_manager in self._ctx.robots.values()))):
            return False
        return True


__all__ = ["TM_Robots", "characterization", "demo", "explore", "guided", "random", "scenario", "search", "stationary"]
