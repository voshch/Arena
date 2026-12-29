import typing
from collections.abc import Sequence

from task_generator.tasks.mode import TaskMode, TaskModeKwargs

from . import callers, clear_forbidden_zones, rviz_ui, sounds, zone_edit

if typing.TYPE_CHECKING:
    from arena_runtime.env.task_layer import ResetPlan
    from arena_simulation_setup.shared import Sound

    from task_generator.tasks.task import Task


class TM_ModuleKwargs(TaskModeKwargs):
    task: "Task"


class TM_Module(TaskMode):
    _task: "Task"

    def __init__(self, *, task: "Task", **kwargs: typing.Unpack[TaskModeKwargs]) -> None:
        super().__init__(**kwargs)
        self._task = task

    def before_reset(self): ...

    def on_reset_plan(self, plan: "ResetPlan") -> None: ...

    def after_reset(self): ...

    def episode_sounds(self) -> "Sequence[Sound]":
        """Sounds this module adds to the episode, read by the sounds module after the reset."""
        return ()

    async def tick(self) -> None:
        """Runs every sim tick of a running episode, after the robot mode."""

    def teardown(self) -> None:
        """Release whatever the module holds outside the reset hooks."""


__all__ = [
    "TM_Module",
    "callers",
    "clear_forbidden_zones",
    "rviz_ui",
    "sounds",
    "zone_edit",
]
