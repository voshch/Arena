import typing
from collections.abc import Sequence

import attrs
from arena_runtime.env.task_api import GoToPhase
from arena_simulation_setup.tree.World.Scenario import Caller, RobotGoal, Scenario, TimelineEntry

from task_generator.tasks.mode import TaskModeKwargs
from task_generator.tasks.registry import _REGISTRY_NAMESPACE
from task_generator.tasks.robots import TM_Robots
from task_generator.tasks.robots.scenario import ScenarioRobotParams
from task_generator.tasks.robots.scenario.impl import TM_Scenario
from task_generator.tasks.robots.search import SearchParams

SCENARIO_NS = _REGISTRY_NAMESPACE("scenario")
ANYWHERE_M = 1.0e4  # a tolerance every pose of a world lies within


def search_target(humans: Sequence[str], configured: str) -> str:
    """The human to find: the configured one, else the scenario's only human."""
    if configured:
        if configured not in humans:
            raise ValueError(f"search target '{configured}' is not a human of the scenario, expected one of {sorted(humans)}")
        return configured
    if len(humans) != 1:
        raise ValueError(f"search needs task.search.target to pick one of {len(humans)} scenario humans {sorted(humans)}")
    return humans[0]


def found_when(target: str, radius: float, line_of_sight: bool, dwell_s: float) -> str:
    """The condition under which a robot has found the target."""
    found = f"robot sees {target} within {radius}" if line_of_sight else f"robot within {radius} of {target}"
    return f"{found} for {dwell_s}" if dwell_s > 0.0 else found


def found_until(target: str, radius: float, line_of_sight: bool, dwell_s: float) -> str | None:
    """The `until` a search goto holds on top of arrival, None when arrival alone finds the target."""
    return found_when(target, radius, line_of_sight, dwell_s) if line_of_sight or dwell_s > 0.0 else None


def _check_start_only(entry: RobotGoal) -> None:
    if entry.phases:
        raise ValueError("a search scenario gives its robots a start only, since their phases would reach the planner")


def find_entries(callers: Sequence[Caller], radius: float, *, line_of_sight: bool, dwell_s: float) -> list[TimelineEntry]:
    """One timeline entry per caller, marking it found as soon as any robot finds it."""
    return [TimelineEntry(set=[{"entity": caller.person, "field": "found", "value": "true"}], when=found_when(caller.person, radius, line_of_sight, dwell_s)) for caller in callers]


def team_goal(entry: RobotGoal, callers: Sequence[Caller]) -> RobotGoal:
    """A scenario robot entry as one judge-only goto that is met wherever the robot is, once every caller is found."""
    _check_start_only(entry)
    every_find = {"all": [{"field": f"{caller.person}.found", "eq": True} for caller in callers]}
    phase = GoToPhase(pose=entry.start, tolerance_radius=ANYWHERE_M, pose_zone=entry.start_zone, dispatch=False, until=every_find)
    return attrs.evolve(entry, goal_level=entry.level, phases=[phase])


def search_goal(entry: RobotGoal, target: str, radius: float, *, line_of_sight: bool = False, dwell_s: float = 0.0) -> RobotGoal:
    """A scenario robot entry as one judge-only goto on the target, its pose the robot's own start."""
    _check_start_only(entry)
    phase = GoToPhase(pose=entry.start, target=target, tolerance_radius=radius, pose_zone=entry.start_zone, dispatch=False, until=found_until(target, radius, line_of_sight, dwell_s))
    return attrs.evolve(entry, goal_level=entry.level, phases=[phase])


class TM_Search(TM_Scenario):
    """Scenario robots that look for a hidden human whose pose never reaches the planner."""

    _params: SearchParams

    def robot_goals(self, scenario: Scenario) -> list[RobotGoal]:
        radius, line_of_sight, dwell_s = self._params.RADIUS.value, self._params.LINE_OF_SIGHT.value, self._params.DWELL_S.value
        if scenario.callers:
            if self._params.TARGET.value:
                raise ValueError("task.search.target picks one human, but the scenario's callers are searched for together")
            self._ctx.episode.add_timeline(find_entries(scenario.callers, radius, line_of_sight=line_of_sight, dwell_s=dwell_s))
            return [team_goal(entry, scenario.callers) for entry in scenario.robots]
        target = search_target(sorted(human.name for human in scenario.humans), self._params.TARGET.value)
        return [search_goal(entry, target, radius, line_of_sight=line_of_sight, dwell_s=dwell_s) for entry in scenario.robots]

    def __init__(self, **kwargs: typing.Unpack[TaskModeKwargs]) -> None:
        TM_Robots.__init__(self, **kwargs)
        self._starts_checked = set()

        self._params = SearchParams(self.node, namespace=self.namespace())
        scenario = ScenarioRobotParams(self.node, namespace=SCENARIO_NS)
        self._config = scenario.FILE
        self._follow_noise = scenario.FOLLOW_NOISE
        self._follow_delay = scenario.FOLLOW_DELAY
        self._occluder_height = scenario.SEES_OCCLUDER_HEIGHT
        self._linger_after_completion = self._params.LINGER_AFTER_COMPLETION
        self._mechanism_map = self._params.MECHANISM_MAP
