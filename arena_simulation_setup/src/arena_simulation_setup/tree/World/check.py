"""What keeps a scenario from running in its world."""

import numpy as np

from arena_simulation_setup.utils.cattrs import converter

from .lane_check import scenario_lane_problems
from .model import World
from .Scenario import Scenario, articulation_problems, floor_problems, parse_scenario, unnamed_model_problems


def check_scenario(raw: object, world: World | None) -> tuple[Scenario | None, list[str]]:
    """The parsed format 2 scenario mapping, None when it does not parse, and its problems, zone references sampled from the zones of `world` when given."""
    convert = converter if world is None else world.compact_world(dict.fromkeys(world.level_ids, (0.0, 0.0))).zone_converter(np.random.default_rng(0))
    try:
        scenario = parse_scenario(raw, convert)
    except Exception as exc:
        return None, [str(exc)]
    problems = unnamed_model_problems(scenario)
    if world is None:
        return scenario, problems
    problems.extend(f"robots[{index}].{key}: no level {value!r}, only {', '.join(world.level_ids)}" for index, robot in enumerate(scenario.robots) for key, value in (("level", robot.level), ("goal_level", robot.goal_level)) if value and value not in world.levels)
    problems.extend(floor_problems(scenario, world))
    problems.extend(articulation_problems(scenario, (obj for level in world.levels.values() for obj in level.objects if obj.name)))
    if isinstance(raw, dict):
        problems.extend(scenario_lane_problems(raw.get("regions"), world))
    return scenario, problems
