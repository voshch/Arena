"""The scenario of one USAR task: standing people calling on and off, a robot given only its start."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path

from arena_simulation_setup.generative.core.agents import TypeFiles, mesh_for
from arena_simulation_setup.generative.core.generated import Generated
from arena_simulation_setup.generative.core.profiles import profile
from arena_simulation_setup.tree.World.Scenario import SCENARIO_FORMAT, parse_scenario

from .manifest import Manifest
from .placement import Hideout
from .sampler import Task

PERSON = "caller"
CALL = "call"
PEDESTRIANS_HEAR = "auditory.pedestrian_listeners.enabled"  # launch key an answer to a call-out needs
CALL_ONSET_S = 1.0  # first call this long into the episode


def _pose(point: tuple[float, float], theta: float) -> list[float]:
    return [round(point[0], 3), round(point[1], 3), round(theta, 3)]


def _sounding(on: bool, offset: float, period: float) -> dict[str, object]:
    return {"every": period, "offset": round(offset, 3), "set": [{"entity": CALL, "field": "sounding", "value": "true" if on else "false"}]}


def _named(name: str, index: int) -> str:
    return name if index == 0 else f"{name}_{index + 1}"


def _person(manifest: Manifest, files: TypeFiles, name: str, hideout: Hideout, rng: random.Random) -> dict[str, object]:
    return {
        "name": name,
        "model": mesh_for(profile(manifest.agent_type), rng),
        "pose": _pose(hideout.person, rng.uniform(-math.pi, math.pi)),
        "agent": {"agent_type": files.standing(manifest.agent_type, name)},
        "waypoints": [[hideout.person[0], hideout.person[1], 0.0]],
        "waypoint_mode": "once",
    }


def _call(manifest: Manifest, task: Task, name: str, hideout: Hideout) -> dict[str, object]:
    return {
        "name": name,
        "asset_id": manifest.call_asset,
        "position": [hideout.person[0], hideout.person[1]],
        "loop": True,
        "semantics": [{"preset": "sound", "params": {"sounding": False, "volume_db": manifest.call_db[task.call_level]}}],
    }


def _caller(manifest: Manifest, task: Task, index: int, rng: random.Random) -> dict[str, object]:
    """The entry of `callers:` of one person, everyone but the first at a drawn phase of the call period."""
    offset = CALL_ONSET_S if index == 0 else round(rng.uniform(0.0, manifest.call_period_s), 3)
    entry: dict[str, object] = {"person": _named(PERSON, index), "sound": _named(CALL, index), "period_s": manifest.call_period_s, "on_s": manifest.call_on_s, "offset_s": offset}
    return entry if task.answer_delay_s is None else {**entry, "answer_delay_s": task.answer_delay_s}


def _hiding(hideout: Hideout) -> dict[str, object]:
    return {
        "person": [hideout.person[0], hideout.person[1]],
        "person_zone": hideout.zone,
        "route": [[round(x, 3), round(y, 3)] for x, y in hideout.route],
        "corners": hideout.corners,
        "doors": hideout.doors,
        "misdirection_rad": round(hideout.misdirection, 3),
    }


def build(manifest: Manifest, task: Task, people: Sequence[Hideout], split: str) -> Generated:
    """The scenario, agent types and provenance of one placed task."""
    rng = random.Random(f"{task.world_key}:{task.spot_key}")
    files = TypeFiles(base_dir=Path())
    first = people[0]
    start = _pose(first.start, first.heading)
    period = manifest.call_period_s
    humans: list[dict[str, object]] = []
    callers: list[dict[str, object]] = []
    for index, hideout in enumerate(people):
        humans.append(_person(manifest, files, _named(PERSON, index), hideout, rng))
        callers.append(_caller(manifest, task, index, rng))
    scenario: dict[str, object] = {
        "format": SCENARIO_FORMAT,
        "humans": humans,
        "sounds": [_call(manifest, task, _named(CALL, index), hideout) for index, hideout in enumerate(people)],
        "robots": [{"start": start}],
        **({"timeline": [_sounding(True, CALL_ONSET_S, period), _sounding(False, CALL_ONSET_S + manifest.call_on_s, period)]} if task.callers is None else {"callers": callers}),
    }
    parse_scenario(scenario)
    design: dict[str, object] = {
        "robot_start": start,
        **_hiding(first),
        "call_db": manifest.call_db[task.call_level],
        "call_period_s": period,
        "call_on_s": manifest.call_on_s,
    }
    run: dict[str, object] = {"task.robots": "search", "task.obstacles": "scenario", "task.scenario.file": task.scenario_key}
    if task.callers is not None:
        design["callers"] = [{"name": _named(PERSON, index), **_hiding(hideout)} for index, hideout in enumerate(people)]
    if task.answer_delay_s is not None:
        run[PEDESTRIANS_HEAR] = True
    provenance: dict[str, object] = {"task": task.to_dict(), "split": split, "design": design, "run": run}
    return Generated(scenario=scenario, types={path[2:]: doc for path, doc in files.docs.items()}, provenance=provenance)
