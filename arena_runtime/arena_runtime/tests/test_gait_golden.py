"""Bit-exact replay of the recorded GaitGenerator grid, the walking and running head roll and yaw aside and its nod within NOD_TOL_RAD."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arena_runtime.humans.gait import GaitGenerator

GOLDEN = Path(__file__).resolve().parent / "golden" / "gait_grid.json"
AGENT_IDS = (1, 2, 7)
STATES = (0, 1, 2, 3)
SPEEDS = (0.0, 0.3, 1.0, 1.6, 2.5)
STEPS = 40
STEADIED_JOINTS = ("r_head", "y_head")
NOD_TOL_RAD = 0.005
STEADIED_STATES = (1, 2)
DT = 0.05


def _grid() -> dict[str, list[dict[str, str]]]:
    with open(GOLDEN) as fh:
        return json.load(fh)


@pytest.mark.parametrize("speed", SPEEDS)
@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("agent_id", AGENT_IDS)
def test_default_profile_matches_golden_grid(agent_id: int, state: int, speed: float) -> None:
    expected = _grid()[f"{agent_id}/{state}/{speed!r}"]
    gen = GaitGenerator()
    for step, frame in enumerate(expected):
        angles = gen.compute(agent_id, state, speed, DT)
        assert list(angles) == list(frame)
        for name, value in frame.items():
            if state in STEADIED_STATES and name in STEADIED_JOINTS:
                continue
            if state in STEADIED_STATES and name == "p_head":
                assert angles[name] == pytest.approx(float(value), abs=NOD_TOL_RAD), f"{name} at step {step}"
                continue
            assert angles[name] == float(value), f"{name} at step {step}"
