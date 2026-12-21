from __future__ import annotations

from pathlib import Path

import pytest
from arena_robots.caps import MobileSpec

from arena_runtime.env.adapters.mobile.drl import _bind_footprint


def _manifest(**subgoal_params: float) -> dict:
    return {
        "observations": {
            "datasources": {
                "subgoal_from_plan": {"type": "SubgoalGenerator", "params": {"lookahead": 2.0, **subgoal_params}},
                "robot_pose_from_tf": {"type": "RobotPoseTFGenerator", "params": {}},
            }
        }
    }


def _sources(manifest: dict) -> dict:
    return manifest["observations"]["datasources"]


def test_subgoal_gets_the_footprint_circumradius():
    manifest = _manifest()
    _bind_footprint(manifest, MobileSpec(path=Path("caps.yaml"), raw={"footprint": [[0.3, 0.2], [-0.3, 0.2], [-0.3, -0.2], [0.3, -0.2]]}))
    assert _sources(manifest)["subgoal_from_plan"]["params"] == {"robot_radius": pytest.approx(0.36056, abs=1e-5), "lookahead": 2.0}
    assert _sources(manifest)["robot_pose_from_tf"]["params"] == {}


def test_subgoal_gets_the_radius_of_a_round_robot():
    manifest = _manifest()
    _bind_footprint(manifest, MobileSpec(path=Path("caps.yaml"), raw={"radius": 0.25}))
    assert _sources(manifest)["subgoal_from_plan"]["params"]["robot_radius"] == 0.25


def test_a_planner_radius_wins_over_the_footprint():
    manifest = _manifest(robot_radius=0.5)
    _bind_footprint(manifest, MobileSpec(path=Path("caps.yaml"), raw={"radius": 0.25}))
    assert _sources(manifest)["subgoal_from_plan"]["params"]["robot_radius"] == 0.5


def test_a_robot_without_size_keeps_the_inscribed_check():
    manifest = _manifest()
    _bind_footprint(manifest, MobileSpec(path=Path("caps.yaml"), raw={}))
    _bind_footprint(manifest, None)
    assert "robot_radius" not in _sources(manifest)["subgoal_from_plan"]["params"]
