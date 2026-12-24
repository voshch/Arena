"""robot.mobile.peds switches a DRL planner's pedestrian input between the simulator's truth and the robot's perception."""

from __future__ import annotations

import pytest
import yaml
from arena_runtime.env.adapters.mobile.drl import DrlAdapter, use_perceived_peds

NS = "/arena/env_0/arena_env_node/jackal"


def _manifest() -> dict:
    return {
        "observations": {
            "datasources": {
                "laser_scan": {"type": "sensor_msgs/LaserScan", "params": {"topic": f"{NS}/lidar"}},
                "pedestrians": {"type": "arena_people_msgs/PedestrianFrame", "params": {"topic": "arena_peds", "max_age": 0.5}},
            },
        },
    }


def test_perceived_moves_only_the_pedestrian_source_to_perceived_peds():
    manifest = _manifest()

    changed = use_perceived_peds(manifest, NS, 0.1)

    sources = manifest["observations"]["datasources"]
    assert changed == ["pedestrians"]
    assert sources["pedestrians"]["params"] == {"topic": f"{NS}/perceived_peds", "max_age": 0.5, "period_s": 0.1, "lag_s": 0.0, "first_within_s": 2.0}
    assert sources["laser_scan"]["params"] == {"topic": f"{NS}/lidar"}


def test_perceived_topic_is_absolute_even_with_a_trailing_slash():
    manifest = _manifest()

    use_perceived_peds(manifest, NS + "/")

    assert manifest["observations"]["datasources"]["pedestrians"]["params"]["topic"] == f"{NS}/perceived_peds"


def test_planner_without_pedestrians_is_left_unchanged():
    manifest = {"observations": {"datasources": {"laser_scan": {"type": "sensor_msgs/LaserScan"}}}}

    assert use_perceived_peds(manifest, NS) == []
    assert manifest == {"observations": {"datasources": {"laser_scan": {"type": "sensor_msgs/LaserScan"}}}}


def test_cadrl_manifest_reads_pedestrians_from_perceived_peds():
    from arena_planners.resolver import planner_dir

    path = planner_dir("cadrl") / "planner.yaml"
    if not path.is_file():
        pytest.skip("cadrl planner not checked out")
    manifest = yaml.safe_load(path.read_text())

    assert use_perceived_peds(manifest, NS) != []


def test_unknown_peds_value_is_rejected():
    with pytest.raises(ValueError, match="robot.mobile.peds"):
        DrlAdapter(None, planner="cadrl", peds="oracle")


def test_unknown_detector_is_rejected_at_startup():
    with pytest.raises(RuntimeError, match="arena_detectors_oracle"):
        DrlAdapter(None, planner="cadrl", peds="perceived", detector="oracle")
