from __future__ import annotations

import logging
import math
import types

import pytest
from arena_robots.Robot import RobotIdentifier
from arena_runtime.env.adapters.mobile.drl import DrlAdapter

MANIFEST = {"observations": {"datasources": {"laser": {"type": "sensor_msgs/LaserScan", "params": {"sensor": "laserscan", "canonical_beams": 720}}}}}


def _laser_params(model: str, manifest: dict = MANIFEST) -> dict:
    view = RobotIdentifier(model).resolve_sync()
    caps = view.effective_caps({})
    adapter = types.SimpleNamespace(_manifest=manifest, _planner_name="scan_reader")
    bound = DrlAdapter._bind_sensor_topics(adapter, view.effective_sensors({}), f"/env_0/{model}", logging.getLogger(__name__), urdf=caps.rendered_urdf, base_frame=caps.body.base_frame)
    return bound["observations"]["datasources"]["laser"]["params"]


@pytest.mark.parametrize("model", ["jackal", "husky", "ridgeback"])
def test_a_scanner_on_the_center_of_the_robot_is_bound_without_a_mount(model: str) -> None:
    pytest.importorskip("xacro")
    assert set(_laser_params(model)) == {"topic", "canonical_beams"}


@pytest.mark.parametrize(("model", "yaw_deg", "flipped", "x"), [("turtlebot", 90.0, False, -0.04), ("mpo700", 45.3, True, 0.327), ("tiago", 0.0, False, 0.202)])
def test_a_scanner_turned_or_off_the_center_is_bound_with_its_mount(model: str, yaw_deg: float, flipped: bool, x: float) -> None:
    pytest.importorskip("xacro")
    mount = _laser_params(model)["mount"]
    assert math.degrees(mount["yaw"]) == pytest.approx(yaw_deg, abs=0.1)
    assert mount["flipped"] is flipped
    assert mount["x"] == pytest.approx(x, abs=0.005)


@pytest.mark.parametrize("relative", [False, True])
def test_a_datasource_naming_the_scanner_topic_is_bound_with_its_mount(relative: bool) -> None:
    pytest.importorskip("xacro")
    topic = _laser_params("tiago")["topic"]
    named = topic.removeprefix("/env_0/tiago/") if relative else topic
    manifest = {"observations": {"datasources": {"laser": {"type": "sensor_msgs/LaserScan", "params": {"topic": named}}}}}
    params = _laser_params("tiago", manifest)
    assert params["topic"] == named
    assert params["mount"]["x"] == pytest.approx(0.202, abs=0.005)
