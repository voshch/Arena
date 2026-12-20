from __future__ import annotations

import logging
import math
import types

import pytest
from arena_robots.Robot import RobotIdentifier
from arena_runtime.env.adapters.mobile.drl import DrlAdapter

MANIFEST = {"observations": {"datasources": {"laser": {"type": "sensor_msgs/LaserScan", "params": {"sensor": "laserscan", "canonical_beams": 720}}}}}


def _laser_params(model: str) -> dict:
    view = RobotIdentifier(model).resolve_sync()
    caps = view.effective_caps({})
    adapter = types.SimpleNamespace(_manifest=MANIFEST, _planner_name="scan_reader")
    bound = DrlAdapter._bind_sensor_topics(adapter, view.effective_sensors({}), f"/env_0/{model}", logging.getLogger(__name__), urdf=caps.rendered_urdf, base_frame=caps.body.base_frame)
    return bound["observations"]["datasources"]["laser"]["params"]


@pytest.mark.parametrize("model", ["jackal", "husky", "tiago"])
def test_a_scanner_aligned_with_the_robot_is_bound_without_a_mount(model: str) -> None:
    pytest.importorskip("xacro")
    assert set(_laser_params(model)) == {"topic", "canonical_beams"}


@pytest.mark.parametrize(("model", "yaw_deg", "flipped"), [("turtlebot", 90.0, False), ("mpo700", 45.3, True)])
def test_a_turned_scanner_is_bound_with_its_mount(model: str, yaw_deg: float, flipped: bool) -> None:
    pytest.importorskip("xacro")
    mount = _laser_params(model)["mount"]
    assert math.degrees(mount["yaw"]) == pytest.approx(yaw_deg, abs=0.1)
    assert mount["flipped"] is flipped
