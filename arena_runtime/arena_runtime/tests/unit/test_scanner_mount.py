from __future__ import annotations

import logging
import math
import types
from collections.abc import Callable

import pytest
from arena_robots.assembly import Mount
from arena_robots.Robot import RobotIdentifier
from arena_runtime.env.adapters.mobile.drl import DrlAdapter

MANIFEST = {"observations": {"datasources": {"laser": {"type": "sensor_msgs/LaserScan", "params": {"sensor": "laserscan", "canonical_beams": 720}}}}}


def _laser_params(model: str, manifest: dict = MANIFEST) -> dict:
    view = RobotIdentifier(model).resolve_sync()
    caps = view.effective_caps({})
    adapter = types.SimpleNamespace(_manifest=manifest, _planner_name="scan_reader")
    bound = DrlAdapter._bind_sensor_topics(adapter, view.effective_sensors({}), f"/env_0/{model}", logging.getLogger(__name__), urdf=caps.rendered_urdf, base_frame=caps.body.base_frame)
    return bound["observations"]["datasources"]["laser"]["params"]


def _stated_mount(model: str) -> Mount:
    """The mount of the first default lidar in the robot's assembly."""
    assembly = RobotIdentifier(model).resolve_sync().assembly
    assert assembly is not None
    mount = assembly.defaults["lidar"][0].mount
    assert mount is not None
    return assembly.mounts[mount]


@pytest.mark.parametrize("model", ["jackal", "husky", "ridgeback"])
def test_a_scanner_on_the_center_of_the_robot_is_bound_without_a_mount(model: str) -> None:
    pytest.importorskip("xacro")
    assert set(_laser_params(model)) == {"topic", "canonical_beams"}


@pytest.mark.parametrize(("model", "turned", "flipped"), [("turtlebot", True, False), ("mpo700", True, True), ("tiago", False, False)])
def test_a_scanner_turned_or_off_the_center_is_bound_with_its_mount(model: str, turned: bool, flipped: bool) -> None:
    pytest.importorskip("xacro")
    mount = _laser_params(model)["mount"]
    stated = _stated_mount(model)
    assert mount["yaw"] == pytest.approx(stated.rpy[2], abs=0.002)
    assert (abs(mount["yaw"]) > 0.1) is turned
    assert mount["flipped"] is flipped
    assert mount["x"] == pytest.approx(stated.xyz[0], abs=0.005)
    assert abs(mount["x"]) > 0.03


@pytest.mark.parametrize("relative", [False, True])
def test_a_datasource_naming_the_scanner_topic_is_bound_with_its_mount(relative: bool) -> None:
    pytest.importorskip("xacro")
    topic = _laser_params("tiago")["topic"]
    named = topic.removeprefix("/env_0/tiago/") if relative else topic
    manifest = {"observations": {"datasources": {"laser": {"type": "sensor_msgs/LaserScan", "params": {"topic": named}}}}}
    params = _laser_params("tiago", manifest)
    assert params["topic"] == named
    assert params["mount"]["x"] == pytest.approx(_stated_mount("tiago").xyz[0], abs=0.005)


def test_a_scanner_that_sees_its_own_robot_is_bound_with_those_parts(require_installed: Callable[..., None]) -> None:
    pytest.importorskip("xacro")
    require_installed("rbsummit", "lidar/robosense_helios_16p")
    own = _laser_params("rbsummit")["own"]
    mast = [arc for arc in own if arc[0] < math.radians(155.0) < arc[1]]
    assert len(mast) == 1
    assert max(distance for _, _, distance in own) < 0.5
