from __future__ import annotations

import pytest

pytest.importorskip("arena_runtime.sim.gazebo_simulator.gazebo_simulator")

from arena_runtime.shared import Orientation, Pose, Position  # noqa: E402
from arena_runtime.sim.gazebo_simulator.gazebo_simulator import _pose_request, _teleport_request  # noqa: E402

POSE = Pose(position=Position(x=1.5, y=-2.0, z=0.07), orientation=Orientation(x=0.0, y=0.0, z=0.6, w=0.8))


def test_a_teleport_request_carries_its_send_time():
    request = _teleport_request("env_0/jackal", 0, POSE, 1797892136.25)
    assert (request.header.stamp.sec, request.header.stamp.nsec) == (1797892136, 250000000)


def test_a_teleport_request_names_the_model_and_adds_a_known_id():
    by_name = _teleport_request("env_0/jackal", 0, POSE, 0.0)
    by_id = _teleport_request("env_0/jackal", 42, POSE, 0.0)
    assert {entry.key: list(entry.value) for entry in by_name.header.data} == {"name": ["env_0/jackal"]}
    assert {entry.key: list(entry.value) for entry in by_id.header.data} == {"name": ["env_0/jackal"], "id": ["42"]}


def test_a_teleport_request_places_the_model_at_rest():
    request = _teleport_request("env_0/jackal", 0, POSE, 0.0)
    assert (request.pose.position.x, request.pose.position.y, request.pose.position.z) == (1.5, -2.0, 0.07)
    assert (request.pose.orientation.z, request.pose.orientation.w) == pytest.approx((0.6, 0.8))
    assert not request.HasField("twist")


def test_a_set_pose_request_names_the_model_and_its_id():
    request = _pose_request("env_0/box", 7, POSE)
    assert (request.name, request.id) == ("env_0/box", 7)
    assert (request.position.x, request.position.y, request.orientation.w) == (1.5, -2.0, pytest.approx(0.8))
