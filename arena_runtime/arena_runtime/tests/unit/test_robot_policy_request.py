"""Contract test that Robot.instance_request preserves assembly policy selection."""

from __future__ import annotations

from arena_runtime.shared import Robot


def test_robot_instance_request_preserves_policy() -> None:
    robot = Robot.parse({"name": "g1_0", "model": "g1", "policy": "rl_lab_v0"}, validate=False)
    assert robot.policy == "rl_lab_v0"
    assert robot.instance_request.policy == "rl_lab_v0"


def test_robot_instance_request_defaults_to_rl_gym_for_g1() -> None:
    robot = Robot.parse({"name": "g1_0", "model": "g1"}, validate=False)
    assert robot.instance_request.policy == "rl_gym"
