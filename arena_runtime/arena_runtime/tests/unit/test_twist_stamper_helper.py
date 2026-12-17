"""The twist stamper a ros2_control robot gets in its helper process."""

from __future__ import annotations

from arena_robots.Robot import RobotIdentifier

from arena_runtime.shared import Pose, Robot
from arena_runtime.sim._control import twist_stamper


def _robot(model: str) -> Robot:
    return Robot(name=model, pose=Pose(), model=RobotIdentifier.parse(model), extra={})


def test_a_ros2_control_robot_stamps_cmd_vel_onto_its_controller_topic() -> None:
    robot = _robot("jackal")
    body = robot.body_of(robot.model.resolve_sync())
    (stamper,) = twist_stamper(robot)
    assert stamper.remappings == {"cmd_vel_in": "cmd_vel", "cmd_vel_out": body.cmd_vel_topic}
    assert stamper.parameters == {"use_sim_time": True, "frame_id": robot.frame.tf(body.base_frame)}
