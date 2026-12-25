"""The controllers and their control config of the G1 policy variants."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from arena_robots.request import InstanceRequest
from arena_robots.Robot import RobotIdentifier, RobotView
from arena_robots.SetupFile import Config

from arena_runtime.env.robot_manager.robots_manager import desugar_robot_entry
from arena_runtime.sim import SimSimulator
from arena_runtime.sim._control import effective_control_yaml, robot_controllers

LEG_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)


def _control(view: RobotView, entry: str, name: str) -> tuple[InstanceRequest, dict, str]:
    (cfg,) = Config.parse(desugar_robot_entry(entry))
    req = InstanceRequest.of(view, cfg)
    caps = req.caps_of(view)
    path = effective_control_yaml(
        None,
        view,
        name,
        "env_0/g1/",
        sim=SimSimulator.MUJOCO,
        urdf=caps.rendered_urdf(),
        base_frame=view.model_params.base_frame,
        odom_frame=caps.mobile.odom_frame,
        drives=caps.drives.all() if caps.drives else {},
        policy=req.policy,
    )
    return req, yaml.safe_load(Path(path).read_text()), path


def test_rl_gym_drives_the_legs_and_holds_the_upper_body() -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier("g1").resolve_sync()
    req, control, path = _control(view, "g1[policy=rl_gym]", "test_gym/g1")
    assert robot_controllers(view, None, policy=req.policy) == ["joint_state_broadcaster", "upper_body_controller", "policy_controller"]
    assert not set(control["/**/upper_body_controller"]["ros__parameters"]["joints"]) & set(LEG_JOINTS)
    assert control["/**/policy_controller"]["ros__parameters"]["joints"] == list(LEG_JOINTS)
    assert control["/**/controller_manager"]["ros__parameters"]["policy_controller"] == {"type": "forward_command_controller/ForwardCommandController", "params_file": path}


def test_rl_lab_v0_drives_every_joint_of_its_contract() -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier("g1").resolve_sync()
    req, control, _path = _control(view, "g1[policy=rl_lab_v0]", "test_lab/g1")
    assert robot_controllers(view, None, policy=req.policy) == ["joint_state_broadcaster", "policy_controller"]
    assert "/**/upper_body_controller" not in control
    spec = view.resolve_policy(req.policy)
    assert spec is not None
    assert control["/**/policy_controller"]["ros__parameters"]["joints"] == list(spec.initial_positions)
