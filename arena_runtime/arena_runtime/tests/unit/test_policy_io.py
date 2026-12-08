"""Contract test: each simulator states the joint topics and exchange period the policy runner must use."""

from __future__ import annotations

import pytest
from arena_robots.served_urdf import LEGGED_COMMAND_TOPIC, LEGGED_STATE_TOPIC
from arena_runtime.sim.policy_io import PolicyIo, policy_bringup_arguments, policy_io


def test_mujoco_exchanges_on_the_policy_tick() -> None:
    assert policy_io("mujoco", 0.002) == PolicyIo(0.02, "mujoco/joint_states", "mujoco/joint_commands_position")


def test_isaac_exchanges_every_rendered_frame_and_takes_name_keyed_commands() -> None:
    assert policy_io("isaac", 0.004) == PolicyIo(0.02, "isaac/joint_states", LEGGED_COMMAND_TOPIC)


@pytest.mark.parametrize("physics_dt", [0.002, 0.001, 1.0 / 30.0])
def test_gazebo_exchanges_every_physics_step_through_the_legged_drive(physics_dt: float) -> None:
    io = policy_io("gazebo", physics_dt)
    assert io.exchange_dt == pytest.approx(physics_dt)
    assert (io.joint_states, io.joint_commands) == (LEGGED_STATE_TOPIC, LEGGED_COMMAND_TOPIC)


def test_unknown_simulator_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown simulator"):
        policy_io("nope", 0.02)


def test_bringup_arguments_carry_topics_and_tick() -> None:
    assert policy_bringup_arguments(policy_io("gazebo", 0.002)) == {
        "joint_states_topic": LEGGED_STATE_TOPIC,
        "joint_commands_topic": LEGGED_COMMAND_TOPIC,
        "sim_tick_s": "0.002",
    }
