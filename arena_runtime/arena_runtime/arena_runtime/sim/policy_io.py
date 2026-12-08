"""Joint topics and exchange step each simulator gives the policy runner."""

from __future__ import annotations

from dataclasses import dataclass

from arena_robots.served_urdf import LEGGED_COMMAND_TOPIC, LEGGED_STATE_TOPIC

_MUJOCO_EXCHANGE_DT = 0.02
_ISAAC_EXCHANGE_DT = 0.02


@dataclass(frozen=True, slots=True)
class PolicyIo:
    """Exchange step in seconds and the relative joint state and command topics of one simulator."""

    exchange_dt: float
    joint_states: str
    joint_commands: str


def policy_io(simulator: str, physics_dt: float) -> PolicyIo:
    """Return the policy exchange contract of simulator, whose physics step is physics_dt seconds."""
    match simulator:
        case "mujoco":
            return PolicyIo(_MUJOCO_EXCHANGE_DT, "mujoco/joint_states", "mujoco/joint_commands_position")
        case "isaac":
            return PolicyIo(_ISAAC_EXCHANGE_DT, "isaac/joint_states", LEGGED_COMMAND_TOPIC)
        case "gazebo":
            return PolicyIo(physics_dt, LEGGED_STATE_TOPIC, LEGGED_COMMAND_TOPIC)
        case _:
            raise ValueError(f"unknown simulator {simulator!r} for the policy runner")


def policy_bringup_arguments(io: PolicyIo) -> dict[str, str]:
    """Bringup launch arguments that hand the policy runner the simulator's topics and exchange step."""
    return {
        "joint_states_topic": io.joint_states,
        "joint_commands_topic": io.joint_commands,
        "sim_tick_s": str(io.exchange_dt),
    }
