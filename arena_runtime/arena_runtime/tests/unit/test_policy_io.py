import pytest
from arena_runtime.sim.policy_io import exchange_dt


@pytest.mark.parametrize(('simulator', 'expected'), [('mujoco', 0.02), ('isaac', 0.02), ('gazebo', 0.002)])
def test_a_policy_exchanges_every_ros_period_and_every_physics_step_in_gazebo(simulator: str, expected: float) -> None:
    assert exchange_dt(simulator, 0.002, 0.02) == expected
