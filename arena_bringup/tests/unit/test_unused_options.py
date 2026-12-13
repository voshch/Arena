"""Launch options that have no effect under the chosen simulators."""

from __future__ import annotations

import pytest
from arena_bringup.defaults import unused_options


@pytest.mark.parametrize(
    ('option', 'sim', 'physics', 'unused'),
    [
        ('sim.isaac.physics', 'isaac', 'isaac', False),
        ('sim.isaac.physics', 'isaac', 'mujoco', True),
        ('sim.isaac.physics', 'mujoco', 'isaac', False),
        ('sim.isaac.render.sync', 'isaac', 'mujoco', False),
        ('sim.isaac.render.sync', 'isaac', 'isaac', True),
        ('sim.isaac.viewport.preset', 'isaac', 'mujoco', False),
        ('sim.isaac.viewport.preset', 'gazebo', 'isaac', True),
        ('sim.flatsim.physics', 'isaac', 'flatsim', False),
        ('sim.flatsim.dynamics', 'isaac', 'mujoco', True),
        ('sim.viewport.resolution', 'gazebo', 'mujoco', False),
        ('sim.viewport.resolution', 'flatsim', 'flatsim', True),
        ('world', 'dummy', 'dummy', False),
        ('sim.render.slot', 'gazebo', 'mujoco', True),
    ],
)
def test_an_option_is_unused_when_its_simulator_is_not_in_that_role(option: str, sim: str, physics: str, unused: bool) -> None:
    assert (option in unused_options([option], sim, physics)) is unused


def test_a_slot_is_used_with_a_shared_renderer() -> None:
    assert unused_options(['sim.render.slot', 'sim.render.shared'], 'gazebo', 'mujoco') == {}
