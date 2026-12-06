"""Best-effort resolution of the sim.dt loop periods against each simulator's constraints."""

from __future__ import annotations

import itertools

import pytest

from arena_runtime.sim.dummy_simulator import DummyHost
from arena_runtime.sim.gazebo_simulator.gazebo_simulator import GazeboHost
from arena_runtime.sim.loop_rates import LoopConstraints, LoopRates, requested, resolve, satisfies
from arena_runtime.sim.mujoco_simulator import MujocoHost

MUJOCO = MujocoHost.CONSTRAINTS
ISAAC_PHYSX = LoopConstraints(defaults=LoopRates(physics=0.004, render=0.02, ros=0.02), chain=('physics', 'render', 'ros'))
ISAAC_NEWTON = LoopConstraints(defaults=ISAAC_PHYSX.defaults, chain=ISAAC_PHYSX.chain, odd_frame=True)
GAZEBO = GazeboHost.CONSTRAINTS
DUMMY = DummyHost.CONSTRAINTS
FLATSIM = LoopConstraints(defaults=LoopRates(physics=0.05, render=0.05, ros=0.05), fixed=True)
ALL = {'mujoco': MUJOCO, 'isaac': ISAAC_PHYSX, 'isaac_newton': ISAAC_NEWTON, 'gazebo': GAZEBO, 'dummy': DUMMY, 'flatsim': FLATSIM}


@pytest.mark.parametrize('name', ALL)
def test_nothing_requested_keeps_the_simulator_defaults(name: str) -> None:
    rates, notes = resolve(name, {}, ALL[name])
    assert rates == ALL[name].defaults
    assert notes == []


def test_shared_period_fills_every_loop_an_override_leaves_unset() -> None:
    assert requested(0.02, 0.005, 0.0, 0.0) == {'physics': 0.005, 'render': 0.02, 'ros': 0.02}
    assert requested(0.0, 0.0, 0.0, 0.04) == {'ros': 0.04}
    assert requested(0.0, 0.0, 0.0, 0.0) == {}


def test_negative_period_is_refused() -> None:
    with pytest.raises(ValueError, match=r'sim\.dt\.ros'):
        requested(0.0, 0.0, 0.0, -0.02)


def test_g1_target_runs_exactly_on_mujoco_and_isaac() -> None:
    wanted = requested(0.0, 0.005, 0.0, 0.02)
    for constraints in (MUJOCO, ISAAC_PHYSX):
        rates, notes = resolve('sim', wanted, constraints)
        assert rates == LoopRates(physics=0.005, render=0.02, ros=0.02)
        assert notes == []


def test_unspecified_physics_is_derived_to_fit_a_given_ros() -> None:
    rates, notes = resolve('mujoco', {'ros': 0.015}, MUJOCO)
    assert rates.ros == 0.015
    assert rates.physics == pytest.approx(0.001875)
    assert rates.render == 0.015
    assert any('sim.dt.physics derived as' in note for note in notes)


def test_conflicting_periods_keep_physics_then_render_then_ros() -> None:
    rates, notes = resolve('isaac', {'physics': 0.005, 'render': 0.012, 'ros': 0.03}, ISAAC_PHYSX)
    assert rates.physics == 0.005
    assert rates.render == pytest.approx(0.01)
    assert rates.ros == pytest.approx(0.03)
    assert [note.split()[0] for note in notes] == ['sim.dt.render']


def test_newton_needs_an_odd_number_of_physics_steps_per_frame() -> None:
    rates, notes = resolve('isaac', {'physics': 0.005, 'render': 0.02}, ISAAC_NEWTON)
    assert rates.physics == 0.005
    assert round(rates.render / rates.physics) % 2 == 1
    assert any('odd number of physics steps' in note for note in notes)


def test_one_loop_simulator_runs_every_loop_at_the_first_given_period() -> None:
    rates, notes = resolve('gazebo', {'ros': 0.01}, GAZEBO)
    assert rates == LoopRates(physics=0.01, render=0.01, ros=0.01)
    assert notes == []
    rates, notes = resolve('gazebo', {'physics': 0.001, 'ros': 0.01}, GAZEBO)
    assert rates == LoopRates(physics=0.001, render=0.001, ros=0.001)
    assert notes == ['gazebo runs one loop, sim.dt.ros 0.01 follows sim.dt.physics 0.001']


def test_fixed_simulator_keeps_its_periods_and_names_what_it_ignored() -> None:
    rates, notes = resolve('flatsim', {'physics': 0.01}, FLATSIM)
    assert rates == FLATSIM.defaults
    assert notes == ['flatsim cannot change its loop periods after start, sim.dt.physics 0.01 keeps 0.05']


_PERIODS = (0.001, 0.002, 0.0025, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.033, 0.05)


@pytest.mark.parametrize('name', ['mujoco', 'isaac', 'isaac_newton'])
def test_every_request_resolves_to_rates_the_simulator_can_run(name: str) -> None:
    constraints = ALL[name]
    for physics, render, ros in itertools.product((0.0, *_PERIODS[::2]), (0.0, *_PERIODS[1::3]), (0.0, *_PERIODS[::3])):
        rates, _ = resolve(name, requested(0.0, physics, render, ros), constraints)
        assert satisfies(rates, constraints), (physics, render, ros, rates)
        if physics:
            assert rates.physics == physics
