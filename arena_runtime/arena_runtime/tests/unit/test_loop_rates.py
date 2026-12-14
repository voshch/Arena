"""Best-effort resolution of the sim.dt loop periods against each simulator's constraints."""

from __future__ import annotations

import dataclasses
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
FLATSIM = LoopConstraints(defaults=LoopRates(physics=0.05, render=0.05, ros=0.02), fixed=True)
ALL = {'mujoco': MUJOCO, 'isaac': ISAAC_PHYSX, 'isaac_newton': ISAAC_NEWTON, 'gazebo': GAZEBO, 'dummy': DUMMY, 'flatsim': FLATSIM}


@pytest.mark.parametrize('name', ALL)
def test_nothing_requested_keeps_the_simulator_defaults(name: str) -> None:
    rates, notes = resolve(name, {}, ALL[name])
    defaults = ALL[name].defaults
    assert rates == LoopRates(physics=defaults.physics, render=defaults.render, ros=max(defaults.ros, defaults.physics))
    assert satisfies(rates, ALL[name])
    assert notes == []


def test_shared_period_fills_every_loop_an_override_leaves_unset() -> None:
    assert requested(0.02, 0.005, None, None) == {'physics': 0.005, 'render': 0.02, 'ros': 0.02}
    assert requested(0.02, None, None, 0.0) == {'physics': 0.02, 'render': 0.02, 'ros': 0.0}
    assert requested(None, None, None, 0.04) == {'ros': 0.04}
    assert requested(None, None, None, None) == {}


@pytest.mark.parametrize('value', [-0.02, float('nan'), float('inf')])
def test_period_that_is_no_number_of_seconds_is_refused(value: float) -> None:
    with pytest.raises(ValueError, match=r'sim\.dt\.ros:='):
        requested(None, None, None, value)


@pytest.mark.parametrize('value', [1e-12, 1e-320])
def test_period_below_a_microsecond_is_refused(value: float) -> None:
    with pytest.raises(ValueError, match=r'sim\.dt\.physics:=.* is below the shortest period'):
        requested(None, value, None, None)


def test_tiny_physics_step_resolves_without_enumerating_every_step() -> None:
    rates, _ = resolve('mujoco', {'physics': 1e-12}, MUJOCO)
    assert rates.physics == 1e-12
    assert satisfies(rates, MUJOCO)


@pytest.mark.parametrize(('given', 'name'), [((0.0, None, None, None), r'sim\.dt:=0'), ((None, 0.0, None, None), r'sim\.dt\.physics:=0')])
def test_zero_is_no_shared_or_physics_period(given: tuple[float | None, float | None, float | None, float | None], name: str) -> None:
    with pytest.raises(ValueError, match=name):
        requested(*given)


@pytest.mark.parametrize('name', ['mujoco', 'gazebo', 'dummy', 'flatsim'])
def test_zero_ros_runs_every_physics_step(name: str) -> None:
    rates, notes = resolve(name, requested(None, None, None, 0.0), ALL[name])
    assert rates == LoopRates(physics=ALL[name].defaults.physics, render=ALL[name].defaults.render, ros=ALL[name].defaults.physics)
    assert notes == []


@pytest.mark.parametrize('name', ['isaac', 'isaac_newton'])
def test_zero_ros_stops_at_the_render_frame_of_isaac(name: str) -> None:
    rates, notes = resolve('isaac', requested(None, 0.002, 0.022, 0.0), ALL[name])
    assert rates == LoopRates(physics=0.002, render=0.022, ros=0.022)
    assert len(notes) == 1
    assert notes[0].startswith('sim.dt.ros 0.0 adjusted to 0.022: ')


def test_zero_render_takes_every_physics_step_where_the_chain_allows() -> None:
    assert resolve('isaac', requested(None, None, 0.0, None), ISAAC_PHYSX)[0].render == ISAAC_PHYSX.defaults.physics
    assert resolve('mujoco', requested(None, None, 0.0, None), MUJOCO)[0].render == MUJOCO.defaults.ros
    assert resolve('gazebo', requested(None, 0.002, 0.0, None), GAZEBO)[0] == LoopRates(physics=0.002, render=0.002, ros=0.02)


def test_g1_target_runs_exactly_on_mujoco_and_isaac() -> None:
    wanted = requested(None, 0.005, None, 0.02)
    for constraints in (MUJOCO, ISAAC_PHYSX):
        rates, notes = resolve('sim', wanted, constraints)
        assert rates == LoopRates(physics=0.005, render=0.02, ros=0.02)
        assert notes == []


@pytest.mark.parametrize(
    ('name', 'ros', 'expected'),
    [
        ('mujoco', 0.005, LoopRates(physics=0.002, render=0.018, ros=0.006)),
        ('mujoco', 0.015, LoopRates(physics=0.002, render=0.016, ros=0.016)),
        ('mujoco', 1e-9, LoopRates(physics=0.002, render=0.02, ros=0.002)),
        ('isaac', 0.03, LoopRates(physics=0.004, render=0.016, ros=0.032)),
    ],
)
def test_lone_ros_is_rounded_to_whole_default_physics_steps(name: str, ros: float, expected: LoopRates) -> None:
    rates, notes = resolve(name, {'ros': ros}, ALL[name])
    assert rates.physics == ALL[name].defaults.physics
    assert dataclasses.astuple(rates) == pytest.approx(dataclasses.astuple(expected))
    assert satisfies(rates, ALL[name])
    assert notes[0].startswith(f'sim.dt.ros {ros!r} adjusted to ')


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


def test_one_loop_simulator_renders_at_its_physics_step() -> None:
    rates, notes = resolve('gazebo', {'render': 0.01}, GAZEBO)
    assert rates == LoopRates(physics=0.01, render=0.01, ros=0.02)
    assert notes == []
    rates, notes = resolve('gazebo', {'physics': 0.001, 'render': 0.01}, GAZEBO)
    assert rates == LoopRates(physics=0.001, render=0.001, ros=0.02)
    assert notes == ['gazebo runs one loop, sim.dt.render 0.01 follows sim.dt.physics 0.001']


def test_one_loop_simulator_exchanges_at_any_period_from_its_physics_step_up() -> None:
    rates, notes = resolve('gazebo', {'physics': 0.003, 'ros': 0.01}, GAZEBO)
    assert rates == LoopRates(physics=0.003, render=0.003, ros=0.01)
    assert notes == []
    rates, notes = resolve('gazebo', {'ros': 0.01}, GAZEBO)
    assert rates == LoopRates(physics=0.0333, render=0.0333, ros=0.0333)
    assert notes == ['sim.dt.ros 0.01 adjusted to 0.0333: gazebo exchanges with ROS at most once per physics step']


def test_fixed_simulator_keeps_its_periods_and_names_what_it_ignored() -> None:
    rates, notes = resolve('flatsim', {'physics': 0.01}, FLATSIM)
    assert rates == LoopRates(physics=0.05, render=0.05, ros=0.05)
    assert notes == ['flatsim cannot change its loop periods after start, sim.dt.physics 0.01 keeps 0.05']


_PERIODS = (0.001, 0.002, 0.0025, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.033, 0.05)


@pytest.mark.parametrize('name', ['mujoco', 'isaac', 'isaac_newton'])
def test_every_request_resolves_to_rates_the_simulator_can_run(name: str) -> None:
    constraints = ALL[name]
    for physics, render, ros in itertools.product((None, *_PERIODS[::2]), (None, 0.0, *_PERIODS[1::3]), (None, 0.0, *_PERIODS[::3])):
        rates, _ = resolve(name, requested(None, physics, render, ros), constraints)
        assert satisfies(rates, constraints), (physics, render, ros, rates)
        if physics:
            assert rates.physics == physics
