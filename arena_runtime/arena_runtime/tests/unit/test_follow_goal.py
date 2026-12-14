from __future__ import annotations

import math

import numpy as np
import pytest
from arena_runtime.env.robot_manager.follow_goal import FollowObserver, ObservationNoise, StandoffGoals
from arena_simulation_setup.shared.judge import Sample

DT = 1 / 30
VELOCITY = (1.2 * math.cos(math.radians(37.0)), 1.2 * math.sin(math.radians(37.0)))


def make(noise: float = 0.0, delay: float = 0.0, seed: int = 1) -> FollowObserver:
    return FollowObserver("p", noise, delay, np.random.default_rng(seed))


def at(t: float, position: tuple[float, float] | None) -> Sample:
    peds = {} if position is None else {"p": position}
    return Sample(t=t, robots={"r": (0.0, 0.0, 0.0)}, peds=peds, field=lambda e, f: None, clips={}, walls=None)


def walker(t: float) -> tuple[float, float]:
    return (2.0 + VELOCITY[0] * t, -1.0 + VELOCITY[1] * t)


def test_noise_free_observation_is_the_true_position() -> None:
    observer = make()
    for k in range(100):
        t = k * DT
        assert observer.observe(at(t, walker(t)), True) == walker(t)


def test_delay_returns_the_position_of_the_latest_stamp_at_or_before_the_cutoff() -> None:
    observer = make(delay=0.5)
    stamps = []
    for k in range(200):
        t = k * DT
        stamps.append(t)
        observed = observer.observe(at(t, walker(t)), True)
        eligible = [s for s in stamps if s <= t - 0.5]
        assert observed == (walker(eligible[-1]) if eligible else None)


def test_an_unseen_or_missing_pedestrian_is_not_observed() -> None:
    observer = make()
    for k in range(90):
        t = k * DT
        observed = observer.observe(at(t, None if 60 <= k < 70 else walker(t)), not 30 <= k < 45)
        assert (observed is None) == (30 <= k < 45 or 60 <= k < 70)


def test_a_delayed_observation_goes_unseen_late() -> None:
    observer = make(delay=0.5)
    results = [observer.observe(at(k * DT, walker(k * DT)), k < 60) for k in range(120)]
    assert results[60] is not None
    assert all(observed is None for observed in results[76:])


def test_noise_draws_do_not_depend_on_visibility() -> None:
    a, b = make(noise=0.3, seed=7), make(noise=0.3, seed=7)
    for k in range(300):
        t = k * DT
        a.observe(at(t, walker(t)), True)
        b.observe(at(t, walker(t)), (k // 20) % 2 == 0)
    t = 300 * DT
    assert a.observe(at(t, walker(t)), True) == b.observe(at(t, walker(t)), True)


def test_same_seed_gives_identical_sequences() -> None:
    def run() -> list:
        observer = make(noise=0.3, delay=0.2, seed=11)
        return [observer.observe(at(k * DT, walker(k * DT)), k % 7 != 0) for k in range(300)]

    assert run() == run()


def _noise_series(tau: float, n: int = 20000) -> np.ndarray:
    noise = ObservationNoise(0.3, tau, np.random.default_rng(3))
    return np.array([noise.sample(k * DT) for k in range(n)])


def _lag1(series: np.ndarray) -> float:
    return float(np.mean([np.corrcoef(series[:-1, axis], series[1:, axis])[0, 1] for axis in range(2)]))


def test_noise_is_ar1_with_the_requested_std_and_correlation() -> None:
    series = _noise_series(0.5)
    for axis in range(2):
        assert float(np.std(series[:, axis])) == pytest.approx(0.3, rel=0.1)
    assert abs(_lag1(series) - math.exp(-DT / 0.5)) < 0.03


def test_zero_correlation_time_is_white_noise() -> None:
    assert abs(_lag1(_noise_series(0.0))) < 0.03


def test_standoff_goal_sits_short_of_the_pedestrian_facing_it() -> None:
    goal = StandoffGoals().next((0.0, 0.0), (5.0, 0.0), 1.2)
    assert goal is not None
    x, y, yaw = goal.to_2d()
    assert (x, y) == pytest.approx((3.8, 0.0)) and yaw == pytest.approx(0.0)


def test_goals_wait_for_a_translation_past_the_threshold() -> None:
    goals = StandoffGoals()
    assert goals.next((0.0, 0.0), (5.0, 0.0), 1.2) is not None
    assert goals.next((0.0, 0.0), (5.15, 0.0), 1.2) is None
    assert goals.next((0.0, 0.0), (5.3, 0.0), 1.2) is not None


def test_goals_wait_for_a_rotation_past_the_threshold() -> None:
    goals = StandoffGoals()
    assert goals.next((0.0, 0.0), (1.0, 0.0), 1.2) is not None
    assert goals.next((0.0, 0.0), (math.cos(0.2), math.sin(0.2)), 1.2) is None
    assert goals.next((0.0, 0.0), (math.cos(0.3), math.sin(0.3)), 1.2) is not None


def test_force_emits_the_next_goal_below_the_thresholds() -> None:
    goals = StandoffGoals()
    assert goals.next((0.0, 0.0), (5.0, 0.0), 1.2) is not None
    assert goals.next((0.0, 0.0), (5.0, 0.0), 1.2) is None
    goals.force()
    assert goals.next((0.0, 0.0), (5.0, 0.0), 1.2) is not None
