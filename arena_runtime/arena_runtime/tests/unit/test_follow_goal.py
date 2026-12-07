from __future__ import annotations

import math

import numpy as np
import pytest
from arena_runtime.env.robot_manager.follow_goal import FollowGoalStream, ObservationNoise
from arena_simulation_setup.shared.judge import Sample

DT = 1 / 30
SPEED = 1.2
DIRECTION = math.radians(37.0)
VELOCITY = (SPEED * math.cos(DIRECTION), SPEED * math.sin(DIRECTION))


def make(noise: float = 0.0, tau: float = 0.5, delay: float = 0.0, seed: int = 1) -> FollowGoalStream:
    return FollowGoalStream(target="p", rule="behind", noise=noise, correlation=tau, acceleration=0.5, standing_sigmas=2.0, delay=delay, translation=0.2, rotation=math.radians(15.0), period=0.0, rng=np.random.default_rng(seed))


def at(t: float, position: tuple[float, float] | None) -> Sample:
    peds = {} if position is None else {"p": position}
    return Sample(t=t, robots={"r": (0.0, 0.0, 0.0)}, peds=peds, field=lambda e, f: None, clips={}, walls=None)


def walker(t: float) -> tuple[float, float]:
    return (2.0 + VELOCITY[0] * t, -1.0 + VELOCITY[1] * t)


def test_noise_free_walker_velocity_and_heading_converge() -> None:
    stream = make()
    for k in range(600):
        t = k * DT
        obs = stream.observe(at(t, walker(t)), True)
        if t >= 3.0:
            assert obs is not None and obs.velocity is not None and obs.heading is not None
            assert math.hypot(obs.velocity[0] - VELOCITY[0], obs.velocity[1] - VELOCITY[1]) < 0.05
            assert abs(math.degrees(math.remainder(obs.heading - DIRECTION, math.tau))) < 2.0


def test_standing_person_never_reports_walking() -> None:
    stream = make()
    for k in range(600):
        obs = stream.observe(at(k * DT, (4.0, 5.0)), True)
        assert obs is not None and obs.velocity == (0.0, 0.0) and obs.heading is None


def test_delay_returns_the_latest_stamp_at_or_before_the_cutoff() -> None:
    stream = make(delay=0.5)
    stamps = []
    for k in range(200):
        t = k * DT
        stamps.append(t)
        obs = stream.observe(at(t, walker(t)), True)
        eligible = [s for s in stamps if s <= t - 0.5]
        if not eligible:
            assert obs is None
        else:
            assert obs is not None and obs.t == eligible[-1]


def test_gating_drops_observations_and_the_tracker_continues() -> None:
    stream = make()
    results = []
    for k in range(300):
        t = k * DT
        seen = not 150 <= k < 180
        results.append((k, stream.observe(at(t, walker(t)), seen)))
    assert all(obs is None for k, obs in results if 150 <= k < 180)
    first = next(obs for k, obs in results if k == 180)
    assert first is not None and first.velocity is not None
    assert math.hypot(first.velocity[0] - VELOCITY[0], first.velocity[1] - VELOCITY[1]) < 0.2


def test_noise_draws_do_not_depend_on_visibility() -> None:
    a, b = make(noise=0.3, seed=7), make(noise=0.3, seed=7)
    for k in range(300):
        t = k * DT
        a.observe(at(t, walker(t)), True)
        b.observe(at(t, walker(t)), (k // 20) % 2 == 0)
    t = 300 * DT
    for stream in (a, b):
        assert stream.observe(at(t, None), True) is None
    t += DT
    first_a, first_b = a.observe(at(t, walker(t)), True), b.observe(at(t, walker(t)), True)
    assert first_a is not None and first_b is not None
    assert first_a.position == first_b.position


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


def test_target_reappearing_reinitialises_the_tracker() -> None:
    stream = make()
    for k in range(120):
        t = k * DT
        stream.observe(at(t, walker(t)), True)
    for k in range(120, 150):
        assert stream.observe(at(k * DT, None), True) is None
    obs = stream.observe(at(150 * DT, walker(150 * DT)), True)
    assert obs is not None and obs.velocity == (0.0, 0.0)


def test_same_seed_gives_identical_sequences() -> None:
    def run() -> list:
        stream = make(noise=0.3, delay=0.2, seed=11)
        return [stream.observe(at(k * DT, walker(k * DT)), k % 7 != 0) for k in range(300)]

    assert run() == run()


def test_behind_uses_the_standoff_pose_until_a_heading_is_known():
    stream = make()
    stream.rule = "behind"
    obs = stream.observe(at(0.0, (5.0, 0.0)), True)
    goal = stream.update((0.0, 0.0), obs, 1.2, 0.0)
    x, y, yaw = goal.to_2d()
    assert (x, y) == pytest.approx((3.8, 0.0)) and yaw == pytest.approx(0.0)


def test_a_standing_pedestrian_keeps_the_last_walking_heading():
    stream = make()
    last = None
    for k in range(150):
        t = k * DT
        pos = walker(t) if k < 90 else walker(90 * DT)
        obs = stream.observe(at(t, pos), True)
        if k == 85:
            last = obs.heading
    assert obs.velocity == (0.0, 0.0)
    assert obs.heading == pytest.approx(last, abs=0.05)
