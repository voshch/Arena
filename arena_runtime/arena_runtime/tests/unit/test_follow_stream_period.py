from __future__ import annotations

import math

import numpy as np
from arena_runtime.env.robot_manager.follow_goal import FollowGoalStream, FollowObservation
from arena_simulation_setup.shared.judge import Sample

DT = 1 / 30


def make(period: float = 0.0, sigmas: float = 2.0, rule: str = "standoff") -> FollowGoalStream:
    return FollowGoalStream(target="p", rule=rule, noise=0.0, correlation=0.5, acceleration=0.5, standing_sigmas=sigmas, delay=0.0, translation=0.2, rotation=math.radians(15.0), period=period, rng=np.random.default_rng(1))


def observation(x: float) -> FollowObservation:
    return FollowObservation(0.0, (x, 0.0), (0.0, 0.0), None)


def test_period_suppresses_an_over_threshold_candidate_inside_the_period() -> None:
    stream = make(period=1.0)
    assert stream.update((0.0, 0.0), observation(5.0), 1.2, 0.0) is not None
    assert stream.update((0.0, 0.0), observation(6.0), 1.2, 0.5) is None
    assert stream.update((0.0, 0.0), observation(6.0), 1.2, 1.0) is not None


def test_force_next_bypasses_thresholds_and_period() -> None:
    stream = make(period=10.0)
    assert stream.update((0.0, 0.0), observation(5.0), 1.2, 0.0) is not None
    assert stream.update((0.0, 0.0), observation(5.0), 1.2, 0.1) is None
    stream.force_next()
    assert stream.update((0.0, 0.0), observation(5.0), 1.2, 0.2) is not None
    assert stream.update((0.0, 0.0), observation(7.0), 1.2, 0.3) is None


def _walk(sigmas: float) -> bool:
    stream = make(sigmas=sigmas)
    obs = None
    for k in range(60):
        t = k * DT
        obs = stream.observe(Sample(t=t, robots={}, peds={"p": (0.6 * t, 0.0)}, field=lambda e, f: None, clips={}, walls=None), True)
    assert obs is not None
    return obs.velocity != (0.0, 0.0)


def test_standing_sigmas_changes_the_standing_decision() -> None:
    assert _walk(2.0)
    assert not _walk(50.0)


def _idle_sends(stream: FollowGoalStream, seconds: float, force_at: dict[int, bool] | None = None) -> list[float]:
    sends = []
    for k in range(int(seconds / DT)):
        t = k * DT
        if force_at and force_at.get(k):
            stream.force_next()
        else:
            stream.force_idle(t)
        if stream.update((0.0, 0.0), observation(5.0), 1.2, t) is not None:
            sends.append(t)
    return sends


def test_an_idle_planner_gets_a_goal_at_once_then_at_most_once_per_second() -> None:
    sends = _idle_sends(make(), 3.0)
    assert sends[0] == 0.0
    assert len(sends) <= 4
    assert all(b - a >= 1.0 - 1e-9 for a, b in zip(sends, sends[1:], strict=False))


def test_a_teleport_force_bypasses_the_idle_limit() -> None:
    sends = _idle_sends(make(), 3.0, force_at={10: True})
    assert any(abs(t - 10 * DT) < 1e-9 for t in sends)
    assert sends[1] < 1.0
