from __future__ import annotations

import math

import numpy as np
import pytest

from arena_runtime.humans.gait import GaitGenerator, GaitStep
from arena_runtime.humans.profile import PoseProfile, default_profile, resolve_pose_profile

# Animation state constants matching Pedestrian.msg
_IDLE = 0
_WALKING = 1
_RUNNING = 2
_PANIC = 3
_SURPRISED = 4
_CURIOUS = 5
_THREATENING = 6

_JOINT_COUNT = 42


@pytest.fixture()
def gen() -> GaitGenerator:
    return GaitGenerator()


def test_joint_names_count() -> None:
    assert len(GaitGenerator.JOINT_NAMES) == _JOINT_COUNT


def test_joint_names_unique() -> None:
    assert len(set(GaitGenerator.JOINT_NAMES)) == _JOINT_COUNT


def test_all_joints_present_walking(gen: GaitGenerator) -> None:
    result = gen.compute(agent_id=1, animation_state=_WALKING, speed=1.0, dt=0.05)
    assert set(result.keys()) == set(GaitGenerator.JOINT_NAMES)


def test_all_joints_present_idle(gen: GaitGenerator) -> None:
    result = gen.compute(agent_id=1, animation_state=_IDLE, speed=0.0, dt=0.05)
    assert set(result.keys()) == set(GaitGenerator.JOINT_NAMES)


def test_all_joints_present_running(gen: GaitGenerator) -> None:
    result = gen.compute(agent_id=1, animation_state=_RUNNING, speed=3.0, dt=0.05)
    assert set(result.keys()) == set(GaitGenerator.JOINT_NAMES)


@pytest.mark.parametrize("state", [_IDLE, _WALKING, _RUNNING, _PANIC, _SURPRISED, _CURIOUS, _THREATENING])
def test_all_values_finite(gen: GaitGenerator, state: int) -> None:
    result = gen.compute(agent_id=2, animation_state=state, speed=1.0, dt=0.05)
    for name, val in result.items():
        assert math.isfinite(val), f"{name} is not finite: {val}"


_LIMITS: tuple[tuple[float, float], ...] = (
    (-0.6, 0.6),
    (-0.8, 0.8),
    (-0.2, 1.0),
    (-0.3, 0.3),
    (-0.4, 0.4),
    (-0.1, 0.5),
    (-0.3, 0.3),
    (-0.4, 0.4),
    (-0.1, 0.5),
    (-1.0, 1.0),
    (-1.4, 1.4),
    (-1.5, 1.5),
    (-0.5, 0.5),
    (-0.2, 0.6),
    (-3.1, 3.1),
    (-1.0, 3.3),
    (-1.6, 1.6),
    (0.0, 2.5),
    (-0.5, 0.5),
    (-0.2, 0.6),
    (-3.1, 3.1),
    (-1.0, 3.3),
    (-1.6, 1.6),
    (0.0, 2.5),
    (-0.1, 0.6),
    (-0.4, 3.3),
    (-0.4, 0.7),
    (-2.5, 0.0),
    (-0.1, 0.6),
    (-0.4, 3.3),
    (-0.4, 0.7),
    (-2.5, 0.0),
    (-0.6, 0.6),
    (-0.9, 0.6),
    (-0.6, 0.6),
    (-0.9, 0.6),
    (-1.4, 1.4),
    (-1.4, 1.2),
    (-1.4, 1.4),
    (-1.4, 1.2),
    (-0.6, 0.35),
    (-0.6, 0.35),
)


@pytest.mark.parametrize("state", [_IDLE, _WALKING, _RUNNING])
def test_values_within_limits(gen: GaitGenerator, state: int) -> None:
    result = gen.compute(agent_id=3, animation_state=state, speed=1.5, dt=0.05)
    for i, name in enumerate(GaitGenerator.JOINT_NAMES):
        lo, hi = _LIMITS[i]
        val = result[name]
        assert lo <= val <= hi, f"{name}={val} outside [{lo}, {hi}]"


def test_phase_monotonic_across_calls(gen: GaitGenerator) -> None:
    """A gait-driving joint should vary across successive WALKING calls."""
    values: list[float] = []
    for _ in range(30):
        result = gen.compute(agent_id=10, animation_state=_WALKING, speed=1.2, dt=0.05)
        values.append(result["l_r_hip"])
    # With 30 steps at cadence ~1.06 Hz and dt=0.05, phase advances ~1.6 rad total.
    # The driven joint cannot be constant for that arc.
    assert max(values) - min(values) > 0.01, "l_r_hip did not change over 30 steps"


def test_phase_completes_cycle(gen: GaitGenerator) -> None:
    """After a full gait cycle the hip joint should return near its start value."""
    g = GaitGenerator()
    cadence = 0.4 + 0.55 * 1.2  # ~1.06 Hz
    period = 1.0 / cadence
    steps = 200
    dt = period / steps
    first = g.compute(agent_id=5, animation_state=_WALKING, speed=1.2, dt=0.0)["l_r_hip"]
    for _ in range(steps):
        last = g.compute(agent_id=5, animation_state=_WALKING, speed=1.2, dt=dt)["l_r_hip"]
    assert math.isclose(first, last, abs_tol=0.05), f"cycle not closed: {first} vs {last}"


def test_different_agents_not_in_lockstep() -> None:
    """Two agents with different ids must start at different phases."""
    g = GaitGenerator()
    r1 = g.compute(agent_id=1, animation_state=_WALKING, speed=1.2, dt=0.0)
    r2 = g.compute(agent_id=37, animation_state=_WALKING, speed=1.2, dt=0.0)
    assert r1["l_r_hip"] != r2["l_r_hip"], "agents 1 and 37 are in lockstep at t=0"


def test_idle_limb_joints_near_zero(gen: GaitGenerator) -> None:
    result = gen.compute(agent_id=1, animation_state=_IDLE, speed=0.0, dt=0.0)
    limb_joints = [
        "l_r_hip",
        "r_r_hip",
        "l_knee",
        "r_knee",
        "l_p_shoulder",
        "r_p_shoulder",
        "l_elbow",
        "r_elbow",
    ]
    for name in limb_joints:
        assert abs(result[name]) < 1e-9, f"idle {name}={result[name]} not near zero"


def test_forget_resets_phase(gen: GaitGenerator) -> None:
    gen.compute(agent_id=99, animation_state=_WALKING, speed=1.0, dt=0.1)
    gen.forget(99)
    # After forget, next call re-seeds from id, giving the same value as a fresh generator.
    fresh = GaitGenerator()
    r_fresh = fresh.compute(agent_id=99, animation_state=_WALKING, speed=1.0, dt=0.0)
    r_reset = gen.compute(agent_id=99, animation_state=_WALKING, speed=1.0, dt=0.0)
    assert math.isclose(r_fresh["l_r_hip"], r_reset["l_r_hip"], abs_tol=1e-12)


def test_behavior_states_treated_as_idle(gen: GaitGenerator) -> None:
    """PANIC/SURPRISED/CURIOUS/THREATENING should produce idle-like limb angles."""
    for state in (_PANIC, _SURPRISED, _CURIOUS, _THREATENING):
        result = gen.compute(agent_id=1, animation_state=state, speed=0.0, dt=0.0)
        assert abs(result["l_r_hip"]) < 1e-9, f"state {state}: l_r_hip not idle"
        assert abs(result["r_r_hip"]) < 1e-9, f"state {state}: r_r_hip not idle"


def test_limb_pairs_exact_antiphase() -> None:
    """L/R limb joints share one profile half a cycle apart (JOINTS.md antiphase).
    Ids 0 and 180 seed phases exactly pi apart, so left at one equals right at the
    other. A plain sign-mirror does not hold because the baked profiles have
    nonzero means (hips average forward-flexed)."""
    g = GaitGenerator()
    r0 = g.compute(agent_id=0, animation_state=_WALKING, speed=1.0, dt=0.0)
    r180 = g.compute(agent_id=180, animation_state=_WALKING, speed=1.0, dt=0.0)
    for left, right in (("l_r_hip", "r_r_hip"), ("l_knee", "r_knee"), ("l_p_shoulder", "r_p_shoulder"), ("l_elbow", "r_elbow")):
        assert math.isclose(r0[left], r180[right], abs_tol=1e-9), f"{left} vs {right} not antiphase"
    assert abs(r0["l_p_shoulder"]) > 1e-6, "l_p_shoulder should be clearly nonzero"
    assert abs(r0["l_r_hip"] - r0["r_r_hip"]) > 1e-6, "hips should differ within one agent"


def test_explicit_phase_matches_the_driven_integrator() -> None:
    driven = GaitGenerator()
    for _ in range(25):
        expected = driven.compute(agent_id=4, animation_state=_WALKING, speed=1.3, dt=0.05)
    phi = driven.phase(4)
    external = GaitGenerator()
    external.compute(agent_id=4, animation_state=_WALKING, speed=0.2, dt=1.0)
    assert external.compute(agent_id=4, animation_state=_WALKING, speed=1.3, dt=0.05, phase=phi) == expected
    assert external.phase(4) == phi


@pytest.mark.parametrize("state", [_IDLE, _WALKING, _RUNNING])
def test_explicit_phase_does_not_advance_the_integrator(gen: GaitGenerator, state: int) -> None:
    first = gen.compute(agent_id=6, animation_state=state, speed=1.0, dt=0.1, phase=2.0)
    second = gen.compute(agent_id=6, animation_state=state, speed=1.0, dt=0.1, phase=2.0)
    assert first == second
    assert gen.phase(6) == 2.0
    gen.compute(agent_id=6, animation_state=state, speed=1.0, dt=0.1)
    assert gen.phase(6) > 2.0


def test_animation_manager_hands_phase_and_profile_to_the_gait() -> None:
    from pathlib import Path

    from arena_runtime.humans.animation_manager import AnimationManager
    from arena_runtime.humans.clips import NoClips
    from arena_runtime.humans.profile import resolve_pose_profile

    class _Logger:
        def info(self, msg: str) -> None:
            pass

        def warning(self, msg: str) -> None:
            pass

    mgr = AnimationManager(logger=_Logger(), fps=20.0, clips=NoClips())
    profile = resolve_pose_profile({"walk": {"joints": {"knee": {"scale": 0.5}}}})
    expected = GaitGenerator().compute(11, _WALKING, 1.0, 0.05, phase=1.25, profile=profile)
    assert mgr.compute(11, _WALKING, 1.0, 0.05, phase=1.25, profile=profile) == expected
    assert mgr.phase(11) == 1.25


def _swing_share(gen: GaitGenerator, agent: int, speed: float, profile: PoseProfile | None = None) -> float:
    """The share of its full swing the walker carries 0.1 s on at this speed, read off its pose against a fresh walker's."""
    walk = (profile or default_profile()).walk
    assert walk is not None
    pose = gen.compute(agent, _WALKING, speed, 0.1, phase=1.0, profile=profile)
    full = GaitGenerator().compute(agent, _WALKING, speed, 0.0, phase=1.0, profile=profile)
    held = {joint: walk.gain(speed) * js.signal.mean for joint, js in walk.joints.items()}
    joint = max(held, key=lambda name: abs(full[name] - held[name]))
    return (pose[joint] - held[joint]) / (full[joint] - held[joint])


def test_a_stopping_walker_shrinks_its_stride_but_keeps_its_held_pose() -> None:
    from arena_runtime.humans.profile import resolve_pose_profile

    profile = resolve_pose_profile({"walk": {"base": "walk_rollator"}})
    gen = GaitGenerator()
    for _ in range(40):
        full = _swing_share(gen, 1, 0.6, profile)
    assert full == pytest.approx(1.0)
    shares = [_swing_share(gen, 1, v, profile) for v in (0.45, 0.3, 0.15, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
    assert shares == sorted(shares, reverse=True) and shares[-1] == pytest.approx(0.0, abs=1e-9)
    still = gen.compute(1, _WALKING, 0.0, 0.0, profile=profile)
    mean = {joint: profile.walk.gain(0.0) * js.signal.mean for joint, js in profile.walk.joints.items()}
    assert {joint: still[joint] for joint in mean} == pytest.approx(mean), "no swing left: the held pose (hands on the grips)"


def test_a_short_dip_in_speed_does_not_pulse_the_stride() -> None:
    gen = GaitGenerator()
    for _ in range(40):
        gen.compute(1, _WALKING, 0.2, 0.1)
    assert _swing_share(gen, 1, 0.0) >= 0.9 - 1e-9


def test_a_walker_held_at_standstill_stays_at_rest() -> None:
    gen = GaitGenerator()
    for _ in range(40):
        gen.compute(1, _WALKING, 1.0, 0.1)
    shares = [_swing_share(gen, 1, 0.0) for _ in range(300)]
    assert max(shares[20:]) == pytest.approx(0.0, abs=1e-9)


def test_a_batch_steps_every_agent_as_it_would_alone() -> None:
    profiles = [None, default_profile(), resolve_pose_profile({"walk": {"base": "walk_pushwheelchair"}}), *(resolve_pose_profile({"walk": {"cadence": {"base": 0.3 + 0.01 * i}, "joints": {"knee": {"scale": 0.8 + 0.01 * i}}}}) for i in range(40))]
    alone, batch = GaitGenerator(), GaitGenerator()
    for tick in range(30):
        steps = [GaitStep(i, (i + tick // 10) % 3, 0.2 * (i % 9) - 0.3, 0.05, None if i % 4 else 0.3 * tick, profiles[(i + 2 * tick) % len(profiles)]) for i in range(24)]
        expected = [list(alone.compute(s.agent_id, s.animation_state, s.speed, s.dt, phase=s.phase, profile=s.profile).values()) for s in steps]
        assert batch.compute_many(steps) == pytest.approx(np.array(expected), abs=1e-12)
    assert [batch.phase(i) for i in range(24)] == [alone.phase(i) for i in range(24)]
