"""Resolved gaits hold the head's roll and yaw over the pelvis while the trunk sways, the nod kept."""

from __future__ import annotations

import math

import numpy as np
import pytest
from arena_simulation_setup.shared.body import quat_to_matrix, semantic_to_body

from arena_runtime.humans.gait import GaitGenerator
from arena_runtime.humans.profile import PoseProfile, load_library, resolve_pose_profile
from arena_runtime.humans.steady import steady_head

_WALKING = 1
_RUNNING = 2
WALKS = sorted(name for name in load_library() if name.startswith("walk_"))


def _head_angles(profile: PoseProfile, state: int) -> np.ndarray:
    """Roll, yaw and pitch (deg) of the head over the pelvis at 64 phases of a full-speed cycle."""
    gait = profile.run if state == _RUNNING else profile.walk
    speed = gait.gain.per_speed * gait.gain.hi
    gen = GaitGenerator()
    out = []
    for k in range(64):
        rotations = semantic_to_body(gen.compute(0, state, speed, 0.0, phase=2.0 * math.pi * k / 64, profile=profile))
        m = np.eye(3)
        for joint in ("spine1", "spine2", "spine3", "neck", "head"):
            m = m @ quat_to_matrix(rotations[joint])
        out.append((math.asin(m[2, 1]), math.atan2(-m[0, 1], m[1, 1]), math.atan2(-m[2, 0], m[2, 2])))
    return np.degrees(np.array(out))


@pytest.mark.parametrize("name", WALKS)
def test_shipped_walks_hold_the_head_roll_and_yaw_and_keep_the_nod(name: str) -> None:
    raw = load_library()[name]
    shaking = _head_angles(PoseProfile(walk=raw, run=raw), _WALKING)
    steady = _head_angles(resolve_pose_profile({"walk": {"base": name}}), _WALKING)
    assert max(shaking[:, 0].std(), shaking[:, 1].std()) > 1.0
    assert steady[:, 0].std() < 0.1 and steady[:, 1].std() < 0.1
    assert np.abs(steady[:, 2] - shaking[:, 2]).max() < 0.2


@pytest.mark.parametrize("name", WALKS)
def test_a_run_made_from_a_walk_holds_the_head_at_the_run_gain(name: str) -> None:
    profile = resolve_pose_profile({"walk": {"base": name}, "run": {"same_as": "walk"}})
    angles = _head_angles(profile, _RUNNING)
    assert angles[:, 0].std() < 1.0 and angles[:, 1].std() < 1.0


@pytest.mark.parametrize("name", ["seated", "seated_wheelchair", "seated_wheelchair_electric", "stand_rollator", "stand_ivpole"])
def test_gaits_without_roll_or_yaw_motion_resolve_unchanged(name: str) -> None:
    profile = load_library()[name]
    assert steady_head(profile) is profile
