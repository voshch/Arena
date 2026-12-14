"""Head steadying of gait profiles: the head triple re-fit so the head holds its roll and yaw over the pelvis while the trunk moves."""

from __future__ import annotations

import functools
import math

import attrs
import numpy as np
from arena_simulation_setup.shared.body import DEFAULT_COMPILED_STANCE, POSED_JOINTS, SEMANTIC_DOFS, head_rotations, rotation_vectors, semantic_to_bodies

from .gait import LIMITS
from .profile import JOINT_NAMES, GaitProfile, JointSignal, Signal

TRUNK_JOINTS = ("r_waist", "y_waist", "waist", "r_spine", "y_spine", "spine", "r_chest", "y_chest", "chest")
HEAD_JOINTS = ("r_head", "y_head", "p_head")
SAMPLES = 64
ITERATIONS = 6
STEP_RAD = 1e-5

_CHAIN = tuple(POSED_JOINTS.index(joint) for joint in ("spine1", "spine2", "spine3", "neck", "head"))
_HEAD_DOFS = [SEMANTIC_DOFS.index(joint) for joint in HEAD_JOINTS]
_PHI = np.arange(SAMPLES) * (2.0 * math.pi / SAMPLES)


def _matrices(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (q[..., k] for k in range(4))
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )


def _about(axis: int, angle: np.ndarray) -> np.ndarray:
    i, j = (axis + 1) % 3, (axis + 2) % 3
    m = np.zeros((*angle.shape, 3, 3))
    m[..., axis, axis] = 1.0
    m[..., i, i] = m[..., j, j] = np.cos(angle)
    m[..., j, i] = np.sin(angle)
    m[..., i, j] = -np.sin(angle)
    return m


def _chain(angles: np.ndarray, joints: tuple[int, ...]) -> list[np.ndarray]:
    """Per joint of `joints`, the rotations of the rows' bodies composed from the first joint up to it."""
    m = _matrices(semantic_to_bodies(angles, [DEFAULT_COMPILED_STANCE] * len(angles))[:, list(joints)])
    out = [m[:, 0]]
    for k in range(1, m.shape[1]):
        out.append(out[-1] @ m[:, k])
    return out


def _fourier(values: np.ndarray, harmonics: int) -> Signal:
    out = []
    for k in range(1, harmonics + 1):
        s = 2.0 * float(np.mean(values * np.sin(k * _PHI)))
        c = 2.0 * float(np.mean(values * np.cos(k * _PHI)))
        out.append((math.hypot(s, c), math.atan2(c, s)))
    return Signal(float(np.mean(values)), tuple(out))


def steady_head(profile: GaitProfile) -> GaitProfile:
    """The gait with r_head, y_head and p_head re-fit so the head's roll and yaw over the pelvis hold their cycle means at the full-speed gain, its pitch kept, unchanged without roll or yaw motion."""
    moving = tuple(joint for joint in (*TRUNK_JOINTS, *HEAD_JOINTS) if joint in profile.joints)
    gain = profile.gain.factor * profile.gain.hi
    if gain <= 0.0 or not any(profile.joints[joint].signal.harmonics for joint in moving if joint[:2] in ("r_", "y_")):
        return profile
    signals = tuple((joint, profile.joints[joint].shift, profile.joints[joint].signal, profile.limits.get(joint, LIMITS[JOINT_NAMES.index(joint)])) for joint in moving)
    joints = dict(profile.joints)
    for joint, signal in zip(HEAD_JOINTS, _steady_signals(signals, gain), strict=True):
        joints[joint] = JointSignal(joint, 0.0, signal)
    return attrs.evolve(profile, joints=joints)


@functools.cache
def _steady_signals(signals: tuple[tuple[str, float, Signal, tuple[float, float]], ...], gain: float) -> tuple[Signal, ...]:
    rows = np.zeros((SAMPLES, len(SEMANTIC_DOFS)))
    for joint, shift, signal, (lo, hi) in signals:
        rows[:, SEMANTIC_DOFS.index(joint)] = np.clip([signal.evaluate(float(p), shift, gain) for p in _PHI], lo, hi)
    chain = _chain(rows, _CHAIN)
    trunk, world = chain[2], chain[-1]
    roll = np.arcsin(np.clip(world[:, 2, 1], -1.0, 1.0))
    yaw = np.arctan2(-world[:, 0, 1], world[:, 1, 1])
    pitch = np.arctan2(-world[:, 2, 0], world[:, 2, 2])
    held = _about(2, np.full(SAMPLES, yaw.mean())) @ _about(0, np.full(SAMPLES, roll.mean())) @ _about(1, pitch)
    target = np.swapaxes(trunk, 1, 2) @ held
    x = rows[:, _HEAD_DOFS].copy()
    for _ in range(ITERATIONS):
        probe = x[None] + STEP_RAD * np.eye(4, 3)[[3, 0, 1, 2], None]
        probes = head_rotations(probe[..., 0], probe[..., 1], probe[..., 2])
        now = np.swapaxes(probes[0], 1, 2)
        jac = np.stack([rotation_vectors(now @ probes[i + 1]) / STEP_RAD for i in range(3)], axis=-1)
        x = x + np.linalg.solve(jac, rotation_vectors(now @ target)[..., None])[..., 0]
    harmonics = max(len(signal.harmonics) for _, _, signal, _ in signals)
    return tuple(_fourier(x[:, i] / gain, harmonics) for i in range(len(HEAD_JOINTS)))
