"""Gait synthesis for pedestrian skeleton animation.

Emits semantic joint angles per the wire contract in JOINTS.md, the shoulder triples
anatomical (sagittal flexion, antiphase baked into the emitted values).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import attrs
import numpy as np

from .profile import JOINT_NAMES, GaitProfile, PoseProfile, default_profile

if TYPE_CHECKING:
    from builtin_interfaces.msg import Time
    from sensor_msgs.msg import JointState
else:
    try:
        from sensor_msgs.msg import JointState
    except ImportError:
        JointState = None  # type: ignore[assignment,misc]

# Animation state constants matching Pedestrian.msg
_IDLE = 0
_WALKING = 1
_RUNNING = 2
# PANIC=3, SURPRISED=4, CURIOUS=5, THREATENING=6 -> treated as idle

# Stride: the swing shrinks with speed below the agent's own walking speed (tracked over STRIDE_REF_TAU_S), so a
# stopping walker's legs come to rest with its body. The shrink is rate-limited so a gait's dips in speed within one
# cycle (a walking frame's lift) do not pulse the swing.
STRIDE_REF_TAU_S = 2.0
STRIDE_FALL_PER_S = 1.0
STRIDE_RISE_PER_S = 4.0

# Advisory generator-side joint limits: (lo, hi) in radians, ordered to match JOINT_NAMES.
LIMITS: tuple[tuple[float, float], ...] = (
    (-0.6, 0.6),  # r_waist
    (-0.8, 0.8),  # y_waist
    (-0.2, 1.0),  # waist
    (-0.3, 0.3),  # r_spine
    (-0.4, 0.4),  # y_spine
    (-0.1, 0.5),  # spine
    (-0.3, 0.3),  # r_chest
    (-0.4, 0.4),  # y_chest
    (-0.1, 0.5),  # chest
    (-1.0, 1.0),  # r_head
    (-1.4, 1.4),  # y_head
    (-1.5, 1.5),  # p_head
    (-0.5, 0.5),  # l_y_collar
    (-0.2, 0.6),  # l_p_collar
    (-3.1, 3.1),  # l_y_shoulder
    (-1.0, 3.3),  # l_p_shoulder
    (-1.6, 1.6),  # l_r_shoulder
    (0.0, 2.5),  # l_elbow
    (-0.5, 0.5),  # r_y_collar
    (-0.2, 0.6),  # r_p_collar
    (-3.1, 3.1),  # r_y_shoulder
    (-1.0, 3.3),  # r_p_shoulder
    (-1.6, 1.6),  # r_r_shoulder
    (0.0, 2.5),  # r_elbow
    (-0.1, 0.6),  # l_y_hip
    (-0.4, 3.3),  # l_p_hip
    (-0.4, 0.7),  # l_r_hip
    (-2.5, 0.0),  # l_knee
    (-0.1, 0.6),  # r_y_hip
    (-0.4, 3.3),  # r_p_hip
    (-0.4, 0.7),  # r_r_hip
    (-2.5, 0.0),  # r_knee
    (-0.6, 0.6),  # l_y_ankle
    (-0.9, 0.6),  # l_ankle
    (-0.6, 0.6),  # r_y_ankle
    (-0.9, 0.6),  # r_ankle
    (-1.4, 1.4),  # l_r_wrist
    (-1.4, 1.2),  # l_wrist
    (-1.4, 1.4),  # r_r_wrist
    (-1.4, 1.2),  # r_wrist
    (-0.6, 0.35),  # l_d_wrist
    (-0.6, 0.35),  # r_d_wrist
)


_LIMITS_LO = np.array([lo for lo, _ in LIMITS])
_LIMITS_HI = np.array([hi for _, hi in LIMITS])
_JOINT_INDEX = {name: i for i, name in enumerate(JOINT_NAMES)}
_WAIST, _Y_HEAD, _P_HEAD = (_JOINT_INDEX[name] for name in ("waist", "y_head", "p_head"))


def _grown(array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """The array in the low corner of a larger one of zeros."""
    out = np.zeros(shape)
    out[tuple(slice(size) for size in array.shape)] = array
    return out


class _GaitStack:
    """The signals and limits of several gaits as arrays (gaits, joints) over JOINT_NAMES, harmonics (gaits, K, joints), with room to grow."""

    def __init__(self) -> None:
        self.index: dict[int, int] = {}  # row by id of the gait, which `_gaits` keeps alive
        self._gaits: list[GaitProfile] = []
        n = len(JOINT_NAMES)
        self.mean, self.shift, self.lo, self.hi = (np.zeros((0, n)) for _ in range(4))
        self.amp, self.phase = np.zeros((0, 1, n)), np.zeros((0, 1, n))
        self._allocate(16, 1)

    def _allocate(self, rows: int, orders: int) -> None:
        n = len(JOINT_NAMES)
        self.mean, self.shift = _grown(self.mean, (rows, n)), _grown(self.shift, (rows, n))
        self.amp, self.phase = _grown(self.amp, (rows, orders, n)), _grown(self.phase, (rows, orders, n))
        lo, hi = np.tile(_LIMITS_LO, (rows, 1)), np.tile(_LIMITS_HI, (rows, 1))
        lo[: len(self.lo)], hi[: len(self.hi)] = self.lo, self.hi
        self.lo, self.hi = lo, hi

    def add(self, gait: GaitProfile) -> None:
        """Take the gait in, nothing for one it has."""
        if id(gait) in self.index:
            return
        g = len(self._gaits)
        orders = max((len(js.signal.harmonics) for js in gait.joints.values()), default=0)
        if g == len(self.mean) or orders > self.amp.shape[1]:
            self._allocate(2 * g if g == len(self.mean) else len(self.mean), max(orders, self.amp.shape[1]))
        for joint, js in gait.joints.items():
            i = _JOINT_INDEX[joint]
            self.mean[g, i], self.shift[g, i] = js.signal.mean, js.shift
            for k, (amp, phase) in enumerate(js.signal.harmonics):
                self.amp[g, k, i], self.phase[g, k, i] = amp, phase
        for joint, (low, high) in gait.limits.items():
            self.lo[g, _JOINT_INDEX[joint]], self.hi[g, _JOINT_INDEX[joint]] = low, high
        self._gaits.append(gait)
        self.index[id(gait)] = g

    def __len__(self) -> int:
        return len(self._gaits)

    def evaluate(self, gaits: np.ndarray, phi: np.ndarray, gain: np.ndarray, stride: np.ndarray) -> np.ndarray:
        """Clamped angles (N, joints) of N gait rows at their warped phases."""
        at = phi[:, None] + self.shift[gaits]
        value = self.mean[gaits]
        for k in range(self.amp.shape[1]):
            value += stride[:, None] * self.amp[gaits, k] * np.sin((k + 1) * at + self.phase[gaits, k])
        return np.clip(gain[:, None] * value, self.lo[gaits], self.hi[gaits])


@attrs.frozen
class GaitStep:
    """One agent's input to `GaitGenerator.compute`."""

    agent_id: int
    animation_state: int
    speed: float
    dt: float
    phase: float | None = None
    profile: PoseProfile | None = None


class GaitGenerator:
    """Deterministic per-agent gait synthesis emitting semantic joint angles per the JOINTS.md wire contract."""

    JOINT_NAMES: tuple[str, ...] = JOINT_NAMES

    def __init__(self) -> None:
        self._phase: dict[int, float] = {}
        self._stride: dict[int, tuple[float, float]] = {}  # agent -> (walking speed, stride share)
        self._stack = _GaitStack()

    def _get_phase(self, agent_id: int) -> float:
        if agent_id not in self._phase:
            self._phase[agent_id] = (agent_id % 360) * math.pi / 180.0
        return self._phase[agent_id]

    def _set_phase(self, agent_id: int, phi: float) -> None:
        self._phase[agent_id] = phi

    def forget(self, agent_id: int) -> None:
        """Drop accumulated phase and stride state for a despawned agent."""
        self._phase.pop(agent_id, None)
        self._stride.pop(agent_id, None)

    def phase(self, agent_id: int) -> float:
        """Return the current walk-cycle phase in radians for an agent, initializing it if unseen."""
        return self._get_phase(agent_id)

    def compute(
        self,
        agent_id: int,
        animation_state: int,
        speed: float,
        dt: float,
        *,
        phase: float | None = None,
        profile: PoseProfile | None = None,
    ) -> dict[str, float]:
        """Return base-joint-name -> angle for all 42 joints, clamped to limits.

        Phase advances by dt each call and is keyed per agent_id, unless `phase` supplies it.
        animation_state: int matching Pedestrian.msg constants (IDLE=0, WALKING=1, RUNNING=2).
        """
        if profile is None:
            profile = default_profile()
        angles: dict[str, float] = {name: 0.0 for name in self.JOINT_NAMES}

        if animation_state == _WALKING:
            gait: GaitProfile | None = profile.walk
            angles = self._gait_cycle(agent_id, speed, dt, profile.walk, phase)
        elif animation_state == _RUNNING:
            gait = profile.run
            angles = self._gait_cycle(agent_id, speed, dt, profile.run, phase)
        elif profile.idle is not None:
            gait = profile.idle
            angles = self._gait_idle_profile(agent_id, dt, profile.idle, phase)
        else:
            gait = None
            angles = self._gait_idle(agent_id, dt, phase)

        limits = gait.limits if gait is not None else {}
        return {name: _clamp(angles.get(name, 0.0), *limits.get(name, LIMITS[i])) for i, name in enumerate(self.JOINT_NAMES)}

    def compute_many(self, steps: Sequence[GaitStep]) -> np.ndarray:
        """`compute` of every step as one (N, JOINT_NAMES) array."""
        out = np.empty((len(steps), len(self.JOINT_NAMES)))
        cycles: list[tuple[int, GaitProfile, float, float, float]] = []
        swaying: list[tuple[int, float]] = []
        for row, step in enumerate(steps):
            profile = default_profile() if step.profile is None else step.profile
            if step.animation_state in (_WALKING, _RUNNING):
                gait = profile.walk if step.animation_state == _WALKING else profile.run
                speed = abs(step.speed)
                phi = self._advance(step.agent_id, math.copysign(2.0 * math.pi * gait.cadence(speed) * step.dt, step.speed), step.phase)
                gain, stride = gait.gain(speed), self._advance_stride(step.agent_id, speed, step.dt)
            else:
                phi = self._advance(step.agent_id, 2.0 * math.pi * 0.25 * step.dt, step.phase)
                if profile.idle is None:
                    swaying.append((row, phi))
                    continue
                gait, gain, stride = profile.idle, 1.0, 1.0
            cycles.append((row, gait, gait.phase_warp(phi), gain, stride))
        if cycles:
            rows, gaits, phi, gain, stride = zip(*cycles, strict=True)
            out[list(rows)] = self._stacked(gaits).evaluate(np.array([self._stack.index[id(gait)] for gait in gaits]), np.array(phi), np.array(gain), np.array(stride))
        if swaying:
            rows, phases = [row for row, _ in swaying], np.array([phi for _, phi in swaying])
            sway = np.zeros((len(rows), len(self.JOINT_NAMES)))
            sway[:, _WAIST] = 0.03 * np.sin(phases)
            sway[:, _Y_HEAD] = 0.06 * np.sin(0.3 * phases)
            sway[:, _P_HEAD] = 0.02 * np.sin(0.5 * phases + 1.0)
            out[rows] = np.clip(sway, _LIMITS_LO, _LIMITS_HI)
        return out

    def _stacked(self, gaits: Sequence[GaitProfile]) -> _GaitStack:
        """The stack with all of these gaits, started over once most of what it holds went unused."""
        if len(self._stack) > 256 + 8 * len(gaits):
            self._stack = _GaitStack()
        for gait in gaits:
            self._stack.add(gait)
        return self._stack

    def _advance(self, agent_id: int, step: float, phase: float | None) -> float:
        if phase is None:
            phi = self._get_phase(agent_id) + step
        else:
            phi = phase
        self._set_phase(agent_id, phi)
        return phi

    def _gait_cycle(self, agent_id: int, speed: float, dt: float, gait: GaitProfile, phase: float | None) -> dict[str, float]:
        speed_abs = abs(speed)
        cadence = gait.cadence(speed_abs)
        phi = self._advance(agent_id, math.copysign(2.0 * math.pi * cadence * dt, speed), phase)

        angles = {name: 0.0 for name in self.JOINT_NAMES}
        angles.update(gait.evaluate(phi, gait.gain(speed_abs), self._advance_stride(agent_id, speed_abs, dt)))
        return angles

    def _advance_stride(self, agent_id: int, speed_abs: float, dt: float) -> float:
        walking, stride = self._stride.get(agent_id, (speed_abs, 1.0))
        if dt > 0.0:
            walking += (speed_abs - walking) * (1.0 - math.exp(-dt / STRIDE_REF_TAU_S))
            target = min(speed_abs / walking, 1.0) if speed_abs > 1e-3 else 0.0
            stride += min(max(target - stride, -STRIDE_FALL_PER_S * dt), STRIDE_RISE_PER_S * dt)
            self._stride[agent_id] = (walking, stride)
        return stride

    def _gait_idle_profile(self, agent_id: int, dt: float, gait: GaitProfile, phase: float | None) -> dict[str, float]:
        phi = self._advance(agent_id, 2.0 * math.pi * 0.25 * dt, phase)
        angles = {name: 0.0 for name in self.JOINT_NAMES}
        angles.update(gait.evaluate(phi, 1.0))
        return angles

    def _gait_idle(self, agent_id: int, dt: float, phase: float | None) -> dict[str, float]:
        phi = self._advance(agent_id, 2.0 * math.pi * 0.25 * dt, phase)

        # breathing sway plus a slow incommensurate gaze wander
        waist = 0.03 * math.sin(phi)
        y_head = 0.06 * math.sin(0.3 * phi)
        p_head = 0.02 * math.sin(0.5 * phi + 1.0)

        return {
            "r_waist": 0.0,
            "y_waist": 0.0,
            "waist": waist,
            "r_spine": 0.0,
            "y_spine": 0.0,
            "spine": 0.0,
            "r_chest": 0.0,
            "y_chest": 0.0,
            "chest": 0.0,
            "r_head": 0.0,
            "y_head": y_head,
            "p_head": p_head,
            "l_y_collar": 0.0,
            "l_p_collar": 0.0,
            "l_y_shoulder": 0.0,
            "l_p_shoulder": 0.0,
            "l_r_shoulder": 0.0,
            "l_elbow": 0.0,
            "r_y_collar": 0.0,
            "r_p_collar": 0.0,
            "r_y_shoulder": 0.0,
            "r_p_shoulder": 0.0,
            "r_r_shoulder": 0.0,
            "r_elbow": 0.0,
            "l_y_hip": 0.0,
            "l_p_hip": 0.0,
            "l_r_hip": 0.0,
            "l_knee": 0.0,
            "r_y_hip": 0.0,
            "r_p_hip": 0.0,
            "r_r_hip": 0.0,
            "r_knee": 0.0,
            "l_y_ankle": 0.0,
            "l_ankle": 0.0,
            "r_y_ankle": 0.0,
            "r_ankle": 0.0,
        }

    def joint_state(
        self,
        angles: dict[str, float],
        stamp: Time | None = None,
    ) -> JointState:
        """Build a sensor_msgs/JointState from a compute() result with bare semantic names."""
        msg = JointState()
        if stamp is not None:
            msg.header.stamp = stamp
        msg.name = list(self.JOINT_NAMES)
        msg.position = [angles[name] for name in self.JOINT_NAMES]
        return msg


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))
