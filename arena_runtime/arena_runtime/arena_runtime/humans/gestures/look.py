"""``look``: closed-form head aim (yaw, pitch) at a ped-local target."""

from __future__ import annotations

import functools
import math

import attrs
import numpy as np
from arena_simulation_setup.shared.body import head_rotations, rotation_vectors

from arena_assets.utils.geom import axis_rotation
from arena_runtime.humans.pointing import skeleton as S
from arena_runtime.humans.pointing.contract import LIMITS, ROS_JOINT_ORDER

from . import BODY_HEIGHT, GestureClip

FPS = 20.0
EASE_IN_S = 0.25
EASE_OUT_S = 0.3
HOLD_FRAMES = 20
HEAD = ("r_head", "y_head", "p_head")
FOLLOW_OMEGA_RAD_S = 7.0
PEAK_RAD_S = math.radians(200.0)
GAIT_HEAD_MAX_RAD = 0.3
LEVEL_STEP_RAD = 0.05
LEVEL_ITERATIONS = 8
LEVEL_PROBE_RAD = 1e-6
LEVEL_MIN_WEIGHT = 1e-3


@attrs.frozen
class LookHold:
    yaw: float
    pitch: float


def _ease(n: int) -> list[float]:
    return [0.5 - 0.5 * math.cos(math.pi * (i + 1) / n) for i in range(n)]


@functools.cache
def _level_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Yaw grid, pitch grid and the head DOFs (yaw, pitch, 3) that turn the head by that yaw, then that pitch, eyes level."""
    yaws = np.arange(LIMITS["y_head"][0], LIMITS["y_head"][1] + LEVEL_STEP_RAD, LEVEL_STEP_RAD)
    pitches = np.arange(LIMITS["p_head"][0], LIMITS["p_head"][1] + LEVEL_STEP_RAD, LEVEL_STEP_RAD)
    yaw, pitch = np.meshgrid(yaws, pitches, indexing="ij")
    target = axis_rotation((0.0, 0.0, 1.0), yaw) @ axis_rotation((0.0, -1.0, 0.0), pitch)
    x = np.stack([np.zeros_like(yaw), yaw, pitch], axis=-1)
    for _ in range(LEVEL_ITERATIONS):
        now = np.swapaxes(head_rotations(x[..., 0], x[..., 1], x[..., 2]), -1, -2)
        probes = [x + LEVEL_PROBE_RAD * np.eye(3)[i] for i in range(3)]
        jac = np.stack([rotation_vectors(now @ head_rotations(p[..., 0], p[..., 1], p[..., 2])) / LEVEL_PROBE_RAD for p in probes], axis=-1)
        x = x + np.linalg.solve(jac, rotation_vectors(now @ target)[..., None])[..., 0]
    return yaws, pitches, x


def level_head(yaw: float, pitch: float) -> tuple[float, float, float]:
    """r_head, y_head and p_head turning the head by `yaw`, then `pitch`, with the eyes level."""
    yaws, pitches, table = _level_table()
    fy = min(max((yaw - yaws[0]) / LEVEL_STEP_RAD, 0.0), len(yaws) - 1.000001)
    fp = min(max((pitch - pitches[0]) / LEVEL_STEP_RAD, 0.0), len(pitches) - 1.000001)
    i, j = int(fy), int(fp)
    a, b = fy - i, fp - j
    v = (1 - a) * (1 - b) * table[i, j] + a * (1 - b) * table[i + 1, j] + (1 - a) * b * table[i, j + 1] + a * b * table[i + 1, j + 1]
    return float(v[0]), float(v[1]), float(v[2])


def _critical(x: float, v: float, target: float, dt: float) -> tuple[float, float]:
    """Exact ``dt`` step of a critically damped follower toward a target held over the step."""
    e = x - target
    c = v + FOLLOW_OMEGA_RAD_S * e
    k = math.exp(-FOLLOW_OMEGA_RAD_S * dt)
    return target + (e + c * dt) * k, (v - FOLLOW_OMEGA_RAD_S * c * dt) * k


class LookGesture:
    """Head triple only. The aim anchor is the rest-pose eye point (torso assumed upright, spine pose ignored)."""

    def __init__(self, height: float = BODY_HEIGHT) -> None:
        pos, _ = S.fk(dict.fromkeys(ROS_JOINT_ORDER, 0.0), S.Body(height))
        self.anchor = np.asarray(pos["eye"], dtype=float)
        _level_table()

    def joints(self, side: str, moving: bool) -> set[str]:
        return set(HEAD)

    def bind(self, slot: str, local: np.ndarray, opts: dict) -> dict:
        return dict(opts)

    def breathing(self, side: str) -> dict[str, float]:
        return {}

    def aim(self, local: np.ndarray) -> LookHold:
        d = np.asarray(local, dtype=float) - self.anchor
        yaw = math.atan2(d[1], d[0])
        pitch = math.atan2(d[2], math.hypot(d[0], d[1]))
        return LookHold(yaw=self._clamp("y_head", yaw), pitch=self._clamp("p_head", pitch))

    @staticmethod
    def _clamp(name: str, value: float) -> float:
        lo, hi = LIMITS[name]
        return min(hi, max(lo, value))

    @staticmethod
    def _frame(yaw: float, pitch: float, weight: float = 1.0) -> dict:
        """The frame whose `weight` share turns the head by that share of the yaw and pitch with the eyes level."""
        w = max(weight, LEVEL_MIN_WEIGHT)
        return {"angles": {dof: LookGesture._clamp(dof, value / w) for dof, value in zip(HEAD, level_head(w * yaw, w * pitch), strict=True)}}

    def _clip(self, start: LookHold, end: LookHold) -> GestureClip:
        n_in = max(1, int(round(EASE_IN_S * FPS)))
        frames = [self._frame(start.yaw + w * (end.yaw - start.yaw), start.pitch + w * (end.pitch - start.pitch)) for w in _ease(n_in)]
        frames += [self._frame(end.yaw, end.pitch) for _ in range(HOLD_FRAMES)]
        n_out = max(1, int(round(EASE_OUT_S * FPS)))
        release = [self._frame(end.yaw * (1.0 - w), end.pitch * (1.0 - w)) for w in _ease(n_out)]
        return GestureClip(frames=frames, fps=FPS, hold_start=n_in, hold_end=len(frames) - 1, side="", hold=end, report={"ok": True}, release=release)

    def start(self, local: np.ndarray, opts: dict) -> GestureClip:
        return self._clip(LookHold(0.0, 0.0), self.aim(local))

    def retarget(self, hold: object, local: np.ndarray, opts: dict) -> GestureClip:
        assert isinstance(hold, LookHold)
        return self._clip(hold, self.aim(local))

    def follower(self, local: np.ndarray) -> HeadFollower:
        aim = self.aim(local)
        return HeadFollower(yaw=aim.yaw, pitch=aim.pitch, aim=aim)


@attrs.define
class HeadFollower:
    """Critically damped head aim and overlay weight of a live look."""

    yaw: float
    pitch: float
    aim: LookHold
    engaged: float = 0.0
    weight: float = 0.0
    yaw_rate: float = 0.0
    pitch_rate: float = 0.0
    weight_rate: float = 0.0

    def step(self, dt: float) -> None:
        if dt <= 0.0:
            return
        yaw, yaw_rate = _critical(self.yaw, self.yaw_rate, self.aim.yaw, dt)
        pitch, pitch_rate = _critical(self.pitch, self.pitch_rate, self.aim.pitch, dt)
        swept = math.hypot(yaw - self.yaw, pitch - self.pitch)
        if swept > PEAK_RAD_S * dt:
            s = PEAK_RAD_S * dt / swept
            yaw, pitch, swept = self.yaw + (yaw - self.yaw) * s, self.pitch + (pitch - self.pitch) * s, PEAK_RAD_S * dt
        speed = math.hypot(yaw_rate, pitch_rate)
        if speed > PEAK_RAD_S:
            yaw_rate, pitch_rate = yaw_rate * PEAK_RAD_S / speed, pitch_rate * PEAK_RAD_S / speed
        w, w_rate = _critical(self.weight, self.weight_rate, self.engaged, dt)
        span = max(math.hypot(self.yaw, self.pitch), math.hypot(yaw, pitch)) + GAIT_HEAD_MAX_RAD
        budget = max(0.0, PEAK_RAD_S * dt - max(self.weight, w) * swept) / span
        if abs(w - self.weight) > budget:
            w = self.weight + math.copysign(budget, w - self.weight)
        w_rate = max(-budget / dt, min(budget / dt, w_rate))
        self.yaw, self.pitch, self.yaw_rate, self.pitch_rate = yaw, pitch, yaw_rate, pitch_rate
        self.weight, self.weight_rate = min(1.0, max(0.0, w)), w_rate

    def frame(self) -> dict:
        return LookGesture._frame(LookGesture._clamp("y_head", self.yaw), LookGesture._clamp("p_head", self.pitch), self.weight)
