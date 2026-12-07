"""Target observations and thresholded goals for a FollowPhase."""

from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING

import attrs
import numpy as np
from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

from arena_runtime.env.robot_manager.task_runner import standoff_pose

if TYPE_CHECKING:
    from arena_simulation_setup.shared.judge import Sample, WallGrid
    from numpy.random import Generator

_MEASUREMENT_FLOOR_M = 0.02
_INITIAL_SPEED_STD_MPS = 1.5
_STANDING_FLOOR_MPS = 0.1
FOLLOW_IDLE_RESEND_S = 1.0
_SEEK_PUSH_S = 1.0
_SEEK_PUSH_MAX_M = 2.0
_SEEK_SNAP_M = 1.0
_SEEK_ARRIVAL_M = 0.5
_SPIN_STEP_S = 2.0
_SPIN_STEP_RAD = math.pi / 2
FOLLOW, SEEK, SPIN, HOLD = "FOLLOW", "SEEK", "SPIN", "HOLD"

_MISSING = object()


@attrs.frozen
class FollowObservation:
    t: float
    position: tuple[float, float]
    velocity: tuple[float, float] | None
    heading: float | None


class _Tracker:
    """Constant-velocity Kalman filter over [x, y, vx, vy] with white-noise acceleration."""

    def __init__(self, acceleration: float, measurement_std: float, standing_sigmas: float) -> None:
        self._acceleration = acceleration
        self._standing_sigmas = standing_sigmas
        self._r = measurement_std**2 * np.eye(2)
        self._measurement_std = measurement_std
        self.reset()

    def reset(self) -> None:
        self.x = np.zeros(4)
        self.p = np.eye(4)
        self._stamp: float | None = None

    def update(self, stamp: float, z: tuple[float, float]) -> None:
        if self._stamp is None:
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            self.p = np.diag([self._measurement_std**2, self._measurement_std**2, _INITIAL_SPEED_STD_MPS**2, _INITIAL_SPEED_STD_MPS**2])
            self._stamp = stamp
            return
        dt = stamp - self._stamp
        self._stamp = stamp
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        block = self._acceleration**2 * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
        q = np.zeros((4, 4))
        for position, velocity in ((0, 2), (1, 3)):
            q[np.ix_([position, velocity], [position, velocity])] = block
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + q
        h = np.zeros((2, 4))
        h[0, 0] = h[1, 1] = 1.0
        innovation = np.asarray(z, dtype=float) - h @ self.x
        s = h @ self.p @ h.T + self._r
        gain = self.p @ h.T @ np.linalg.inv(s)
        self.x = self.x + gain @ innovation
        i_kh = np.eye(4) - gain @ h
        self.p = i_kh @ self.p @ i_kh.T + gain @ self._r @ gain.T

    def standing(self) -> bool:
        v = self.x[2:4]
        speed = float(np.hypot(v[0], v[1]))
        if speed == 0.0:
            sigma = math.sqrt(max(float(self.p[2, 2]), 0.0))
        else:
            u = v / speed
            sigma = math.sqrt(max(float(u @ self.p[2:4, 2:4] @ u), 0.0))
        return speed < max(_STANDING_FLOOR_MPS, self._standing_sigmas * sigma)


class FollowGoalStream:
    def __init__(self, *, target: str, rule: str, noise: float, correlation: float, acceleration: float, standing_sigmas: float, delay: float, translation: float, rotation: float, period: float, rng: Generator, recovery: bool = True) -> None:
        self.target = target
        self.rule = rule
        self.noise = noise
        self.correlation = correlation
        self.delay = delay
        self.translation = translation
        self.rotation = rotation
        self.period = period
        self.recovery = recovery
        self.state = FOLLOW
        self.standing = True
        self.last_goal_pose: Pose | None = None
        self._seen_once = False
        self._walls: WallGrid | None = None
        self._last_position: tuple[float, float] | None = None
        self._last_velocity = (0.0, 0.0)
        self._seek: tuple[tuple[float, float], float | None] | None = None
        self._spin_last = -math.inf
        self._rng = rng
        self._tracker = _Tracker(acceleration, max(noise, _MEASUREMENT_FLOOR_M), standing_sigmas)
        self._noise_state: np.ndarray | None = None
        self._noise_stamp = 0.0
        self._pending: deque[tuple[float, object]] = deque()
        self._stamp = -math.inf
        self._output: FollowObservation | None = None
        self._heading: float | None = None
        self._last_goal: Pose | None = None
        self._last_emit = -math.inf
        self._forced = False
        self._last_idle_force = -math.inf
        self._last_measurement: tuple[float, float] | None = None

    def observe(self, sample: Sample, seen: bool) -> FollowObservation | None:
        """Track the target on measurements at or before the requested sim-time delay, None while there is nothing to act on."""
        now = sample.t
        self._walls = sample.walls
        if now > self._stamp:
            self._stamp = now
            self._pending.append((now, self._measure(sample, now, seen)))

        cutoff = now - self.delay
        while self._pending and self._pending[0][0] <= cutoff:
            stamp, measurement = self._pending.popleft()
            self._output = self._feed(stamp, measurement)
        return self._output

    def _measure(self, sample: Sample, now: float, seen: bool) -> object:
        position = sample.peds.get(self.target)
        if position is None:
            self._last_measurement = None
            return _MISSING
        x, y = position
        if self.noise:
            self._advance_noise(now)
            assert self._noise_state is not None
            x, y = x + float(self._noise_state[0]), y + float(self._noise_state[1])
        self._last_measurement = (x, y) if seen else None
        return self._last_measurement

    def _advance_noise(self, now: float) -> None:
        if self._noise_state is None:
            self._noise_state = self._rng.normal(0.0, self.noise, size=2)
        else:
            rho = math.exp(-(now - self._noise_stamp) / self.correlation) if self.correlation > 0.0 else 0.0
            self._noise_state = rho * self._noise_state + math.sqrt(1.0 - rho * rho) * self.noise * self._rng.normal(0.0, 1.0, size=2)
        self._noise_stamp = now

    def _feed(self, stamp: float, measurement: object) -> FollowObservation | None:
        if measurement is _MISSING:
            self._tracker.reset()
            return None
        if measurement is None:
            if self._seen_once and self.state == FOLLOW:
                self.state = SEEK if self.recovery else HOLD
                self._seek = None
            return None
        assert isinstance(measurement, tuple)
        self._seen_once = True
        if self.state != FOLLOW:
            self.state = FOLLOW
            self.force_next()
        self._tracker.update(stamp, measurement)
        x, y, vx, vy = (float(value) for value in self._tracker.x)
        self.standing = self._tracker.standing()
        self._last_position = (x, y)
        self._last_velocity = (0.0, 0.0) if self.standing else (vx, vy)
        if self.standing:
            velocity = (0.0, 0.0)
        else:
            velocity = (vx, vy)
            self._heading = math.atan2(vy, vx)
        return FollowObservation(stamp, (x, y), velocity, self._heading)

    def _free_near(self, point: tuple[float, float]) -> tuple[float, float] | None:
        """`point` itself when it is no wall cell (or the walls are unknown), else the nearest free cell centre within `_SEEK_SNAP_M`, None when there is none."""
        walls = self._walls
        if walls is None or not walls.cells[walls.cell(*point)]:
            return point
        rows, cols = walls.cells.shape
        row0, col0 = walls.cell(*point)
        reach = int(_SEEK_SNAP_M / walls.resolution) + 1
        best = None
        for row in range(max(row0 - reach, 0), min(row0 + reach + 1, rows)):
            for col in range(max(col0 - reach, 0), min(col0 + reach + 1, cols)):
                if walls.cells[row, col]:
                    continue
                x = walls.origin[0] + (col + 0.5) * walls.resolution
                y = walls.origin[1] + (rows - row - 0.5) * walls.resolution
                d = math.hypot(x - point[0], y - point[1])
                if d <= _SEEK_SNAP_M and (best is None or d < best[0]):
                    best = (d, x, y)
        return None if best is None else (best[1], best[2])

    def _seek_target(self) -> tuple[tuple[float, float], float | None]:
        assert self._last_position is not None
        x, y = self._last_position
        px, py = self._last_velocity[0] * _SEEK_PUSH_S, self._last_velocity[1] * _SEEK_PUSH_S
        norm = math.hypot(px, py)
        if norm > _SEEK_PUSH_MAX_M:
            px, py = px * _SEEK_PUSH_MAX_M / norm, py * _SEEK_PUSH_MAX_M / norm
        yaw = math.atan2(py, px) if norm > 1e-6 else None
        return self._free_near((x + px, y + py)) or (x, y), yaw

    @property
    def seek_point(self) -> tuple[float, float] | None:
        return None if self._seek is None else self._seek[0]

    def recovery_goal(self, robot: tuple[float, float, float], now: float) -> Pose | None:
        """The goal of the current recovery state, None when nothing is to be sent this tick."""
        if self.state == SEEK:
            if self._seek is None:
                self._seek = self._seek_target()
                (x, y), yaw = self._seek
                goal = Pose(Position(x, y), Orientation.from_yaw(math.atan2(y - robot[1], x - robot[0]) if yaw is None else yaw))
                self.last_goal_pose = goal
                return goal
            if math.hypot(self._seek[0][0] - robot[0], self._seek[0][1] - robot[1]) <= _SEEK_ARRIVAL_M:
                self.state = SPIN
        if self.state == SPIN and now - self._spin_last >= _SPIN_STEP_S:
            self._spin_last = now
            goal = Pose(Position(robot[0], robot[1]), Orientation.from_yaw(robot[2] + _SPIN_STEP_RAD))
            self.last_goal_pose = goal
            return goal
        return None

    def force_next(self) -> None:
        """Make the next candidate emit whatever the thresholds and the minimum period say."""
        self._last_goal = None
        self._forced = True

    def force_idle(self, now: float) -> None:
        """`force_next` for a planner without a goal, at most once per `FOLLOW_IDLE_RESEND_S` sim seconds."""
        if now - self._last_idle_force >= FOLLOW_IDLE_RESEND_S:
            self._last_idle_force = now
            self.force_next()

    def update(self, robot: tuple[float, float], observation: FollowObservation, distance: float, now: float) -> Pose | None:
        """Return the first candidate and later candidates that cross either update threshold, at most once per `period` sim seconds unless forced."""
        heading = observation.heading
        x, y = observation.position
        if self.rule == "behind" and heading is not None:
            goal = Pose(Position(x - distance * math.cos(heading), y - distance * math.sin(heading)), Orientation.from_yaw(heading))
        else:
            goal = standoff_pose(robot, observation.position, distance)
        if self._last_goal is not None:
            x, y, yaw = goal.to_2d()
            last_x, last_y, last_yaw = self._last_goal.to_2d()
            turn = abs(math.remainder(yaw - last_yaw, math.tau))
            if math.hypot(x - last_x, y - last_y) <= self.translation and turn <= self.rotation:
                return None
            if now - self._last_emit < self.period and not self._forced:
                return None
        self._last_goal = goal
        self.last_goal_pose = goal
        self._last_emit = now
        self._forced = False
        return goal
