"""Observed pedestrian positions and thresholded standoff goals for a FollowPhase."""

from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from arena_runtime.env.robot_manager.task_runner import standoff_pose

if TYPE_CHECKING:
    from arena_simulation_setup.shared.judge import Sample
    from arena_simulation_setup.utils.geometry import Pose
    from numpy.random import Generator

NOISE_CORRELATION_S = 0.5
GOAL_TRANSLATION_M = 0.2
GOAL_ROTATION_RAD = math.radians(15.0)


class ObservationNoise:
    """AR(1) Gaussian position noise per axis with standard deviation `std` and correlation time `correlation`."""

    def __init__(self, std: float, correlation: float, rng: Generator) -> None:
        self.std = std
        self.correlation = correlation
        self._rng = rng
        self._state: np.ndarray | None = None
        self._stamp = 0.0

    def sample(self, now: float) -> tuple[float, float]:
        if self._state is None:
            self._state = self._rng.normal(0.0, self.std, size=2)
        else:
            rho = math.exp(-(now - self._stamp) / self.correlation) if self.correlation > 0.0 else 0.0
            self._state = rho * self._state + math.sqrt(1.0 - rho * rho) * self.std * self._rng.normal(0.0, 1.0, size=2)
        self._stamp = now
        return float(self._state[0]), float(self._state[1])


class FollowObserver:
    """Position of the followed pedestrian as the robot observes it, noisy and `delay` sim seconds old, None while unseen."""

    def __init__(self, target: str, noise: float, delay: float, rng: Generator) -> None:
        self.target = target
        self.delay = delay
        self._noise = ObservationNoise(noise, NOISE_CORRELATION_S, rng) if noise > 0.0 else None
        self._pending: deque[tuple[float, tuple[float, float] | None]] = deque()
        self._stamp = -math.inf
        self._output: tuple[float, float] | None = None
        self.goal: Pose | None = None

    def observe(self, sample: Sample, seen: bool) -> tuple[float, float] | None:
        now = sample.t
        if now > self._stamp:
            self._stamp = now
            position = sample.peds.get(self.target)
            if position is not None and self._noise is not None:
                dx, dy = self._noise.sample(now)
                position = (position[0] + dx, position[1] + dy)
            self._pending.append((now, position if seen else None))
        while self._pending and self._pending[0][0] <= now - self.delay:
            self._output = self._pending.popleft()[1]
        return self._output


class StandoffGoals:
    """Standoff goals toward an observed pedestrian, emitted once the goal moves past the update thresholds."""

    def __init__(self) -> None:
        self._last: Pose | None = None

    def force(self) -> None:
        """Emit the next goal whatever the thresholds say."""
        self._last = None

    def next(self, robot: tuple[float, float], target: tuple[float, float], distance: float) -> Pose | None:
        goal = standoff_pose(robot, target, distance)
        if self._last is not None:
            x, y, yaw = goal.to_2d()
            last_x, last_y, last_yaw = self._last.to_2d()
            if math.hypot(x - last_x, y - last_y) <= GOAL_TRANSLATION_M and abs(math.remainder(yaw - last_yaw, math.tau)) <= GOAL_ROTATION_RAD:
                return None
        self._last = goal
        return goal
