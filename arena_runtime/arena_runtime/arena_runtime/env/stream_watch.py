"""Detection of a robot cut off from its env: streams gone silent and commands without motion, ROS-independent."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import attrs

if TYPE_CHECKING:
    from collections.abc import Callable

    from arena_rclpy_mixins.Time import TimeNode

ENV_FAULT = "env fault"
WALL_FLOOR = 5.0
PLAN_TOLERANCE = 1.0
PLAN_STALE = 3.0
MIN_COMMANDED_SPEED = 0.1
_COMMAND_HOLD = 0.5
_MOVED_M = 0.05
_MOVED_RAD = 0.1


class EnvFault(RuntimeError):
    """A fault of the env itself, its message led by `ENV_FAULT`."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"{ENV_FAULT}: {reason}")


@attrs.frozen
class Now:
    """One instant in sim and wall seconds."""

    sim: float
    wall: float

    @classmethod
    def of(cls, node: TimeNode) -> Now:
        return cls(node.sim_time.to_seconds(), time.monotonic())


@attrs.define
class Silence:
    """How long nothing was heard, over a limit only once the sim limit and `WALL_FLOOR` have both passed."""

    _since: Now | None = attrs.field(default=None, init=False)

    def heard(self, now: Now) -> None:
        self._since = now

    def over(self, now: Now, limit: float) -> bool:
        if self._since is None:
            self._since = now
        return now.sim - self._since.sim > limit and now.wall - self._since.wall > WALL_FLOOR


@attrs.define
class PoseWatch:
    """Silent while the stamp of the robot's pose stands still."""

    _silence: Silence = attrs.field(factory=Silence, init=False)
    _stamp: int | None = attrs.field(default=None, init=False)

    def restart(self, now: Now) -> None:
        self._silence.heard(now)

    def fault(self, stamp: int | None, now: Now, limit: float) -> str | None:
        if stamp is not None and stamp != self._stamp:
            self._stamp = stamp
            self._silence.heard(now)
        return f"its pose has not updated for {limit:.0f} sim s" if self._silence.over(now, limit) else None


@attrs.define
class PlanWatch:
    """Silent while no global plan ends at the current goal and no request for one is answered, after the first answer only with `replans`. The last plan heard before a goal is aimed at counts for it."""

    replans: bool = attrs.field(default=True, kw_only=True)
    _silence: Silence = attrs.field(factory=Silence, init=False)
    _goal: tuple[float, float] | None = attrs.field(default=None, init=False)
    _goal_since: float = attrs.field(default=0.0, init=False)
    _answered: bool = attrs.field(default=False, init=False)
    _last: float = attrs.field(default=0.0, init=False)
    _age_at_goal: float = attrs.field(default=0.0, init=False)
    _elsewhere: tuple[float, float] | None = attrs.field(default=None, init=False)
    _heard: tuple[float, float] | None = attrs.field(default=None, init=False)

    def restart(self, now: Now) -> None:
        self._goal = None
        self._heard = None
        self._age_at_goal = 0.0
        self._silence.heard(now)

    def aim(self, goal: tuple[float, float] | None, now: Now) -> None:
        """Expect plans to `goal`, starting over when it changes."""
        if goal == self._goal:
            return
        if goal is None:
            self._age_at_goal = now.sim - self._last
        self._goal = goal
        self._goal_since = self._last = now.sim
        self._answered = False
        self._elsewhere = None
        self._silence.heard(now)
        if goal is not None and self._heard is not None and math.dist(self._heard, goal) <= PLAN_TOLERANCE:
            self.refused(now)
        self._heard = None

    def plan(self, end: tuple[float, float], now: Now) -> None:
        self._heard = end
        if self._goal is None:
            return
        if math.dist(end, self._goal) > PLAN_TOLERANCE:
            self._elsewhere = end
            return
        self._elsewhere = None
        self.refused(now)

    def refused(self, now: Now) -> None:
        """Take an answer that carries no plan, such as no path to the goal."""
        self._answered = True
        self._last = now.sim
        self._silence.heard(now)

    def arrived(self) -> None:
        """Count the goal as answered, a robot that stands at it needs no plan."""
        self._answered = True

    def stale(self, now: Now, limit: float) -> float | None:
        """Sim seconds a replanning robot had been without an answer, now or when it was done with its goal, None up to `limit`."""
        age = self._age_at_goal if self._goal is None else now.sim - self._last
        return age if self.replans and age > limit else None

    def fault(self, now: Now, limit: float, *, ended: bool = False) -> str | None:
        """Why the plan counts as silent, for an ended episode also when its goal was never answered."""
        if self._goal is None:
            return None
        unanswered = ended and not self._answered and now.sim - self._goal_since > limit
        silent = self._silence.over(now, limit) and (self.replans or not self._answered)
        if not unanswered and not silent:
            return None
        if self._elsewhere is not None:
            return f"its global plan still ends at ({self._elsewhere[0]:.2f}, {self._elsewhere[1]:.2f}), not at its goal ({self._goal[0]:.2f}, {self._goal[1]:.2f})"
        return f"no global plan to its goal for {limit:.0f} sim s"


@attrs.define
class DriveWatch:
    """Commanded translation since the robot last moved, its body frame standing still meanwhile."""

    _silence: Silence = attrs.field(factory=Silence, init=False)
    _anchor: tuple[float, float, float] | None = attrs.field(default=None, init=False)
    _since: float = attrs.field(default=0.0, init=False)
    _net: tuple[float, float] = attrs.field(default=(0.0, 0.0), init=False)
    _command: tuple[float, float] = attrs.field(default=(0.0, 0.0), init=False)
    _command_at: float = attrs.field(default=0.0, init=False)

    def restart(self, now: Now) -> None:
        self._silence.heard(now)
        self._anchor = None
        self._since = now.sim
        self._net = (0.0, 0.0)

    def command(self, velocity: tuple[float, float], sim: float) -> None:
        held = min(max(sim - self._command_at, 0.0), _COMMAND_HOLD)
        self._net = (self._net[0] + self._command[0] * held, self._net[1] + self._command[1] * held)
        self._command, self._command_at = velocity, sim

    def fault(self, pose: tuple[float, float, float], now: Now, limit: float, *, blocked: Callable[[], bool]) -> str | None:
        """Why the robot counts as deaf to its commands, never while `blocked()`, which is asked only while the robot stands."""
        anchor = self._anchor
        if anchor is None or math.dist(pose[:2], anchor[:2]) > _MOVED_M or abs(math.remainder(pose[2] - anchor[2], math.tau)) > _MOVED_RAD or blocked():
            self.restart(now)
            self._anchor = pose
            return None
        if not self._silence.over(now, limit) or math.hypot(*self._net) < MIN_COMMANDED_SPEED * (now.sim - self._since):
            return None
        return f"it has not moved for {limit:.0f} sim s under {math.hypot(*self._net):.1f} m of commands with nothing near it"
