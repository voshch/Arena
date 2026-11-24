from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from pathlib import Path

import attrs
import numpy as np
from arena_simulation_setup.shared.judge import Sample, Zones
from arena_simulation_setup.shared.ref import Action, ArmPose, ArmRef, Speed

from arena_script.events import EventRunner, Fired

TIME_COLUMN = "t"
DEFAULT_JOINT_SPEED = 0.5
DEFAULT_MIN_DURATION_S = 1.0


@attrs.frozen
class ArmDefault:
    """Arm reference of a phase without an arm block, a named pose or a gesture by name."""

    named: str | None = None
    gesture: str | None = None

    def __attrs_post_init__(self) -> None:
        if (self.named is None) == (self.gesture is None):
            raise ValueError("an arm default takes exactly one of named and gesture")


def default_arm_ref(
    spec: ArmDefault,
    chain: Sequence[str],
    named_poses: Mapping[str, Mapping[str, float]],
    joints: Mapping[str, float],
    keyframes: Sequence[tuple[str, float]] = (),
) -> ArmRef:
    """Pose waypoints of a default, the first one lasting at least the time to travel there from `joints` at 0.5 rad/s."""

    def auto(pose: str) -> float:
        target = named_poses[pose]
        distance = max((abs(float(value) - joints[joint]) for joint, value in target.items() if joint in chain), default=0.0)
        return max(DEFAULT_MIN_DURATION_S, distance / DEFAULT_JOINT_SPEED)

    if spec.named is not None:
        if spec.named not in named_poses:
            raise ValueError(f"unknown named pose {spec.named!r}, expected one of {sorted(named_poses)}")
        return ArmRef(poses=(ArmPose(auto(spec.named), named=spec.named),))
    if not keyframes:
        raise ValueError(f"gesture {spec.gesture!r} has no keyframes")
    for pose, _ in keyframes:
        if pose not in named_poses:
            raise ValueError(f"gesture {spec.gesture!r} keyframe pose {pose!r} is not a named pose of the arm, expected one of {sorted(named_poses)}")
    poses = []
    previous = 0.0
    for index, (pose, t) in enumerate(keyframes):
        duration = max(t, auto(pose)) if index == 0 else t - previous
        if duration <= 0.0:
            raise ValueError(f"gesture {spec.gesture!r} keyframe times must increase, got {t:g} after {previous:g}")
        poses.append(ArmPose(duration, named=pose))
        previous = t
    return ArmRef(poses=tuple(poses))


@attrs.frozen(eq=False)
class JointTrack:
    """Rows of reference time and one position per chain joint, linearly interpolated and clamped at both ends."""

    t: np.ndarray
    joints: tuple[str, ...]
    values: np.ndarray

    @classmethod
    def load(cls, path: Path, chain: Sequence[str]) -> JointTrack:
        with open(path) as f:
            names = [name.strip() for name in f.readline().strip().split(",")]
            if names[0] != TIME_COLUMN:
                raise ValueError(f"{path}: header {','.join(names)!r} must start with {TIME_COLUMN!r}")
            missing = [joint for joint in chain if joint not in names]
            if missing:
                raise ValueError(f"{path}: track lacks chain joints {missing}")
            rows = np.loadtxt(f, delimiter=",", ndmin=2)
        if rows.size == 0:
            raise ValueError(f"{path}: track has no rows")
        if rows.shape[1] != len(names):
            raise ValueError(f"{path}: {rows.shape[1]} columns, header names {len(names)}")
        if np.any(np.diff(rows[:, 0]) <= 0.0):
            raise ValueError(f"{path}: track times must increase strictly")
        columns = [names.index(joint) for joint in chain]
        return cls(rows[:, 0], tuple(chain), rows[:, columns])

    @property
    def end(self) -> float:
        return float(self.t[-1])

    def at(self, clock: float) -> dict[str, float]:
        return {joint: float(np.interp(clock, self.t, self.values[:, i])) for i, joint in enumerate(self.joints)}


class ArmReference:
    """Joint targets of an arm ref block from a reference clock advanced by dt times speed and held by stop."""

    def __init__(self, ref: ArmRef, chain: Sequence[str], named_poses: Mapping[str, Mapping[str, float]], track: JointTrack | None = None) -> None:
        if (ref.track is None) != (track is None):
            raise ValueError("an arm ref with a track needs the loaded track, one without must get none")
        if ref.track is None and not ref.poses:
            raise ValueError("an arm ref needs a track or poses")
        if track is not None and track.joints != tuple(chain):
            raise ValueError(f"track joints {list(track.joints)} differ from the chain {list(chain)}")
        self._ref = ref
        self._chain = tuple(chain)
        self._track = track
        self._targets = [self._resolve(pose.named, pose.joints, named_poses) for pose in ref.poses]
        self._events = EventRunner(ref.events)
        self._legs: list[tuple[dict[str, float], dict[str, float]]] = []
        self._cum = [0.0]
        self._end = 0.0
        self.begin(None, 0.0)

    def _resolve(self, named: str | None, joints: Mapping[str, float], named_poses: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
        if named is not None:
            if named not in named_poses:
                raise ValueError(f"unknown named pose {named!r}, expected one of {sorted(named_poses)}")
            return {joint: float(value) for joint, value in named_poses[named].items() if joint in self._chain}
        unknown = [joint for joint in joints if joint not in self._chain]
        if unknown:
            raise ValueError(f"joints {unknown} are not in the arm chain {list(self._chain)}")
        return {joint: float(value) for joint, value in joints.items()}

    @property
    def started(self) -> bool:
        """Whether poses have their start joint positions, a track needs none."""
        return self._track is not None or bool(self._legs)

    def begin(self, start: Mapping[str, float] | None, t: float) -> None:
        """Start a phase: clears the queue, fired events and the clock, poses start from the joint positions in `start`."""
        self._events.reset(t)
        self._speed = self._ref.speed
        self._clock = 0.0
        self._legs = []
        self._cum = [0.0]
        if self._track is not None:
            self._end = self._track.end
        else:
            if start is None:
                self._end = sum(pose.duration for pose in self._ref.poses)
                self._done = False
                return
            missing = [joint for joint in self._chain if joint not in start]
            if missing:
                raise ValueError(f"joint states lack chain joints {missing}")
            previous = {joint: float(start[joint]) for joint in self._chain}
            for pose, target in zip(self._ref.poses, self._targets, strict=True):
                goal = {**previous, **target}
                self._legs.append((previous, goal))
                self._cum.append(self._cum[-1] + pose.duration)
                previous = goal
            self._end = self._cum[-1]
        self._done = self._clock >= self._end

    @property
    def done(self) -> bool:
        return self._done

    @property
    def clock(self) -> float:
        return self._clock

    @property
    def progress(self) -> float:
        if self._done:
            return 1.0
        return max(0.0, min(1.0, self._clock / self._end)) if self._end > 0 else 0.0

    @property
    def fired(self) -> tuple[Fired, ...]:
        return self._events.fired

    @property
    def unresolved(self) -> tuple[str, ...]:
        return self._events.unresolved

    def _pose_at(self, clock: float) -> dict[str, float]:
        i = max(0, min(len(self._legs) - 1, bisect.bisect_right(self._cum, clock) - 1))
        a, b = self._legs[i]
        span = self._cum[i + 1] - self._cum[i]
        u = max(0.0, min(1.0, (clock - self._cum[i]) / span)) if span > 0 else 1.0
        return {joint: a[joint] + (b[joint] - a[joint]) * u for joint in self._chain}

    def target(self) -> dict[str, float]:
        """Joint targets at the current clock."""
        if self._track is not None:
            return self._track.at(self._clock)
        return self._pose_at(self._clock)

    def _apply(self, action: Action) -> None:
        if isinstance(action, Speed):
            self._speed = action.value

    def step(self, sample: Sample, zones: Zones, dt: float) -> dict[str, float]:
        """Joint targets for this tick, the clock advances unless a stop holds it."""
        if not self.started:
            raise RuntimeError("step before begin got the start joint positions")
        self._events.fire(sample, zones)
        self._events.advance(sample, zones, self._apply)
        if not self._events.holding:
            self._clock += dt * self._speed
        if self._clock >= self._end:
            self._done = True
        return self.target()
