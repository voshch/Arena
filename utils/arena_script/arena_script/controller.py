from __future__ import annotations

import bisect
import math
from collections.abc import Callable

import attrs
from arena_simulation_setup.shared.judge import Sample, Zones
from arena_simulation_setup.shared.ref import Action, MobileRef, Offset, Speed
from arena_simulation_setup.shared.track import Track

from arena_script.events import EventRunner, Fired

DONE_M = 0.15
GOAL_JOIN_M = 0.05
TURN_IN_PLACE = math.radians(60.0)
HOLONOMIC_YAW_GAIN = 1.5
TIME_LEAD_S = 0.5
TIME_GAIN = 0.5
SEGMENT_EPS = 1e-9
FORWARD_WINDOW = 3.0
MIN_TURN_TOLERANCE = math.radians(1.0)


@attrs.frozen
class Limits:
    """Velocity and acceleration bounds of the robot."""

    v_max: float
    w_max: float
    a_max: float
    alpha_max: float
    holonomic: bool = False
    vy_max: float = 0.0


@attrs.frozen
class Command:
    """Body-frame velocity command."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _clip(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _slew(current: float, target: float, delta: float) -> float:
    return current + _clip(target - current, delta)


def _dedup(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for point in points:
        if not out or math.dist(out[-1], point) > 1e-6:
            out.append(point)
    return out


class Controller:
    """Pure pursuit follower of a mobile ref block, deterministic in its arguments."""

    def __init__(self, ref: MobileRef, limits: Limits, track: Track | None = None) -> None:
        if (ref.track is None) != (track is None):
            raise ValueError("a mobile ref with a track needs the loaded track, one without must get none")
        self._ref = ref
        self._limits = limits
        self._track = track
        self._events = EventRunner(ref.events)
        self._path: list[tuple[float, float]] = []
        self._cum: list[float] = [0.0]
        self._seg_speed: list[float] = []
        self._tracked = False
        self._pose_t = 0.0
        self._goal_yaw: float | None = None
        self._turn_tol: float | None = None
        self._reset_phase((0.0, 0.0, 0.0), 0.0)
        self._done = True

    def _reset_phase(self, pose: tuple[float, float, float], t: float) -> None:
        self._t0 = t
        self._pose = pose
        self._events.reset(t)
        self._speed = self._ref.speed
        self._off_from = 0.0
        self._off_to = 0.0
        self._off_s0 = 0.0
        self._off_over = 1.0
        self._v = 0.0
        self._vy = 0.0
        self._w = 0.0
        self._s = 0.0
        self._lead: tuple[float, float, float, float, float, float] | None = None
        self._done = False
        self._turning = False

    def _set_path(self, points: list[tuple[float, float]], speeds: list[float] | None = None) -> None:
        self._path = _dedup(points)
        self._cum = [0.0]
        for a, b in zip(self._path, self._path[1:], strict=False):
            self._cum.append(self._cum[-1] + math.dist(a, b))
        self._s = 0.0
        self._seg_speed = speeds or []
        self._done = False
        self._turning = False
        if len(self._path) < 2:
            self._finish_path()

    def _finish_path(self) -> None:
        self._turning = self._turn_tol is not None
        self._done = not self._turning

    def _track_points(self) -> tuple[list[tuple[float, float]], list[float]]:
        assert self._track is not None
        kept: list[tuple[float, float, float]] = []
        for x, y, t in zip(self._track.x, self._track.y, self._track.t, strict=True):
            if not kept or math.hypot(float(x) - kept[-1][0], float(y) - kept[-1][1]) > 1e-6:
                kept.append((float(x), float(y), float(t)))
        speeds = [math.hypot(b[0] - a[0], b[1] - a[1]) / (b[2] - a[2]) for a, b in zip(kept, kept[1:], strict=False)]
        return [(x, y) for x, y, _ in kept], speeds

    def _tail(self, points: list[tuple[float, float]], goal: tuple[float, float, float] | None) -> list[tuple[float, float]]:
        if goal is not None and math.dist(points[-1], goal[:2]) > GOAL_JOIN_M:
            points.append((goal[0], goal[1]))
        return points

    def begin(self, start: tuple[float, float, float], goal: tuple[float, float, float] | None, t: float, yaw_tolerance: float | None = None) -> None:
        """Start a phase: clears the queue, fired events and offsets and builds the reference path, a goal and a yaw tolerance add a final turn in place to the goal yaw."""
        self._reset_phase(start, t)
        self._goal_yaw = None if goal is None else goal[2]
        self._turn_tol = None if goal is None or yaw_tolerance is None else max(0.5 * yaw_tolerance, MIN_TURN_TOLERANCE)
        self._pose_t = t
        origin = (start[0], start[1])
        self._tracked = self._track is not None
        speeds = None
        if self._track is not None:
            points, speeds = self._track_points()
        elif self._ref.path is None or not self._ref.path.points:
            points = self._tail([origin], goal)
        else:
            spec = self._ref.path
            if spec.frame == "world":
                via = list(spec.points)
            elif spec.frame == "start":
                c, s = math.cos(start[2]), math.sin(start[2])
                via = [(origin[0] + c * fx - s * fy, origin[1] + s * fx + c * fy) for fx, fy in spec.points]
            else:
                if goal is None:
                    raise ValueError("path.frame: 'goal' needs a goal, none was given to begin")
                length = math.dist(origin, goal[:2])
                ux, uy = ((goal[0] - origin[0]) / length, (goal[1] - origin[1]) / length) if length > SEGMENT_EPS else (math.cos(start[2]), math.sin(start[2]))
                via = [(origin[0] + along * ux - left * uy, origin[1] + along * uy + left * ux) for along, left in spec.points]
            points = self._tail([origin, *via], goal)
        self._set_path(points, speeds)

    def retarget(self, goal: tuple[float, float, float]) -> None:
        """Rebuild the path from the current pose to a new goal, keeping events."""
        pose = self._pose
        current = self._offset_at(self._s)
        self._tracked = False
        if self._turn_tol is not None:
            self._goal_yaw = goal[2]
        self._set_path(self._tail([(pose[0], pose[1])], goal))
        self._off_from = self._off_to = current
        self._off_s0 = 0.0

    @property
    def done(self) -> bool:
        return self._done

    @property
    def fired(self) -> tuple[Fired, ...]:
        return self._events.fired

    @property
    def unresolved(self) -> tuple[str, ...]:
        return self._events.unresolved

    @property
    def progress(self) -> float:
        if self._done:
            return 1.0
        return max(0.0, min(1.0, self._s / self._total)) if self._total > 0 else 0.0

    @property
    def clock(self) -> float:
        return self._pose_t - self._t0

    @property
    def path(self) -> tuple[tuple[float, float], ...]:
        return tuple(self._path)

    @property
    def _total(self) -> float:
        return self._cum[-1]

    def _segment(self, s: float) -> int:
        return max(0, min(len(self._path) - 2, bisect.bisect_right(self._cum, s) - 1))

    def _point_at(self, s: float) -> tuple[float, float]:
        i = self._segment(s)
        a, b = self._path[i], self._path[i + 1]
        length = self._cum[i + 1] - self._cum[i]
        u = max(0.0, min(1.0, (s - self._cum[i]) / length)) if length > 0 else 0.0
        return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u

    def _tangent_at(self, s: float) -> tuple[float, float]:
        i = self._segment(s)
        a, b = self._path[i], self._path[i + 1]
        length = math.dist(a, b)
        return (b[0] - a[0]) / length, (b[1] - a[1]) / length

    def _project(self, x: float, y: float) -> float:
        lo = self._s - self._ref.lookahead
        hi = self._s + FORWARD_WINDOW * self._ref.lookahead
        best, best_s = math.inf, self._s
        for i in range(len(self._path) - 1):
            if self._cum[i + 1] < lo or self._cum[i] > hi:
                continue
            (ax, ay), (bx, by) = self._path[i], self._path[i + 1]
            length = self._cum[i + 1] - self._cum[i]
            u = max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / (length * length)))
            s = self._cum[i] + u * length
            if s < lo or s > hi:
                continue
            distance = math.hypot(x - (ax + (bx - ax) * u), y - (ay + (by - ay) * u))
            if distance < best - 1e-9:
                best, best_s = distance, s
        return best_s

    def _offset_at(self, s: float) -> float:
        u = max(0.0, min(1.0, (s - self._off_s0) / self._off_over))
        return self._off_from + (self._off_to - self._off_from) * u

    def _apply_offset(self, action: Offset, sample: Sample) -> None:
        target = action.meters
        name = action.toward or action.away
        if name:
            ped = sample.peds.get(name)
            if ped is None:
                if name not in sample.known:
                    raise ValueError(f"offset names {name!r}, no pedestrian of that name has been seen this episode")
                return
            px, py = self._point_at(self._s)
            tx, ty = self._tangent_at(self._s)
            lateral = tx * (ped[1] - py) - ty * (ped[0] - px)
            side = -1.0 if lateral < 0 else 1.0
            target = abs(action.meters) * side * (1.0 if action.toward else -1.0)
        self._off_from = self._offset_at(self._s)
        self._off_to = target
        self._off_s0 = self._s
        self._off_over = action.over

    def _apply(self, sample: Sample) -> Callable[[Action], None]:
        def apply(action: Action) -> None:
            if isinstance(action, Speed):
                self._speed = action.value
            elif isinstance(action, Offset):
                self._apply_offset(action, sample)

        return apply

    def _reference(self, sample: Sample, x: float, y: float) -> tuple[float, float, float]:
        assert self._track is not None
        t_rel = sample.t - self._t0
        now = self._track.state(t_rel, hold_start=True)
        ahead = self._track.state(t_rel + TIME_LEAD_S, hold_start=True)
        if now is not None and ahead is not None:
            self._lead = (now.x, now.y, now.vx, now.vy, ahead.x, ahead.y)
        elif t_rel >= self._track.end or self._lead is None:
            ex, ey = float(self._track.x[-1]), float(self._track.y[-1])
            self._lead = (ex, ey, 0.0, 0.0, ex, ey)
        px, py, vx, vy, tx, ty = self._lead
        speed = math.hypot(vx, vy)
        if speed > 1e-6:
            ux, uy = vx / speed, vy / speed
        else:
            distance = math.hypot(px - x, py - y)
            ux, uy = ((px - x) / distance, (py - y) / distance) if distance > 1e-6 else (0.0, 0.0)
        error = (px - x) * ux + (py - y) * uy
        return tx, ty, max(0.0, speed + TIME_GAIN * error)

    def _turn(self, yaw: float, dt: float) -> Command:
        assert self._goal_yaw is not None and self._turn_tol is not None
        limits = self._limits
        error = _wrap(self._goal_yaw - yaw)
        at_rest = max(abs(self._v), abs(self._vy)) <= limits.a_max * dt + 1e-9 and abs(self._w) <= limits.alpha_max * dt + 1e-9
        if abs(error) < self._turn_tol and at_rest:
            self._done = True
            return Command()
        rate = min(limits.w_max, HOLONOMIC_YAW_GAIN * abs(error), math.sqrt(2.0 * limits.alpha_max * abs(error)))
        self._v = _slew(self._v, 0.0, limits.a_max * dt)
        self._vy = _slew(self._vy, 0.0, limits.a_max * dt)
        self._w = _slew(self._w, math.copysign(rate, error), limits.alpha_max * dt)
        return Command(self._v, self._vy, self._w)

    def step(self, sample: Sample, zones: Zones, dt: float) -> Command:
        """Command for this tick, zero once done."""
        x, y, yaw = sample.robots["robot"]
        self._pose = (x, y, yaw)
        self._pose_t = sample.t
        if self._done:
            return Command()
        if self._turning:
            return self._turn(yaw, dt)
        lookahead = self._ref.lookahead
        self._s = self._project(x, y)
        remaining = self._total - self._s
        end = self._path[-1]
        if (math.hypot(x - end[0], y - end[1]) < DONE_M or remaining <= 0.5 * DONE_M) and remaining <= lookahead and max(abs(self._v), abs(self._vy)) <= self._limits.a_max * dt + 1e-9:
            self._finish_path()
            return self._turn(yaw, dt) if self._turning else Command()
        self._events.fire(sample, zones)
        self._events.advance(sample, zones, self._apply(sample), settled=max(abs(self._v), abs(self._vy)) <= 1e-9)
        stopped = self._events.holding

        limits = self._limits
        offset = self._offset_at(self._s) * min(1.0, remaining / lookahead)
        tx, ty = self._tangent_at(self._s)
        nx, ny = -ty, tx
        if self._tracked and self._ref.timing == "time":
            cx, cy, cruise = self._reference(sample, x, y)
            cx, cy = cx + offset * nx, cy + offset * ny
        else:
            if self._tracked:
                cruise = self._seg_speed[self._segment(self._s)]
            else:
                cruise = self._speed
            carrot_s = min(self._total, self._s + lookahead)
            cx, cy = self._point_at(carrot_s)
            ctx, cty = self._tangent_at(carrot_s)
            cx, cy = cx - offset * cty, cy + offset * ctx
        target_v = min(cruise, limits.v_max, math.sqrt(2.0 * limits.a_max * max(remaining - 0.5 * DONE_M, 0.0)))
        if stopped:
            target_v = 0.0

        dx, dy = cx - x, cy - y
        if limits.holonomic:
            c, s = math.cos(yaw), math.sin(yaw)
            bx, by = c * dx + s * dy, -s * dx + c * dy
            distance = math.hypot(bx, by)
            vx, vy = (target_v * bx / distance, target_v * by / distance) if distance > 1e-6 else (0.0, 0.0)
            vy = _clip(vy, limits.vy_max)
            wz = _clip(HOLONOMIC_YAW_GAIN * _wrap(math.atan2(ty, tx) - yaw), limits.w_max)
            if stopped:
                vx = vy = wz = 0.0
            self._v = _slew(self._v, vx, limits.a_max * dt)
            self._vy = _slew(self._vy, vy, limits.a_max * dt)
            self._w = _slew(self._w, wz, limits.alpha_max * dt)
            return Command(self._v, self._vy, self._w)

        alpha = _wrap(math.atan2(dy, dx) - yaw)
        if stopped:
            v_cmd, w_cmd = 0.0, 0.0
        elif abs(alpha) > TURN_IN_PLACE:
            v_cmd, w_cmd = 0.0, math.copysign(limits.w_max, alpha)
        else:
            v_cmd = target_v
            w_cmd = _clip(2.0 * target_v * math.sin(alpha) / lookahead, limits.w_max)
        self._v = _slew(self._v, v_cmd, limits.a_max * dt)
        self._w = _slew(self._w, w_cmd, limits.alpha_max * dt)
        return Command(self._v, 0.0, self._w)
