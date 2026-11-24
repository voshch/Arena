"""Reference behavior a scripted driver realizes for a task phase, one block per robot cap."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping
from typing import TypeGuard

import attrs

from arena_simulation_setup.shared.conditions import ConditionSource, Node, node_subjects, parse_node

CAPS = ("mobile", "arm", "gripper", "lift")
FRAMES = ("world", "start", "goal")
TIMINGS = ("arc", "time")
GRIPPER_WORDS = ("open", "close")
OFFSET_KEYS = ("away", "offset", "over", "toward")
EVENT_KEYS = ("at", "do", "when")
CAP_ACTIONS: dict[str, tuple[str, ...]] = {
    "mobile": ("go", "offset", "speed", "stop"),
    "arm": ("go", "speed", "stop"),
    "gripper": ("go", "set", "stop"),
    "lift": ("go", "set", "stop"),
}
ALL_ACTIONS = ("go", "offset", "set", "speed", "stop")
BLOCK_KEYS: dict[str, tuple[str, ...]] = {
    "mobile": ("events", "lookahead", "path", "speed", "timing", "track"),
    "arm": ("events", "instance", "poses", "speed", "track"),
    "gripper": ("events", "instance"),
    "lift": ("events", "instance"),
}


def _is_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(value: object, where: str, *, positive: bool = False, minimum: float | None = None) -> float:
    if not _is_number(value):
        raise ValueError(f"{where}: expected a number, got {value!r}")
    number = float(value)
    if positive and number <= 0.0:
        raise ValueError(f"{where}: must be > 0, got {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{where}: must be >= {minimum:g}, got {value!r}")
    return number


def _mapping(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where}: expected a mapping, got {value!r}")
    return {str(key): item for key, item in value.items()}


def _unknown(data: Mapping[str, object], allowed: tuple[str, ...], where: str, what: str = "keys") -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ValueError(f"{where}: unknown {what} {unknown}, expected one of {sorted(allowed)}")


def _condition(raw: object, where: str) -> ConditionSource:
    if isinstance(raw, str):
        source: ConditionSource = raw
    elif isinstance(raw, Mapping):
        source = copy.deepcopy({str(key): item for key, item in raw.items()})
    else:
        raise ValueError(f"{where}: a condition is a string or a mapping, got {raw!r}")
    try:
        parse_node(source)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error
    return source


def _text(value: object, where: str, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: expected {what}, got {value!r}")
    return value


def _list(value: object, where: str, what: str = "a list") -> list[object]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{where}: expected {what}, got {value!r}")
    return list(value)


@attrs.frozen
class Stop:
    """Hold for a time or until a condition holds, blocks the queue."""

    seconds: float | None = None
    until: ConditionSource | None = None

    def __attrs_post_init__(self) -> None:
        if (self.seconds is None) == (self.until is None):
            raise ValueError("stop takes exactly one of seconds and until")

    @property
    def until_node(self) -> Node | None:
        return None if self.until is None else parse_node(self.until)


@attrs.frozen
class Go:
    """Keep running for a time before the next queued action."""

    seconds: float


@attrs.frozen
class Speed:
    """Cruise speed in m/s for a mobile base, time scale for an arm."""

    value: float


@attrs.frozen
class Offset:
    """Lateral path offset in m, ramped over a travel distance."""

    meters: float
    toward: str | None = None
    away: str | None = None
    over: float = 1.0

    def __attrs_post_init__(self) -> None:
        if self.toward and self.away:
            raise ValueError("offset takes at most one of toward and away")
        if self.over <= 0.0:
            raise ValueError(f"offset over must be > 0, got {self.over!r}")


@attrs.frozen
class Set:
    """Gripper `open`, `close` or position, lift height."""

    value: float | str

    def __attrs_post_init__(self) -> None:
        if isinstance(self.value, str) and self.value not in GRIPPER_WORDS:
            raise ValueError(f"set value {self.value!r} is not one of {sorted(GRIPPER_WORDS)} or a number")


Action = Stop | Go | Speed | Offset | Set


def _allowed(cap: str, where: str, name: str) -> None:
    allowed = CAP_ACTIONS[cap]
    if name not in allowed:
        raise ValueError(f"{where}: action {name!r} is not allowed for {cap}, expected one of {sorted(allowed)}")


def _parse_action(data: object, where: str, cap: str) -> Action:
    body = _mapping(data, where)
    allowed = CAP_ACTIONS[cap]
    if not body:
        raise ValueError(f"{where}: expected a one-key mapping naming one of {sorted(allowed)}")
    if "offset" in body:
        _allowed(cap, where, "offset")
        _unknown(body, OFFSET_KEYS, where, "offset keys")
        meters = _number(body["offset"], f"{where}.offset")
        names: dict[str, str | None] = {}
        for key in ("toward", "away"):
            name = body.get(key)
            if name is not None and not isinstance(name, str):
                raise ValueError(f"{where}.{key}: expected a pedestrian name, got {name!r}")
            names[key] = name or None
        if names["toward"] and names["away"]:
            raise ValueError(f"{where}: offset takes at most one of toward and away, got both")
        over = _number(body["over"], f"{where}.over", positive=True) if "over" in body else 1.0
        return Offset(meters, names["toward"], names["away"], over)
    unknown = sorted(set(body) - set(ALL_ACTIONS))
    if unknown:
        raise ValueError(f"{where}: unknown action keys {unknown}, expected one of {sorted(allowed)}")
    if len(body) != 1:
        raise ValueError(f"{where}: one action per entry, got {sorted(body)}")
    key, value = next(iter(body.items()))
    _allowed(cap, where, key)
    if key == "stop":
        if isinstance(value, Mapping):
            inner = _mapping(value, f"{where}.stop")
            _unknown(inner, ("until",), f"{where}.stop")
            if "until" not in inner:
                raise ValueError(f"{where}.stop: a mapping needs 'until', got {sorted(inner)}")
            return Stop(until=_condition(inner["until"], f"{where}.stop.until"))
        return Stop(seconds=_number(value, f"{where}.stop", minimum=0.0))
    if key == "go":
        return Go(_number(value, f"{where}.go", minimum=0.0))
    if key == "speed":
        return Speed(_number(value, f"{where}.speed", positive=True))
    if isinstance(value, str):
        if cap == "lift" or value not in GRIPPER_WORDS:
            expected = "a number" if cap == "lift" else f"{sorted(GRIPPER_WORDS)} or a number"
            raise ValueError(f"{where}.set: expected {expected}, got {value!r}")
        return Set(value)
    return Set(_number(value, f"{where}.set"))


def _serialize_action(action: Action) -> dict:
    if isinstance(action, Stop):
        return {"stop": action.seconds} if action.until is None else {"stop": {"until": copy.deepcopy(action.until)}}
    if isinstance(action, Go):
        return {"go": action.seconds}
    if isinstance(action, Speed):
        return {"speed": action.value}
    if isinstance(action, Set):
        return {"set": action.value}
    out: dict = {"offset": action.meters}
    if action.toward:
        out["toward"] = action.toward
    if action.away:
        out["away"] = action.away
    if action.over != 1.0:
        out["over"] = action.over
    return out


def _action_subjects(action: Action) -> set[str]:
    if isinstance(action, Stop) and action.until_node is not None:
        return set(node_subjects(action.until_node))
    if isinstance(action, Offset):
        return {name for name in (action.toward, action.away) if name}
    return set()


@attrs.frozen
class Event:
    """Actions queued once when a condition first holds or a time since the phase began passes."""

    do: tuple[Action, ...]
    when: ConditionSource | None = None
    at: float | None = None

    def __attrs_post_init__(self) -> None:
        if (self.when is None) == (self.at is None):
            raise ValueError("an event takes exactly one of when and at")
        if not self.do:
            raise ValueError("an event needs a non-empty do")

    @property
    def when_node(self) -> Node | None:
        return None if self.when is None else parse_node(self.when)

    @classmethod
    def parse(cls, data: object, where: str, cap: str) -> Event:
        body = _mapping(data, where)
        _unknown(body, EVENT_KEYS, where)
        if ("when" in body) == ("at" in body):
            raise ValueError(f"{where}: exactly one of 'when' and 'at' is required, got {sorted(set(body) & {'when', 'at'})}")
        raw = body.get("do")
        if not isinstance(raw, (list, tuple)) or not raw:
            raise ValueError(f"{where}.do: expected a non-empty list of actions, got {raw!r}")
        do = tuple(_parse_action(item, f"{where}.do[{i}]", cap) for i, item in enumerate(raw))
        if "when" in body:
            return cls(do, when=_condition(body["when"], f"{where}.when"))
        return cls(do, at=_number(body["at"], f"{where}.at", minimum=0.0))

    def serialize(self) -> dict:
        out: dict = {"when": copy.deepcopy(self.when)} if self.at is None else {"at": self.at}
        out["do"] = [_serialize_action(action) for action in self.do]
        return out

    def subjects(self) -> set[str]:
        names: set[str] = set() if self.when_node is None else set(node_subjects(self.when_node))
        for action in self.do:
            names |= _action_subjects(action)
        return names


def _parse_events(body: Mapping[str, object], where: str, cap: str) -> tuple[Event, ...]:
    raw = _list(body.get("events", []), f"{where}.events")
    return tuple(Event.parse(item, f"{where}.events[{i}]", cap) for i, item in enumerate(raw))


def _parse_instance(body: Mapping[str, object], where: str) -> str:
    instance = body.get("instance", "")
    if not isinstance(instance, str):
        raise ValueError(f"{where}.instance: expected a mount name, got {instance!r}")
    return instance


@attrs.frozen
class PathSpec:
    """Via points of the reference path in the frame they are authored in."""

    frame: str = "world"
    points: tuple[tuple[float, float], ...] = ()

    def __attrs_post_init__(self) -> None:
        if self.frame not in FRAMES:
            raise ValueError(f"path.frame: {self.frame!r} is not one of {sorted(FRAMES)}")

    @classmethod
    def parse(cls, data: object, where: str) -> PathSpec:
        body = _mapping(data, where)
        _unknown(body, ("frame", "points"), where)
        frame = body.get("frame", "world")
        if frame not in FRAMES:
            raise ValueError(f"{where}.frame: {frame!r} is not one of {sorted(FRAMES)}")
        raw = _list(body.get("points", []), f"{where}.points", "a list of [x, y]")
        points = []
        for i, item in enumerate(raw):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"{where}.points[{i}]: expected [x, y], got {item!r}")
            points.append((_number(item[0], f"{where}.points[{i}][0]"), _number(item[1], f"{where}.points[{i}][1]")))
        return cls(str(frame), tuple(points))

    def serialize(self) -> dict:
        out: dict = {}
        if self.frame != "world":
            out["frame"] = self.frame
        out["points"] = [[x, y] for x, y in self.points]
        return out


@attrs.frozen
class MobileRef:
    """Mobile base reference: cruise settings, a path or a track, and events."""

    speed: float = 0.5
    lookahead: float = 0.8
    path: PathSpec | None = None
    track: str | None = None
    timing: str = "arc"
    events: tuple[Event, ...] = ()

    def __attrs_post_init__(self) -> None:
        if self.speed <= 0.0:
            raise ValueError(f"speed: must be > 0, got {self.speed!r}")
        if self.lookahead <= 0.0:
            raise ValueError(f"lookahead: must be > 0, got {self.lookahead!r}")
        if self.path is not None and self.track is not None:
            raise ValueError("path and track are exclusive, got both")
        if self.timing not in TIMINGS:
            raise ValueError(f"timing: {self.timing!r} is not one of {sorted(TIMINGS)}")
        if self.timing != "arc" and self.track is None:
            raise ValueError("timing: only allowed together with track")

    @property
    def routed(self) -> bool:
        """Whether the ref names a route of its own, a track or via points."""
        return self.track is not None or (self.path is not None and bool(self.path.points))

    @classmethod
    def parse(cls, data: object, where: str) -> MobileRef:
        body = _mapping(data, where)
        _unknown(body, BLOCK_KEYS["mobile"], where)
        speed = _number(body["speed"], f"{where}.speed", positive=True) if "speed" in body else 0.5
        lookahead = _number(body["lookahead"], f"{where}.lookahead", positive=True) if "lookahead" in body else 0.8
        if "path" in body and "track" in body:
            raise ValueError(f"{where}: path and track are exclusive, got both")
        if "timing" in body and "track" not in body:
            raise ValueError(f"{where}.timing: only allowed together with track")
        timing = body.get("timing", "arc")
        if timing not in TIMINGS:
            raise ValueError(f"{where}.timing: {timing!r} is not one of {sorted(TIMINGS)}")
        path = PathSpec.parse(body["path"], f"{where}.path") if "path" in body else None
        track = _text(body["track"], f"{where}.track", "a CSV file name") if "track" in body else None
        return cls(speed, lookahead, path, track, str(timing), _parse_events(body, where, "mobile"))

    def serialize(self) -> dict:
        out: dict = {}
        if self.speed != 0.5:
            out["speed"] = self.speed
        if self.lookahead != 0.8:
            out["lookahead"] = self.lookahead
        if self.path is not None:
            out["path"] = self.path.serialize()
        if self.track is not None:
            out["track"] = self.track
            if self.timing != "arc":
                out["timing"] = self.timing
        if self.events:
            out["events"] = [event.serialize() for event in self.events]
        return out


@attrs.frozen
class ArmPose:
    """One waypoint of an arm pose sequence, a named configuration or joint values."""

    duration: float
    named: str | None = None
    joints: Mapping[str, float] = attrs.field(factory=dict)

    def __attrs_post_init__(self) -> None:
        if self.duration <= 0.0:
            raise ValueError(f"duration: must be > 0, got {self.duration!r}")
        if (self.named is None) == (not self.joints):
            raise ValueError("an arm pose takes exactly one of named and joints")

    @classmethod
    def parse(cls, data: object, where: str) -> ArmPose:
        body = _mapping(data, where)
        _unknown(body, ("duration", "joints", "named"), where)
        if ("named" in body) == ("joints" in body):
            raise ValueError(f"{where}: exactly one of 'named' and 'joints' is required, got {sorted(set(body) & {'named', 'joints'})}")
        if "duration" not in body:
            raise ValueError(f"{where}: 'duration' is required")
        duration = _number(body["duration"], f"{where}.duration", positive=True)
        if "named" in body:
            return cls(duration, named=_text(body["named"], f"{where}.named", "a pose name"))
        raw = _mapping(body["joints"], f"{where}.joints")
        if not raw:
            raise ValueError(f"{where}.joints: expected at least one joint")
        return cls(duration, joints={name: _number(value, f"{where}.joints.{name}") for name, value in raw.items()})

    def serialize(self) -> dict:
        if self.named is not None:
            return {"named": self.named, "duration": self.duration}
        return {"joints": dict(self.joints), "duration": self.duration}


@attrs.frozen
class ArmRef:
    """Arm reference: a joint track or a pose sequence, a time scale, and events."""

    instance: str = ""
    speed: float = 1.0
    track: str | None = None
    poses: tuple[ArmPose, ...] = ()
    events: tuple[Event, ...] = ()

    def __attrs_post_init__(self) -> None:
        if self.speed <= 0.0:
            raise ValueError(f"speed: must be > 0, got {self.speed!r}")
        if self.track is not None and self.poses:
            raise ValueError("track and poses are exclusive, got both")

    @classmethod
    def parse(cls, data: object, where: str) -> ArmRef:
        body = _mapping(data, where)
        _unknown(body, BLOCK_KEYS["arm"], where)
        if "track" in body and "poses" in body:
            raise ValueError(f"{where}: track and poses are exclusive, got both")
        speed = _number(body["speed"], f"{where}.speed", positive=True) if "speed" in body else 1.0
        track = _text(body["track"], f"{where}.track", "a CSV file name") if "track" in body else None
        raw = _list(body.get("poses", []), f"{where}.poses")
        poses = tuple(ArmPose.parse(item, f"{where}.poses[{i}]") for i, item in enumerate(raw))
        return cls(_parse_instance(body, where), speed, track, poses, _parse_events(body, where, "arm"))

    def serialize(self) -> dict:
        out: dict = {}
        if self.instance:
            out["instance"] = self.instance
        if self.speed != 1.0:
            out["speed"] = self.speed
        if self.track is not None:
            out["track"] = self.track
        if self.poses:
            out["poses"] = [pose.serialize() for pose in self.poses]
        if self.events:
            out["events"] = [event.serialize() for event in self.events]
        return out


@attrs.frozen
class SetpointRef:
    """Gripper or lift reference: events setting positions."""

    instance: str = ""
    events: tuple[Event, ...] = ()

    @classmethod
    def parse(cls, data: object, where: str, cap: str) -> SetpointRef:
        body = _mapping(data, where)
        _unknown(body, BLOCK_KEYS[cap], where)
        return cls(_parse_instance(body, where), _parse_events(body, where, cap))

    def serialize(self) -> dict:
        out: dict = {}
        if self.instance:
            out["instance"] = self.instance
        if self.events:
            out["events"] = [event.serialize() for event in self.events]
        return out


def _blocks(value: object) -> tuple:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return (value,)


def _check_instances(blocks: tuple[ArmRef | SetpointRef, ...], where: str) -> None:
    if len(blocks) < 2:
        return
    seen: dict[str, int] = {}
    for index, block in enumerate(blocks):
        if not block.instance:
            raise ValueError(f"{where}[{index}].instance: an empty instance is only allowed when {where} has one block, name the mount of each block")
        if block.instance in seen:
            raise ValueError(f"{where}[{index}].instance: {block.instance!r} is already used by {where}[{seen[block.instance]}]")
        seen[block.instance] = index


def _parse_blocks(raw: object, where: str, parse_one: Callable[[object, str], ArmRef | SetpointRef]) -> tuple[ArmRef | SetpointRef, ...]:
    if isinstance(raw, (list, tuple)):
        if not raw:
            raise ValueError(f"{where}: expected at least one block, got an empty list")
        blocks = tuple(parse_one(item, f"{where}[{i}]") for i, item in enumerate(raw))
    else:
        blocks = (parse_one(raw, where),)
    _check_instances(blocks, where)
    return blocks


@attrs.frozen
class Ref:
    """Per-cap reference blocks of a task phase, read only by caps run as scripted, arm, gripper and lift taking one block per instance."""

    mobile: MobileRef | None = None
    arm: tuple[ArmRef, ...] = attrs.field(default=(), converter=_blocks)
    gripper: tuple[SetpointRef, ...] = attrs.field(default=(), converter=_blocks)
    lift: tuple[SetpointRef, ...] = attrs.field(default=(), converter=_blocks)

    def __attrs_post_init__(self) -> None:
        for cap in ("arm", "gripper", "lift"):
            _check_instances(self._instanced(cap), f"ref.{cap}")

    @classmethod
    def parse(cls, data: Mapping[str, object], where: str = "ref") -> Ref:
        body = _mapping(data, where)
        unknown = sorted(set(body) - set(CAPS))
        if unknown:
            raise ValueError(f"{where}: unknown caps {unknown}, expected one of {list(CAPS)}")
        return cls(
            mobile=MobileRef.parse(body["mobile"], f"{where}.mobile") if "mobile" in body else None,
            arm=_parse_blocks(body["arm"], f"{where}.arm", ArmRef.parse) if "arm" in body else (),
            gripper=_parse_blocks(body["gripper"], f"{where}.gripper", lambda data, at: SetpointRef.parse(data, at, "gripper")) if "gripper" in body else (),
            lift=_parse_blocks(body["lift"], f"{where}.lift", lambda data, at: SetpointRef.parse(data, at, "lift")) if "lift" in body else (),
        )

    def blocks(self, cap: str) -> tuple[MobileRef | ArmRef | SetpointRef, ...]:
        if cap not in CAPS:
            raise ValueError(f"unknown cap {cap!r}, expected one of {list(CAPS)}")
        if cap == "mobile":
            return () if self.mobile is None else (self.mobile,)
        return self._instanced(cap)

    def _instanced(self, cap: str) -> tuple[ArmRef | SetpointRef, ...]:
        return {"arm": self.arm, "gripper": self.gripper, "lift": self.lift}[cap]

    def block(self, cap: str, instance: str = "") -> MobileRef | ArmRef | SetpointRef | None:
        blocks = self.blocks(cap)
        if cap == "mobile":
            return blocks[0] if blocks else None
        instanced = self._instanced(cap)
        for block in instanced:
            if block.instance == instance:
                return block
        if len(instanced) == 1 and not instanced[0].instance:
            return instanced[0]
        return None

    def serialize(self) -> dict:
        out: dict = {}
        for cap in CAPS:
            blocks = self.blocks(cap)
            if len(blocks) == 1:
                out[cap] = blocks[0].serialize()
            elif blocks:
                out[cap] = [block.serialize() for block in blocks]
        return out

    def subjects(self) -> set[str]:
        names: set[str] = set()
        for cap in CAPS:
            for block in self.blocks(cap):
                for event in block.events:
                    names |= event.subjects()
        names.discard("robot")
        return names


__all__ = [
    "CAPS",
    "Action",
    "ArmPose",
    "ArmRef",
    "Event",
    "Go",
    "MobileRef",
    "Offset",
    "PathSpec",
    "Ref",
    "Set",
    "SetpointRef",
    "Speed",
    "Stop",
]
