"""Affordance slots and placement volumes of placed objects, the claims that keep overlapping slots from being occupied together, and item placement in volumes."""

from __future__ import annotations

import enum
import math
import typing
from collections.abc import Iterable, Mapping, Sequence

import attrs
import numpy as np

from arena_simulation_setup.utils.geometry import Facing, Orientation, Pose, Position, Scale, scaled

Side = tuple[float, float]
Footprint = tuple[Side, Side]
Box = tuple[Side, Side, Side]


class AffordanceKind(enum.StrEnum):
    SIT = "sit"
    PLACE = "place"


def affordance_kind(kind: AffordanceKind | str) -> AffordanceKind:
    try:
        return AffordanceKind(kind)
    except ValueError:
        raise ValueError(f"unknown affordance {kind!r}, known: {', '.join(AffordanceKind)}") from None


def has_z(box: Box) -> bool:
    """Whether the box has a z range, an unbuilt slot's is zero-height."""
    return box[2][1] > box[2][0]


def slot_box(value: Iterable[Iterable[float]]) -> Box:
    """A slot bbox from [[x_min, x_max], [y_min, y_max]] with an optional [z_min, z_max], zero-height without one."""
    sides = [typing.cast(Side, tuple(float(bound) for bound in side)) for side in value]
    if len(sides) == 2:
        sides.append((0.0, 0.0))
    if len(sides) != 3 or any(len(side) != 2 for side in sides):
        raise ValueError(f"slot bbox must be [[x_min, x_max], [y_min, y_max]] or with a third [z_min, z_max], got {value}")
    (x_min, x_max), (y_min, y_max), (z_min, z_max) = sides
    if not (x_max > x_min and y_max > y_min) or z_max < z_min:
        raise ValueError(f"slot bbox needs positive x and y extents and z_max >= z_min, got {value}")
    return ((x_min, x_max), (y_min, y_max), (z_min, z_max))


def _optional_box(value: Iterable[Iterable[float]] | None) -> Box | None:
    return None if value is None else slot_box(value)


def _optional_facing(value: Facing | Sequence[float | str] | float | str | None) -> Facing | None:
    return value if value is None or isinstance(value, Facing) else Facing.parse(value)


@attrs.define
class Slot:
    """Seat-surface bbox and allowed facings in the object frame, both absent on a slot the build places."""

    bbox: Box | None = attrs.field(default=None, converter=_optional_box)
    facing: Facing | None = attrs.field(default=None, converter=_optional_facing)

    def __attrs_post_init__(self) -> None:
        if self.bbox is not None and self.facing is None:
            raise ValueError(f"a slot with a bbox needs a yaw, got bbox {self.bbox}")

    @classmethod
    def parse(cls, value: Slot | Mapping[str, typing.Any]) -> Slot:
        """A slot from its annotation entry, {bbox, yaw} with either left out."""
        if isinstance(value, Slot):
            return value
        if not isinstance(value, Mapping):
            raise ValueError(f"slot must be a mapping with bbox and yaw, got {value!r}")
        if unknown := sorted(set(value) - {"bbox", "yaw"}):
            raise ValueError(f"slot keys are bbox and yaw, got unknown {', '.join(unknown)}")
        return cls(bbox=value.get("bbox"), facing=value.get("yaw"))

    def unstructure(self) -> dict[str, object]:
        result: dict[str, object] = {}
        if self.bbox is not None:
            result["bbox"] = [list(side) for side in (self.bbox if has_z(self.bbox) else self.bbox[:2])]
        if self.facing is not None:
            result["yaw"] = self.facing.serialize()
        return result

    def placed(self, kind: AffordanceKind | str, index: int) -> AffordanceSlot:
        """This slot as slot index of its kind, refused while the build has not placed it."""
        if self.bbox is None or self.facing is None:
            raise ValueError(f"{kind} slot {index} is not placed yet, build the asset")
        return AffordanceSlot(kind=affordance_kind(kind), index=index, bbox=self.bbox, facing=self.facing)


SIDES = ("-x", "+x", "-y", "+y")


def volume_box(value: Iterable[Iterable[float | None]]) -> Box:
    """A volume bbox from [[x_min, x_max], [y_min, y_max]] with an optional [floor, ceiling], a null ceiling open to infinity, zero-height without heights."""
    sides = [list(side) for side in value]
    open_top = len(sides) == 3 and len(sides[2]) == 2 and sides[2][0] is not None and sides[2][1] is None
    if open_top:
        sides[2] = [sides[2][0], sides[2][0]]
    box = slot_box(typing.cast(Iterable[Iterable[float]], sides))
    if open_top:
        return (box[0], box[1], (box[2][0], math.inf))
    if len(sides) == 3 and not has_z(box):
        raise ValueError(f"volume bbox needs ceiling > floor or a null ceiling, got {sides[2]}")
    return box


def _access(value: Iterable[str] | None) -> tuple[str, ...]:
    sides = tuple(value or ())
    if unknown := sorted(set(sides) - set(SIDES)):
        raise ValueError(f"volume access sides are {', '.join(SIDES)}, got {', '.join(unknown)}")
    return tuple(side for side in SIDES if side in sides)


@attrs.define
class Volume:
    """Free cuboid in the object frame or a link's frame that items rest in, open-top when its ceiling is infinite, unbuilt without heights."""

    bbox: Box = attrs.field(converter=volume_box)
    facing: Facing | None = attrs.field(default=None, converter=_optional_facing)
    link: str | None = None
    access: tuple[str, ...] = attrs.field(default=(), converter=_access)

    @property
    def built(self) -> bool:
        return has_z(self.bbox)

    @property
    def open_top(self) -> bool:
        return math.isinf(self.bbox[2][1])

    @classmethod
    def parse(cls, value: Volume | Mapping[str, typing.Any]) -> Volume:
        """A volume from its annotation entry, {bbox, yaw, link, access} with all but bbox optional."""
        if isinstance(value, Volume):
            return value
        if not isinstance(value, Mapping):
            raise ValueError(f"volume must be a mapping with a bbox, got {value!r}")
        if unknown := sorted(set(value) - {"bbox", "yaw", "link", "access"}):
            raise ValueError(f"volume keys are bbox, yaw, link and access, got unknown {', '.join(unknown)}")
        if "bbox" not in value:
            raise ValueError(f"volume needs a bbox, got {value!r}")
        return cls(bbox=value["bbox"], facing=value.get("yaw"), link=value.get("link"), access=value.get("access"))

    def unstructure(self) -> dict[str, object]:
        (x_min, x_max), (y_min, y_max), (floor, ceiling) = self.bbox
        bbox: list[list[float | None]] = [[x_min, x_max], [y_min, y_max]]
        if self.built:
            bbox.append([floor, None if self.open_top else ceiling])
        result: dict[str, object] = {"bbox": bbox}
        if self.facing is not None:
            result["yaw"] = self.facing.serialize()
        if self.link is not None:
            result["link"] = self.link
        if self.access:
            result["access"] = list(self.access)
        return result


@attrs.define
class Affordances:
    """The affordances block of an object annotation: sit slots and place volumes."""

    sit: list[Slot] = attrs.field(factory=list)
    place: list[Volume] = attrs.field(factory=list)

    def __bool__(self) -> bool:
        return bool(self.sit or self.place)


def _footprints_overlap(a: Footprint, b: Footprint) -> bool:
    return all(low < other_high and other_low < high for (low, high), (other_low, other_high) in zip(a, b, strict=True))


def structure_affordances(value: Affordances | Mapping[str, Iterable[typing.Any] | None] | None) -> Affordances:
    """The affordances block of an annotation, at most one sit slot left to the build, no object-frame volume over a sit slot."""
    if isinstance(value, Affordances):
        return value
    affordances = Affordances()
    for kind, entries in (value or {}).items():
        match affordance_kind(kind):
            case AffordanceKind.SIT:
                affordances.sit = [Slot.parse(slot) for slot in entries or ()]
            case AffordanceKind.PLACE:
                affordances.place = [Volume.parse(volume) for volume in entries or ()]
    if sum(slot.bbox is None for slot in affordances.sit) > 1:
        raise ValueError("at most one sit slot may leave its bbox to the build, give the others a bbox")
    for index, volume in enumerate(affordances.place):
        seat = next((i for i, slot in enumerate(affordances.sit) if volume.link is None and slot.bbox is not None and _footprints_overlap(volume.bbox[:2], slot.bbox[:2])), None)
        if seat is not None:
            raise ValueError(f"place volume {index} overlaps sit slot {seat}, seats take no items")
    return affordances


def unstructure_affordances(affordances: Affordances) -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {}
    if affordances.sit:
        result[str(AffordanceKind.SIT)] = [slot.unstructure() for slot in affordances.sit]
    if affordances.place:
        result[str(AffordanceKind.PLACE)] = [volume.unstructure() for volume in affordances.place]
    return result


@attrs.frozen
class AffordanceSlot:
    """A placed slot of one affordance kind, its bbox being the box that claims compare."""

    kind: AffordanceKind
    index: int
    bbox: Box
    facing: Facing

    @property
    def center(self) -> tuple[float, float]:
        (x_min, x_max), (y_min, y_max), _ = self.bbox
        return ((x_min + x_max) / 2, (y_min + y_max) / 2)

    def pose(self, rng: np.random.Generator) -> Pose:
        """Object-local pose at the box center facing one allowed yaw drawn from rng."""
        return Pose(Position(*self.center), self.facing.sample(rng))

    def overlaps(self, other: AffordanceSlot) -> bool:
        """Boxes overlap with positive volume, a box without a z range overlaps through all heights."""
        sides = 3 if has_z(self.bbox) and has_z(other.bbox) else 2
        return all(low < other_high and other_low < high for (low, high), (other_low, other_high) in zip(self.bbox[:sides], other.bbox[:sides], strict=True))

    def distance(self, xy: tuple[float, float]) -> float:
        """Distance in the object frame from a point to the box footprint, 0 inside."""
        (x_min, x_max), (y_min, y_max), _ = self.bbox
        x, y = xy
        return math.hypot(max(x_min - x, 0.0, x - x_max), max(y_min - y, 0.0, y - y_max))

    def rank(self, xy: tuple[float, float]) -> tuple[float, float]:
        """Sort key toward an object-frame point: footprint distance, ties going to the nearer box center."""
        return (self.distance(xy), math.dist(self.center, xy))


def placed_slots(affordances: Affordances | Mapping[str, Iterable[typing.Any]]) -> list[AffordanceSlot]:
    """Placed sit slots of an annotation's affordances block."""
    return [slot.placed(AffordanceKind.SIT, index) for index, slot in enumerate(structure_affordances(affordances).sit) if slot.bbox is not None]


def max_occupancy(slots: Sequence[AffordanceSlot]) -> int:
    """Most of the slots that can be occupied at once, no two of them overlapping."""
    if not slots:
        return 0
    first, rest = slots[0], slots[1:]
    return max(max_occupancy(rest), 1 + max_occupancy([slot for slot in rest if not slot.overlaps(first)]))


def conflicts(slots: Sequence[AffordanceSlot]) -> list[list[int]]:
    """Per slot, the indices of the other slots it overlaps."""
    return [[j for j, other in enumerate(slots) if j != i and slot.overlaps(other)] for i, slot in enumerate(slots)]


class SlotOccupied(ValueError):
    pass


@attrs.define
class AffordanceClaims:
    """Occupied slots of one placed object, no two of them overlapping."""

    slots: list[AffordanceSlot]
    _active: dict[tuple[AffordanceKind, int], AffordanceSlot] = attrs.field(factory=dict, init=False)

    @classmethod
    def parse(cls, affordances: Affordances | Mapping[str, Iterable[typing.Any]]) -> AffordanceClaims:
        """Claims over the placed slots of an annotation's affordances block."""
        return cls(placed_slots(affordances))

    def occupied(self) -> list[AffordanceSlot]:
        return list(self._active.values())

    def blocking(self, slot: AffordanceSlot) -> AffordanceSlot | None:
        return next((active for active in self._active.values() if active.overlaps(slot)), None)

    def available(self, kind: AffordanceKind | str | None = None) -> list[AffordanceSlot]:
        """Slots overlapping no occupied slot, of every kind when kind is None."""
        wanted = None if kind is None else affordance_kind(kind)
        return [slot for slot in self.slots if wanted in (None, slot.kind) and self.blocking(slot) is None]

    def closest(self, xy: tuple[float, float], kind: AffordanceKind | str | None = None) -> AffordanceSlot | None:
        """Available slot nearest to an object-frame point, ties going to the nearer box center."""
        return min(self.available(kind), key=lambda slot: slot.rank(xy), default=None)

    def claim(self, slot: AffordanceSlot) -> AffordanceSlot:
        if (blocker := self.blocking(slot)) is not None:
            raise SlotOccupied(f"{slot.kind} slot {slot.index} overlaps the occupied {blocker.kind} slot {blocker.index}")
        self._active[(slot.kind, slot.index)] = slot
        return slot

    def release(self, slot: AffordanceSlot) -> None:
        if self._active.pop((slot.kind, slot.index), None) is None:
            raise KeyError(f"{slot.kind} slot {slot.index} is not claimed")


DROP = 0.005
MARGIN = 0.01
TRIES = 32


@attrs.frozen
class PlacedVolume:
    """A built volume posed in the map frame: its bbox in the frame of pose, scaled with its object."""

    owner: str
    index: int
    pose: Pose
    bbox: Box
    facing: Facing | None = None

    def local(self, point: Position) -> Position:
        return self.pose.inverse() * point

    def distance(self, point: Position) -> float:
        """Map-frame distance in the volume plane from a point to the volume footprint, 0 inside."""
        local = self.local(point)
        (x_min, x_max), (y_min, y_max), _ = self.bbox
        return math.hypot(max(x_min - local.x, 0.0, local.x - x_max), max(y_min - local.y, 0.0, local.y - y_max))


def _scaled_box(box: Box, scale: Scale | None) -> Box:
    if scale is None:
        return box
    (x_min, x_max), (y_min, y_max), (z_min, z_max) = box
    return ((x_min * scale.x, x_max * scale.x), (y_min * scale.y, y_max * scale.y), (z_min * scale.z, z_max * scale.z))


def posed_volumes(owner: str, volumes: Sequence[Volume], pose: Pose, scale: Scale | None = None, link_poses: Mapping[str, Pose] | None = None) -> list[PlacedVolume]:
    """The built volumes of an object at pose, link volumes through their model-frame link poses."""
    placed = []
    for index, volume in enumerate(volumes):
        if not volume.built:
            continue
        frame = pose
        if volume.link is not None:
            if link_poses is None or volume.link not in link_poses:
                raise ValueError(f"{owner} place volume {index} names link {volume.link!r}, the object has links {sorted(link_poses or ())}")
            frame = pose * scaled(link_poses[volume.link], scale)
        placed.append(PlacedVolume(owner=owner, index=index, pose=frame, bbox=_scaled_box(volume.bbox, scale), facing=volume.facing))
    return placed


def _rotated(item: Box, yaw: float) -> Footprint:
    (x_min, x_max), (y_min, y_max), _ = item
    c, s = math.cos(yaw), math.sin(yaw)
    xs = [x * c - y * s for x in (x_min, x_max) for y in (y_min, y_max)]
    ys = [x * s + y * c for x in (x_min, x_max) for y in (y_min, y_max)]
    return (min(xs), max(xs)), (min(ys), max(ys))


@attrs.frozen
class Resting:
    """An item at rest in a volume: its box in its own frame, its pose in the volume frame and the item below it."""

    item: Box
    x: float
    y: float
    yaw: float
    floor: float
    below: Resting | None = None

    @property
    def top(self) -> float:
        return self.floor + self.item[2][1] - self.item[2][0]

    @property
    def footprint(self) -> Footprint:
        """Axis-aligned bounds of the turned item in the volume frame."""
        (x_min, x_max), (y_min, y_max) = _rotated(self.item, self.yaw)
        return (self.x + x_min, self.x + x_max), (self.y + y_min, self.y + y_max)

    @property
    def center(self) -> tuple[float, float]:
        (x_min, x_max), (y_min, y_max) = self.footprint
        return (x_min + x_max) / 2, (y_min + y_max) / 2

    def carries(self, xy: tuple[float, float]) -> bool:
        """Whether a volume-frame point lies on the turned item and on every item below it, at least MARGIN inside."""
        dx, dy = xy[0] - self.x, xy[1] - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        (x_min, x_max), (y_min, y_max), _ = self.item
        inside = x_min + MARGIN <= dx * c + dy * s <= x_max - MARGIN and y_min + MARGIN <= dy * c - dx * s <= y_max - MARGIN
        return inside and (self.below is None or self.below.carries(xy))


def place(volume: PlacedVolume, item: Box, occupied: Sequence[Resting], rng: np.random.Generator, tries: int = TRIES) -> tuple[Pose, Resting] | None:
    """Map-frame pose of an item with object-frame bbox item resting in the volume, and the item at rest, None when it does not fit."""
    (x_min, x_max), (y_min, y_max), (floor, ceiling) = volume.bbox
    for _ in range(tries):
        yaw = volume.facing.sample(rng).to_yaw() if volume.facing is not None else float(rng.uniform(-math.pi, math.pi))
        (rx_min, rx_max), (ry_min, ry_max) = _rotated(item, yaw)
        low_x, high_x = x_min - rx_min + MARGIN, x_max - rx_max - MARGIN
        low_y, high_y = y_min - ry_min + MARGIN, y_max - ry_max - MARGIN
        if low_x > high_x or low_y > high_y:
            continue
        resting = Resting(item, float(rng.uniform(low_x, high_x)), float(rng.uniform(low_y, high_y)), yaw, floor)
        under = [other for other in occupied if _footprints_overlap(resting.footprint, other.footprint)]
        if under:
            below = max(under, key=lambda other: other.top)
            if not below.carries(resting.center):
                continue
            resting = attrs.evolve(resting, floor=below.top, below=below)
        if resting.top > ceiling:
            continue
        local = Pose(Position(resting.x, resting.y, resting.floor - item[2][0] + DROP), Orientation.from_yaw(yaw))
        return volume.pose * local, resting
    return None
