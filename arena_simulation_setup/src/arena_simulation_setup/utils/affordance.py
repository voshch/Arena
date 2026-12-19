"""Affordance slots and placement volumes of placed objects, the claims that keep overlapping slots from being occupied together, and item placement in volumes."""

from __future__ import annotations

import enum
import math
import typing
from collections.abc import Iterable, Mapping, Sequence

import attrs
import numpy as np
import shapely
import shapely.affinity

from arena_simulation_setup.utils.geometry import Facing, Orientation, Pose, Position, Scale, scaled

Side = tuple[float, float]
Footprint = tuple[Side, Side]
Box = tuple[Side, Side, Side]
Point = tuple[float, float]
Polygon = tuple[Point, ...]

CIRCLE_SIDES = 24
_EPS = 1e-9


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def polygon_area(polygon: Sequence[Point]) -> float:
    """Signed area, positive for counterclockwise vertices."""
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(polygon, [*polygon[1:], polygon[0]], strict=True)) / 2


def rectangle(footprint: Footprint) -> Polygon:
    """Counterclockwise corners of a ((x_min, x_max), (y_min, y_max)) footprint."""
    (x_min, x_max), (y_min, y_max) = footprint
    return ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max))


def polygon_bounds(polygon: Sequence[Point]) -> Footprint:
    xs, ys = [x for x, _ in polygon], [y for _, y in polygon]
    return (min(xs), max(xs)), (min(ys), max(ys))


def circle_polygon(center: Sequence[float], radius: float) -> Polygon:
    """The counterclockwise 24-gon inscribed in a circle."""
    x, y = (float(value) for value in center)
    return tuple((x + radius * math.cos(2 * math.pi * k / CIRCLE_SIDES), y + radius * math.sin(2 * math.pi * k / CIRCLE_SIDES)) for k in range(CIRCLE_SIDES))


def _ring(value: Iterable[Iterable[float]]) -> Polygon:
    """Vertices without repeated or collinear ones."""
    points = [typing.cast(Point, tuple(float(coordinate) for coordinate in point)) for point in value]
    if any(len(point) != 2 for point in points):
        raise ValueError(f"polygon vertices are [x, y], got {[list(point) for point in points]}")
    ring = [point for index, point in enumerate(points) if math.dist(point, points[index - 1]) > _EPS]
    changed = True
    while changed and len(ring) > 3:
        changed = False
        for index in range(len(ring)):
            if abs(_cross(ring[index - 1], ring[index], ring[(index + 1) % len(ring)])) <= _EPS:
                ring.pop(index)
                changed = True
                break
    if len(ring) < 3:
        raise ValueError(f"polygon needs three or more vertices enclosing an area, got {[list(point) for point in points]}")
    return tuple(ring)


def _oriented(ring: Polygon, counterclockwise: bool) -> Polygon:
    return ring if (polygon_area(ring) >= 0) == counterclockwise else ring[::-1]


def _outline(value: Iterable[Iterable[float]] | None) -> Polygon | None:
    return None if value is None else _oriented(_ring(value), True)


def _outlines(value: Iterable[Iterable[Iterable[float]]]) -> tuple[Polygon, ...]:
    return tuple(_oriented(_ring(hole), False) for hole in value)


def _checked(shape: shapely.Geometry) -> shapely.Polygon:
    if not isinstance(shape, shapely.Polygon):
        raise ValueError(f"volume footprint must be one polygon, got {type(shape).__name__}")
    if shape.is_empty or shape.convex_hull.area <= _EPS:
        raise ValueError(f"polygon needs three or more vertices enclosing an area, got {shapely.to_wkt(shape, rounding_precision=6)}")
    if not shape.is_valid:
        raise ValueError(f"polygon edges cross each other or a hole leaves it ({shapely.is_valid_reason(shape)}), got {shapely.to_wkt(shape, rounding_precision=6)}")
    return shape


def _shape(polygon: Iterable[Iterable[float]], holes: Iterable[Iterable[Iterable[float]]] = ()) -> shapely.Polygon:
    shell = [typing.cast(Point, tuple(float(coordinate) for coordinate in point)) for point in polygon]
    rings = [[typing.cast(Point, tuple(float(coordinate) for coordinate in point)) for point in hole] for hole in holes]
    if any(len(point) != 2 for ring in (shell, *rings) for point in ring):
        raise ValueError(f"polygon vertices are [x, y], got {[list(point) for point in shell]}")
    if any(len(ring) < 3 for ring in (shell, *rings)):
        raise ValueError(f"polygon needs three or more vertices enclosing an area, got {[list(point) for point in shell]}")
    return shapely.Polygon(shell, rings)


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
    """A volume bbox from [[x_min, x_max], [y_min, y_max]] with an optional [floor, ceiling], a null ceiling open to infinity, zero-height without heights, as a built Box of an unbuilt volume carries them."""
    if isinstance(value, tuple) and len(value) == 3 and tuple(value[2]) == (0.0, 0.0):
        value = value[:2]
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


def _heights(value: Iterable[float | None] | None) -> Side:
    if value is None:
        return (0.0, 0.0)
    floor, ceiling = (*value,) if isinstance(value, Sequence) and len(value) == 2 else (None, None)
    if floor is None:
        raise ValueError(f"volume z must be [floor, ceiling] with a null ceiling for an open top, got {value}")
    top = math.inf if ceiling is None else float(ceiling)
    if not top > float(floor):
        raise ValueError(f"volume z needs ceiling > floor or a null ceiling, got {value}")
    return (float(floor), top)


VOLUME_KEYS = ("bbox", "polygon", "holes", "circle", "z", "yaw", "link", "access")


@attrs.define
class Volume:
    """Free prism in the object frame or a link's frame that items rest in: a possibly concave footprint with holes over its bbox's z range, open-top when the ceiling is infinite, unbuilt without heights. polygon is None for the bbox rectangle, circle (x, y, r) names the circle a 24-gon polygon is inscribed in."""

    bbox: Box = attrs.field(converter=volume_box)
    facing: Facing | None = attrs.field(default=None, converter=_optional_facing)
    link: str | None = None
    access: tuple[str, ...] = attrs.field(default=(), converter=_access)
    polygon: Polygon | None = attrs.field(default=None, converter=_outline)
    holes: tuple[Polygon, ...] = attrs.field(default=(), converter=_outlines)
    circle: tuple[float, float, float] | None = None

    def __attrs_post_init__(self) -> None:
        if self.polygon is None:
            if self.holes:
                raise ValueError(f"volume holes need a polygon, got {[list(hole) for hole in self.holes]}")
            return
        bounds = _checked(self.footprint).bounds
        if not all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(bounds, (self.bbox[0][0], self.bbox[1][0], self.bbox[0][1], self.bbox[1][1]), strict=True)):
            raise ValueError(f"volume bbox {self.bbox[:2]} must bound its polygon {self.polygon}")

    @classmethod
    def region(cls, footprint: shapely.Polygon, heights: Side | None = None, **fields: typing.Any) -> Volume:
        """A volume over a shapely polygon, concave and with holes, unbuilt without heights."""
        _checked(footprint)
        exterior = _oriented(_ring(footprint.exterior.coords[:-1]), True)
        holes = tuple(_oriented(_ring(hole.coords[:-1]), False) for hole in footprint.interiors)
        bounds = polygon_bounds(exterior)
        plain = not holes and len(exterior) == 4 and set(exterior) == set(rectangle(bounds))
        z = (0.0, 0.0) if heights is None else heights
        return cls(bbox=(*bounds, z), polygon=None if plain else exterior, holes=holes, **fields)

    @classmethod
    def cylinder(cls, center: Sequence[float], radius: float, heights: Side | None = None, **fields: typing.Any) -> Volume:
        """A volume over the 24-gon inscribed in a circle, written back as the circle."""
        x, y = (float(value) for value in center)
        volume = cls.region(shapely.Polygon(circle_polygon((x, y), radius)), heights, **fields)
        return attrs.evolve(volume, circle=(x, y, float(radius)))

    def expanded(self) -> Volume:
        """This volume with a circle written as its 24-gon."""
        return attrs.evolve(self, circle=None)

    @property
    def corners(self) -> Polygon:
        """Counterclockwise corners of the footprint exterior."""
        return self.polygon if self.polygon is not None else rectangle(self.bbox[:2])

    @property
    def footprint(self) -> shapely.Polygon:
        return shapely.Polygon(self.corners, self.holes)

    @property
    def built(self) -> bool:
        return has_z(self.bbox)

    @property
    def open_top(self) -> bool:
        return math.isinf(self.bbox[2][1])

    @classmethod
    def parse(cls, value: Volume | Mapping[str, typing.Any]) -> Volume:
        """The volume of an annotation entry: one bbox, polygon (concave, with holes) or circle, with optional z, yaw, link and access."""
        if isinstance(value, Volume):
            return value
        if not isinstance(value, Mapping):
            raise ValueError(f"volume must be a mapping with a bbox, polygon or circle, got {value!r}")
        if unknown := sorted(set(value) - set(VOLUME_KEYS)):
            raise ValueError(f"volume keys are {', '.join(VOLUME_KEYS)}, got unknown {', '.join(unknown)}")
        shapes = [key for key in ("bbox", "polygon", "circle") if key in value]
        if len(shapes) != 1:
            raise ValueError(f"volume needs exactly one of bbox, polygon or circle, got {value!r}")
        if "holes" in value and shapes != ["polygon"]:
            raise ValueError(f"volume holes go with polygon, got {value!r}")
        fields: dict[str, typing.Any] = {"facing": value.get("yaw"), "link": value.get("link"), "access": value.get("access")}
        if shapes == ["bbox"]:
            if "z" in value:
                raise ValueError(f"a bbox volume gives its heights as the third bbox side, z goes with polygon and circle, got {value!r}")
            return cls(bbox=value["bbox"], **fields)
        heights = None if value.get("z") is None else _heights(value["z"])
        if shapes == ["circle"]:
            circle = value["circle"]
            if not isinstance(circle, Mapping) or set(circle) != {"center", "r"} or len(circle["center"]) != 2 or not float(circle["r"]) > 0:
                raise ValueError(f"volume circle is {{center: [x, y], r: radius > 0}}, got {circle!r}")
            return cls.cylinder(circle["center"], float(circle["r"]), heights, **fields)
        return cls.region(_shape(value["polygon"], value.get("holes") or ()), heights, **fields)

    def unstructure(self) -> dict[str, object]:
        (x_min, x_max), (y_min, y_max), (floor, ceiling) = self.bbox
        heights: list[float | None] = [floor, None if self.open_top else ceiling]
        result: dict[str, object]
        if self.polygon is None:
            bbox: list[list[float | None]] = [[x_min, x_max], [y_min, y_max]]
            if self.built:
                bbox.append(heights)
            result = {"bbox": bbox}
        else:
            if self.circle is not None:
                result = {"circle": {"center": [self.circle[0], self.circle[1]], "r": self.circle[2]}}
            else:
                result = {"polygon": [list(corner) for corner in self.polygon]}
                if self.holes:
                    result["holes"] = [[list(corner) for corner in hole] for hole in self.holes]
            if self.built:
                result["z"] = heights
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


def _overlap(footprint: shapely.Polygon, other: Polygon) -> bool:
    return footprint.intersection(shapely.Polygon(other)).area > _EPS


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
        seat = next((i for i, slot in enumerate(affordances.sit) if volume.link is None and slot.bbox is not None and _overlap(volume.footprint, rectangle(slot.bbox[:2]))), None)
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
        if has_z(self.bbox) and has_z(other.bbox) and not (self.bbox[2][0] < other.bbox[2][1] and other.bbox[2][0] < self.bbox[2][1]):
            return False
        return _overlap(shapely.Polygon(rectangle(self.bbox[:2])), rectangle(other.bbox[:2]))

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
    """A built volume posed in the map frame: its bbox, exterior corners and holes in the frame of pose, scaled with its object, polygon None for the bbox rectangle."""

    owner: str
    index: int
    pose: Pose
    bbox: Box
    facing: Facing | None = None
    polygon: Polygon | None = None
    holes: tuple[Polygon, ...] = ()

    @property
    def corners(self) -> Polygon:
        return self.polygon if self.polygon is not None else rectangle(self.bbox[:2])

    @property
    def footprint(self) -> shapely.Polygon:
        return shapely.Polygon(self.corners, self.holes)

    def local(self, point: Position) -> Position:
        return self.pose.inverse() * point

    def distance(self, point: Position) -> float:
        """Map-frame distance in the volume plane from a point to the volume footprint, 0 inside."""
        local = self.local(point)
        return self.footprint.distance(shapely.Point(local.x, local.y))


def _scaled_box(box: Box, scale: Scale | None) -> Box:
    if scale is None:
        return box
    (x_min, x_max), (y_min, y_max), (z_min, z_max) = box
    return ((x_min * scale.x, x_max * scale.x), (y_min * scale.y, y_max * scale.y), (z_min * scale.z, z_max * scale.z))


def _scaled_ring(ring: Polygon, scale: Scale) -> Polygon:
    corners = tuple((x * scale.x, y * scale.y) for x, y in ring)
    return corners if scale.x * scale.y > 0 else corners[::-1]


def _scaled_polygon(polygon: Polygon | None, holes: tuple[Polygon, ...], scale: Scale | None) -> tuple[Polygon | None, tuple[Polygon, ...]]:
    if polygon is None or scale is None:
        return polygon, holes
    return _scaled_ring(polygon, scale), tuple(_scaled_ring(hole, scale) for hole in holes)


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
        polygon, holes = _scaled_polygon(volume.polygon, volume.holes, scale)
        placed.append(PlacedVolume(owner=owner, index=index, pose=frame, bbox=_scaled_box(volume.bbox, scale), facing=volume.facing, polygon=polygon, holes=holes))
    return placed


def _turned(item: Box, yaw: float) -> Polygon:
    c, s = math.cos(yaw), math.sin(yaw)
    return tuple((x * c - y * s, x * s + y * c) for x, y in rectangle(item[:2]))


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
    def corners(self) -> Polygon:
        """Corners of the turned item in the volume frame."""
        return tuple((self.x + x, self.y + y) for x, y in _turned(self.item, self.yaw))

    @property
    def footprint(self) -> Footprint:
        """Axis-aligned bounds of the turned item in the volume frame."""
        return polygon_bounds(self.corners)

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


def _triangles(region: shapely.Geometry) -> list[tuple[Point, Point, Point]]:
    parts = [part for part in shapely.get_parts(region) if isinstance(part, shapely.Polygon) and part.area > _EPS]
    triangles = [triangle for part in parts for triangle in shapely.get_parts(shapely.constrained_delaunay_triangles(part))]
    return [typing.cast(tuple[Point, Point, Point], tuple(triangle.exterior.coords[:3])) for triangle in triangles]


def _origins(inner: shapely.Polygon, turned: Polygon) -> list[tuple[Point, Point, Point]]:
    region: shapely.Geometry = inner
    for x, y in turned:
        region = region.intersection(shapely.affinity.translate(inner, -x, -y))
        if region.is_empty or region.area <= _EPS:
            return []
    return _triangles(region)


def _sample(triangles: Sequence[tuple[Point, Point, Point]], rng: np.random.Generator) -> Point:
    areas = np.array([abs(_cross(*triangle)) for triangle in triangles])
    a, b, c = triangles[int(rng.choice(len(triangles), p=areas / areas.sum()))]
    u, v = (float(value) for value in rng.random(2))
    if u + v > 1:
        u, v = 1 - u, 1 - v
    return (a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]), a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]))


def place(volume: PlacedVolume, item: Box, occupied: Sequence[Resting], rng: np.random.Generator, tries: int = TRIES) -> tuple[Pose, Resting] | None:
    """Map-frame pose of an item with object-frame bbox item resting in the volume, and the item at rest, None when it does not fit: per try a yaw and an origin drawn uniformly over the origins that keep the turned item MARGIN inside the footprint."""
    floor, ceiling = volume.bbox[2]
    inner = volume.footprint.buffer(-MARGIN, join_style="mitre")
    if inner.is_empty:
        return None
    limit = inner.buffer(_EPS, join_style="mitre")
    for _ in range(tries):
        yaw = volume.facing.sample(rng).to_yaw() if volume.facing is not None else float(rng.uniform(-math.pi, math.pi))
        triangles = _origins(inner, _turned(item, yaw))
        if not triangles:
            continue
        x, y = _sample(triangles, rng)
        resting = Resting(item, x, y, yaw, floor)
        if not limit.covers(shapely.Polygon(resting.corners)):
            continue
        under = [other for other in occupied if shapely.Polygon(resting.corners).intersection(shapely.Polygon(other.corners)).area > _EPS]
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
