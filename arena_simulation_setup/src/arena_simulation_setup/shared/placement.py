"""Authoring-time placement instructions, resolved against live anchors at reset."""

from __future__ import annotations

from collections.abc import Mapping

import attrs
import numpy as np
from typing_extensions import Self

from arena_simulation_setup.utils.cattrs import Parseable, Serializable
from arena_simulation_setup.utils.geometry import Orientation, Pose, Position

MAP_FRAME = 'map'
ANCHOR_KINDS = ('map', 'robot', 'object', 'zone')

DeltaRange = tuple[float, float]


def _anchor(value: object) -> str:
    """Validate an anchor reference: `map`, `robot`, `robot:<name>`,
    `object:<name>` or `zone:<name>`."""
    text = str(value).strip()
    kind, sep, name = text.partition(':')
    if kind not in ANCHOR_KINDS:
        raise ValueError(f'place.anchor must be one of {ANCHOR_KINDS} or <kind>:<name>, got {text!r}')
    if kind == 'map':
        if sep:
            raise ValueError(f'place.anchor {text!r}: map takes no name')
    elif kind == 'robot':
        if sep and not name:
            raise ValueError(f'place.anchor {text!r}: robot name is empty')
    elif not name:
        raise ValueError(f'place.anchor {text!r}: {kind} needs a name')
    return text


def _number(value: object, field: str) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    raise ValueError(f'place.{field} must be a number, got {value!r}')


def _delta_range(value: object, field: str) -> DeltaRange:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'place.{field} must be [low, high], got {value!r}')
    low, high = (float(item) for item in value)
    if low > high:
        raise ValueError(f'place.{field} range is [{low}, {high}], expected low <= high')
    return low, high


def _x_spread(value: object) -> DeltaRange:
    return _delta_range(value, 'x_spread')


def _y_spread(value: object) -> DeltaRange:
    return _delta_range(value, 'y_spread')


def _z_spread(value: object) -> DeltaRange:
    return _delta_range(value, 'z_spread')


def _yaw(value: object) -> float:
    return _number(value, 'yaw')


def _yaw_spread(value: object) -> DeltaRange:
    return _delta_range(value, 'yaw_spread')


def _nonzero(position: Position) -> bool:
    return position.x != 0.0 or position.y != 0.0 or position.z != 0.0


def _short_position(position: Position) -> list[float]:
    return [position.x, position.y] if position.z == 0.0 else [position.x, position.y, position.z]


def _position(value: object, field: str) -> Position:
    if isinstance(value, Position):
        return value
    if isinstance(value, Mapping):
        if not {'x', 'y'} <= set(value) or not set(value) <= {'x', 'y', 'z'}:
            raise ValueError(f'place.{field} must be [x, y], [x, y, z] or {{x, y[, z]}}, got {value!r}')
        return Position(x=value['x'], y=value['y'], z=value.get('z', 0.0))
    if isinstance(value, (list, tuple)) and len(value) in (2, 3):
        return Position.parse(value)
    raise ValueError(f'place.{field} must be [x, y], [x, y, z] or {{x, y[, z]}}, got {value!r}')


def _offset(value: object) -> Position:
    return _position(value, 'offset')


def _sample(rng: np.random.Generator, bounds: DeltaRange) -> float:
    low, high = bounds
    return 0.0 if low == high else float(rng.uniform(low, high))


@attrs.define(kw_only=True)
class PlacementSpec(Parseable, Serializable):
    """How an object's map-frame start pose is derived at reset.

    The parser only validates the instruction. The task layer resolves it after
    `reset_robots`, against the live robot starts, the already resolved objects
    and the world's zones.

    `anchor` is `map`, `robot` (the sole robot), `robot:<name>`, `object:<name>`
    or `zone:<name>`. `offset` is the nominal displacement in the anchor's frame.
    Each `_spread` is a delta range around its nominal; `[0, 0]` means
    deterministic. `yaw` is in radians and relative to the anchor's yaw.
    """

    anchor: str = attrs.field(default='map', converter=_anchor)
    offset: Position = attrs.field(factory=lambda: Position(0.0, 0.0, 0.0), converter=_offset)
    x_spread: DeltaRange = attrs.field(default=(0.0, 0.0), converter=_x_spread)
    y_spread: DeltaRange = attrs.field(default=(0.0, 0.0), converter=_y_spread)
    z_spread: DeltaRange = attrs.field(default=(0.0, 0.0), converter=_z_spread)
    yaw: float = attrs.field(default=0.0, converter=_yaw)
    yaw_spread: DeltaRange = attrs.field(default=(0.0, 0.0), converter=_yaw_spread)

    @classmethod
    def parse(cls, value: object) -> Self:
        if not isinstance(value, Mapping):
            raise TypeError(f'place must be a mapping, got {value!r}')
        unknown = set(value) - {field.name for field in attrs.fields(cls)}
        if unknown:
            raise ValueError(f'place has unknown keys {sorted(unknown)}')
        return cls(
            anchor=_anchor(value.get('anchor', 'map')),
            offset=_offset(value.get('offset', [0.0, 0.0])),
            x_spread=_x_spread(value.get('x_spread', [0.0, 0.0])),
            y_spread=_y_spread(value.get('y_spread', [0.0, 0.0])),
            z_spread=_z_spread(value.get('z_spread', [0.0, 0.0])),
            yaw=_yaw(value.get('yaw', 0.0)),
            yaw_spread=_yaw_spread(value.get('yaw_spread', [0.0, 0.0])),
        )

    def resolve(self, anchor: Pose, rng: np.random.Generator) -> Pose:
        """The map-frame pose this instruction asks for, relative to the anchor's map-frame pose.

        Samples x, y, z, yaw in that order. A spread of [0, 0] consumes no RNG,
        so a deterministic spec has a stable stream.
        """
        offset = Position(
            self.offset.x + _sample(rng, self.x_spread),
            self.offset.y + _sample(rng, self.y_spread),
            self.offset.z + _sample(rng, self.z_spread),
        )
        yaw = self.yaw + _sample(rng, self.yaw_spread)
        return anchor * Pose(position=offset, orientation=Orientation.from_yaw(yaw))

    def serialize(self) -> dict:
        result: dict[str, object] = {}
        if self.anchor != 'map':
            result['anchor'] = self.anchor
        if _nonzero(self.offset):
            result['offset'] = _short_position(self.offset)
        for name in ('x_spread', 'y_spread', 'z_spread'):
            low, high = getattr(self, name)
            if low != 0.0 or high != 0.0:
                result[name] = [low, high]
        if self.yaw != 0.0:
            result['yaw'] = self.yaw
        if self.yaw_spread != (0.0, 0.0):
            result['yaw_spread'] = list(self.yaw_spread)
        return result
