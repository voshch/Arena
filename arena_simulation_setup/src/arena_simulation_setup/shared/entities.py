from __future__ import annotations

import typing
from collections.abc import Mapping
from pathlib import Path
from types import NotImplementedType
from typing import TYPE_CHECKING, Union

import attrs
import cattrs
from typing_extensions import Self

from arena_simulation_setup.tree.assets.Human import HumanIdentifier
from arena_simulation_setup.tree.assets.Object import ObjectIdentifier
from arena_simulation_setup.utils.articulation import FAMILIES, WRITABLE_FAMILIES
from arena_simulation_setup.utils.cattrs import (
    ArenaConverter,
    Parseable,
    Serializable,
    converter,
)
from arena_simulation_setup.utils.geometry import Pose, Position, Scale, Vector3
from arena_simulation_setup.utils.resolution import resolve_zone_point

from .light_state import ObjectLightSettings
from .placement import MAP_FRAME, PlacementSpec
from .track import Stay, parse_stays

if TYPE_CHECKING:
    import geometry_msgs.msg
    import shapely

    from arena_simulation_setup.utils.affordance import AffordanceSlot, PlacedVolume


_WAYPOINT_SOURCES = ('zone', 'elevator')
_WAYPOINT_KEYS = frozenset({'x', 'y', 'z', *_WAYPOINT_SOURCES, 'level', 'dwell'})


def _resolve_elevator_point(name: str) -> Position:
    """A point in the named elevator's cabin, `<level_id>.<name>` accepted."""
    try:
        return resolve_zone_point(name)
    except ValueError:
        if '.' not in name:
            raise
        return resolve_zone_point(name.split('.', 1)[1])


@attrs.define(auto_attribs=True, kw_only=True)
class Waypoint(Position):
    level: str = ''
    zone: str = ''
    dwell: float = attrs.field(default=0.0, converter=float, validator=attrs.validators.ge(0.0))
    elevator: str | None = None

    @property
    def position(self) -> Position:
        return self

    @position.setter
    def position(self, value: Position) -> None:
        self.x = value.x
        self.y = value.y
        self.z = value.z

    @classmethod
    def parse(cls, value: Union[geometry_msgs.msg.Point, Position, Mapping, str, typing.Sequence[float]]) -> Self:
        return cls.from_any(value)

    @classmethod
    def from_any(cls, obj: Union[geometry_msgs.msg.Point, Position, Mapping, str, typing.Sequence[float]]) -> Self:
        """A waypoint from a zone name, a position, `[x, y[, z]]` or a mapping with x/y, zone or elevator."""
        if isinstance(obj, str):
            return cls.from_position(pos=resolve_zone_point(obj), zone=obj)
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, Position):
            return cls.from_position(pos=obj)
        if isinstance(obj, Mapping):
            unknown = set(obj) - _WAYPOINT_KEYS
            if unknown:
                raise ValueError(f'waypoint has unknown keys {sorted(unknown)}')
            sources = [key for key in _WAYPOINT_SOURCES if key in obj] + (['x/y'] if {'x', 'y'} & set(obj) else [])
            if len(sources) != 1:
                raise ValueError(f'waypoint needs exactly one of zone, elevator or x/y, got {dict(obj)!r}')
            zone = ''
            elevator = None
            if 'zone' in obj:
                zone = str(obj['zone'])
                pos = resolve_zone_point(zone)
            elif 'elevator' in obj:
                elevator = str(obj['elevator'])
                pos = _resolve_elevator_point(elevator)
            else:
                pos = Position.parse({k: obj[k] for k in ('x', 'y', 'z') if k in obj})
            return cls(x=pos.x, y=pos.y, z=pos.z, level=str(obj.get('level', '')), zone=zone, dwell=obj.get('dwell', 0.0), elevator=elevator)
        return cls.from_position(pos=Position.parse(obj))

    @classmethod
    def from_position(cls, pos: Position, level: str = '', zone: str = '') -> Self:
        return cls(x=pos.x, y=pos.y, z=pos.z, level=level, zone=zone)

    def _moved(self, pos: Position) -> Waypoint:
        return attrs.evolve(self, x=pos.x, y=pos.y, z=pos.z)

    def __add__(self, other: Vector3) -> Waypoint | NotImplementedType:
        if isinstance(other, Position):
            return self._moved(Position(x=self.x + other.x, y=self.y + other.y, z=self.z + other.z))
        return NotImplemented

    def __radd__(self, other: Position) -> Waypoint | NotImplementedType:
        if isinstance(other, Position):
            return self._moved(other + Position(x=self.x, y=self.y, z=self.z))
        return NotImplemented


@attrs.define(kw_only=True)
class Named(Parseable, Serializable):
    name: str
    extra: dict = attrs.field(factory=dict, eq=False)

    @property
    def sim_path(self) -> str:
        return self.extra.get('sim_path', self.name)

    @sim_path.setter
    def sim_path(self, value: str) -> None:
        self.extra['sim_path'] = str(value)

    @property
    def placement_zone(self) -> str:
        """The zone name a parsed `pose` or `position` was sampled from, its point then lies in the map frame."""
        return self.extra.get('placement_zone', '')

    @classmethod
    def parse(cls, value: dict) -> Self:
        if not isinstance(value, Mapping):
            raise TypeError(f'{cls.__name__} must be a mapping, got {value!r}')
        unknown = set(value) - {field.name for field in attrs.fields(cls)} | ({'extra'} & set(value))
        if unknown:
            raise ValueError(f"{cls.__name__.lower()} {value.get('name')!r} has unknown keys {sorted(unknown)}")
        result = ArenaConverter.current().structure_attrs_fromdict(dict(value), cls)
        zones = [value[key] for key in ('pose', 'position') if isinstance(value.get(key), str)]
        if zones:
            result.extra['placement_zone'] = zones[0]
        return result

    def serialize(self) -> dict:
        result = cattrs.gen.make_dict_unstructure_fn(type(self), converter, _cattrs_omit_if_default=True)(self)
        result.pop('extra', None)
        return result


@attrs.define(kw_only=True)
class ObjectDefinition(Named):
    """Everything an object is before it has a pose: identity, asset and placement metadata."""

    model: ObjectIdentifier = attrs.field(converter=ObjectIdentifier.converter)
    level: str = ''
    included_from: Path | None = attrs.field(default=None, repr=False)

    @classmethod
    def parse(cls, value: dict) -> Self:
        if isinstance(value, Mapping) and 'included_from' in value:
            raise ValueError(f"{cls.__name__.lower()} {value.get('name')!r} has unknown keys ['included_from']")
        return super().parse(value)


@attrs.define(kw_only=True)
class Entity(ObjectDefinition):
    pose: Pose = attrs.field(converter=Pose.converter)


HUMANSIM_OBJECT_KEYS = frozenset({'type', 'capacity', 'satisfies', 'interaction_radius', 'formation', 'seats'})


def _humansim_object(value: Mapping[str, object] | None) -> dict:
    value = dict(value or {})
    unknown = set(value) - HUMANSIM_OBJECT_KEYS
    if unknown:
        raise ValueError(f'humansim block has unknown keys {sorted(unknown)}, expected some of {sorted(HUMANSIM_OBJECT_KEYS)}')
    return value


JointValue = float | str
Joints = str | float | dict[str, JointValue] | dict[str, dict[str, JointValue]] | None
JOINTS_FORMS = f'a state name, an openness in [0, 1], a mapping of joint names to values or state names, or a mapping of families ({", ".join(WRITABLE_FAMILIES)}) to mappings of their joints to fractions, detent names or values'


def _joint_value(joint: object, position: object) -> JointValue:
    if isinstance(position, str):
        return position
    if isinstance(position, (int, float)) and not isinstance(position, bool):
        return float(position)
    raise ValueError(f'joint {joint!r} takes a number or a state name, got {position!r}')


def _joints(value: object) -> Joints:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f'joints as a number is an openness in [0, 1], got {value!r}')
        return float(value)
    if not isinstance(value, Mapping):
        raise ValueError(f'joints must be {JOINTS_FORMS}, got {value!r}')
    families = {str(key) for key in value} & set(FAMILIES)
    if families and len(families) != len(value):
        raise ValueError(f'joints mixes family keys {sorted(families)} with joint names, use one or the other: {JOINTS_FORMS}')
    if not families:
        return {str(joint): _joint_value(joint, position) for joint, position in value.items()}
    joints: dict[str, dict[str, JointValue]] = {}
    for family, members in value.items():
        if not isinstance(members, Mapping):
            raise ValueError(f'joints family {family} maps its joints to fractions, detent names or values, got {members!r}')
        joints[str(family)] = {str(joint): _joint_value(joint, position) for joint, position in members.items()}
    return joints


def _index(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'volume is a non-negative index, got {value!r}')
    return value


def _standing(value: Mapping) -> dict:
    """The raw object with a bare YAML `on` key restored, refused unless it gives a pose or stands on another object."""
    result = {'on' if key is True else key: item for key, item in value.items()}
    name = result.get('name')
    _index(result.get('volume'))
    if result.get('on') is None:
        if 'volume' in result:
            raise ValueError(f'object {name!r} gives volume without on')
        if 'pose' not in result:
            raise ValueError(f'object {name!r} needs a pose or an on')
    elif 'pose' in result:
        raise ValueError(f'object {name!r} takes on or pose, not both')
    return result


@attrs.define(slots=False)
class SpawnProperties:
    """Optional values applied when the object is spawned. Fields only, no behaviour."""

    scale: Scale | None = None
    light: ObjectLightSettings | None = None
    humansim: dict = attrs.field(factory=dict, converter=_humansim_object)
    joints: Joints = attrs.field(default=None, converter=_joints)
    interest: bool = False


@attrs.define
class Obstacle(SpawnProperties, Entity):
    pose: Pose = attrs.field(converter=Pose.converter, factory=Pose, kw_only=True)
    on: str | None = attrs.field(default=None, kw_only=True)
    volume: int | None = attrs.field(default=None, converter=_index, kw_only=True)

    def __attrs_post_init__(self) -> None:
        if self.on is not None and (not isinstance(self.on, str) or not self.on):
            raise ValueError(f'object {self.name!r} on names the object it stands on, got {self.on!r}')
        if self.volume is not None and self.on is None:
            raise ValueError(f'object {self.name!r} gives volume {self.volume} without on')

    @classmethod
    def parse(cls, value: dict) -> Self:
        return super().parse(_standing(value) if isinstance(value, Mapping) else value)

    def serialize(self) -> dict:
        result = super().serialize()
        if self.on is None:
            result['pose'] = converter.unstructure(self.pose)
        return result

    async def _corners(self) -> list[Position] | None:
        try:
            view = await self.model.resolve()
        except FileNotFoundError:
            return None
        if view.extent is None:
            return None
        return [self.pose * Position(x, y, z) for x in view.extent[0] for y in view.extent[1] for z in view.extent[2]]

    async def footprint(self) -> shapely.Polygon | None:
        """Map-frame 2D footprint of the asset's annotated box through the full pose, None when unannotated."""
        import shapely

        corners = await self._corners()
        if corners is None:
            return None
        hull = shapely.MultiPoint([(corner.x, corner.y) for corner in corners]).convex_hull
        if isinstance(hull, shapely.Polygon):
            return hull
        return shapely.Polygon([(corners[i].x, corners[i].y) for i in (0, 2, 6, 4)])

    async def span(self) -> tuple[float, float] | None:
        """Map-frame z range of the asset's annotated box through the full pose, None when unannotated."""
        corners = await self._corners()
        if corners is None:
            return None
        return min(corner.z for corner in corners), max(corner.z for corner in corners)

    async def affordance_slots(self) -> list[AffordanceSlot]:
        """Placed affordance slots of the asset in the obstacle-local frame, empty when unannotated."""
        try:
            view = await self.model.resolve()
        except FileNotFoundError:
            return []
        return view.affordances

    async def placed_volumes(self) -> list[PlacedVolume]:
        """Built place volumes of the asset posed in the obstacle's frame, link volumes at the joint values the obstacle starts from."""
        from arena_simulation_setup.utils.affordance import posed_volumes

        try:
            view = await self.model.resolve()
        except FileNotFoundError:
            return []
        volumes = view.volumes
        link_poses = None
        if any(volume.link is not None for volume in volumes) and view.articulation is not None:
            link_poses = view.articulation.link_poses(view.articulation.resolve(self.joints))
        return posed_volumes(self.name, volumes, self.pose, self.scale, link_poses)


@attrs.define
class ObstacleSpec(SpawnProperties, ObjectDefinition):
    """An authoring object whose pose comes from a `place` instruction at reset."""

    place: PlacementSpec = attrs.field(kw_only=True)

    @classmethod
    def check_placement_keys(cls, value: Mapping) -> None:
        """Refuse the inline pose keys and level a `place` instruction replaces."""
        for key in ('pose', 'position', 'pos'):
            if key in value:
                raise ValueError(f"placed object {value.get('name')!r} takes `place`, not {key!r}")
        if 'level' in value:
            raise ValueError(f"placed object {value.get('name')!r} takes no level; `place` resolves in the map frame")

    @classmethod
    def parse(cls, value: dict) -> Self:
        if isinstance(value, Mapping):
            cls.check_placement_keys(value)
        return super().parse(value)

    def realize(self, pose: Pose) -> Obstacle:
        """The spawn-ready obstacle for this recipe and a resolved map-frame pose."""
        values = {field.name: getattr(self, field.name) for field in attrs.fields(type(self)) if field.name != 'place'}
        values['level'] = ''
        values['extra'] = {**values['extra'], 'placement_zone': MAP_FRAME}
        return Obstacle(pose=pose, **values)


_structure_obstacle = converter.get_structure_hook(Obstacle)
converter.register_structure_hook(Obstacle, lambda value, t: _structure_obstacle(_standing(value) if isinstance(value, Mapping) else value, t))
converter.register_structure_hook_func(lambda t: t == dict | str | None, lambda v, _t: v)
converter.register_structure_hook_func(lambda t: t == Joints, lambda v, _t: _joints(v))


def _waypoints_converter(value: object) -> list[Waypoint]:
    if not isinstance(value, list):
        raise TypeError("waypoints must be a list")
    return [Waypoint.from_any(wp) for wp in value]


WAYPOINT_MODES = ('repeat', 'reverse', 'once', 'random')


@attrs.define
class DynamicObstacle(Entity):
    model: HumanIdentifier = attrs.field(converter=HumanIdentifier.converter)
    waypoints: list[Waypoint] = attrs.field(factory=list, converter=_waypoints_converter)
    waypoint_mode: str = attrs.field(default='repeat', validator=attrs.validators.in_(WAYPOINT_MODES))
    velocity: float | None = attrs.field(converter=attrs.converters.optional(float), default=None)  # m/s, None = its agent type's
    agent: dict | str | None = None
    hunav: dict = attrs.field(factory=dict)
    spawn_delay: float = attrs.field(default=0.0, converter=float, validator=attrs.validators.ge(0.0))
    lifetime: float | None = attrs.field(default=None, converter=attrs.converters.optional(float), validator=attrs.validators.optional(attrs.validators.gt(0.0)))  # s from its spawn, None = until removed otherwise
    semantic_alias: dict[str, str] = attrs.field(factory=dict)
    track: str = ''
    prespawn: bool = False
    stays: list[Stay] = attrs.field(factory=list, converter=parse_stays)


@attrs.define
class CustomDynamicObstacle(DynamicObstacle):
    """
    DynamicObstacles but with properties can be define in runtime
    """

    def __getattr__(self, name: str) -> object:
        """
        Allow access to dynamic attributes "attr_name" via self.attr_name
        """
        if name in self.extra:
            return self.extra[name]
        raise AttributeError(f"{name} not found")
