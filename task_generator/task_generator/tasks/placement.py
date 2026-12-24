from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence

import attrs
import numpy as np
import shapely
from arena_runtime.shared import Obstacle, Orientation, Pose, Position
from arena_simulation_setup.utils.affordance import Box, PlacedVolume, Resting, place

Occupancy = dict[tuple[str, int], list[Resting]]
NEAR_DRAWS = 50


@attrs.frozen
class RobotStart:
    """A robot's start pose in the frame of the level an object near it is placed on, and the robot's radius."""

    pose: Pose
    radius: float


async def item_box(item: Obstacle) -> Box:
    """The annotated bounding box of an item's model in its own frame, scaled by the item's scale."""
    view = await item.model.resolve()
    raw = (view.annotation or {}).get("bounding_box")
    if raw is None:
        raise ValueError(f"object {item.name!r} has no bounding_box in the annotation of {item.model}, placing it needs one")
    scale = item.scale
    factors = (1.0, 1.0, 1.0) if scale is None else (scale.x, scale.y, scale.z)
    sides = [sorted((float(low) * factor, float(high) * factor)) for (low, high), factor in zip(raw, factors, strict=True)]
    (x_min, x_max), (y_min, y_max), (z_min, z_max) = sides
    return (x_min, x_max), (y_min, y_max), (z_min, z_max)


def stand_on(item: Obstacle, target: Obstacle, pose: Pose) -> Obstacle:
    """The item at pose in the frame of target, on its level."""
    extra = {**item.extra, "placement_zone": target.placement_zone} if target.placement_zone else item.extra
    return attrs.evolve(item, pose=pose, on=None, volume=None, level=target.level, extra=extra)


def beside(item: Obstacle, target: Obstacle, pose: Pose) -> Obstacle:
    """The item at pose in the frame of target, on its level, its near resolved."""
    extra = {**item.extra, "placement_zone": target.placement_zone} if target.placement_zone else item.extra
    return attrs.evolve(item, pose=pose, near=None, offset=None, spread=None, level=target.level, extra=extra)


async def outline(item: Obstacle) -> shapely.Polygon | None:
    """The item's footprint in its level frame from its scaled bounding box, else from its annotated extent, None when it has neither."""
    try:
        (x_min, x_max), (y_min, y_max), _ = await item_box(item)
    except ValueError:
        return await item.footprint()
    corners = [item.pose * Position(x, y, 0.0) for x, y in ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max))]
    return shapely.Polygon([(corner.x, corner.y) for corner in corners])


def _draw(anchor: Pose, offset: Pose | None, spread: Pose | None, rng: np.random.Generator) -> Pose:
    base = offset or Pose()
    yaw = base.orientation.to_yaw()
    x, y = base.position.x, base.position.y
    if spread is not None:
        x += rng.uniform(-abs(spread.position.x), abs(spread.position.x))
        y += rng.uniform(-abs(spread.position.y), abs(spread.position.y))
        reach = abs(spread.orientation.to_yaw())
        yaw += rng.uniform(-reach, reach)
    turn = anchor.orientation.to_yaw()
    cos, sin = math.cos(turn), math.sin(turn)
    position = Position(anchor.position.x + x * cos - y * sin, anchor.position.y + x * sin + y * cos, base.position.z)
    return Pose(position, Orientation.from_yaw(turn + yaw))


async def _place_near(
    obj: Obstacle,
    anchor: Pose,
    others: Sequence[Obstacle],
    robots: Iterable[RobotStart],
    rng: np.random.Generator,
    is_free: Callable[[Position], bool] | None,
) -> Pose:
    """A floor pose at the object's planar offset from anchor, drawn within its spread, clear of the others, the robots and occupied map cells."""
    taken = [shape for shape in [await outline(other) for other in others] if shape is not None]
    taken += [shapely.Point(robot.pose.position.x, robot.pose.position.y).buffer(robot.radius) for robot in robots]
    draws = NEAR_DRAWS if obj.spread is not None else 1
    for _ in range(draws):
        pose = _draw(anchor, obj.offset, obj.spread, rng)
        shape = await outline(attrs.evolve(obj, pose=pose))
        if is_free is not None and not is_free(pose.position):
            continue
        if shape is not None and any(shape.intersects(other) and shape.intersection(other).area > 1e-9 for other in taken):
            continue
        return pose
    raise ValueError(f"object {obj.name!r} near {obj.near!r} finds no free pose in {draws} draw(s) within offset {obj.offset} and spread {obj.spread}")


def _fit(volumes: Sequence[PlacedVolume], box: Box, occupied: Occupancy, rng: np.random.Generator) -> tuple[PlacedVolume, Pose] | None:
    for volume in volumes:
        taken = occupied.setdefault((volume.owner, volume.index), [])
        found = place(volume, box, taken, rng)
        if found is not None:
            taken.append(found[1])
            return volume, found[0]
    return None


async def resolve_on(
    objects: Iterable[Obstacle],
    world_objects: Iterable[Obstacle],
    rng: np.random.Generator,
    level_of: Callable[[Obstacle], str],
    *,
    near_rng: np.random.Generator | None = None,
    robots: Callable[[Obstacle], Mapping[str, RobotStart]] = lambda _obj: {},
    is_free: Callable[[Position, str], bool] | None = None,
) -> list[Obstacle]:
    """The objects with each `on` one placed on a volume and each `near` one beside an earlier scenario object, a world object or a robot, in listing order."""
    targets = {obj.name: obj for obj in world_objects}
    occupied: Occupancy = {}
    resolved: list[Obstacle] = []
    objects = list(objects)
    unresolved = {obj.name for obj in objects if obj.on is not None or obj.near is not None}
    fixed = [attrs.evolve(obj, level=level_of(obj)) for obj in objects if obj.on is None and obj.near is None]
    for obj in objects:
        if obj.near is not None:
            unresolved.discard(obj.name)
            starts = robots(obj)
            target = targets.get(obj.near)
            if obj.near in unresolved or (target is None and obj.near not in starts):
                known = sorted({name for name in targets if name not in unresolved} | set(starts))
                raise ValueError(f"object {obj.name!r} is near {obj.near!r}, which is neither an earlier scenario object, a world object nor a robot, known: {known}")
            level = target.level if target is not None else level_of(obj)
            anchor = target.pose if target is not None else starts[obj.near].pose
            others = [other for other in [*targets.values(), *(item for item in fixed if item.name not in targets)] if other.level == level]
            free = None if is_free is None else (lambda position, level=level: is_free(position, level))
            pose = await _place_near(obj, anchor, others, starts.values(), near_rng if near_rng is not None else rng, free)
            placed = beside(obj, target, pose) if target is not None else attrs.evolve(obj, pose=pose, near=None, offset=None, spread=None, level=level)
            resolved.append(placed)
            targets[obj.name] = placed
            continue
        if obj.on is None:
            resolved.append(obj)
            targets[obj.name] = attrs.evolve(obj, level=level_of(obj))
            continue
        unresolved.discard(obj.name)
        target = targets.get(obj.on)
        if target is None or obj.on in unresolved:
            known = sorted(name for name in targets if name not in unresolved)
            raise ValueError(f"object {obj.name!r} is on {obj.on!r}, which is neither an earlier scenario object nor a world object, known: {known}")
        built = await target.placed_volumes()
        if not built:
            raise ValueError(f"object {obj.name!r} is on {obj.on!r}, whose model {target.model} has no built place volumes")
        if obj.volume is None:
            volumes = [built[i] for i in rng.permutation(len(built))]
        elif not (volumes := [volume for volume in built if volume.index == obj.volume]):
            raise ValueError(f"object {obj.name!r} is on {obj.on!r} volume {obj.volume}, the model has built place volumes {[volume.index for volume in built]}")
        fitted = _fit(volumes, await item_box(obj), occupied, rng)
        if fitted is None:
            raise ValueError(f"object {obj.name!r} does not fit on {obj.on!r} volume {[volume.index for volume in volumes]}")
        placed = stand_on(obj, target, fitted[1])
        resolved.append(placed)
        targets[obj.name] = placed
    return resolved


async def place_on(
    obstacles: Iterable[Obstacle],
    item: Obstacle,
    rng: np.random.Generator,
    *,
    target: str | None = None,
    near: Position | None = None,
    reach: float | None = None,
    occupied: Occupancy | None = None,
) -> Obstacle | None:
    """The item resting on a place volume of the obstacles, of target only and within reach of near when given, None when none fits."""
    if (near is None) != (reach is None):
        raise ValueError("near and reach go together")
    candidates = [obstacle for obstacle in obstacles if target is None or obstacle.name == target]
    if target is not None and not candidates:
        raise ValueError(f"no obstacle named {target!r} to place {item.name!r} on")
    volumes = [volume for obstacle in candidates for volume in await obstacle.placed_volumes() if near is None or reach is None or volume.distance(near) <= reach]
    volumes = [volumes[i] for i in rng.permutation(len(volumes))]
    fitted = _fit(volumes, await item_box(item), {} if occupied is None else occupied, rng)
    if fitted is None:
        return None
    volume, pose = fitted
    return stand_on(item, next(obstacle for obstacle in candidates if obstacle.name == volume.owner), pose)
