from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import attrs
import numpy as np
from arena_runtime.shared import Obstacle, Pose, Position
from arena_simulation_setup.utils.affordance import Box, PlacedVolume, Resting, place

Occupancy = dict[tuple[str, int], list[Resting]]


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
) -> list[Obstacle]:
    """The objects with each `on` one placed on a volume of an earlier scenario object or a world object, in listing order."""
    targets = {obj.name: obj for obj in world_objects}
    occupied: Occupancy = {}
    resolved: list[Obstacle] = []
    objects = list(objects)
    unresolved = {obj.name for obj in objects if obj.on is not None}
    for obj in objects:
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
