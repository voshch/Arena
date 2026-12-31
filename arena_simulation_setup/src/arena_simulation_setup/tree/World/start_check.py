"""Robot starts and people of a scenario against the walls and zones of its world."""

from __future__ import annotations

import logging
import typing
from collections.abc import Mapping

import shapely
import shapely.affinity
from shapely.geometry.base import BaseGeometry

from arena_simulation_setup.shared.walls import wall_bodies
from arena_simulation_setup.tree.World.model import render_door_polygons, render_elevator_polygons

if typing.TYPE_CHECKING:
    from arena_robots.caps import RobotCaps

    from arena_simulation_setup.tree.World.model import Level, World
    from arena_simulation_setup.tree.World.Scenario import Scenario


def robot_outline(caps: RobotCaps) -> shapely.Polygon | None:
    """The footprint of a robot about its base, a disc of its radius without one, None without either."""
    if 'mobile' not in caps.available:
        return None
    if footprint := caps.mobile.footprint:
        return shapely.Polygon(footprint)
    radius = caps.mobile.radius
    return shapely.Point(0.0, 0.0).buffer(radius) if radius else None


def model_outline(model: str) -> shapely.Polygon | None:
    """The outline of a robot model by name, a preset's from its base robot, None for one that is unknown or cannot be rendered here."""
    from arena_robots.Robot import RobotIdentifier

    try:
        view = RobotIdentifier(model).resolve_sync()
        if view.preset is not None:
            view = RobotIdentifier(view.preset.robot).resolve_sync()
        return robot_outline(view.caps) if view.is_definition else None
    except FileNotFoundError:
        return None
    except Exception as exc:
        logging.warning(f"no footprint of robot {model!r}, its start is checked by its center: {exc}")
        return None


def _floor(level: Level) -> BaseGeometry | None:
    """The area of the zones, doors and elevators of a level, None without zones."""
    zones = [zone.shape() for zone in level.zones if len(zone.polygon) >= 3]
    if not zones:
        return None
    openings = [polygon for door in level.doors for polygon in render_door_polygons(door)] + [polygon for elevator in level.elevators for polygon in render_elevator_polygons(elevator)]
    return shapely.union_all([shapely.make_valid(shape) for shape in (*zones, *openings)])


async def _shapes(level: Level) -> tuple[BaseGeometry, BaseGeometry | None]:
    return shapely.union_all(await wall_bodies(level.all_walls)), _floor(level)


def _misplaced(center: shapely.Point, walls: BaseGeometry, floor: BaseGeometry | None) -> str:
    """Why nothing can stand at a point, empty when it can."""
    if walls.intersects(center):
        return "is on a wall"
    return "is outside every zone" if floor is not None and not floor.covers(center) else ""


async def start_warnings(scenario: Scenario, world: World, outlines: Mapping[int, shapely.Polygon | None]) -> list[str]:
    """One line per robot that starts on a wall, too close to one for its outline (by robot index) or outside every zone."""
    levels: dict[str, tuple[BaseGeometry, BaseGeometry | None]] = {}
    found: list[str] = []
    for index, robot in enumerate(scenario.robots):
        level_id = robot.level or world.level_ids[0]
        if robot.start_zone or level_id not in world.levels:
            continue
        if level_id not in levels:
            levels[level_id] = await _shapes(world.levels[level_id])
        walls, floor = levels[level_id]
        x, y, yaw = robot.start.position.x, robot.start.position.y, robot.start.orientation.to_yaw()
        center = shapely.Point(x, y)
        outline = outlines.get(index)
        if misplaced := _misplaced(center, walls, floor):
            problem = misplaced
        elif outline is not None and walls.intersects(shapely.affinity.translate(shapely.affinity.rotate(outline, yaw, origin=(0, 0), use_radians=True), x, y)):
            problem = f"is too close to a wall for its footprint, {walls.distance(center):.2f} m from its center"
        else:
            continue
        name = " ".join(part for part in (robot.name, f"({robot.model})" if robot.model else "") if part)
        found.append(f"robots[{index}]{f' {name}' if name else ''}: start [{x:g}, {y:g}, {yaw:.2f}] on level {level_id!r} {problem}")
    return found


async def person_warnings(scenario: Scenario, world: World) -> list[str]:
    """One line per person whose start or fixed waypoints are on a wall or outside every zone."""
    levels: dict[str, tuple[BaseGeometry, BaseGeometry | None]] = {}
    found: list[str] = []
    for index, person in enumerate(scenario.humans):
        points = [] if person.placement_zone else [("start", person.pose.position, person.level)]
        points += [(f"waypoint {number}", point, point.level or person.level) for number, point in enumerate(person.waypoints, 1) if not point.zone and point.elevator is None]
        problems: dict[tuple[str, float, float], str] = {}
        for label, position, level in points:
            level_id = level or world.level_ids[0]
            if level_id not in world.levels or (level_id, position.x, position.y) in problems:
                continue
            if level_id not in levels:
                levels[level_id] = await _shapes(world.levels[level_id])
            if problem := _misplaced(shapely.Point(position.x, position.y), *levels[level_id]):
                problems[level_id, position.x, position.y] = f"{label} [{position.x:g}, {position.y:g}] on level {level_id!r} {problem}"
        if problems:
            found.append(f"humans[{index}]{f' {person.name}' if person.name else ''}: {', '.join(problems.values())}")
    return found
