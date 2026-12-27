"""Tests for CollisionGrid: labelled occupancy -> footprint hits."""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest
import shapely
import shapely.affinity

try:
    from arena_rclpy_mixins.Time import Time

    from arena_simulation_setup.shared.walls import wall_bodies

    from arena_runtime.env.collision_grid import MAP_ID, WALL_ID, Cell, CollisionGrid
    from arena_runtime.env.world_manager.utils import WorldLayers, WorldMap, WorldOccupancy
    from arena_runtime.shared import Position, Wall
except ImportError:
    pytestmark = pytest.mark.skip(reason="ROS2 not available")


def _world_map(rows: list[str], origin: Position | None = None) -> WorldMap:
    cell = {"#": WorldOccupancy.FULL, ".": WorldOccupancy.EMPTY}
    grid = np.array([[cell[c] for c in row] for row in rows], dtype=np.uint8)
    return WorldMap(occupancy=WorldLayers(walls=WorldOccupancy(grid)), origin=origin or Position(x=0.0, y=0.0), resolution=1.0, time=Time(-1, 0))


def _box(x: float, y: float, half: float = 0.4) -> shapely.Polygon:
    return shapely.box(x - half, y - half, x + half, y + half)


# 4x4 map, one occupied cell at grid (row 1, col 2) = map (2..3, 2..3)
_ROWS = [
    "....",
    "..#.",
    "....",
    "....",
]


def test_map_cell_hits_as_map():
    grid = CollisionGrid.build(_world_map(_ROWS), origin=Position(x=0.0, y=0.0), walls=(), bodies=())
    assert grid.hit(_box(2.5, 2.5)) == (Cell.MAP, MAP_ID)
    assert grid.hit(_box(0.5, 0.5)) is None


def test_off_grid_is_clear():
    grid = CollisionGrid.build(_world_map(_ROWS), origin=Position(x=0.0, y=0.0), walls=(), bodies=())
    assert grid.hit(_box(40.0, 40.0)) is None
    assert grid.hit(_box(-40.0, -40.0)) is None


def test_authored_wall_outranks_map():
    wall = Wall(start=Position(x=0.5, y=2.5), end=Position(x=3.5, y=2.5))
    grid = CollisionGrid.build(_world_map(_ROWS), origin=Position(x=0.0, y=0.0), walls=[wall], bodies=asyncio.run(wall_bodies([wall])))
    assert grid.hit(_box(2.5, 2.5)) == (Cell.WALL, WALL_ID)
    assert grid.hit(_box(0.5, 2.5)) == (Cell.WALL, WALL_ID)
    assert grid.hit(_box(0.5, 0.5)) is None


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, 0.6])
@pytest.mark.parametrize("shift", [0.0, 0.01, 0.024, 0.04])
@pytest.mark.parametrize("side", [1, -1])
def test_wall_is_hit_at_its_face_from_both_sides(yaw: float, shift: float, side: int):
    along, normal = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    middle = np.array([5.0, 5.0]) + shift * normal
    start, end = middle - 2.0 * along, middle + 2.0 * along
    wall = Wall(start=Position(x=start[0], y=start[1]), end=Position(x=end[0], y=end[1]))
    empty = WorldMap(occupancy=WorldLayers(walls=WorldOccupancy(np.full((200, 200), WorldOccupancy.EMPTY, dtype=np.uint8))), origin=Position(x=0.0, y=0.0), resolution=0.05, time=Time(-1, 0))
    drawn = empty.frame.lines_mask([((start[0], start[1]), (end[0], end[1]))])
    world_map = WorldMap(occupancy=WorldLayers(walls=WorldOccupancy(np.where(drawn, WorldOccupancy.FULL, WorldOccupancy.EMPTY).astype(np.uint8))), origin=Position(x=0.0, y=0.0), resolution=0.05, time=Time(-1, 0))
    grid = CollisionGrid.build(world_map, origin=world_map.origin, walls=[wall], bodies=asyncio.run(wall_bodies([wall])))

    def robot(gap: float) -> shapely.Polygon:
        center = middle + side * (0.025 + 0.215 + gap) * normal
        return shapely.affinity.translate(shapely.affinity.rotate(shapely.box(-0.25, -0.215, 0.25, 0.215), yaw, origin=(0, 0), use_radians=True), *center)

    assert grid.hit(robot(-0.001)) == (Cell.WALL, WALL_ID)
    assert grid.hit(robot(-0.01)) == (Cell.WALL, WALL_ID)
    assert grid.hit(robot(0.001)) is None
    assert grid.hit(robot(0.01)) is None


@pytest.mark.parametrize("dx, dy", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_static_footprint_is_hit_at_its_edge(dx: int, dy: int):
    grid = CollisionGrid.build(_world_map(["...."] * 4), origin=Position(x=0.0, y=0.0), walls=(), bodies=())
    grid.stamp("crate", shapely.box(1.6, 1.6, 2.4, 2.4))
    assert grid.hit(_box(2.0 + dx * 0.799, 2.0 + dy * 0.799)) == (Cell.STATIC, "crate")
    assert grid.hit(_box(2.0 + dx * 0.81, 2.0 + dy * 0.81)) is None


def test_door_leaf_hits_as_a_wall_named_after_its_door():
    grid = CollisionGrid.build(_world_map(["...."] * 4), origin=Position(x=0.0, y=0.0), walls=(), bodies=())
    grid.stamp("crate", shapely.box(0.1, 0.1, 0.5, 0.5))
    doors = {"door_a": shapely.box(1.95, 0.0, 2.05, 2.0)}
    assert grid.hit(_box(1.6, 1.0, 0.36), doors) == (Cell.WALL, "door_a")
    assert grid.hit(_box(1.6, 1.0, 0.36)) is None
    assert grid.hit(_box(1.5, 1.0, 0.4), doors) is None
    assert grid.hit(shapely.box(0.3, 0.3, 2.0, 1.0), doors) == (Cell.STATIC, "crate")


def test_cutout_clears_map_cells():
    grid = CollisionGrid.build(_world_map(_ROWS), origin=Position(x=0.0, y=0.0), walls=(), bodies=(), cutouts=[shapely.box(2.0, 2.0, 3.0, 3.0)])
    assert grid.hit(_box(2.5, 2.5)) is None


def test_static_stamp_and_sync():
    grid = CollisionGrid.build(_world_map(_ROWS), origin=Position(x=0.0, y=0.0), walls=(), bodies=())
    grid.stamp("crate", shapely.box(0.0, 0.0, 1.0, 1.0))
    grid.stamp("bench", shapely.box(2.0, 2.0, 3.0, 3.0))
    assert grid.hit(_box(0.5, 0.5)) == (Cell.STATIC, "crate")
    assert grid.hit(_box(2.5, 2.5)) == (Cell.STATIC, "bench")
    grid.sync(["bench"])
    assert grid.hit(_box(0.5, 0.5)) is None
    assert grid.hit(_box(2.5, 2.5)) == (Cell.STATIC, "bench")
    grid.sync([])
    assert grid.hit(_box(2.5, 2.5)) == (Cell.MAP, MAP_ID)


def test_sub_half_cell_overlap_misses():
    grid = CollisionGrid.build(_world_map(_ROWS), origin=Position(x=0.0, y=0.0), walls=(), bodies=())
    # covers x in [1.7, 2.3]: only 0.3 of the occupied cell, its centre (2.5) is outside
    assert grid.hit(shapely.box(1.7, 2.2, 2.3, 2.8)) is None


def test_realized_origin_shift():
    grid = CollisionGrid.build(_world_map(_ROWS), origin=Position(x=10.0, y=-5.0), walls=(), bodies=())
    assert grid.hit(_box(12.5, -2.5)) == (Cell.MAP, MAP_ID)
    assert grid.hit(_box(2.5, 2.5)) is None


def test_tf_poly2mask_matches_window():
    world_map = _world_map(_ROWS)
    poly = shapely.box(1.0, 1.0, 3.0, 3.0)
    mask = world_map.tf_poly2mask(poly)
    window = world_map.frame.poly_window(poly)
    assert window is not None
    rows, cols, inside = window
    expected = np.zeros(world_map.shape[:2], dtype=bool)
    expected[rows, cols] = inside
    assert np.array_equal(mask, expected)
    assert mask.sum() == 4
