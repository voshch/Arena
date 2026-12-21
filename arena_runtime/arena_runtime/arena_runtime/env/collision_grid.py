"""Per-world static geometry driving robot static-collision detection."""

from __future__ import annotations

import enum
from collections.abc import Iterable, Mapping

import numpy as np
import shapely

from arena_runtime.env.world_manager.utils import GridFrame, WorldMap, WorldOccupancy
from arena_runtime.shared import Position, Wall

MAP_ID = '<map>'
WALL_ID = '<wall>'

_WALL_BAND_CELLS = 1.5


class Cell(enum.IntEnum):
    """Contact provenance, higher wins when a footprint touches several."""

    FREE = 0
    MAP = 1  # occupied in the world map, nothing authored behind it
    WALL = 2  # authored wall body
    STATIC = 3  # stamped static-obstacle footprint


async def wall_bodies(walls: Iterable[Wall]) -> list[shapely.Polygon]:
    """Plan outline of every solid segment the walls are built from."""
    bodies = []
    for wall in walls:
        segments, _ = await wall.assets()
        for segment in segments:
            line = shapely.LineString([(segment.start.x, segment.start.y), (segment.end.x, segment.end.y)])
            if segment.solid and line.length > 0.0:
                bodies.append(line.buffer(segment.width / 2.0, cap_style='flat'))
    return bodies


class CollisionGrid:
    """Occupied map cells, wall bodies of the loaded world and static footprints of the current episode."""

    def __init__(self, occupied: np.ndarray, frame: GridFrame, bodies: Iterable[shapely.Polygon] = ()):
        self._occupied = occupied
        self._frame = frame
        self._walls = shapely.STRtree(list(bodies))
        self._statics: dict[str, shapely.Polygon] = {}

    @classmethod
    def build(
        cls,
        world_map: WorldMap,
        *,
        origin: Position,
        walls: Iterable[Wall],
        bodies: Iterable[shapely.Polygon],
        cutouts: Iterable[shapely.Polygon] = (),
    ) -> CollisionGrid:
        """Occupied cells of the map's walls layer without `cutouts` (doors, elevators) and the cells drawn for `walls`, whose `bodies` replace them."""
        occupied = np.array(WorldOccupancy.full(world_map.occupancy.walls), dtype=bool)
        frame = GridFrame(shape=occupied.shape, origin=origin, resolution=world_map.resolution)
        bands = (shapely.LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]).buffer(_WALL_BAND_CELLS * world_map.resolution) for w in walls)
        for poly in (*cutouts, *bands):
            window = frame.poly_window(poly)
            if window is not None:
                rows, cols, inside = window
                occupied[rows, cols][inside] = False
        return cls(occupied, frame, bodies)

    def stamp(self, name: str, poly: shapely.Polygon) -> None:
        self._statics[name] = poly

    def sync(self, names: Iterable[str]) -> None:
        """Keep only the footprints in `names`."""
        keep = set(names)
        self._statics = {n: p for n, p in self._statics.items() if n in keep}

    def hit(self, poly: shapely.Polygon, doors: Mapping[str, shapely.Geometry] | None = None) -> tuple[Cell, str] | None:
        """Highest-ranked geometry `poly` touches and its obstacle id, None when clear, a door leaf in `doors` ranking as a wall."""
        touched = np.flatnonzero(shapely.intersects(np.array(list(self._statics.values()), dtype=object), poly))
        if touched.size:
            return Cell.STATIC, list(self._statics)[touched[0]]
        if self._walls.query(poly, predicate='intersects').size:
            return Cell.WALL, WALL_ID
        for name, leaf in (doors or {}).items():
            if shapely.intersects(leaf, poly):
                return Cell.WALL, name
        window = self._frame.poly_window(poly)
        if window is None:
            return None
        rows, cols, inside = window
        return (Cell.MAP, MAP_ID) if np.any(self._occupied[rows, cols] & inside) else None
