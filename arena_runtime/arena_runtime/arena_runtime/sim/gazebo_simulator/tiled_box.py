"""Box meshes whose texture repeats by the meter instead of stretching over each face."""

from __future__ import annotations

import functools
import os
import tempfile
from pathlib import Path

from arena_simulation_setup.utils.material import TILE_M

from arena_assets import hulls

PREFIX = "tiled_box_"
_KEPT = 4096

_FACES = (((0, 1, 2), 1.0), ((0, 1, 2), -1.0), ((0, 2, 1), 1.0), ((0, 2, 1), -1.0), ((1, 2, 0), 1.0), ((1, 2, 0), -1.0))
_CORNERS = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))


def tiled_box_obj(size: tuple[float, float, float], tile: tuple[float, float] = (TILE_M, TILE_M), underside: bool = False) -> str:
    """A unit cube, or only its lower face at height 0, to be scaled to `size`, with one texture image per `tile` meters on every face, the first one in its upper left corner."""
    vertices: list[str] = []
    coordinates: list[str] = []
    normals: list[str] = []
    faces: list[str] = []
    for (across, up, out), side in _FACES[1:2] if underside else _FACES:
        for a, b in _CORNERS:
            point = [0.0, 0.0, 0.0]
            point[across], point[up], point[out] = a, b, 0.0 if underside else side * 0.5
            vertices.append("v {:g} {:g} {:g}".format(*point))
            upward = -b if underside else b
            coordinates.append(f"vt {(a + 0.5) * size[across] / tile[0]:.6g} {(upward - 0.5) * size[up] / tile[1]:.6g}")
        normal = [0.0, 0.0, 0.0]
        normal[out] = side
        normals.append("vn {:g} {:g} {:g}".format(*normal))
        first, facing = len(vertices) - 3, len(normals)
        outward = side * (-1.0 if (across, up) == (0, 2) else 1.0) > 0
        corners = (0, 1, 2, 3) if outward else (0, 3, 2, 1)
        for triangle in ((0, 1, 2), (0, 2, 3)):
            faces.append("f " + " ".join(f"{first + corners[i]}/{first + corners[i]}/{facing}" for i in triangle))
    return "\n".join([*vertices, *coordinates, *normals, *faces, ""])


@functools.cache
def _prepare(directory: Path) -> None:
    """Create the cache of box meshes, trimmed to the ones used last."""
    directory.mkdir(parents=True, exist_ok=True)
    kept = sorted(directory.glob(f"{PREFIX}*.obj"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in kept[_KEPT:]:
        path.unlink(missing_ok=True)


def tiled_box(size: tuple[float, float, float], tile: tuple[float, float] = (TILE_M, TILE_M), underside: bool = False) -> Path:
    """The mesh of a box of `size` with images of `tile`, or only of its lower face, to the millimeter, written when there was none before."""
    millimeters = tuple(max(1, round(side * 1000.0)) for side in size)
    images = tuple(max(1, round(side * 1000.0)) for side in tile)
    directory = hulls.cache_dir("gazebo_boxes")
    _prepare(directory)
    path = directory / f"{PREFIX}{'under_' if underside else ''}{'_'.join(map(str, millimeters))}_by_{images[0]}_{images[1]}.obj"
    if path.is_file():
        os.utime(path)
        return path
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".", suffix=".tmp", delete=False) as stage:
        stage.write(tiled_box_obj((millimeters[0] / 1000.0, millimeters[1] / 1000.0, millimeters[2] / 1000.0), (images[0] / 1000.0, images[1] / 1000.0), underside))
    Path(stage.name).chmod(0o644)
    Path(stage.name).replace(path)
    return path
