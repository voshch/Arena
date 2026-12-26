"""Textured walls, floors, ceilings and boxes repeat their texture by the meter and keep their collision."""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

import pytest

pytest.importorskip("arena_runtime.sim.gazebo_simulator.gazebo_simulator")

from arena_simulation_setup.tree.Wall import WallSegment  # noqa: E402
from arena_simulation_setup.utils.geometry import Position  # noqa: E402
from arena_simulation_setup.utils.material import TILE_M, Look  # noqa: E402

from arena_runtime.sim.gazebo_simulator.gazebo_simulator import _generate_box_sdf, _generate_wall_sdf  # noqa: E402
from arena_runtime.sim.gazebo_simulator.tiled_box import PREFIX, tiled_box  # noqa: E402

LOOK = Look(texture=Path("/m/tile.png"))
SIZE = (4.0, 0.2, 2.5)


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ARENA_DATA_DIR", str(tmp_path))
    return tmp_path / "cache" / "gazebo_boxes"


def _triangles(path: Path, size: tuple[float, float, float]) -> list[tuple[list[list[float]], list[list[float]], list[float]]]:
    rows = [line.split() for line in path.read_text().splitlines()]
    v, vt, vn = ([[float(x) for x in row[1:]] for row in rows if row[0] == kind] for kind in ("v", "vt", "vn"))
    found = []
    for row in rows:
        if row[0] == "f":
            corners = [[int(i) - 1 for i in corner.split("/")] for corner in row[1:]]
            found.append(([[a * b for a, b in zip(v[c[0]], size, strict=True)] for c in corners], [vt[c[1]] for c in corners], vn[corners[0][2]]))
    return found


def test_every_face_carries_one_image_per_tile_and_looks_outward() -> None:
    triangles = _triangles(tiled_box(SIZE), SIZE)
    assert len(triangles) == 12
    for points, coordinates, normal in triangles:
        for i in range(3):
            assert math.dist(points[i], points[i - 1]) == pytest.approx(math.dist(coordinates[i], coordinates[i - 1]) * TILE_M, abs=1e-4)
        (ax, ay, az), (bx, by, bz) = ([p - q for p, q in zip(points[i], points[0], strict=True)] for i in (1, 2))
        cross = (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
        assert sum(c * n for c, n in zip(cross, normal, strict=True)) > 0
        assert sum(points[0][i] * normal[i] for i in range(3)) > 0


def test_a_picture_covers_its_own_size() -> None:
    for points, coordinates, normal in _triangles(tiled_box(SIZE, (0.5, 0.25)), SIZE):
        if normal[2] == 0.0:
            assert max(c[1] for c in coordinates) - min(c[1] for c in coordinates) == pytest.approx((max(p[2] for p in points) - min(p[2] for p in points)) / 0.25)


def test_the_underside_is_one_face_at_height_zero_looking_down() -> None:
    triangles = _triangles(tiled_box((3.0, 2.0, 1.0), underside=True), (3.0, 2.0, 1.0))
    assert len(triangles) == 2
    assert all(normal == [0.0, 0.0, -1.0] and all(p[2] == 0.0 for p in points) for points, _, normal in triangles)


def test_the_first_image_starts_in_the_upper_left_corner() -> None:
    corners = {tuple(p): t for points, coordinates, normal in _triangles(tiled_box(SIZE), SIZE) for p, t in zip(points, coordinates, strict=True) if normal[1] != 0.0}
    assert corners[(-2.0, -0.1, 1.25)] == [0.0, 0.0]
    assert corners[(2.0, 0.1, -1.25)] == [4.0, -2.5]


def test_boxes_equal_to_the_millimeter_share_one_file(cache: Path) -> None:
    assert tiled_box((1.0, 2.0, 3.0)) == tiled_box((1.0004, 2.0, 2.9996))
    assert tiled_box((1.0, 2.0, 3.0)) != tiled_box((1.001, 2.0, 3.0))
    assert len(list(cache.iterdir())) == 2


def test_the_cache_drops_the_boxes_unused_longest(cache: Path) -> None:
    cache.mkdir(parents=True)
    for age in range(5000):
        path = cache / f"{PREFIX}{age}.obj"
        path.touch()
        os.utime(path, (10000.0 - age, 10000.0 - age))
    kept = tiled_box(SIZE)
    names = {path.name for path in cache.iterdir()}
    assert {kept.name, f"{PREFIX}0.obj"} <= names
    assert f"{PREFIX}4999.obj" not in names
    assert len(names) < 5000


def test_a_textured_wall_changes_only_its_look() -> None:
    segment = WallSegment(start=Position(0.0, 0.0, 0.0), end=Position(4.0, 0.0, 0.0), height=2.5, width=0.2)
    plain, textured = (ET.fromstring(_generate_wall_sdf("wall", [(segment, look)])).find("./model/link") for look in (None, LOOK))
    assert ET.tostring(textured.find("collision")) == ET.tostring(plain.find("collision"))
    assert textured.findtext("pose") == plain.findtext("pose")
    assert plain.find("visual/geometry/box") is not None
    assert textured.findtext("visual/geometry/mesh/scale") == plain.findtext("visual/geometry/box/size")
    assert Path(urlparse(textured.findtext("visual/geometry/mesh/uri")).path).is_file()


def test_a_textured_box_keeps_the_box_as_its_collision() -> None:
    link = ET.fromstring(_generate_box_sdf("door", SIZE, look=LOOK)).find("./model/link")
    assert link.find("visual/geometry/mesh") is not None
    assert link.findtext("collision/geometry/box/size") == "4.0 0.2 2.5"
