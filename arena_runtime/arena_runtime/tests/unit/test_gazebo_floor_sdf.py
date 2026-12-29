"""Floor SDF generation puts the visible floor where robots stand on it."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("arena_runtime.sim.gazebo_simulator.gazebo_simulator")

from arena_simulation_setup.utils.geometry import Position  # noqa: E402

from arena_runtime.sim.gazebo_simulator.gazebo_simulator import _generate_floor_sdf  # noqa: E402
from arena_runtime.shared import Floor  # noqa: E402


def _top(link: ET.Element, kind: str) -> float:
    element = link.find(kind)
    assert element is not None
    z = float(element.findtext("pose", "0 0 0").split()[2])
    size = element.findtext("geometry/box/size")
    assert size is not None
    return z + float(size.split()[2]) / 2


@pytest.mark.parametrize("base", [0.0, 3.0])
def test_visual_top_lies_on_the_collision_top(base: float) -> None:
    sdf = _generate_floor_sdf("floor", Floor(pos=Position(1.0, 2.0, base), name="floor", extra={}), None)
    link = ET.fromstring(sdf).find("./model/link")
    assert link is not None
    assert float(link.findtext("pose", "").split()[2]) == base
    assert _top(link, "collision") == pytest.approx(0.0)
    assert 0.0 < _top(link, "visual") <= 0.001 + 1e-9
