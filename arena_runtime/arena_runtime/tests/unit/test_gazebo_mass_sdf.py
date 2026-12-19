"""A framed Gazebo model takes its static flag and inertia from the annotated mass, not from its SDF."""

from __future__ import annotations

import xml.etree.ElementTree
from pathlib import Path

import pytest

pytest.importorskip("arena_runtime.sim.gazebo_simulator.gazebo_simulator")

from arena_runtime.sim.gazebo_simulator.gazebo_simulator import _generate_box_sdf, _is_static, _with_mass  # noqa: E402

MODEL = """<sdf version="1.9"><model name="crate"><static>true</static>
<link name="body"><inertial><mass>40</mass></inertial>
<visual name="visual"><geometry><mesh><uri>meshes/crate.obj</uri></mesh></geometry></visual></link>
<link name="lid"><visual name="visual"><geometry><mesh><uri>model://lids/lid.dae</uri></mesh></geometry></visual></link>
</model></sdf>"""


def _inertials(sdf: str) -> dict[str, tuple[float, tuple[float, ...], tuple[float, ...]]]:
    model = xml.etree.ElementTree.fromstring(sdf).find("model")
    assert model is not None
    result = {}
    for link in model.findall("link"):
        (inertial,) = link.findall("inertial")
        inertia = inertial.find("inertia")
        assert inertia is not None
        diagonal = tuple(float(inertia.findtext(axis) or "nan") for axis in ("ixx", "iyy", "izz"))
        pose = tuple(float(value) for value in (inertial.findtext("pose") or "").split())
        result[link.get("name", "")] = (float(inertial.findtext("mass") or "nan"), diagonal, pose)
    return result


def test_a_static_model_with_a_mass_is_freed_and_its_links_share_the_mass_with_box_inertias(tmp_path: Path) -> None:
    sdf = _with_mass(MODEL, tmp_path, 2.0, ((0.6, 0.4, 0.2), (0.0, 0.0, 0.1)))
    assert not _is_static(sdf)
    inertials = _inertials(sdf)
    assert set(inertials) == {"body", "lid"}
    mass, diagonal, pose = inertials["body"]
    assert mass == pytest.approx(1.0)
    assert diagonal == pytest.approx(((0.16 + 0.04) / 12.0, (0.36 + 0.04) / 12.0, (0.36 + 0.16) / 12.0))
    assert pose == pytest.approx((0.0, 0.0, 0.1, 0.0, 0.0, 0.0))
    assert f"<uri>{(tmp_path / 'meshes' / 'crate.obj').as_uri()}</uri>" in sdf
    assert "<uri>model://lids/lid.dae</uri>" in sdf


def test_a_model_without_a_mass_stays_static_whatever_its_sdf_says() -> None:
    loose = MODEL.replace("<static>true</static>", "<static>false</static>")
    assert not _is_static(loose)
    sdf = _with_mass(loose, None, None, None)
    assert _is_static(sdf)
    assert "<mass>40</mass>" in sdf


def test_a_box_obstacle_with_a_mass_gets_an_inertia_of_its_own_size() -> None:
    sdf = _with_mass(_generate_box_sdf("crate", (0.4, 0.3, 0.4), (0.0, 0.0, 0.2)), None, 0.5, ((0.4, 0.3, 0.4), (0.0, 0.0, 0.0)))
    assert not _is_static(sdf)
    mass, diagonal, pose = _inertials(sdf)["link"]
    assert mass == pytest.approx(0.5)
    assert diagonal == pytest.approx((0.5 * 0.25 / 12.0, 0.5 * 0.32 / 12.0, 0.5 * 0.25 / 12.0))
    assert pose == pytest.approx((0.0,) * 6)
