"""A carried Gazebo model respawns from its SDF without collisions, its meshes still found from outside its directory."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("arena_runtime.sim.gazebo_simulator.gazebo_simulator")

from arena_runtime.sim.gazebo_simulator.gazebo_simulator import _generate_box_sdf, _is_static, without_collisions  # noqa: E402

MODEL = """<sdf version="1.9"><model name="crate"><static>true</static><link name="link">
<visual name="visual"><geometry><mesh><uri>meshes/crate.obj</uri></mesh></geometry></visual>
<collision name="collision"><geometry><mesh><uri>meshes/crate.obj</uri></mesh></geometry></collision>
<visual name="logo"><geometry><mesh><uri>model://logos/meshes/logo.dae</uri></mesh></geometry></visual>
</link></model></sdf>"""


def test_a_model_loses_its_collisions_and_keeps_its_visuals(tmp_path: Path) -> None:
    sdf = without_collisions(MODEL, tmp_path)
    assert "<collision" not in sdf
    assert sdf.count("<visual") == 2
    assert f"<uri>{(tmp_path / 'meshes' / 'crate.obj').as_uri()}</uri>" in sdf
    assert "<uri>model://logos/meshes/logo.dae</uri>" in sdf


def test_a_model_without_collisions_is_static_so_it_hangs_where_it_is_placed() -> None:
    loose = MODEL.replace("<static>true</static>", "")
    assert not _is_static(loose)
    assert _is_static(without_collisions(loose, None))
    assert _is_static(without_collisions(MODEL.replace("<static>true</static>", "<static>false</static>"), None))


def test_a_box_obstacle_loses_its_collision() -> None:
    sdf = without_collisions(_generate_box_sdf("crate", (0.4, 0.3, 0.4), (0.0, 0.0, 0.2)), None)
    assert "<collision" not in sdf
    assert "<size>0.4 0.3 0.4</size>" in sdf


def test_only_a_model_without_the_static_flag_is_moved_by_physics() -> None:
    assert _is_static(MODEL)
    assert _is_static(_generate_box_sdf("crate", (0.4, 0.3, 0.4), (0.0, 0.0, 0.2)))
    assert not _is_static(MODEL.replace("<static>true</static>", ""))
    assert not _is_static(MODEL.replace("<static>true</static>", "<static>false</static>"))
