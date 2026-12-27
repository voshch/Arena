"""MuJoCo obstacles take every mesh visual of their SDF, glow visuals included, collide as its collision mesh, and prefer the SDF over a Y-up OBJ beside it."""

from __future__ import annotations

import asyncio
from pathlib import Path

from arena_simulation_setup.tree.assets.Object import ObjectView
from arena_simulation_setup.utils.models import Model, ModelType
from arena_simulation_setup.utils.models.meshes import MESH_MODEL_TYPES, collision_meshes, visual_meshes

_LAMP_SDF = """<sdf version="1.9"><model name="lamp"><link name="link">
<visual name="visual"><geometry><mesh><uri>lamp.dae</uri></mesh></geometry></visual>
<visual name="glow_Shade"><geometry><mesh><uri>file://lamp.glow_0.dae</uri></mesh></geometry><material><diffuse>0.85 0.8 0.7 1</diffuse></material></visual>
<visual name="marker"><geometry><box><size>1 1 1</size></box></geometry></visual>
<collision name="collision"><geometry><mesh><uri>lamp.dae</uri></mesh></geometry></collision>
</link></model></sdf>"""


def _sdf(path: Path | None, text: str = _LAMP_SDF) -> Model:
    return Model(type=ModelType.SDF, name="lamp", description=text, path=path)


def test_sdf_lamp_gives_its_body_and_glow_meshes_and_skips_primitives(tmp_path: Path):
    assert visual_meshes(_sdf(tmp_path / "lamp.sdf")) == [("visual", tmp_path / "lamp.dae"), ("glow_Shade", tmp_path / "lamp.glow_0.dae")]


def test_obj_is_its_own_single_visual_and_a_pathless_model_has_none(tmp_path: Path):
    assert visual_meshes(Model(type=ModelType.OBJ, name="crate", description="", path=tmp_path / "crate.obj")) == [("visual", tmp_path / "crate.obj")]
    assert visual_meshes(_sdf(None)) == []


def test_an_sdf_collides_as_its_collision_mesh_and_without_one_as_what_it_shows(tmp_path: Path):
    path = tmp_path / "lamp.sdf"
    assert collision_meshes(_sdf(path)) == [tmp_path / "lamp.dae"]
    assert collision_meshes(_sdf(path, _LAMP_SDF.replace('<collision name="collision"><geometry><mesh><uri>lamp.dae', '<collision name="collider"><geometry><mesh><uri>lamp.collider.obj'))) == [tmp_path / "lamp.collider.obj"]
    start, end = _LAMP_SDF.index("<collision"), _LAMP_SDF.index("</collision>") + len("</collision>")
    assert collision_meshes(_sdf(path, _LAMP_SDF[:start] + _LAMP_SDF[end:])) == [tmp_path / "lamp.dae", tmp_path / "lamp.glow_0.dae"]


def test_an_obj_collides_as_the_collider_beside_it(tmp_path: Path):
    model = Model(type=ModelType.OBJ, name="crate", description="", path=tmp_path / "crate.obj")
    assert collision_meshes(model) == [tmp_path / "crate.obj"]
    (tmp_path / "crate.collider.obj").write_text("v 0 0 0\n")
    assert collision_meshes(model) == [tmp_path / "crate.collider.obj"]


def test_a_link_bundle_with_obj_and_sdf_spawns_from_the_sdf(tmp_path: Path):
    bundle = tmp_path / "door"
    for suffix, text in ((".obj", "v 0 0 0\n"), (".sdf", _LAMP_SDF)):
        (bundle / f"door{suffix}").mkdir(parents=True)
        (bundle / f"door{suffix}" / f"door{suffix}").write_text(text)
    model = asyncio.run(ObjectView(bundle).model.get(MESH_MODEL_TYPES))
    assert (model.type, model.path) == (ModelType.SDF, bundle / "door.sdf" / "door.sdf")
