from __future__ import annotations

import io
import logging
import subprocess
import sys
from pathlib import Path

import pytest
from arena_assets.importers.material import Maps, stage
from PIL import Image

from arena_simulation_setup.utils.material import Color, ImgUtil, Look, MdlUtil


# ---------------------------------------------------------------------------
# Color
# ---------------------------------------------------------------------------


def test_color_hex_string():
    c = Color("#ff0000")
    assert c is not None


def test_color_rgb_tuple():
    c = Color("rgb(1.0,0.0,0.0)")
    assert c is not None


def test_color_named():
    c = Color("red")
    assert c is not None


def test_color_invalid_raises():
    with pytest.raises(Exception):
        Color("not_a_color_xyz_12345")


# ---------------------------------------------------------------------------
# ImgUtil.tint
# ---------------------------------------------------------------------------


def _make_rgba_image(w: int = 8, h: int = 8) -> Image.Image:
    img = Image.new("RGBA", (w, h), (128, 128, 128, 255))
    return img


def test_imutil_tint_image_input():
    img = _make_rgba_image()
    result = ImgUtil.tint(img, "red")
    assert result.mode == "RGB"
    assert result.size == (8, 8)


def test_imutil_tint_path_input(tmp_path):
    img = _make_rgba_image()
    img_path = tmp_path / "test.png"
    img.save(img_path)
    result = ImgUtil.tint(img_path, "blue")
    assert result.mode == "RGB"


def test_imutil_tint_preserves_nonuniform_alpha():
    img = Image.new("RGBA", (2, 1), (128, 128, 128, 255))
    img.putpixel((1, 0), (128, 128, 128, 0))
    result = ImgUtil.tint(img, "red")
    assert result.mode == "RGBA"
    assert [result.getpixel((x, 0))[3] for x in (0, 1)] == [255, 0]


def test_imutil_tint_rgba_strength_affects_result():
    img = Image.new("RGBA", (4, 4), (0, 0, 0, 255))
    result_light = ImgUtil.tint(img, "rgba(255,255,255,0.1)")
    result_heavy = ImgUtil.tint(img, "rgba(255,255,255,0.9)")
    r_light = result_light.getpixel((0, 0))[0]
    r_heavy = result_heavy.getpixel((0, 0))[0]
    assert r_heavy > r_light


@pytest.mark.parametrize(("tint", "pixel"), [("rgba(90, 90, 90, 0.8)", (72, 72, 72)), ("rgba(255, 0, 255, 0.2)", (51, 0, 51)), ("#5A5A5A", (90, 90, 90)), ("red", (255, 0, 0))])
def test_imutil_tint_blends_by_opacity_on_the_scale_to_255(tint, pixel):
    assert ImgUtil.tint(Image.new("RGB", (1, 1), (0, 0, 0)), tint).getpixel((0, 0)) == pixel
    if tint in ("#5A5A5A", "red"):
        assert ImgUtil.tint(Image.new("RGB", (1, 1), (128, 128, 128)), tint).getpixel((0, 0)) == pixel


# ---------------------------------------------------------------------------
# MdlUtil.diffuse_texture_paths
# ---------------------------------------------------------------------------


def test_mdlutil_diffuse_texture_paths_found(tmp_path):
    mdl_content = 'diffuse_texture: texture_2d("./textures/albedo.png")\n'
    mdl_file = tmp_path / "mat.mdl"
    mdl_file.write_text(mdl_content)
    util = MdlUtil(mdl_file)
    paths = list(util.diffuse_texture_paths)
    assert len(paths) == 1
    assert paths[0].name == "albedo.png"


def test_mdlutil_diffuse_texture_paths_multiple(tmp_path):
    mdl_content = 'diffuse_texture: texture_2d("./tex1.png")\ndiffuse_texture: texture_2d("./tex2.png")\n'
    mdl_file = tmp_path / "mat.mdl"
    mdl_file.write_text(mdl_content)
    paths = list(MdlUtil(mdl_file).diffuse_texture_paths)
    assert len(paths) == 2


def test_mdlutil_diffuse_texture_paths_empty(tmp_path):
    mdl_file = tmp_path / "mat.mdl"
    mdl_file.write_text("# no textures\nsome_other_field: value\n")
    paths = list(MdlUtil(mdl_file).diffuse_texture_paths)
    assert paths == []


def test_mdlutil_diffuse_texture_paths_invalid_lines(tmp_path):
    mdl_file = tmp_path / "mat.mdl"
    mdl_file.write_text("diffuse_texture: not_a_texture_2d(blah)\n")
    paths = list(MdlUtil(mdl_file).diffuse_texture_paths)
    assert paths == []


# ---------------------------------------------------------------------------
# MdlUtil.texture
# ---------------------------------------------------------------------------


def test_mdlutil_texture_diffuse_slot(tmp_path):
    mdl_file = tmp_path / "mat.mdl"
    mdl_file.write_text('diffuse_texture: texture_2d("./Mat/Mat_BaseColor.png")\n')
    tex = MdlUtil(mdl_file).texture("diffuse_texture")
    assert tex is not None
    assert tex.name == "Mat_BaseColor.png"
    assert tex.parent == tmp_path / "Mat"


def test_mdlutil_texture_normal_slot(tmp_path):
    mdl_content = 'diffuse_texture: texture_2d("./Mat/Mat_BaseColor.png")\nnormalmap_texture: texture_2d("./Mat/Mat_N.png")\n'
    mdl_file = tmp_path / "mat.mdl"
    mdl_file.write_text(mdl_content)
    assert MdlUtil(mdl_file).texture("normalmap_texture").name == "Mat_N.png"


def test_mdlutil_texture_reads_the_slots_of_an_imported_material(tmp_path):
    color, normal, orm = (tmp_path / name for name in ("c.jpg", "n.jpg", "arm.jpg"))
    for file in (color, normal, orm):
        file.write_bytes(file.name.encode())
    source = stage("Oak", Maps(color=color, normal=normal, orm=orm), "", [], tmp_path / "dataset")
    util = MdlUtil(source / "Oak.mdl")
    assert util.texture("diffuse_texture") == source / "Oak" / "Oak_BaseColor.jpg"
    assert util.texture("normalmap_texture") == source / "Oak" / "Oak_N.jpg"
    assert util.texture("ORM_texture") == source / "Oak" / "Oak_ORM.jpg"
    assert all(path.is_file() for path in (util.texture("diffuse_texture"), util.texture("normalmap_texture")))
    assert list(util.diffuse_texture_paths) == [source / "Oak" / "Oak_BaseColor.jpg"]


def test_mdlutil_texture_empty_slot_returns_none(tmp_path):
    mdl_content = 'diffuse_texture: texture_2d("./Mat/Mat_BaseColor.png")\nnormalmap_texture: texture_2d()\n'
    mdl_file = tmp_path / "mat.mdl"
    mdl_file.write_text(mdl_content)
    assert MdlUtil(mdl_file).texture("normalmap_texture") is None


def test_mdlutil_texture_absent_slot_returns_none(tmp_path):
    mdl_file = tmp_path / "mat.mdl"
    mdl_file.write_text('diffuse_texture: texture_2d("./Mat/Mat_BaseColor.png")\n')
    assert MdlUtil(mdl_file).texture("ORM_texture") is None


# ---------------------------------------------------------------------------
# Look
# ---------------------------------------------------------------------------


def test_look_takes_the_annotation_before_the_mdl(tmp_path):
    (tmp_path / "Mat.mdl").write_text('diffuse_texture: texture_2d("./bound.png")\n')
    (tmp_path / "annotation.yaml").write_text('texture: maps/a.png\nnormal_texture: maps/n.png\ncolor: "#FF8000"\ntexture_size: [0.3, 0.6]\n')
    look = Look.of(tmp_path / "Mat.mdl")
    assert (look.texture, look.normal_texture, look.texture_size) == (tmp_path / "maps/a.png", tmp_path / "maps/n.png", (0.3, 0.6))
    assert look.color == pytest.approx((1.0, 128 / 255, 0.0))
    assert look.linear_color == pytest.approx((1.0, 0.2158605, 0.0))


def test_look_without_keys_takes_the_bound_pictures(tmp_path):
    (tmp_path / "Mat.mdl").write_text('diffuse_texture: texture_2d("./bound.png")\nnormalmap_texture: texture_2d("./n.png")\n')
    (tmp_path / "annotation.yaml").write_text("desc: plain\n")
    assert Look.of(tmp_path / "Mat.mdl") == Look(texture=tmp_path / "bound.png", normal_texture=tmp_path / "n.png")


def test_look_is_named_once_when_nothing_states_it(tmp_path):
    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("arena_simulation_setup.utils.material")
    logger.addHandler(handler)
    (tmp_path / "Unstated.mdl").write_text('x = texture_2d("./unstated_diff.png")\n')
    looks = [Look.of(tmp_path / "Unstated.mdl") for _ in range(2)]
    logger.removeHandler(handler)
    assert looks == [None, None]
    assert records == ["material 'Unstated' states no look, its annotation.yaml needs a `texture` or a `color`"]


def test_reading_materials_leaves_the_log_level_of_a_launch_alone():
    code = "import logging; logging.getLogger().setLevel(logging.INFO); import arena_simulation_setup.tree.assets.Material; print(logging.getLogger().level, len(logging.getLogger().handlers))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split() == ["20", "0"]
