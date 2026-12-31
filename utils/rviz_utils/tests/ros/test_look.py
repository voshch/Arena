"""The Arena look of rviz: window files, display colors and repainted copies in both themes."""

from __future__ import annotations

import colorsys
import configparser
import dataclasses
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import rclpy.executors
import rclpy.node
import rclpy.qos
from arena_runtime_msgs.msg import AdapterDisplay
from arena_viz import DisplayKind, StyleSpec
from hri_msgs.msg import IdsList
from rclpy.serialization import serialize_message
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

from rviz_utils.look import ArenaLook, light_body, light_mesh, light_urdf, repaint_markers, rviz_color
from rviz_utils.palette import PALETTES, RGB
from rviz_utils.params import THEME
from rviz_utils.renderers import REGISTRY

ENV = "/arena/env_0"
THEMES = sorted(PALETTES)
LATCHED = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)

DAE = """<COLLADA><library_effects><effect><profile_COMMON><technique><phong>
<diffuse><color sid="diffuse">0.1 0.1 0.1 1</color></diffuse>
</phong></technique></profile_COMMON></effect></library_effects></COLLADA>"""


@pytest.fixture
def node() -> Iterator[rclpy.node.Node]:
    node = rclpy.node.Node("look_test")
    yield node
    node.destroy_node()


def _rendered(kind: DisplayKind, rviz: dict[str, object] | None = None) -> dict:
    display = AdapterDisplay(name="d", topic=f"{ENV}/some/topic", kind=kind.value, style_json=StyleSpec(extra={"rviz": rviz or {}}).to_json(), group="g")
    rendered = REGISTRY[kind](display, None)
    assert rendered is not None
    return rendered


def _luminance(rgb: RGB) -> float:
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (v / 255.0 for v in rgb)]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(a: RGB, b: RGB) -> float:
    low, high = sorted((_luminance(a), _luminance(b)))
    return (high + 0.05) / (low + 0.05)


def _brightness(color: ColorRGBA) -> float:
    return color.r + color.g + color.b


def _spin_until(node: rclpy.node.Node, done: Callable[[], bool], timeout: float = 10.0) -> bool:
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    deadline = time.monotonic() + timeout
    while not done() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.05)
    executor.remove_node(node)
    return done()


def test_every_theme_of_the_parameter_has_a_palette() -> None:
    for theme in THEMES:
        THEME.check(theme)
    with pytest.raises(ValueError):
        THEME.check("sepia")


@pytest.mark.parametrize("theme", THEMES)
def test_palette_keeps_text_walls_and_plan_readable(theme: str) -> None:
    palette = PALETTES[theme]
    assert _contrast(palette.text, palette.window) >= 7.0
    assert _contrast(palette.text, palette.view) >= 7.0
    assert _contrast(palette.walls, palette.map_free) >= 4.5
    assert _contrast(palette.local_plan, palette.map_free) >= 3.0
    assert _contrast(palette.lidar, palette.map_free) >= 2.5


@pytest.mark.parametrize("theme", THEMES)
def test_window_files_are_filled_from_the_palette(node: rclpy.node.Node, theme: str) -> None:
    look = ArenaLook(node, ENV, theme)
    splash_flag, splash, style_flag, style = look.window_arguments()
    assert (splash_flag, style_flag) == ("-s", "-stylesheet")
    assert Path(splash).is_file()
    qss = Path(style).read_text()
    assert "$" not in qss
    assert ",".join(map(str, PALETTES[theme].accent)) in qss

    folder = Path(look.window_environment()["XDG_CONFIG_DIRS"].split(":")[0])
    kde = configparser.ConfigParser()
    kde.read_string((folder / "kdeglobals").read_text())
    assert kde["Colors:Window"]["BackgroundNormal"] == ",".join(map(str, PALETTES[theme].window))


@pytest.mark.parametrize("theme", THEMES)
def test_maps_and_costmaps_use_the_arena_schemes(node: rclpy.node.Node, theme: str) -> None:
    look, palette = ArenaLook(node, ENV, theme), PALETTES[theme]
    world = _rendered(DisplayKind.MAP)
    look.dress_display(DisplayKind.MAP, world)
    assert (world["Color Scheme"], world["Free Color"]) == ("arena_map", rviz_color(palette.map_free))
    cost = _rendered(DisplayKind.MAP, {"Color Scheme": "costmap"})
    look.dress_display(DisplayKind.MAP, cost)
    assert (cost["Color Scheme"], cost["Lethal Color"]) == ("arena_costmap", rviz_color(palette.cost_lethal))
    assert world["Class"] == cost["Class"] == "task_generator_gui::MapDisplay"


@pytest.mark.parametrize("theme", THEMES)
def test_scene_gets_the_ground_and_one_grid(node: rclpy.node.Node, theme: str) -> None:
    manager: dict = {"Global Options": {"Background Color": "211; 211; 211"}, "Displays": []}
    ArenaLook(node, ENV, theme).dress_scene(manager)
    assert manager["Global Options"]["Background Color"] == rviz_color(PALETTES[theme].ground)
    assert [d["Class"] for d in manager["Displays"]] == ["rviz_default_plugins/Grid"]


def test_a_color_chosen_for_a_scan_is_kept(node: rclpy.node.Node) -> None:
    look = ArenaLook(node, ENV, "dark")
    scan = _rendered(DisplayKind.LASER_SCAN) | {"Color": "255; 255; 255"}
    look.dress_display(DisplayKind.LASER_SCAN, scan)
    assert scan["Color"] == rviz_color(PALETTES["dark"].lidar)
    chosen = _rendered(DisplayKind.LASER_SCAN) | {"Color": "1; 2; 3"}
    look.dress_display(DisplayKind.LASER_SCAN, chosen)
    assert chosen["Color"] == "1; 2; 3"


def test_plans_are_brightened_on_the_dark_ground_only(node: rclpy.node.Node) -> None:
    values = {}
    for theme in THEMES:
        path = _rendered(DisplayKind.PATH) | {"Color": "10; 40; 90"}
        ArenaLook(node, ENV, theme).dress_display(DisplayKind.PATH, path)
        values[theme] = path["Color"]
    assert values["light"] == "10; 40; 90"
    assert colorsys.rgb_to_hsv(*(float(c) / 255.0 for c in values["dark"].split(";")))[2] == pytest.approx(1.0)


def test_robot_keeps_its_own_description_on_the_light_ground(node: rclpy.node.Node) -> None:
    topics = {}
    for theme in THEMES:
        model = {"Description Topic": {"Value": f"{ENV}/robot/robot_description"}}
        ArenaLook(node, ENV, theme).dress_display(DisplayKind.ROBOT_MODEL, model)
        topics[theme] = model["Description Topic"]["Value"]
    assert topics == {"dark": f"{ENV}/viewer/dark/robot/robot_description", "light": f"{ENV}/robot/robot_description"}


def test_light_urdf_lifts_dark_colors_and_keeps_alpha() -> None:
    lifted = re.findall(r'rgba="([^"]+)"', light_urdf('<color rgba="0.05 0.05 0.05 0.5"/><color rgba="1 1 1 1"/>'))
    dark, white = ([float(v) for v in rgba.split()] for rgba in lifted)
    assert min(dark[:3]) > 0.5
    assert dark[3] == 0.5
    assert white == [1.0, 1.0, 1.0, 1.0]


def test_light_body_keeps_the_eyes_dark() -> None:
    eyes, shirt = '<color rgba="0.05 0.05 0.05 1"/>', '<color rgba="0.2 0.25 0.35 1"/>'
    out = light_body(eyes + shirt)
    assert eyes in out
    assert shirt not in out


def test_light_mesh_copies_untextured_meshes_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    plain, textured = tmp_path / "plain.dae", tmp_path / "textured.dae"
    plain.write_text(DAE)
    textured.write_text(DAE.replace("<library_effects>", "<init_from>skin.png</init_from><library_effects>"))
    copy = Path(light_mesh(f"file://{plain}").removeprefix("file://"))
    assert copy != plain
    assert "0.1 0.1 0.1" not in copy.read_text()
    assert plain.read_text() == DAE
    for uri in (f"file://{textured}", f"file://{tmp_path}/gone.dae", "package://no_such_package_here/a.dae"):
        assert light_mesh(uri) == uri


def _markers() -> MarkerArray:
    brown = ColorRGBA(r=0.4, g=0.25, b=0.05, a=0.4)
    label = Marker(ns="obstacles_label", type=Marker.TEXT_VIEW_FACING, color=ColorRGBA(r=1.0, g=0.8, b=0.2, a=1.0))
    label.scale.z = 0.5
    return MarkerArray(markers=[Marker(ns="walls", type=Marker.CUBE, color=brown), Marker(ns="obstacles", type=Marker.CUBE, color=brown), label])


def test_markers_are_lifted_on_dark_and_labels_inked_on_light() -> None:
    before = _markers().markers
    dark = repaint_markers(PALETTES["dark"], _markers()).markers
    light = repaint_markers(PALETTES["light"], _markers()).markers
    for theme, (wall, _, label) in (("dark", dark), ("light", light)):
        assert [round(255 * c) for c in (wall.color.r, wall.color.g, wall.color.b)] == list(PALETTES[theme].walls)
        assert label.scale.z < before[2].scale.z
    assert _brightness(dark[1].color) > _brightness(before[1].color)
    assert light[1].color == before[1].color
    assert _brightness(light[2].color) < _brightness(before[2].color)


def test_late_viewer_gets_the_repainted_latched_markers(node: rclpy.node.Node) -> None:
    source = f"{ENV}/look_test/markers"
    display = {"Topic": {"Value": source, "Durability Policy": "Transient Local"}}
    ArenaLook(node, ENV, "dark").dress_display(DisplayKind.MARKER_ARRAY, display)
    copy = display["Topic"]["Value"]
    assert copy == f"{ENV}/viewer/dark/look_test/markers"
    node.create_publisher(MarkerArray, source, LATCHED).publish(_markers())
    got: list[MarkerArray] = []
    originals: list[MarkerArray] = []
    node.create_subscription(MarkerArray, copy, got.append, LATCHED)
    node.create_subscription(MarkerArray, source, originals.append, LATCHED)
    assert _spin_until(node, lambda: bool(got and originals))
    assert _brightness(got[0].markers[1].color) > _brightness(originals[0].markers[1].color)
    assert serialize_message(originals[0]) == serialize_message(_markers())


def test_unlatched_copy_reaches_a_reliable_viewer(node: rclpy.node.Node) -> None:
    source = f"{ENV}/look_test/live"
    display = {"Topic": {"Value": source, "Durability Policy": "Volatile"}}
    ArenaLook(node, ENV, "light").dress_display(DisplayKind.MARKER_ARRAY, display)
    publisher = node.create_publisher(MarkerArray, source, 5)
    got: list[MarkerArray] = []
    node.create_subscription(MarkerArray, display["Topic"]["Value"], got.append, 5)
    node.create_timer(0.1, lambda: publisher.publish(_markers()))
    assert _spin_until(node, lambda: bool(got))


def test_bodies_are_copied_once_they_are_tracked(node: rclpy.node.Node) -> None:
    display = {"Namespace": ENV}
    ArenaLook(node, ENV, "dark").dress_display(DisplayKind.PEDESTRIANS, display)
    assert display["Namespace"] == f"{ENV}/viewer/dark"
    node.create_publisher(String, f"{ENV}/humans/bodies/ann/urdf", LATCHED).publish(String(data='<color rgba="0.2 0.25 0.35 1"/>'))
    node.create_publisher(IdsList, f"{ENV}/humans/bodies/tracked", LATCHED).publish(IdsList(ids=["ann"]))
    got: list[String] = []
    node.create_subscription(String, f"{display['Namespace']}/humans/bodies/ann/urdf", got.append, LATCHED)
    assert _spin_until(node, lambda: bool(got))
    assert got[0].data != '<color rgba="0.2 0.25 0.35 1"/>'


def test_palettes_name_the_same_colors_in_byte_range() -> None:
    for palette in PALETTES.values():
        colors = [v for v in dataclasses.asdict(palette).values() if isinstance(v, tuple)]
        assert all(len(c) == 3 and all(0 <= v <= 255 for v in c) for c in colors)
