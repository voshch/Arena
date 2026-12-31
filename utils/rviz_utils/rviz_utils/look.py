"""The Arena look of rviz: window, start picture and scene in the palette of a theme, with copies of models and markers that would not show on its ground."""

from __future__ import annotations

import colorsys
import dataclasses
import functools
import hashlib
import os
import re
import string
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import rclpy.node
import rclpy.publisher
import rclpy.qos
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from arena_viz import DisplayKind
from hri_msgs.msg import IdsList
from rclpy.serialization import deserialize_message
from rclpy.type_support import Msg
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

from rviz_utils.palette import PALETTES, RGB, Palette

DEFAULT_GOAL = "255; 85; 255"
DEFAULT_PLAN = "255; 0; 0"
DEFAULT_WHITE = "255; 255; 255"
MAP_CLASS = "task_generator_gui::MapDisplay"
LABEL_ALPHA = 0.75
LABEL_SIZE = 0.6
LIFT = 0.8
BODY_LIFT = 1.35
EYES = 0.15

_LATCHED = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
_LIVE = rclpy.qos.QoSProfile(depth=5, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT)
_RGBA = re.compile(r"""(rgba=)(["'])([^"']+)\2""")
_DAE = re.compile(r"""(filename=)(["'])((?:file|package)://[^"']+\.dae)\2""", re.IGNORECASE)
_DIFFUSE = re.compile(rb"(<diffuse>\s*<color[^>]*>)([^<]+)(</color>)")


def rviz_color(rgb: Sequence[float]) -> str:
    return "; ".join(str(round(c)) for c in rgb)


def ros_color(rgb: RGB) -> ColorRGBA:
    r, g, b = (c / 255.0 for c in rgb)
    return ColorRGBA(r=r, g=g, b=b, a=1.0)


def lift(rgb: Sequence[float], strength: float = LIFT) -> tuple[float, float, float]:
    """A color in [0, 1] moved toward white by how dark it is."""
    r, g, b = rgb
    luma = 0.3 * r + 0.59 * g + 0.11 * b
    share = min(1.0, strength * (1.0 - (max(r, g, b) + luma) / 2.0))
    return r + (1.0 - r) * share, g + (1.0 - g) * share, b + (1.0 - b) * share


def bright(color: str) -> str:
    """An rviz color string at full brightness, hue and saturation kept below 0.75."""
    h, s, _ = colorsys.rgb_to_hsv(*(float(c) / 255.0 for c in color.split(";")))
    return rviz_color([255.0 * c for c in colorsys.hsv_to_rgb(h, min(s, 0.75), 1.0)])


def _lift_text(values: str, strength: float = LIFT) -> str:
    r, g, b, *rest = (float(v) for v in values.split())
    return " ".join(f"{v:.4g}" for v in (*lift((r, g, b), strength), *rest))


def _mesh_path(uri: str) -> Path:
    scheme, _, rest = uri.partition("://")
    if scheme.lower() == "file":
        return Path(rest)
    package, _, relative = rest.partition("/")
    return Path(get_package_share_directory(package)) / relative


def light_mesh(uri: str) -> str:
    """The URI of a copy of an untextured .dae with lifted colors, `uri` itself when it has none to lift."""
    try:
        source = _mesh_path(uri)
        stat = source.stat()
    except (PackageNotFoundError, FileNotFoundError):
        return uri
    key = hashlib.sha256(f"{source}:{stat.st_size}:{stat.st_mtime_ns}:{LIFT}".encode()).hexdigest()[:16]
    copy = Path(tempfile.gettempdir()) / f"rviz_look_{os.getuid()}" / f"{key}_{source.name}"
    if not copy.exists():
        data = source.read_bytes()
        if b"<init_from>" in data:
            return uri
        lifted, count = _DIFFUSE.subn(lambda m: m[1] + _lift_text(m[2].decode()).encode() + m[3], data)
        if not count:
            return uri
        copy.parent.mkdir(exist_ok=True)
        part = copy.with_suffix(f".{os.getpid()}")
        part.write_bytes(lifted)
        part.replace(copy)
    return f"file://{copy}"


def light_urdf(urdf: str) -> str:
    urdf = _RGBA.sub(lambda m: f"{m[1]}{m[2]}{_lift_text(m[3])}{m[2]}", urdf)
    return _DAE.sub(lambda m: f"{m[1]}{m[2]}{light_mesh(m[3])}{m[2]}", urdf)


def light_body(urdf: str) -> str:
    """The URDF of a pedestrian body in light colors, its eyes stay dark."""
    return _RGBA.sub(lambda m: m[0] if max(float(v) for v in m[3].split()[:3]) < EYES else f"{m[1]}{m[2]}{_lift_text(m[3], BODY_LIFT)}{m[2]}", urdf)


def light_color(color: ColorRGBA) -> ColorRGBA:
    """A marker color for the dark ground: brighter and a little whiter."""
    peak = max(color.r, color.g, color.b)
    gain = 1.0 + 0.7 * (1.0 / peak - 1.0) if peak else 1.0
    r, g, b = (0.35 + 0.65 * gain * c for c in (color.r, color.g, color.b))
    return ColorRGBA(r=r, g=g, b=b, a=color.a + 0.25 * (1.0 - color.a) if color.a else 0.0)


def ink_color(color: ColorRGBA) -> ColorRGBA:
    """A text color for the light ground."""
    return ColorRGBA(r=0.45 * color.r, g=0.45 * color.g, b=0.45 * color.b, a=color.a)


def repaint_markers(palette: Palette, markers: MarkerArray) -> MarkerArray:
    """The markers readable on the palette's ground, walls in its wall color, object labels small and quiet."""
    for marker in markers.markers:
        if marker.ns == "walls":
            marker.color = ros_color(palette.walls)
        elif palette.lights_models:
            marker.color = light_color(marker.color)
            marker.colors = [light_color(color) for color in marker.colors]
        elif marker.type == Marker.TEXT_VIEW_FACING:
            marker.color = ink_color(marker.color)
        if marker.ns.endswith("_label"):
            marker.color.a = LABEL_ALPHA
            marker.scale.z *= LABEL_SIZE
    return markers


class ArenaLook:
    def __init__(self, node: rclpy.node.Node, env_ns: str, theme: str) -> None:
        self._node = node
        self._env_ns = env_ns
        self._theme = theme
        self._palette = PALETTES[theme]
        self._assets = Path(get_package_share_directory("rviz_utils")) / "config" / "look"
        self._copies: dict[str, rclpy.publisher.Publisher] = {}

    @functools.cached_property
    def _window_files(self) -> Path:
        """The window style and palette files, filled with the palette's colors."""
        folder = Path(tempfile.mkdtemp(prefix="rviz_window_"))
        colors = {name: ",".join(map(str, value)) for name, value in dataclasses.asdict(self._palette).items() if isinstance(value, tuple)}
        for name in ("window.qss", "kdeglobals"):
            (folder / name).write_text(string.Template((self._assets / name).read_text()).substitute(colors))
        return folder

    def window_arguments(self) -> list[str]:
        return ["-s", str(self._assets / f"splash-{self._theme}.png"), "-stylesheet", str(self._window_files / "window.qss")]

    def window_environment(self) -> dict[str, str]:
        """Qt reads the window palette from the kdeglobals file, task_generator_gui the icon of the Arena panels and tool."""
        config_dirs = os.environ.get("XDG_CONFIG_DIRS") or "/etc/xdg"
        return {"ARENA_ICON": str(self._assets / f"icon-{self._theme}.png"), "QT_QPA_PLATFORMTHEME": "kde", "KDE_SESSION_VERSION": "5", "XDG_CONFIG_DIRS": f"{self._window_files}:{config_dirs}"}

    def dress_scene(self, manager: Mapping[str, Any]) -> None:
        manager["Global Options"]["Background Color"] = rviz_color(self._palette.ground)
        manager["Displays"].append(
            {
                "Class": "rviz_default_plugins/Grid",
                "Name": "Grid",
                "Enabled": True,
                "Cell Size": 1,
                "Plane Cell Count": 200,
                "Color": rviz_color(self._palette.grid),
                "Alpha": 0.6,
                "Offset": {"X": 0, "Y": 0, "Z": 0.005},
            }
        )

    def dress_display(self, kind: DisplayKind, display: dict[str, Any]) -> None:
        colors = self._palette
        match kind:
            case DisplayKind.MAP if display["Color Scheme"] == "map":
                display.update({"Class": MAP_CLASS, "Color Scheme": "arena_map", "Alpha": 1.0})
                display.update({"Free Color": rviz_color(colors.map_free), "Occupied Color": rviz_color(colors.map_occupied), "Unknown Color": rviz_color(colors.map_unknown)})
            case DisplayKind.MAP if display["Color Scheme"] == "costmap":
                display.update({"Class": MAP_CLASS, "Color Scheme": "arena_costmap", "Alpha": 0.9})
                display.update({"Cost Color": rviz_color(colors.cost), "Inscribed Color": rviz_color(colors.cost_inscribed), "Lethal Color": rviz_color(colors.cost_lethal), "Unknown Color": rviz_color(colors.map_occupied)})
            case DisplayKind.PATH:
                if display["Color"] == DEFAULT_PLAN:
                    display["Color"] = rviz_color(colors.local_plan)
                elif colors.lights_models:
                    display["Color"] = bright(display["Color"])
                display.update({"Alpha": 1.0, "Line Style": "Billboards"})
            case DisplayKind.LASER_SCAN if display["Color"] == DEFAULT_WHITE:
                display.update({"Color Transformer": "FlatColor", "Color": rviz_color(colors.lidar), "Size (Pixels)": 4})
            case DisplayKind.POINTS_3D if display["Color"] == DEFAULT_WHITE:
                display.update({"Color Transformer": "FlatColor", "Color": rviz_color(colors.cloud), "Alpha": 0.5 * display["Alpha"]})
            case DisplayKind.POSE if display["Color"] == DEFAULT_GOAL:
                display["Color"] = rviz_color(colors.goal)
            case DisplayKind.POLYGON if display["Color"] == DEFAULT_WHITE:
                display["Color"] = rviz_color(colors.footprint)
            case DisplayKind.ODOM:
                display["Shape"] = {"Value": "Arrow", "Color": rviz_color(colors.heading), "Shaft Length": 0.5, "Shaft Radius": 0.03, "Head Length": 0.2, "Head Radius": 0.08}
            case DisplayKind.MARKER_ARRAY:
                topic = display["Topic"]
                topic["Value"] = self._copy(MarkerArray, topic["Value"], functools.partial(repaint_markers, colors), latched=topic["Durability Policy"] == "Transient Local")
            case DisplayKind.ROBOT_MODEL if colors.lights_models:
                display["Description Topic"]["Value"] = self._copy(String, display["Description Topic"]["Value"], self._light_robot)
            case DisplayKind.PEDESTRIANS if colors.lights_models:
                display["Namespace"] = self._copy_bodies(display["Namespace"])

    def _light_robot(self, msg: String) -> String:
        return String(data=light_urdf(msg.data))

    def _light_body(self, msg: String) -> String:
        return String(data=light_body(msg.data))

    def _viewer_topic(self, topic: str) -> str:
        return f"{self._env_ns}/viewer/{self._theme}/{topic.removeprefix(self._env_ns).lstrip('/')}"

    def _copy[T: Msg](self, msg_type: type[T], topic: str, change: Callable[[T], T], latched: bool = True) -> str:
        """Publish the changed messages of a topic under the env's viewer namespace, whose topic is returned. An unlatched copy runs only while watched."""
        copy = self._viewer_topic(topic)
        if copy not in self._copies:
            publisher = self._copies[copy] = self._node.create_publisher(msg_type, copy, _LATCHED if latched else 5)

            def forward(data: bytes) -> None:
                if latched or publisher.get_subscription_count():
                    publisher.publish(change(deserialize_message(data, msg_type)))

            self._node.create_subscription(msg_type, topic, forward, _LATCHED if latched else _LIVE, raw=True)
        return copy

    def _copy_bodies(self, namespace: str) -> str:
        bodies = f"{namespace}/humans/bodies"

        def track(msg: IdsList) -> IdsList:
            for body_id in msg.ids:
                self._copy(String, f"{bodies}/{body_id}/urdf", self._light_body)
            return msg

        self._copy(IdsList, f"{bodies}/tracked", track)
        return self._viewer_topic(namespace).rstrip("/")
