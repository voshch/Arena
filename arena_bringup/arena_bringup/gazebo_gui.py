"""Gazebo GUI layout for a fixed-size viewport."""

from __future__ import annotations

import re

TOOLBAR_HEIGHT = 48
SPLIT_HANDLE_WIDTH = 1

_VIEWPORT_CAMERA = "Arena viewport camera"
_PANEL_NAMES = ("Component inspector", "Entity tree", _VIEWPORT_CAMERA)
_FLOATING_VIEWPORT_PLUGIN = """\
<plugin filename="ViewportCamera" name="Arena viewport camera">
  <gz-gui>
    <property type="bool" key="showTitleBar">false</property>
    <property type="string" key="state">floating</property>
    <property type="double" key="width">5</property>
    <property type="double" key="height">5</property>
  </gz-gui>
</plugin>
"""


def parse_resolution(value: str) -> tuple[int, int]:
    """Parse WxH into positive integers."""
    match = re.fullmatch(r"(\d+)x(\d+)", value.strip().lower())
    if match is None or not all(int(g) > 0 for g in match.groups()):
        raise ValueError(f"viewport.resolution: expected WxH, got {value!r}")
    return int(match.group(1)), int(match.group(2))


_STYLES = {
    "stock": '<style material_theme="Light" material_primary="DeepOrange" material_accent="LightBlue" toolbar_color_light="#f3f3f3" toolbar_text_color_light="#111111" toolbar_color_dark="#414141" toolbar_text_color_dark="#f3f3f3" plugin_toolbar_color_light="#bbdefb" plugin_toolbar_text_color_light="#111111" plugin_toolbar_color_dark="#607d8b" plugin_toolbar_text_color_dark="#eeeeee"/>',
    "dark": '<style material_theme="Dark" material_primary="#e83030" material_accent="#e83030" toolbar_color_light="#17181b" toolbar_text_color_light="#e6e6e6" toolbar_color_dark="#17181b" toolbar_text_color_dark="#e6e6e6" plugin_toolbar_color_light="#2a2c31" plugin_toolbar_text_color_light="#e6e6e6" plugin_toolbar_color_dark="#2a2c31" plugin_toolbar_text_color_dark="#e6e6e6"/>',
    "light": '<style material_theme="Light" material_primary="#ab0000" material_accent="#ab0000" toolbar_color_light="#ebebeb" toolbar_text_color_light="#101010" toolbar_color_dark="#ebebeb" toolbar_text_color_dark="#101010" plugin_toolbar_color_light="#d9d9dc" plugin_toolbar_text_color_light="#101010" plugin_toolbar_color_dark="#d9d9dc" plugin_toolbar_text_color_dark="#101010"/>',
}


def _accents(style: str) -> tuple[str, ...]:
    return tuple(re.findall(r'\bmaterial_(?:primary|accent)="([^"]*)"', style))


def _restyled(style: str, look: str) -> str:
    """The style of look in place of the stock one or one of Arena's, any other is the user's own and stays."""
    return _STYLES[look] if _accents(style) in {_accents(known) for known in _STYLES.values()} else style


def window_config(content: str, branded: bool, theme: str) -> str:
    """Give the window Arena's title and its dark or light style when branded, else neither, also when an earlier layout saved them."""
    content = re.sub(r"\s*<window_title>[^<]*</window_title>", "", content).replace(f"<title>{_VIEWPORT_CAMERA}</title>", "<title>Viewport camera</title>")
    content = re.sub(r"<style\b[^>]*/>", lambda style: _restyled(style[0], theme if branded else "stock"), content, count=1)
    if not branded:
        return content
    return re.sub(rf'(<plugin\b[^>]*\bname="{_VIEWPORT_CAMERA}"[^>]*>)', r"\1\n  <window_title>Arena - Gazebo</window_title>", content, count=1)


def fixed_viewport_config(content: str, resolution: tuple[int, int]) -> str:
    """Resize the window and drop the docked panels so the 3D view is exactly the resolution."""
    width, height = resolution
    for name in _PANEL_NAMES:
        content = re.sub(rf'<plugin\b[^>]*\bname="{re.escape(name)}"[^>]*>.*?</plugin>\s*', "", content, flags=re.DOTALL)
    content = re.sub(r"<width>\d+</width>", f"<width>{width + SPLIT_HANDLE_WIDTH}</width>", content, count=1)
    content = re.sub(r"<height>\d+</height>", f"<height>{height + TOOLBAR_HEIGHT}</height>", content, count=1)
    return content.rstrip() + "\n\n" + _FLOATING_VIEWPORT_PLUGIN
