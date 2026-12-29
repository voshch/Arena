"""The colors of the Arena look of rviz, one palette per theme."""

from __future__ import annotations

from dataclasses import dataclass

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Palette:
    """Scene colors, then the map display, then the window."""

    ground: RGB
    grid: RGB
    walls: RGB
    lidar: RGB
    cloud: RGB
    local_plan: RGB
    goal: RGB
    heading: RGB
    footprint: RGB

    map_free: RGB
    map_occupied: RGB
    map_unknown: RGB
    cost: RGB
    cost_inscribed: RGB
    cost_lethal: RGB

    text: RGB
    text_faint: RGB
    window: RGB
    view: RGB
    view_alternate: RGB
    raised: RGB
    bar: RGB
    border: RGB
    accent: RGB
    accent_deep: RGB
    selection: RGB

    lights_models: bool


PALETTES: dict[str, Palette] = {
    "dark": Palette(
        ground=(23, 24, 27),
        grid=(70, 78, 100),
        walls=(176, 189, 222),
        lidar=(255, 125, 0),
        cloud=(90, 165, 190),
        local_plan=(0, 235, 90),
        goal=(255, 85, 255),
        heading=(235, 238, 245),
        footprint=(255, 255, 255),
        map_free=(42, 44, 50),
        map_occupied=(150, 156, 172),
        map_unknown=(28, 29, 33),
        cost=(190, 0, 8),
        cost_inscribed=(255, 96, 44),
        cost_lethal=(255, 222, 160),
        text=(236, 236, 240),
        text_faint=(139, 141, 152),
        window=(35, 36, 41),
        view=(27, 28, 32),
        view_alternate=(35, 36, 41),
        raised=(47, 48, 54),
        bar=(23, 24, 27),
        border=(74, 76, 85),
        accent=(232, 46, 46),
        accent_deep=(176, 24, 28),
        selection=(125, 20, 23),
        lights_models=True,
    ),
    "light": Palette(
        ground=(222, 224, 229),
        grid=(176, 181, 194),
        walls=(48, 52, 66),
        lidar=(240, 100, 0),
        cloud=(70, 150, 172),
        local_plan=(0, 140, 60),
        goal=(190, 30, 170),
        heading=(28, 29, 33),
        footprint=(28, 29, 33),
        map_free=(250, 250, 252),
        map_occupied=(120, 125, 140),
        map_unknown=(206, 209, 216),
        cost=(226, 44, 44),
        cost_inscribed=(164, 8, 16),
        cost_lethal=(66, 4, 12),
        text=(28, 29, 33),
        text_faint=(120, 122, 132),
        window=(240, 240, 243),
        view=(255, 255, 255),
        view_alternate=(246, 246, 248),
        raised=(226, 227, 232),
        bar=(250, 250, 251),
        border=(176, 178, 188),
        accent=(214, 32, 36),
        accent_deep=(200, 28, 32),
        selection=(200, 28, 32),
        lights_models=False,
    ),
}
