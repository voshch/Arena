"""The mark drawn from its geometry at an exact pixel size, as a PNG with a transparent ground."""

import math
import struct
import zlib

CENTER = (79.375, 79.375)
CORNERS = ((157.427, 79.375), (118.401, 146.968), (40.349, 146.968), (1.323, 79.375), (40.349, 11.782), (118.401, 11.782))
STROKE = 2.646
BASE = 146.968
BAR = 20.726
SHORT, MEDIUM, LONG = 22.685, 33.798, 44.91
STARTS = (42.995, 69.011, 95.028)
GROUPS = ((0.0, (SHORT, MEDIUM, LONG)), (121.15359, (MEDIUM, SHORT, LONG)), (-120.0, (SHORT, LONG, MEDIUM)))
WIDTH = 159.16
HEIGHT = 137.832
MIN_STROKE_PX = 2.0
MIN_GAP_PX = 1.4


def _segment(row: bytearray, y: float, x0: int, x1: int, scale: float, bar: tuple[float, ...], ink: tuple[int, int, int]) -> None:
    """Blend one bar (center, half sizes, direction) into a row of RGBA pixels."""
    cx, cy, half_u, half_v, cos, sin = bar
    dy = (y - cy) * scale
    half_u, half_v = half_u * scale + 0.5, half_v * scale + 0.5
    for x in range(x0, x1):
        dx = x + 0.5 - cx * scale
        u = half_u - abs(dx * cos + dy * sin)
        if u <= 0:
            continue
        v = half_v - abs(dy * cos - dx * sin)
        if v <= 0:
            continue
        cover = min(u, 1.0) * min(v, 1.0)
        at = 4 * x
        if cover * 255 > row[at + 3]:
            row[at : at + 4] = bytes((*ink, round(cover * 255)))


def png(width: int, height: int, inks: tuple[tuple[int, int, int], ...]) -> bytes:
    """The mark height pixels high at the left of a width by height picture, in the inks of its bars and outline. Outline and gaps never get thinner than they stay visible."""
    scale = height / HEIGHT
    left, top = CENTER[0] - WIDTH / 2, CENTER[1] - HEIGHT / 2
    stroke = max(STROKE, MIN_STROKE_PX / scale)
    shrink = max(0.0, MIN_GAP_PX / scale - (STARTS[1] - STARTS[0] - BAR)) / 2
    ink, red, taupe, outline = inks
    bars = []
    for angle, lengths in GROUPS:
        cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        for start, length, color in zip(STARTS, lengths, (ink, red, taupe), strict=True):
            x, y = start + BAR / 2 - CENTER[0], BASE - length / 2 - CENTER[1]
            bars.append(((x * cos - y * sin + CENTER[0] - left, x * sin + y * cos + CENTER[1] - top, BAR / 2 - shrink, length / 2, cos, sin), color))
    inset = (stroke - STROKE) / 2
    apothem = BASE - CENTER[1] - inset
    corners = [((x - CENTER[0]) * apothem / (BASE - CENTER[1]) + WIDTH / 2, (y - CENTER[1]) * apothem / (BASE - CENTER[1]) + HEIGHT / 2) for x, y in CORNERS]
    sides = []
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1], strict=True):
        length = math.hypot(bx - ax, by - ay)
        sides.append(((ax + bx) / 2, (ay + by) / 2, length / 2 + stroke * 0.28, stroke / 2, (bx - ax) / length, (by - ay) / length))
    shapes = [*bars, *((side, outline) for side in sides)]
    extents = [(abs(s[2] * s[4]) + abs(s[3] * s[5]), abs(s[2] * s[5]) + abs(s[3] * s[4])) for s, _ in shapes]
    rows = []
    for j in range(height):
        row = bytearray(4 * width)
        y = (j + 0.5) / scale
        for (shape, color), (reach_x, reach_y) in zip(shapes, extents, strict=True):
            if abs(y - shape[1]) > reach_y + 1 / scale:
                continue
            x0, x1 = (shape[0] - reach_x) * scale - 1, (shape[0] + reach_x) * scale + 2
            if abs(shape[5]) > 0.1 and shape[3] < BAR / 4:
                middle, spread = shape[0] + (y - shape[1]) * shape[4] / shape[5], shape[3] / abs(shape[5]) + 1 / scale
                x0, x1 = max(x0, (middle - spread) * scale - 1), min(x1, (middle + spread) * scale + 2)
            _segment(row, y, max(0, int(x0)), min(width, int(x1)), scale, shape, color)
        rows.append(b"\0" + bytes(row))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b"")
