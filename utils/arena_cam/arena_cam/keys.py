"""Key tables for the drive panel: physical position first, Qt key as the fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING

from python_qt_binding.QtCore import Qt

if TYPE_CHECKING:
    from python_qt_binding.QtGui import QKeyEvent

# xkb keycodes (evdev + 8): the physical key, identical under any layout.
_SCANCODES = {
    25: "w",
    38: "a",
    39: "s",
    40: "d",
    24: "q",
    26: "e",
    113: "left",
    114: "right",
    111: "up",
    116: "down",
    34: "[",
    35: "]",
    23: "tab",
    41: "f",
    43: "h",
    10: "1",
    12: "3",
    16: "7",
    65: "space",
    33: "p",
    27: "r",
}

# Layout-dependent Qt keys, for platforms that report no scancode or one outside the
# table (xorgxrdp numbers the arrows 98/100/102/104 rather than evdev's 111-116).
_KEYS = {
    Qt.Key.Key_W: "w",
    Qt.Key.Key_A: "a",
    Qt.Key.Key_S: "s",
    Qt.Key.Key_D: "d",
    Qt.Key.Key_Q: "q",
    Qt.Key.Key_E: "e",
    Qt.Key.Key_Left: "left",
    Qt.Key.Key_Right: "right",
    Qt.Key.Key_Up: "up",
    Qt.Key.Key_Down: "down",
    Qt.Key.Key_BracketLeft: "[",
    Qt.Key.Key_BracketRight: "]",
    Qt.Key.Key_Tab: "tab",
    Qt.Key.Key_F: "f",
    Qt.Key.Key_H: "h",
    Qt.Key.Key_1: "1",
    Qt.Key.Key_3: "3",
    Qt.Key.Key_7: "7",
    Qt.Key.Key_Space: "space",
    Qt.Key.Key_P: "p",
    Qt.Key.Key_R: "r",
}


def label(event: QKeyEvent) -> str | None:
    """Logical label of a key event, None when it is not bound."""
    return _SCANCODES.get(event.nativeScanCode()) or _KEYS.get(event.key())
