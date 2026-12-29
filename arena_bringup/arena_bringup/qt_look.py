"""Arena's dark and light look for its own Qt windows."""

from python_qt_binding.QtGui import QColor, QPalette
from python_qt_binding.QtWidgets import QApplication, QWidget

_ROLES = (
    QPalette.ColorRole.Window,
    QPalette.ColorRole.WindowText,
    QPalette.ColorRole.Base,
    QPalette.ColorRole.AlternateBase,
    QPalette.ColorRole.Text,
    QPalette.ColorRole.Button,
    QPalette.ColorRole.ButtonText,
    QPalette.ColorRole.ToolTipBase,
    QPalette.ColorRole.ToolTipText,
    QPalette.ColorRole.Highlight,
    QPalette.ColorRole.HighlightedText,
    QPalette.ColorRole.Link,
    QPalette.ColorRole.PlaceholderText,
)
_COLORS = {
    "dark": ("#17181b", "#e6e6e6", "#1f2125", "#2a2c31", "#e6e6e6", "#2a2c31", "#e6e6e6", "#2a2c31", "#e6e6e6", "#e83030", "#ffffff", "#ff7a7a", "#8a8c92"),
    "light": ("#ebebeb", "#101010", "#fafafa", "#e0e0e3", "#101010", "#dedee1", "#101010", "#fafafa", "#101010", "#ab0000", "#ffffff", "#ab0000", "#77787d"),
}
_DISABLED = {"dark": "#6d6f75", "light": "#9a9ba0"}


def own_window(plugin: str) -> QWidget | None:
    """The rqt window opened for plugin alone, None inside a larger rqt."""
    return next((window for window in QApplication.topLevelWidgets() if window.windowTitle().startswith(f"{plugin}__")), None)


def dress(theme: str) -> None:
    """Give every window of this process the dark or light look."""
    palette = QPalette()
    for role, color in zip(_ROLES, _COLORS[theme], strict=True):
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(_DISABLED[theme]))
    QApplication.setStyle("Fusion")
    QApplication.setPalette(palette)
