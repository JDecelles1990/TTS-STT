"""PySide6 overlay UI components for TTS/STT."""

from ui.countdown_bar import CountdownBar
from ui.effects import (
    NEON_HALO_MARGIN,
    InteractiveGlassButton,
    IridescentBackdropController,
    IridescentLanguagePill,
)
from ui.overlay_window import OverlayWindow
from ui.qt_bridge import OverlayQtBridge, QTimerDriver
from ui.reading_editor import ReadingEditor
from ui.tray_manager import SettingsDialog, TrayManager

__all__ = [
    "CountdownBar",
    "InteractiveGlassButton",
    "IridescentBackdropController",
    "IridescentLanguagePill",
    "NEON_HALO_MARGIN",
    "OverlayQtBridge",
    "OverlayWindow",
    "QTimerDriver",
    "ReadingEditor",
    "SettingsDialog",
    "TrayManager",
]
