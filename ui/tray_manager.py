"""System tray icon and context menu for TTS/STT."""

from __future__ import annotations

from PySide6.QtCore import QObject, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QColor, QGuiApplication, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from ui.settings_page import (  # noqa: F401
    EN_VOICES,
    FR_VOICES,
    TRANSLATION_PROVIDERS,
    WHISPER_MODELS,
)
from ui.styles import ACCENT_CYAN


def create_overlay_icon() -> QIcon:
    """Generate a crisp monochrome/dark-glass tray icon with cyan voice bars."""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(QPen(QColor(255, 255, 255, 190), 2.5))
    painter.setBrush(QColor(14, 14, 18, 240))
    painter.drawRoundedRect(4, 4, 56, 56, 14, 14)

    bar_pen = QPen(QColor(ACCENT_CYAN), 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(bar_pen)
    painter.drawLine(20, 26, 20, 38)
    painter.drawLine(32, 16, 32, 48)
    painter.drawLine(44, 24, 44, 40)
    painter.end()

    return QIcon(pixmap)


_TRAY_RETRY_INTERVAL_MS = 1000
_TRAY_MAX_RETRIES = 30


class TrayManager(QObject):
    """System tray icon and context menu for TTS/STT."""

    show_hide_requested = Signal()
    paste_read_requested = Signal()
    pause_history_toggled = Signal(bool)
    forget_last_requested = Signal()
    settings_requested = Signal()
    start_at_login_toggled = Signal(bool)
    quit_requested = Signal()

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        history_logging_enabled: bool = True,
        start_at_login: bool = False,
    ) -> None:
        super().__init__(parent)
        self.icon = create_overlay_icon()
        self.menu = QMenu()

        self.show_action = QAction("Show / Hide Overlay", self.menu)
        self.paste_action = QAction("Paste & Read Clipboard", self.menu)
        self.pause_history_action = QAction("Pause History Logging", self.menu)
        self.pause_history_action.setCheckable(True)
        self.pause_history_action.setChecked(not history_logging_enabled)
        self.forget_last_action = QAction("Forget Last Entry", self.menu)
        self.settings_action = QAction("Voice & Model Settings", self.menu)
        self.start_at_login_action = QAction("Start at Windows Startup", self.menu)
        self.start_at_login_action.setCheckable(True)
        self.start_at_login_action.setChecked(bool(start_at_login))
        self.quit_action = QAction("Quit", self.menu)

        self.show_action.triggered.connect(self.show_hide_requested.emit)
        self.paste_action.triggered.connect(self.paste_read_requested.emit)
        self.pause_history_action.toggled.connect(self.pause_history_toggled.emit)
        self.forget_last_action.triggered.connect(self.forget_last_requested.emit)
        self.settings_action.triggered.connect(self.settings_requested.emit)
        self.start_at_login_action.toggled.connect(self.start_at_login_toggled.emit)
        self.quit_action.triggered.connect(self.quit_requested.emit)

        self.menu.addAction(self.show_action)
        self.menu.addAction(self.paste_action)
        self.menu.addSeparator()
        self.menu.addAction(self.pause_history_action)
        self.menu.addAction(self.forget_last_action)
        self.menu.addSeparator()
        self.menu.addAction(self.settings_action)
        self.menu.addAction(self.start_at_login_action)
        self.menu.addSeparator()
        self.menu.addAction(self.quit_action)

        self.tray_icon = QSystemTrayIcon(self.icon, self)
        self.tray_icon.setToolTip("TTS/STT (Ctrl+Shift+Space)")
        self.tray_icon.setContextMenu(self.menu)
        self.tray_icon.activated.connect(self._on_tray_activated)

        self._tray_retries = 0
        self._tray_retry_timer = QTimer(self)
        self._tray_retry_timer.setInterval(_TRAY_RETRY_INTERVAL_MS)
        self._tray_retry_timer.timeout.connect(self._retry_show_tray)

    def show(self) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray_retry_timer.stop()
            self._tray_retries = 0
            self.tray_icon.show()
            return
        if QGuiApplication.platformName().lower() != "offscreen":
            self._tray_retries = 0
            if not self._tray_retry_timer.isActive():
                self._tray_retry_timer.start()

    def _retry_show_tray(self) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray_retry_timer.stop()
            self._tray_retries = 0
            self.tray_icon.show()
            return
        self._tray_retries += 1
        if self._tray_retries >= _TRAY_MAX_RETRIES:
            self._tray_retry_timer.stop()

    def hide(self) -> None:
        self._tray_retry_timer.stop()
        self.tray_icon.hide()

    def set_history_logging_enabled(self, enabled: bool) -> None:
        """Sync the 'Pause History Logging' checkable action without re-emitting toggled."""
        was_blocked = self.pause_history_action.blockSignals(True)
        try:
            self.pause_history_action.setChecked(not bool(enabled))
        finally:
            self.pause_history_action.blockSignals(was_blocked)

    def set_start_at_login_enabled(self, enabled: bool) -> None:
        """Sync the 'Start at Windows Startup' checkable action without re-emitting toggled."""
        was_blocked = self.start_at_login_action.blockSignals(True)
        try:
            self.start_at_login_action.setChecked(bool(enabled))
        finally:
            self.start_at_login_action.blockSignals(was_blocked)

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.show_hide_requested.emit()
