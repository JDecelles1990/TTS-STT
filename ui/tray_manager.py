"""System tray menu and Voice & Model Settings dialog for QuickVoiceOverlay."""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from core.settings import OverlaySettings
from ui.styles import ACCENT_CYAN, SETTINGS_DIALOG_QSS

EN_VOICES = ("en-CA-ClaraNeural", "en-CA-LiamNeural")
FR_VOICES = ("fr-CA-SylvieNeural", "fr-CA-JeanNeural", "fr-CA-AntoineNeural")
WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3")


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


class SettingsDialog(QDialog):
    """Lightweight dark-styled dialog editing OverlaySettings."""

    def __init__(
        self,
        settings: OverlaySettings,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self.setWindowTitle("QuickVoiceOverlay — Voice & Model Settings")
        self.setMinimumWidth(380)
        self.setStyleSheet(SETTINGS_DIALOG_QSS)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)

        self.en_voice_combo = QComboBox(self)
        self.en_voice_combo.setEditable(True)
        self.en_voice_combo.addItems(list(EN_VOICES))
        self.en_voice_combo.setCurrentText(settings.en_voice)
        form.addRow("English (CA) Voice:", self.en_voice_combo)

        self.fr_voice_combo = QComboBox(self)
        self.fr_voice_combo.setEditable(True)
        self.fr_voice_combo.addItems(list(FR_VOICES))
        self.fr_voice_combo.setCurrentText(settings.fr_voice)
        form.addRow("Français (CA) Voice:", self.fr_voice_combo)

        self.whisper_combo = QComboBox(self)
        self.whisper_combo.addItems(list(WHISPER_MODELS))
        idx = self.whisper_combo.findText(settings.whisper_model)
        if idx >= 0:
            self.whisper_combo.setCurrentIndex(idx)
        else:
            self.whisper_combo.setCurrentText(settings.whisper_model)
        form.addRow("Whisper Model:", self.whisper_combo)

        self.replace_checkbox = QCheckBox("Replace existing text on paste", self)
        self.replace_checkbox.setChecked(settings.replace_on_paste)
        form.addRow("", self.replace_checkbox)

        self.hotkey_auto_paste_checkbox = QCheckBox(
            "Global hotkey (Ctrl+Shift+Space) auto-speaks clipboard",
            self,
        )
        self.hotkey_auto_paste_checkbox.setChecked(settings.hotkey_auto_paste)
        form.addRow("", self.hotkey_auto_paste_checkbox)

        layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Save", self)
        save_btn.setObjectName("SaveButton")
        save_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

    def apply_to_settings(self) -> OverlaySettings:
        """Apply dialog inputs onto the OverlaySettings instance and return it."""
        self._settings.en_voice = self.en_voice_combo.currentText().strip() or "en-CA-ClaraNeural"
        self._settings.fr_voice = self.fr_voice_combo.currentText().strip() or "fr-CA-SylvieNeural"
        self._settings.whisper_model = self.whisper_combo.currentText().strip() or "small"
        self._settings.replace_on_paste = self.replace_checkbox.isChecked()
        self._settings.hotkey_auto_paste = self.hotkey_auto_paste_checkbox.isChecked()
        return self._settings


class TrayManager(QObject):
    """System tray icon and context menu for QuickVoiceOverlay."""

    show_hide_requested = Signal()
    paste_read_requested = Signal()
    settings_requested = Signal()
    quit_requested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.icon = create_overlay_icon()
        self.menu = QMenu()

        self.show_action = QAction("Show / Hide Overlay", self.menu)
        self.paste_action = QAction("Paste & Read Clipboard", self.menu)
        self.settings_action = QAction("Voice & Model Settings", self.menu)
        self.quit_action = QAction("Quit", self.menu)

        self.show_action.triggered.connect(self.show_hide_requested.emit)
        self.paste_action.triggered.connect(self.paste_read_requested.emit)
        self.settings_action.triggered.connect(self.settings_requested.emit)
        self.quit_action.triggered.connect(self.quit_requested.emit)

        self.menu.addAction(self.show_action)
        self.menu.addAction(self.paste_action)
        self.menu.addSeparator()
        self.menu.addAction(self.settings_action)
        self.menu.addSeparator()
        self.menu.addAction(self.quit_action)

        self.tray_icon = QSystemTrayIcon(self.icon, self)
        self.tray_icon.setToolTip("QuickVoiceOverlay (Ctrl+Shift+Space)")
        self.tray_icon.setContextMenu(self.menu)
        self.tray_icon.activated.connect(self._on_tray_activated)

    def show(self) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray_icon.show()

    def hide(self) -> None:
        self.tray_icon.hide()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.show_hide_requested.emit()
