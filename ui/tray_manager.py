"""System tray menu and Voice & Model Settings dialog for TTS/STT."""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSpinBox,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from core.settings import OverlaySettings
from services.credentials import (
    AZURE_TRANSLATOR_KEY,
    GOOGLE_CLOUD_TRANSLATE_KEY,
    CredentialStore,
)
from ui.styles import ACCENT_CYAN, SETTINGS_DIALOG_QSS

EN_VOICES = ("en-CA-ClaraNeural", "en-CA-LiamNeural")
FR_VOICES = ("fr-CA-SylvieNeural", "fr-CA-JeanNeural", "fr-CA-AntoineNeural")
WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3")
TRANSLATION_PROVIDERS: tuple[tuple[str, str], ...] = (
    ("Google Translate (Free — No Key)", "google_free"),
    ("Azure AI Translator (Official F0)", "azure"),
    ("Google Cloud Translation (Official)", "google_cloud"),
    ("Disabled (Offline Only)", "disabled"),
)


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
    """Lightweight dark-styled dialog editing OverlaySettings and CredentialStore keys."""

    def __init__(
        self,
        settings: OverlaySettings,
        credential_store: CredentialStore | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._credential_store = credential_store
        self.setWindowTitle("TTS/STT — Voice & Model Settings")
        self.setMinimumWidth(440)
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

        self.auto_stt_delay_spin = QSpinBox(self)
        self.auto_stt_delay_spin.setRange(1, 60)
        self.auto_stt_delay_spin.setSuffix(" s")
        self.auto_stt_delay_spin.setToolTip(
            "Seconds to wait in an empty or cleared box before Auto-STT starts listening"
        )
        self.auto_stt_delay_spin.setValue(settings.auto_stt_delay_seconds)
        form.addRow("Auto-STT Delay:", self.auto_stt_delay_spin)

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

        # Online Translation section
        translation_group = QGroupBox("Online Translation", self)
        translation_group.setStyleSheet(
            "QGroupBox { border: 1px solid rgba(255,255,255,0.12); "
            "border-radius: 8px; margin-top: 8px; padding: 12px 10px 10px 10px; "
            "color: #E2E8F0; font-weight: 600; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }"
        )
        t_layout = QVBoxLayout(translation_group)
        t_form = QFormLayout()
        t_form.setSpacing(8)

        self.translation_provider_combo = QComboBox(self)
        for label, provider_id in TRANSLATION_PROVIDERS:
            self.translation_provider_combo.addItem(label, provider_id)
        p_idx = self.translation_provider_combo.findData(settings.translation_provider)
        self.translation_provider_combo.setCurrentIndex(p_idx if p_idx >= 0 else 0)
        t_form.addRow("Provider:", self.translation_provider_combo)

        self.auto_speak_translation_checkbox = QCheckBox(
            "Auto-speak after translating",
            self,
        )
        self.auto_speak_translation_checkbox.setChecked(settings.auto_speak_translation)
        t_form.addRow("", self.auto_speak_translation_checkbox)
        t_layout.addLayout(t_form)

        # Contextual credentials widget (Azure / Google Cloud)
        self.credentials_container = QWidget(self)
        cred_form = QFormLayout(self.credentials_container)
        cred_form.setContentsMargins(0, 4, 0, 0)
        cred_form.setSpacing(8)

        self.azure_region_label = QLabel("Azure Region:", self.credentials_container)
        self.azure_region_edit = QLineEdit(self.credentials_container)
        self.azure_region_edit.setText(settings.azure_translator_region)
        self.azure_region_edit.setPlaceholderText("canadacentral")
        cred_form.addRow(self.azure_region_label, self.azure_region_edit)

        key_row_widget = QWidget(self.credentials_container)
        key_row = QHBoxLayout(key_row_widget)
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.setSpacing(6)

        self.api_key_edit = QLineEdit(key_row_widget)
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("Enter API key…")
        key_row.addWidget(self.api_key_edit, 1)

        self.toggle_key_btn = QPushButton("Show", key_row_widget)
        self.toggle_key_btn.clicked.connect(self._on_toggle_key_visibility)
        key_row.addWidget(self.toggle_key_btn)

        self.save_key_btn = QPushButton("Save", key_row_widget)
        self.save_key_btn.clicked.connect(self._on_save_key_clicked)
        key_row.addWidget(self.save_key_btn)

        self.clear_key_btn = QPushButton("Clear", key_row_widget)
        self.clear_key_btn.clicked.connect(self._on_clear_key_clicked)
        key_row.addWidget(self.clear_key_btn)

        cred_form.addRow("API Key:", key_row_widget)

        self.key_status_badge = QLabel("Not set", self.credentials_container)
        cred_form.addRow("Vault Status:", self.key_status_badge)

        t_layout.addWidget(self.credentials_container)
        layout.addWidget(translation_group)

        self.translation_provider_combo.currentIndexChanged.connect(
            self._on_provider_changed
        )
        self._sync_translation_fields()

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

    def _active_provider_id(self) -> str:
        data = self.translation_provider_combo.currentData()
        return str(data) if data else "google_free"

    def _active_key_name(self) -> str | None:
        provider_id = self._active_provider_id()
        if provider_id == "azure":
            return AZURE_TRANSLATOR_KEY
        if provider_id == "google_cloud":
            return GOOGLE_CLOUD_TRANSLATE_KEY
        return None

    def _on_provider_changed(self) -> None:
        self.api_key_edit.clear()
        self._sync_translation_fields()

    def _sync_translation_fields(self) -> None:
        provider_id = self._active_provider_id()
        needs_key = provider_id in ("azure", "google_cloud")
        self.credentials_container.setVisible(needs_key)

        is_azure = provider_id == "azure"
        self.azure_region_label.setVisible(is_azure)
        self.azure_region_edit.setVisible(is_azure)

        self._refresh_key_badge()

    def _refresh_key_badge(self) -> None:
        key_name = self._active_key_name()
        has_secret = (
            key_name is not None
            and self._credential_store is not None
            and self._credential_store.has_key(key_name)
        )
        if has_secret:
            self.key_status_badge.setText("Saved in Credential Manager")
            self.key_status_badge.setStyleSheet(
                "color: #38BDF8; font-weight: 600;"
            )
        else:
            self.key_status_badge.setText("Not set")
            self.key_status_badge.setStyleSheet("color: #94A3B8;")

    def _on_toggle_key_visibility(self) -> None:
        if self.api_key_edit.echoMode() == QLineEdit.EchoMode.Password:
            self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal)
            self.toggle_key_btn.setText("Hide")
        else:
            self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
            self.toggle_key_btn.setText("Show")

    def _on_save_key_clicked(self) -> None:
        key_name = self._active_key_name()
        secret = self.api_key_edit.text().strip()
        if key_name and secret and self._credential_store is not None:
            self._credential_store.set_key(key_name, secret)
            self.api_key_edit.clear()
            self._refresh_key_badge()

    def _on_clear_key_clicked(self) -> None:
        key_name = self._active_key_name()
        if key_name and self._credential_store is not None:
            self._credential_store.delete_key(key_name)
        self.api_key_edit.clear()
        self._refresh_key_badge()

    def apply_to_settings(self) -> OverlaySettings:
        """Apply dialog inputs onto OverlaySettings (and save any pending API key)."""
        self._settings.en_voice = (
            self.en_voice_combo.currentText().strip() or "en-CA-ClaraNeural"
        )
        self._settings.fr_voice = (
            self.fr_voice_combo.currentText().strip() or "fr-CA-SylvieNeural"
        )
        self._settings.whisper_model = (
            self.whisper_combo.currentText().strip() or "small"
        )
        self._settings.auto_stt_delay_seconds = int(self.auto_stt_delay_spin.value())
        self._settings.replace_on_paste = self.replace_checkbox.isChecked()
        self._settings.hotkey_auto_paste = (
            self.hotkey_auto_paste_checkbox.isChecked()
        )
        self._settings.translation_provider = self._active_provider_id()
        self._settings.azure_translator_region = (
            self.azure_region_edit.text().strip() or "canadacentral"
        )
        self._settings.auto_speak_translation = (
            self.auto_speak_translation_checkbox.isChecked()
        )

        key_name = self._active_key_name()
        pending_secret = self.api_key_edit.text().strip()
        if key_name and pending_secret and self._credential_store is not None:
            self._credential_store.set_key(key_name, pending_secret)
            self.api_key_edit.clear()
            self._refresh_key_badge()

        return self._settings


class TrayManager(QObject):
    """System tray icon and context menu for TTS/STT."""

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
        self.tray_icon.setToolTip("TTS/STT (Ctrl+Shift+Space)")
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
