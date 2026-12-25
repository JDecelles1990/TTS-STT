"""Inline scrollable dark neon glass Settings page embedded in the main window."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.settings import OverlaySettings
from services.credentials import (
    AZURE_TRANSLATOR_KEY,
    GOOGLE_CLOUD_TRANSLATE_KEY,
    CredentialStore,
)
from services.stt.whisper_provider import AudioDeviceInfo, list_audio_devices
from services.translate.ollama_provider import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    OllamaHealthStatus,
    check_ollama_health,
)
from ui.styles import SETTINGS_PAGE_QSS

EN_VOICES = ("en-CA-ClaraNeural", "en-CA-LiamNeural")
FR_VOICES = ("fr-CA-SylvieNeural", "fr-CA-JeanNeural", "fr-CA-AntoineNeural")
WHISPER_MODELS = ("base.en", "tiny", "base", "small", "medium", "large-v3")
STT_AUDIO_SOURCES: tuple[tuple[str, str], ...] = (
    ("System Audio (YouTube / Edge)", "system_loopback"),
    ("Microphone", "microphone"),
)
TRANSLATION_PROVIDERS: tuple[tuple[str, str], ...] = (
    ("Google Translate (Free — No Key)", "google_free"),
    ("Ollama (Local)", "ollama"),
    ("Azure AI Translator (Official F0)", "azure"),
    ("Google Cloud Translation (Official)", "google_cloud"),
    ("Disabled (Offline Only)", "disabled"),
)


class _OllamaHealthCheckThread(QThread):
    """Non-blocking worker checking local Ollama reachability and model presence."""

    def __init__(
        self,
        generation: int,
        checker: Callable[[str, str], OllamaHealthStatus],
        base_url: str,
        model: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.generation = generation
        self._checker = checker
        self._base_url = base_url
        self._model = model
        self.status = OllamaHealthStatus(
            reachable=False,
            model_installed=False,
            message="Offline — Ollama unreachable",
        )

    def run(self) -> None:
        try:
            self.status = self._checker(self._base_url, self._model)
        except Exception:  # noqa: BLE001
            self.status = OllamaHealthStatus(
                reachable=False,
                model_installed=False,
                message="Offline — Ollama unreachable",
            )


class SettingsPage(QWidget):
    """Scrollable inline Settings page replacing modal dialogs."""

    back_requested = Signal()
    settings_changed = Signal(object)

    def __init__(
        self,
        settings: OverlaySettings,
        credential_store: CredentialStore | None = None,
        device_lister: Callable[[str], list[AudioDeviceInfo]] | None = None,
        ollama_health_checker: Callable[[str, str], OllamaHealthStatus] | None = None,
        demo_mode: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._credential_store = credential_store
        self._device_lister = device_lister or list_audio_devices
        self._ollama_health_checker = ollama_health_checker or check_ollama_health
        self._demo_mode = bool(demo_mode)
        self._syncing = False
        self._health_gen = 0
        self._active_health_threads: set[_OllamaHealthCheckThread] = set()

        self.setObjectName("SettingsPage")
        self.setStyleSheet(SETTINGS_PAGE_QSS)
        self._build_ui()
        self.sync_from_settings(settings)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 4, 14, 8)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 2)
        header.setSpacing(8)
        self.back_btn = QPushButton("← Back", self)
        self.back_btn.setObjectName("BackButton")
        self.back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_btn.clicked.connect(self.back_requested.emit)
        header.addWidget(self.back_btn, 0)

        title = QLabel("Voice, Audio & Translation Settings", self)
        title.setStyleSheet("font-size: 13px; font-weight: 600; color: #F8FAFC;")
        header.addWidget(title, 1)
        root.addLayout(header)

        scroll = QScrollArea(self)
        scroll.setObjectName("SettingsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget(scroll)
        content.setObjectName("SettingsScrollContent")
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 2, 4, 6)
        body.setSpacing(8)

        # 1) Audio Source & STT
        stt_group = QGroupBox("Speech-to-Text & Audio Input", content)
        stt_form = QFormLayout(stt_group)
        stt_form.setSpacing(7)

        self.audio_source_combo = QComboBox(stt_group)
        for label, source_id in STT_AUDIO_SOURCES:
            self.audio_source_combo.addItem(label, source_id)
        stt_form.addRow("Audio Source:", self.audio_source_combo)

        dev_row_widget = QWidget(stt_group)
        dev_row = QHBoxLayout(dev_row_widget)
        dev_row.setContentsMargins(0, 0, 0, 0)
        dev_row.setSpacing(6)
        self.device_combo = QComboBox(dev_row_widget)
        dev_row.addWidget(self.device_combo, 1)
        self.refresh_devices_btn = QPushButton("↻", dev_row_widget)
        self.refresh_devices_btn.setFixedWidth(30)
        self.refresh_devices_btn.setToolTip("Refresh audio devices")
        self.refresh_devices_btn.clicked.connect(self.refresh_devices)
        dev_row.addWidget(self.refresh_devices_btn)
        stt_form.addRow("Device:", dev_row_widget)

        meter_row_widget = QWidget(stt_group)
        meter_row = QHBoxLayout(meter_row_widget)
        meter_row.setContentsMargins(0, 0, 0, 0)
        meter_row.setSpacing(8)
        self.audio_level_bar = QProgressBar(meter_row_widget)
        self.audio_level_bar.setObjectName("AudioLevelBar")
        self.audio_level_bar.setRange(0, 100)
        self.audio_level_bar.setValue(0)
        self.audio_level_bar.setTextVisible(False)
        meter_row.addWidget(self.audio_level_bar, 1)
        self.audio_level_label = QLabel("Quiet", meter_row_widget)
        self.audio_level_label.setMinimumWidth(68)
        self.audio_level_label.setStyleSheet("color: #94A3B8; font-size: 11px;")
        meter_row.addWidget(self.audio_level_label)
        stt_form.addRow("Input Level:", meter_row_widget)

        self.whisper_combo = QComboBox(stt_group)
        self.whisper_combo.addItems(list(WHISPER_MODELS))
        stt_form.addRow("Whisper Model:", self.whisper_combo)

        self.auto_stt_delay_spin = QSpinBox(stt_group)
        self.auto_stt_delay_spin.setRange(1, 60)
        self.auto_stt_delay_spin.setSuffix(" s")
        self.auto_stt_delay_spin.setToolTip(
            "Seconds to wait in an empty or cleared box before Auto-STT starts listening"
        )
        stt_form.addRow("Auto-STT Delay:", self.auto_stt_delay_spin)
        body.addWidget(stt_group)

        # 2) Voices & Behavior
        voice_group = QGroupBox("Voices & Behavior", content)
        voice_form = QFormLayout(voice_group)
        voice_form.setSpacing(7)

        self.en_voice_combo = QComboBox(voice_group)
        self.en_voice_combo.setEditable(True)
        self.en_voice_combo.addItems(list(EN_VOICES))
        voice_form.addRow("English (CA) Voice:", self.en_voice_combo)

        self.fr_voice_combo = QComboBox(voice_group)
        self.fr_voice_combo.setEditable(True)
        self.fr_voice_combo.addItems(list(FR_VOICES))
        voice_form.addRow("Français (CA) Voice:", self.fr_voice_combo)

        self.replace_checkbox = QCheckBox("Replace existing text on paste", voice_group)
        voice_form.addRow("", self.replace_checkbox)

        self.hotkey_auto_paste_checkbox = QCheckBox(
            "Global hotkey (Ctrl+Shift+Space) auto-speaks clipboard",
            voice_group,
        )
        voice_form.addRow("", self.hotkey_auto_paste_checkbox)
        body.addWidget(voice_group)

        # 3) Translation
        translation_group = QGroupBox("Translation", content)
        t_layout = QVBoxLayout(translation_group)
        t_form = QFormLayout()
        t_form.setSpacing(7)

        self.translation_provider_combo = QComboBox(translation_group)
        for label, provider_id in TRANSLATION_PROVIDERS:
            self.translation_provider_combo.addItem(label, provider_id)
        t_form.addRow("Provider:", self.translation_provider_combo)

        self.auto_speak_translation_checkbox = QCheckBox(
            "Auto-speak after translating",
            translation_group,
        )
        t_form.addRow("", self.auto_speak_translation_checkbox)
        t_layout.addLayout(t_form)

        self.credentials_container = QWidget(translation_group)
        cred_form = QFormLayout(self.credentials_container)
        cred_form.setContentsMargins(0, 4, 0, 0)
        cred_form.setSpacing(7)

        self.azure_region_label = QLabel("Azure Region:", self.credentials_container)
        self.azure_region_edit = QLineEdit(self.credentials_container)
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

        self.ollama_container = QWidget(translation_group)
        ollama_form = QFormLayout(self.ollama_container)
        ollama_form.setContentsMargins(0, 4, 0, 0)
        ollama_form.setSpacing(6)

        self.ollama_base_url_edit = QLineEdit(self.ollama_container)
        self.ollama_base_url_edit.setPlaceholderText(DEFAULT_OLLAMA_BASE_URL)
        self.ollama_base_url_edit.setToolTip(
            "Local Ollama HTTP endpoint (default: http://127.0.0.1:11434)"
        )
        ollama_form.addRow("Base URL:", self.ollama_base_url_edit)

        ollama_model_widget = QWidget(self.ollama_container)
        ollama_model_row = QHBoxLayout(ollama_model_widget)
        ollama_model_row.setContentsMargins(0, 0, 0, 0)
        ollama_model_row.setSpacing(6)

        self.ollama_model_edit = QLineEdit(ollama_model_widget)
        self.ollama_model_edit.setPlaceholderText(DEFAULT_OLLAMA_MODEL)
        self.ollama_model_edit.setToolTip(
            "Installed Ollama model name for local EN/FR-CA translation (e.g. qwen3.5:4b)"
        )
        ollama_model_row.addWidget(self.ollama_model_edit, 1)

        self.ollama_test_btn = QPushButton("Test", ollama_model_widget)
        self.ollama_test_btn.setToolTip(
            "Ping local Ollama and check if the configured model is installed"
        )
        self.ollama_test_btn.clicked.connect(self._on_test_ollama_clicked)
        ollama_model_row.addWidget(self.ollama_test_btn)
        ollama_form.addRow("Model:", ollama_model_widget)

        self.ollama_status_label = QLabel(
            "Local only — not tested",
            self.ollama_container,
        )
        self.ollama_status_label.setStyleSheet("color: #94A3B8; font-size: 11px;")
        self.ollama_status_label.setWordWrap(True)
        ollama_form.addRow("Status:", self.ollama_status_label)

        self.ollama_cloud_fallback_checkbox = QCheckBox(
            "Allow cloud fallback if Ollama is offline",
            self.ollama_container,
        )
        self.ollama_cloud_fallback_checkbox.setToolTip(
            "Off by default for privacy: when unchecked, confidential text is never sent to cloud APIs if Ollama fails."
        )
        ollama_form.addRow("", self.ollama_cloud_fallback_checkbox)

        t_layout.addWidget(self.ollama_container)
        body.addWidget(translation_group)
        body.addStretch(1)

        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        # Wire live-applying controls
        self.audio_source_combo.currentIndexChanged.connect(self._on_audio_source_changed)
        self.device_combo.currentIndexChanged.connect(self._on_live_control_changed)
        self.whisper_combo.currentIndexChanged.connect(self._on_live_control_changed)
        self.auto_stt_delay_spin.valueChanged.connect(self._on_live_control_changed)
        self.en_voice_combo.currentTextChanged.connect(self._on_live_control_changed)
        self.fr_voice_combo.currentTextChanged.connect(self._on_live_control_changed)
        self.replace_checkbox.toggled.connect(self._on_live_control_changed)
        self.hotkey_auto_paste_checkbox.toggled.connect(self._on_live_control_changed)
        self.translation_provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        self.auto_speak_translation_checkbox.toggled.connect(self._on_live_control_changed)
        self.azure_region_edit.editingFinished.connect(self._on_live_control_changed)
        self.ollama_base_url_edit.editingFinished.connect(self._on_live_control_changed)
        self.ollama_model_edit.editingFinished.connect(self._on_live_control_changed)
        self.ollama_cloud_fallback_checkbox.toggled.connect(
            self._on_live_control_changed
        )

    def sync_from_settings(self, settings: OverlaySettings) -> None:
        """Populate controls from OverlaySettings without triggering live-edit loops."""
        self._settings = settings
        self._syncing = True
        try:
            src_idx = self.audio_source_combo.findData(settings.stt_audio_source)
            self.audio_source_combo.setCurrentIndex(src_idx if src_idx >= 0 else 0)
            self._populate_device_combo(
                self._active_audio_source(),
                selected_name=settings.stt_device_name,
            )

            w_idx = self.whisper_combo.findText(settings.whisper_model)
            if w_idx >= 0:
                self.whisper_combo.setCurrentIndex(w_idx)
            else:
                self.whisper_combo.setCurrentText(settings.whisper_model)

            self.auto_stt_delay_spin.setValue(settings.auto_stt_delay_seconds)
            self.en_voice_combo.setCurrentText(settings.en_voice)
            self.fr_voice_combo.setCurrentText(settings.fr_voice)
            self.replace_checkbox.setChecked(settings.replace_on_paste)
            self.hotkey_auto_paste_checkbox.setChecked(settings.hotkey_auto_paste)

            p_idx = self.translation_provider_combo.findData(settings.translation_provider)
            self.translation_provider_combo.setCurrentIndex(p_idx if p_idx >= 0 else 0)
            self.auto_speak_translation_checkbox.setChecked(
                settings.auto_speak_translation
            )
            self.azure_region_edit.setText(settings.azure_translator_region)
            self.ollama_base_url_edit.setText(settings.ollama_base_url)
            self.ollama_model_edit.setText(settings.ollama_model)
            self.ollama_cloud_fallback_checkbox.setChecked(
                settings.ollama_allow_cloud_fallback
            )
            self._sync_translation_fields()
        finally:
            self._syncing = False

    def refresh_devices(self) -> None:
        """Re-enumerate audio devices for the active audio source."""
        prev_syncing = self._syncing
        self._syncing = True
        try:
            current_sel = self._active_device_name()
            self._populate_device_combo(
                self._active_audio_source(),
                selected_name=current_sel or self._settings.stt_device_name,
            )
        finally:
            self._syncing = prev_syncing

    def set_audio_level(self, level: float) -> None:
        """Update the live RMS input meter bar (level in 0.0..1.0)."""
        clamped = max(0.0, min(1.0, float(level)))
        pct = int(round(clamped * 100.0))
        self.audio_level_bar.setValue(pct)
        if pct >= 8:
            self.audio_level_label.setText("Signal OK")
            self.audio_level_label.setStyleSheet("color: #34D399; font-size: 11px; font-weight: 600;")
        else:
            self.audio_level_label.setText("Quiet")
            self.audio_level_label.setStyleSheet("color: #94A3B8; font-size: 11px;")

    def _populate_device_combo(self, source: str, *, selected_name: str = "") -> None:
        self.device_combo.clear()
        self.device_combo.addItem("Default (Auto)", "")
        try:
            devices = self._device_lister(source)
        except Exception:  # noqa: BLE001
            devices = []
        for dev in devices:
            suffix = " (Default)" if dev.is_default else ""
            self.device_combo.addItem(f"{dev.name}{suffix}", dev.name)

        if selected_name:
            idx = self.device_combo.findData(selected_name)
            if idx < 0:
                self.device_combo.addItem(selected_name, selected_name)
                idx = self.device_combo.findData(selected_name)
            if idx >= 0:
                self.device_combo.setCurrentIndex(idx)

    def _active_audio_source(self) -> str:
        data = self.audio_source_combo.currentData()
        return str(data) if data in ("system_loopback", "microphone") else "system_loopback"

    def _active_device_name(self) -> str:
        data = self.device_combo.currentData()
        return str(data).strip() if isinstance(data, str) else ""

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

    def _on_audio_source_changed(self) -> None:
        if self._syncing:
            return
        prev_syncing = self._syncing
        self._syncing = True
        try:
            self._populate_device_combo(self._active_audio_source(), selected_name="")
        finally:
            self._syncing = prev_syncing
        self._emit_live_settings()

    def _on_provider_changed(self) -> None:
        self.api_key_edit.clear()
        self._sync_translation_fields()
        if not self._syncing:
            self._emit_live_settings()

    def _on_live_control_changed(self, *_args: object) -> None:
        if self._syncing:
            return
        self._emit_live_settings()

    def _emit_live_settings(self) -> None:
        updated = self.apply_to_settings()
        self.settings_changed.emit(updated)

    def cancel_background_checks(self, *, wait_ms: int = 1000) -> None:
        """Invalidate and optionally join any in-flight Ollama health check threads."""
        self._health_gen += 1
        self.ollama_test_btn.setEnabled(True)
        if wait_ms > 0:
            for worker in list(self._active_health_threads):
                if worker.isRunning():
                    worker.wait(wait_ms)

    def _on_test_ollama_clicked(self) -> None:
        if self._demo_mode:
            self.ollama_status_label.setText("Demo mode — live check skipped")
            self.ollama_status_label.setToolTip(
                "Live HTTP checks to localhost are disabled in --demo mode."
            )
            self.ollama_status_label.setStyleSheet("color: #94A3B8; font-size: 11px;")
            return

        base_url = (
            self.ollama_base_url_edit.text().strip().rstrip("/")
            or DEFAULT_OLLAMA_BASE_URL
        )
        model = self.ollama_model_edit.text().strip() or DEFAULT_OLLAMA_MODEL
        self._health_gen += 1
        gen = self._health_gen
        self.ollama_test_btn.setEnabled(False)
        self.ollama_status_label.setText("Testing…")
        self.ollama_status_label.setStyleSheet("color: #94A3B8; font-size: 11px;")

        worker = _OllamaHealthCheckThread(
            gen,
            self._ollama_health_checker,
            base_url,
            model,
            parent=self,
        )
        self._active_health_threads.add(worker)
        worker.finished.connect(
            lambda w=worker: self._on_ollama_health_finished(w),
            Qt.ConnectionType.QueuedConnection,
        )
        worker.start()

    def _on_ollama_health_finished(self, worker: _OllamaHealthCheckThread) -> None:
        self._active_health_threads.discard(worker)
        gen = worker.generation
        status = worker.status
        worker.deleteLater()
        if gen != self._health_gen:
            return
        self.ollama_test_btn.setEnabled(True)
        self.ollama_status_label.setText(status.message)
        self.ollama_status_label.setToolTip(status.message)
        if status.reachable and status.model_installed:
            self.ollama_status_label.setStyleSheet(
                "color: #34D399; font-size: 11px; font-weight: 600;"
            )
        elif status.reachable:
            self.ollama_status_label.setStyleSheet(
                "color: #FBBF24; font-size: 11px; font-weight: 600;"
            )
        else:
            self.ollama_status_label.setStyleSheet(
                "color: #FB7185; font-size: 11px; font-weight: 600;"
            )

    def _sync_translation_fields(self) -> None:
        provider_id = self._active_provider_id()
        needs_key = provider_id in ("azure", "google_cloud")
        self.credentials_container.setVisible(needs_key)
        self.ollama_container.setVisible(provider_id == "ollama")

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
            self.key_status_badge.setStyleSheet("color: #38BDF8; font-weight: 600;")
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
        """Apply current inline controls onto OverlaySettings."""
        self._settings.stt_audio_source = self._active_audio_source()
        self._settings.stt_device_name = self._active_device_name()
        self._settings.en_voice = (
            self.en_voice_combo.currentText().strip() or "en-CA-ClaraNeural"
        )
        self._settings.fr_voice = (
            self.fr_voice_combo.currentText().strip() or "fr-CA-SylvieNeural"
        )
        self._settings.whisper_model = (
            self.whisper_combo.currentText().strip() or "base.en"
        )
        self._settings.auto_stt_delay_seconds = int(self.auto_stt_delay_spin.value())
        self._settings.replace_on_paste = self.replace_checkbox.isChecked()
        self._settings.hotkey_auto_paste = self.hotkey_auto_paste_checkbox.isChecked()
        self._settings.translation_provider = self._active_provider_id()
        self._settings.azure_translator_region = (
            self.azure_region_edit.text().strip() or "canadacentral"
        )
        self._settings.ollama_base_url = (
            self.ollama_base_url_edit.text().strip().rstrip("/")
            or DEFAULT_OLLAMA_BASE_URL
        )
        self._settings.ollama_model = (
            self.ollama_model_edit.text().strip() or DEFAULT_OLLAMA_MODEL
        )
        self._settings.ollama_allow_cloud_fallback = (
            self.ollama_cloud_fallback_checkbox.isChecked()
        )
        self._settings.auto_speak_translation = (
            self.auto_speak_translation_checkbox.isChecked()
        )
        return self._settings
