"""Frameless translucent always-on-top QuickVoiceOverlay window."""

from __future__ import annotations

import math

from PySide6.QtCore import QPoint, QRect, QTimer, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QGuiApplication,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QMenu,
    QPushButton,
    QSizeGrip,
    QVBoxLayout,
    QWidget,
)

from core.models import DetectedLanguage, OverlaySnapshot, OverlayState
from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
from services.translate.base import TranslatorProvider
from services.translate.worker import TranslationRunner
from ui.countdown_bar import CountdownBar
from ui.qt_bridge import OverlayQtBridge
from ui.reading_editor import ReadingEditor
from ui.styles import (
    ACCENT_CYAN,
    COMPACT_RADIUS,
    FULLSCREEN_RADIUS,
    GLASS_BG_RGBA,
    LANGUAGE_PILL_QSS,
    TOP_CONTROLS_QSS,
)

_RESIZE_MARGIN = 8


class LanguagePillButton(QPushButton):
    """Top-left white-bordered pill displaying active mode and pulsing STT dot."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LanguagePill")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._listening = False
        self._pulse_phase = 0.0
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(60)
        self._pulse_timer.timeout.connect(self._advance_pulse)
        self.setStyleSheet(LANGUAGE_PILL_QSS)

    def set_listening(self, listening: bool) -> None:
        """Enable pulsing mic indicator dot only while actively listening and visible."""
        if self._listening == listening:
            return
        self._listening = listening
        self._sync_pulse_state()
        self.update()

    def _sync_pulse_state(self) -> None:
        is_offscreen = QGuiApplication.platformName().lower() == "offscreen"
        if self._listening and self.isVisible() and not is_offscreen:
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self._pulse_phase = 0.0
        self.setStyleSheet(
            LANGUAGE_PILL_QSS
            + (
                "\nQPushButton#LanguagePill { padding-left: 22px; }"
                if self._listening
                else ""
            )
        )

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._sync_pulse_state()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self._sync_pulse_state()

    def _advance_pulse(self) -> None:
        self._pulse_phase = (self._pulse_phase + 0.18) % (2.0 * math.pi)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self._listening:
            return
        alpha = int(140 + 115 * (0.5 + 0.5 * math.sin(self._pulse_phase)))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        dot_color = QColor(ACCENT_CYAN)
        dot_color.setAlpha(alpha)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_color)
        cy = self.height() / 2.0
        painter.drawEllipse(QPoint(12, int(round(cy))), 3, 3)


class _TopBarDragArea(QWidget):
    """Top bar container initiating native system move when dragged outside buttons."""

    def __init__(self, overlay: OverlayWindow) -> None:
        super().__init__(overlay)
        self._overlay = overlay

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and not self._overlay.is_fullscreen:
            edges = self._overlay._hit_test_edges(
                self.mapTo(self._overlay, event.position().toPoint())
            )
            handle = self._overlay.windowHandle()
            if handle is not None:
                if edges != Qt.Edge(0):
                    handle.startSystemResize(edges)
                else:
                    handle.startSystemMove()
                event.accept()
                return
        super().mousePressEvent(event)


class OverlayWindow(QWidget):
    """Frameless translucent always-on-top glass voice overlay."""

    engine_changed = Signal(str)
    voice_changed = Signal(str, str)
    settings_requested = Signal()
    closed_to_tray = Signal()

    def __init__(
        self,
        controller: OverlayController,
        bridge: OverlayQtBridge,
        settings_store: SettingsStore,
        settings: OverlaySettings,
        translator: TranslatorProvider | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._bridge = bridge
        self._settings_store = settings_store
        self._settings = settings
        self._translator = translator
        self._translation_runner = (
            TranslationRunner(translator, parent=self)
            if translator is not None
            else None
        )
        self._active_translation_gen: int | None = None

        self._fullscreen = False
        self._compact_rect = QRect(0, 0, settings.window_width, settings.window_height)
        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.timeout.connect(self._reset_copy_button)

        self._geometry_save_timer = QTimer(self)
        self._geometry_save_timer.setSingleShot(True)
        self._geometry_save_timer.setInterval(400)
        self._geometry_save_timer.timeout.connect(self.save_settings)

        self.setWindowTitle("QuickVoiceOverlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 130)

        self._build_ui()
        self._wire_signals()
        self._setup_shortcuts()
        self._restore_initial_geometry()
        self._apply_snapshot(self._controller.snapshot())

    @property
    def is_fullscreen(self) -> bool:
        return self._fullscreen

    @property
    def editor(self) -> ReadingEditor:
        return self._editor

    def _build_ui(self) -> None:
        self.setStyleSheet(TOP_CONTROLS_QSS)
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Top bar
        self._top_bar = _TopBarDragArea(self)
        top_layout = QHBoxLayout(self._top_bar)
        top_layout.setContentsMargins(14, 10, 12, 6)
        top_layout.setSpacing(6)

        self.language_pill = LanguagePillButton(self._top_bar)
        self.language_pill.setToolTip(
            "Voice / Dictation language lock (click to switch voice/accent, "
            "right-click for voices; use 🌐 EN ⇄ FR to translate)"
        )
        self.language_pill.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        top_layout.addWidget(self.language_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        top_layout.addStretch(1)

        self.translate_btn = self._make_top_button(
            "🌐 EN ⇄ FR",
            "Translate text (EN ⇄ FR-CA) and read aloud",
            "TopPill",
        )
        self.copy_btn = self._make_top_button("📋", "Copy transcript", "TopControl")
        self.clear_btn = self._make_top_button("⌫", "Clear text", "TopControl")
        self.speed_btn = self._make_top_button(
            f"{self._settings.speed:g}x", "Cycle playback speed", "TopPill"
        )
        self.play_pause_btn = self._make_top_button("▶", "Play / Pause (Ctrl+Space)", "TopControl")
        self.engine_btn = self._make_top_button(
            "Neural" if self._settings.tts_engine == "neural" else "Offline",
            "Toggle TTS Engine (Neural / Offline)",
            "TopPill",
        )
        self.settings_btn = self._make_top_button("⚙", "Voice & Model Settings", "TopControl")
        self.fullscreen_btn = self._make_top_button("⛶", "Toggle Fullscreen (F11)", "TopControl")
        self.close_btn = self._make_top_button("✕", "Hide to tray (Esc)", "TopControl")
        self.close_btn.setObjectName("CloseButton")

        for btn in (
            self.translate_btn,
            self.copy_btn,
            self.clear_btn,
            self.speed_btn,
            self.play_pause_btn,
            self.engine_btn,
            self.settings_btn,
            self.fullscreen_btn,
            self.close_btn,
        ):
            top_layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignVCenter)

        root_layout.addWidget(self._top_bar)

        # Main paste & reading editor
        editor_container = QWidget(self)
        editor_layout = QHBoxLayout(editor_container)
        editor_layout.setContentsMargins(16, 2, 14, 6)
        editor_layout.setSpacing(0)
        self._editor = ReadingEditor(font_size_px=self._settings.font_size_compact, parent=self)
        editor_layout.addWidget(self._editor)
        root_layout.addWidget(editor_container, 1)

        # Bottom size-grip row + 3px countdown bar
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 4, 2)
        grip_row.addStretch(1)
        self._size_grip = QSizeGrip(self)
        self._size_grip.setFixedSize(14, 10)
        self._size_grip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        grip_row.addWidget(self._size_grip, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        root_layout.addLayout(grip_row)

        self.countdown_bar = CountdownBar(self)
        root_layout.addWidget(self.countdown_bar)

    @staticmethod
    def _make_top_button(label: str, tooltip: str, css_class: str) -> QPushButton:
        btn = QPushButton(label)
        btn.setProperty("class", css_class)
        btn.setToolTip(tooltip)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        return btn

    def _wire_signals(self) -> None:
        self.language_pill.clicked.connect(self._on_language_clicked)
        self.language_pill.customContextMenuRequested.connect(self._show_voice_menu)
        self.translate_btn.clicked.connect(self._on_translate_clicked)
        self.copy_btn.clicked.connect(self._on_copy_clicked)
        self.clear_btn.clicked.connect(self._on_clear_clicked)
        self.speed_btn.clicked.connect(self._on_speed_clicked)
        self.play_pause_btn.clicked.connect(self._controller.toggle_play_pause)
        self.engine_btn.clicked.connect(self._on_engine_clicked)
        self.settings_btn.clicked.connect(self.settings_requested.emit)
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        self.close_btn.clicked.connect(self.hide_to_tray)

        self._editor.text_pasted.connect(self._on_editor_pasted)
        self._editor.user_typed.connect(self._on_editor_typed)
        self._editor.stt_click_to_clear.connect(self._controller.on_text_area_clicked)

        if self._translation_runner is not None:
            self._translation_runner.finished.connect(
                self._on_translation_finished,
                Qt.ConnectionType.QueuedConnection,
            )
            self._translation_runner.failed.connect(
                self._on_translation_failed,
                Qt.ConnectionType.QueuedConnection,
            )

        self._bridge.snapshot_updated.connect(
            self._apply_snapshot,
            Qt.ConnectionType.QueuedConnection,
        )
        self._bridge.word_boundary_received.connect(
            self._editor.highlight_word,
            Qt.ConnectionType.QueuedConnection,
        )

    def _setup_shortcuts(self) -> None:
        # Note: Ctrl+V is intentionally NOT registered as a QShortcut so ReadingEditor's
        # native insertFromMimeData() owns paste without QShortcut::activatedAmbiguously.
        play_sc = QShortcut(QKeySequence("Ctrl+Space"), self)
        play_sc.activated.connect(self._controller.toggle_play_pause)

        fs_sc = QShortcut(QKeySequence(Qt.Key.Key_F11), self)
        fs_sc.activated.connect(self.toggle_fullscreen)

        esc_sc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        esc_sc.activated.connect(self.hide_to_tray)

        inc_sc = QShortcut(QKeySequence("Ctrl+="), self)
        inc_sc.activated.connect(lambda: self._adjust_font_size(2))

        inc_plus_sc = QShortcut(QKeySequence("Ctrl++"), self)
        inc_plus_sc.activated.connect(lambda: self._adjust_font_size(2))

        dec_sc = QShortcut(QKeySequence("Ctrl+-"), self)
        dec_sc.activated.connect(lambda: self._adjust_font_size(-2))

    def _restore_initial_geometry(self) -> None:
        w = self._settings.window_width
        h = self._settings.window_height
        x = self._settings.window_x
        y = self._settings.window_y

        if x is not None and y is not None:
            candidate = QRect(x, y, w, h)
            screens = QGuiApplication.screens()
            if any(candidate.intersects(scr.availableGeometry()) for scr in screens):
                self._compact_rect = candidate
                self.setGeometry(candidate)
                return

        primary = QGuiApplication.primaryScreen()
        if primary is not None:
            avail = primary.availableGeometry()
            centered_x = avail.x() + max(0, (avail.width() - w) // 2)
            centered_y = avail.y() + max(0, (avail.height() - h) // 2)
            self._compact_rect = QRect(centered_x, centered_y, w, h)
        else:
            self._compact_rect = QRect(100, 100, w, h)
        self.setGeometry(self._compact_rect)

    def summon(self, *, open_controller: bool = True) -> None:
        """Show, raise, activate, and focus the reading editor."""
        if open_controller:
            self._controller.open_overlay()
        self.show()
        self.raise_()
        self.activateWindow()
        self._editor.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def hide_to_tray(self) -> None:
        """Stop active audio/mic, persist settings, and hide overlay."""
        self._cancel_translation()
        self._controller.close_overlay()
        self._editor.clear_highlight()
        self.save_settings()
        self.hide()
        self.closed_to_tray.emit()

    def toggle_visibility(self) -> None:
        """Hide if currently visible, otherwise summon overlay."""
        if self.isVisible():
            self.hide_to_tray()
        else:
            self.summon(open_controller=True)

    def toggle_fullscreen(self) -> None:
        """Toggle between saved compact geometry and active monitor fullscreen."""
        if not self._fullscreen:
            self._compact_rect = self.geometry()
            self._fullscreen = True
            screen = self.screen() or QGuiApplication.primaryScreen()
            if screen is not None:
                self.setGeometry(screen.geometry())
            self._editor.set_font_size(self._settings.font_size_fullscreen)
            self._size_grip.hide()
            self.fullscreen_btn.setText("🗗")
        else:
            self._fullscreen = False
            self.setGeometry(self._compact_rect)
            self._editor.set_font_size(self._settings.font_size_compact)
            self._size_grip.show()
            self.fullscreen_btn.setText("⛶")
        self.update()

    def apply_settings(self, settings: OverlaySettings) -> None:
        """Apply updated settings from SettingsDialog."""
        self._settings = settings
        self._controller.replace_on_paste = settings.replace_on_paste
        self.engine_btn.setText("Neural" if settings.tts_engine == "neural" else "Offline")
        target_font = (
            settings.font_size_fullscreen if self._fullscreen else settings.font_size_compact
        )
        self._editor.set_font_size(target_font)
        self.save_settings()

    def save_settings(self) -> None:
        """Persist current settings and compact window geometry."""
        self._settings.window_x = self._compact_rect.x()
        self._settings.window_y = self._compact_rect.y()
        self._settings.window_width = self._compact_rect.width()
        self._settings.window_height = self._compact_rect.height()
        self._settings_store.save(self._settings)

    def _apply_snapshot(self, snapshot: OverlaySnapshot) -> None:
        self.language_pill.setText(snapshot.pill_badge)
        self.language_pill.set_listening(snapshot.state == OverlayState.STT_LISTENING)
        self.speed_btn.setText(f"{snapshot.speed:g}x")

        if snapshot.state == OverlayState.TTS_SPEAKING and not snapshot.tts_paused:
            self.play_pause_btn.setText("⏸")
        else:
            self.play_pause_btn.setText("▶")

        self._editor.apply_snapshot(snapshot)

        if snapshot.countdown_active:
            self.countdown_bar.start_countdown(snapshot.countdown_duration_ms)
        else:
            self.countdown_bar.stop_countdown()

    def _on_language_clicked(self) -> None:
        snap = self._controller.cycle_language_mode()
        self._settings.language_mode = snap.language_mode.value
        self.save_settings()

    def _on_copy_clicked(self) -> None:
        text = self._controller.get_copy_text()
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.copy_btn.setText("Copied")
        self._copy_reset_timer.start(1200)

    def _reset_copy_button(self) -> None:
        self.copy_btn.setText("📋")

    def _on_speed_clicked(self) -> None:
        snap = self._controller.cycle_speed()
        self._settings.speed = snap.speed
        self.save_settings()

    def _on_engine_clicked(self) -> None:
        self._settings.tts_engine = (
            "offline" if self._settings.tts_engine == "neural" else "neural"
        )
        self.engine_btn.setText("Neural" if self._settings.tts_engine == "neural" else "Offline")
        self.engine_btn.setToolTip("Toggle TTS Engine (Neural / Offline)")
        self.save_settings()
        self.engine_changed.emit(self._settings.tts_engine)

    def set_offline_fallback_badge(self, active: bool, reason: str = "") -> None:
        """Reflect automatic neural->offline fallback on the engine pill."""
        if active:
            self.engine_btn.setText("Offline")
            tip = "Using Offline TTS fallback"
            if reason:
                tip = f"{tip}: {reason}"
            self.engine_btn.setToolTip(tip)
        else:
            self.engine_btn.setText("Neural" if self._settings.tts_engine == "neural" else "Offline")
            self.engine_btn.setToolTip("Toggle TTS Engine (Neural / Offline)")

    def _show_voice_menu(self, pos: QPoint) -> None:
        from ui.tray_manager import EN_VOICES, FR_VOICES

        menu = QMenu(self)
        en_header = menu.addAction("English (CA)")
        en_header.setEnabled(False)
        for voice in EN_VOICES:
            act = QAction(voice, menu)
            act.setCheckable(True)
            act.setChecked(self._settings.en_voice == voice)
            act.triggered.connect(lambda _chk=False, v=voice: self._select_voice("en", v))
            menu.addAction(act)

        menu.addSeparator()
        fr_header = menu.addAction("Français (CA)")
        fr_header.setEnabled(False)
        for voice in FR_VOICES:
            act = QAction(voice, menu)
            act.setCheckable(True)
            act.setChecked(self._settings.fr_voice == voice)
            act.triggered.connect(lambda _chk=False, v=voice: self._select_voice("fr", v))
            menu.addAction(act)

        menu.exec(self.language_pill.mapToGlobal(pos))

    def _select_voice(self, lang: str, voice: str) -> None:
        if lang == "fr":
            self._settings.fr_voice = voice
        else:
            self._settings.en_voice = voice
        self.save_settings()
        self.voice_changed.emit(self._settings.en_voice, self._settings.fr_voice)

    def _cancel_translation(self) -> None:
        self._active_translation_gen = None
        if self._translation_runner is not None:
            self._translation_runner.cancel()

    def _on_clear_clicked(self) -> None:
        self._cancel_translation()
        self._controller.clear_text()

    def _on_editor_pasted(self, text: str) -> None:
        self._cancel_translation()
        self._controller.on_paste(text)

    def _on_editor_typed(self, text: str) -> None:
        self._cancel_translation()
        self._controller.on_user_typing(text)

    def _on_translate_clicked(self) -> None:
        if self._translation_runner is None:
            return
        if not self._controller.get_copy_text().strip():
            return
        self._cancel_translation()
        text, source_lang = self._controller.stop_for_translation("Translating…")
        if not text.strip():
            self._controller.set_status_notice("")
            return
        target_lang: DetectedLanguage = "fr-CA" if source_lang == "en-CA" else "en-CA"
        self._active_translation_gen = self._translation_runner.start(
            text,
            source_lang,
            target_lang,
        )

    def _on_translation_finished(
        self,
        generation: int,
        translated_text: str,
        target_lang: str,
    ) -> None:
        if generation != self._active_translation_gen:
            return
        self._active_translation_gen = None
        resolved: DetectedLanguage = "fr-CA" if target_lang == "fr-CA" else "en-CA"
        self._controller.apply_translated_text(translated_text, resolved)

    def _on_translation_failed(self, generation: int, _error_msg: str) -> None:
        if generation != self._active_translation_gen:
            return
        self._active_translation_gen = None
        self._controller.set_status_notice("Translation offline")

    def _adjust_font_size(self, delta: int) -> None:
        if self._fullscreen:
            updated = max(14, min(64, self._settings.font_size_fullscreen + delta))
            self._settings.font_size_fullscreen = updated
        else:
            updated = max(12, min(48, self._settings.font_size_compact + delta))
            self._settings.font_size_compact = updated
        self._editor.set_font_size(updated)
        self.save_settings()

    def _hit_test_edges(self, pos: QPoint) -> Qt.Edge:
        if self._fullscreen:
            return Qt.Edge(0)
        edges = Qt.Edge(0)
        if pos.x() <= _RESIZE_MARGIN:
            edges |= Qt.Edge.LeftEdge
        elif pos.x() >= self.width() - _RESIZE_MARGIN:
            edges |= Qt.Edge.RightEdge
        if pos.y() <= _RESIZE_MARGIN:
            edges |= Qt.Edge.TopEdge
        elif pos.y() >= self.height() - _RESIZE_MARGIN:
            edges |= Qt.Edge.BottomEdge
        return edges

    def _cursor_for_edges(self, edges: Qt.Edge) -> Qt.CursorShape:
        if edges in (
            Qt.Edge.LeftEdge | Qt.Edge.TopEdge,
            Qt.Edge.RightEdge | Qt.Edge.BottomEdge,
        ):
            return Qt.CursorShape.SizeFDiagCursor
        if edges in (
            Qt.Edge.RightEdge | Qt.Edge.TopEdge,
            Qt.Edge.LeftEdge | Qt.Edge.BottomEdge,
        ):
            return Qt.CursorShape.SizeBDiagCursor
        if edges in (Qt.Edge.LeftEdge, Qt.Edge.RightEdge):
            return Qt.CursorShape.SizeHorCursor
        if edges in (Qt.Edge.TopEdge, Qt.Edge.BottomEdge):
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.ArrowCursor

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        edges = self._hit_test_edges(event.position().toPoint())
        self.setCursor(self._cursor_for_edges(edges))
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and not self._fullscreen:
            edges = self._hit_test_edges(event.position().toPoint())
            if edges != Qt.Edge(0):
                handle = self.windowHandle()
                if handle is not None:
                    handle.startSystemResize(edges)
                    event.accept()
                    return
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        # Fallback Ctrl+V handler only when focus is outside ReadingEditor.
        if event.matches(QKeySequence.StandardKey.Paste) and not self._editor.hasFocus():
            clipboard = QGuiApplication.clipboard()
            if clipboard is not None:
                self._controller.on_paste(clipboard.text())
            self._editor.setFocus(Qt.FocusReason.ShortcutFocusReason)
            event.accept()
            return
        super().keyPressEvent(event)

    def moveEvent(self, event) -> None:  # noqa: N802
        super().moveEvent(event)
        if not self._fullscreen and self.isVisible():
            self._compact_rect = self.geometry()
            self._geometry_save_timer.start()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._fullscreen and self.isVisible():
            self._compact_rect = self.geometry()
            self._geometry_save_timer.start()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        radius = float(FULLSCREEN_RADIUS if self._fullscreen else COMPACT_RADIUS)

        path = QPainterPath()
        rect = self.rect().adjusted(0, 0, -1, -1) if not self._fullscreen else self.rect()
        path.addRoundedRect(rect, radius, radius)

        r, g, b, a = GLASS_BG_RGBA
        painter.fillPath(path, QColor(r, g, b, a))

        if not self._fullscreen:
            painter.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
            painter.drawPath(path)
