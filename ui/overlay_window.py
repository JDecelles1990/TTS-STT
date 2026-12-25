"""Frameless translucent always-on-top TTS/STT window with inline Settings page."""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QParallelAnimationGroup,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QGuiApplication,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QShortcut,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizeGrip,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.lang_detect import detect_language
from core.models import DetectedLanguage, OverlaySnapshot, OverlayState
from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
from platform_win.hotkey import force_foreground_window
from services.credentials import CredentialStore
from services.ollama_actions import OllamaActionClient
from services.stt.whisper_provider import AudioDeviceInfo
from services.translate.base import TranslatorProvider
from services.translate.worker import TranslationRunner
from ui.countdown_bar import CountdownBar
from ui.effects import (
    NEON_HALO_MARGIN,
    InteractiveGlassButton,
    IridescentBackdropController,
    IridescentLanguagePill,
)
from ui.ollama_context_menu import OllamaContextMenuController
from ui.qt_bridge import OverlayQtBridge
from ui.reading_editor import ReadingEditor
from ui.settings_page import EN_VOICES, FR_VOICES, SettingsPage
from ui.styles import COMPACT_RADIUS, TOP_CONTROLS_QSS

LanguagePillButton = IridescentLanguagePill

_RESIZE_MARGIN = NEON_HALO_MARGIN + 6


def _is_offscreen() -> bool:
    return QGuiApplication.platformName().lower() == "offscreen"


def _format_engine_label(engine: str) -> str:
    return "💻 Offline" if engine == "offline" else "⚡ Neural"


class _TopBarDragArea(QWidget):
    """Top bar container initiating native system move when dragged outside buttons."""

    def __init__(self, overlay: OverlayWindow) -> None:
        super().__init__(overlay)
        self._overlay = overlay
        self.setMouseTracking(True)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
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
    """Frameless translucent always-on-top glass voice overlay with inline Settings."""

    engine_changed = Signal(str)
    voice_changed = Signal(str, str)
    settings_requested = Signal()
    settings_applied = Signal(object)
    settings_page_toggled = Signal(bool)
    audio_level_received = Signal(float)
    closed_to_tray = Signal()

    def __init__(
        self,
        controller: OverlayController,
        bridge: OverlayQtBridge,
        settings_store: SettingsStore,
        settings: OverlaySettings,
        translator: TranslatorProvider | None = None,
        credential_store: CredentialStore | None = None,
        device_lister: Callable[[str], list[AudioDeviceInfo]] | None = None,
        history_store: Any | None = None,
        ollama_client: OllamaActionClient | None = None,
        demo_mode: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._bridge = bridge
        self._settings_store = settings_store
        self._settings = settings
        self._translator = translator
        self._credential_store = credential_store
        self._device_lister = device_lister
        self._history_store = history_store
        self._demo_mode = bool(demo_mode)
        self._active_history_menu: QMenu | None = None
        self._translation_runner = (
            TranslationRunner(translator, parent=self)
            if translator is not None
            else None
        )
        self._active_translation_gen: int | None = None

        self._transitioning_geometry = False
        self._hiding_animated = False
        self._was_maximized = False
        self._compact_rect = QRect(0, 0, settings.window_width, settings.window_height)

        self._backdrop = IridescentBackdropController()
        self._last_frame_ts = time.monotonic()
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._on_animation_tick)

        self._summon_anim_group: QParallelAnimationGroup | None = None
        self._hide_anim: QPropertyAnimation | None = None

        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.timeout.connect(self._reset_copy_button)

        self._geometry_save_timer = QTimer(self)
        self._geometry_save_timer.setSingleShot(True)
        self._geometry_save_timer.setInterval(400)
        self._geometry_save_timer.timeout.connect(self.save_settings)

        self.setWindowTitle("TTS/STT")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 170)

        self._build_ui()
        self._ollama_controller = OllamaContextMenuController(
            editor=self._editor,
            overlay=self,
            controller=self._controller,
            client=ollama_client,
            parent=self,
        )
        self._install_interaction_filters()
        self._wire_signals()
        self._setup_shortcuts()
        self._restore_initial_geometry()
        self._sync_translate_button_state()
        self._sync_engine_button_state(fallback_active=False, reason="")
        self._apply_snapshot(self._controller.snapshot())

    @property
    def editor(self) -> ReadingEditor:
        return self._editor

    @property
    def settings_page(self) -> SettingsPage:
        return self._settings_page

    @property
    def stack(self) -> QStackedWidget:
        return self._stack

    @property
    def backdrop(self) -> IridescentBackdropController:
        return self._backdrop

    @property
    def bottom_bar(self) -> QWidget:
        return self._bottom_bar

    @property
    def ollama_controller(self) -> OllamaContextMenuController:
        return self._ollama_controller

    def is_settings_open(self) -> bool:
        """Return True when the inline Settings page (Page 1) is visible."""
        return self._stack.currentIndex() == 1

    def _build_ui(self) -> None:
        self.setStyleSheet(TOP_CONTROLS_QSS)
        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(
            NEON_HALO_MARGIN,
            NEON_HALO_MARGIN,
            NEON_HALO_MARGIN,
            NEON_HALO_MARGIN,
        )
        self._root_layout.setSpacing(0)

        # Slim unobtrusive top drag strip so the window stays easy to move
        self._drag_strip = _TopBarDragArea(self)
        self._drag_strip.setFixedHeight(8)
        self._root_layout.addWidget(self._drag_strip)

        # Stacked body: Page 0 = Reader/Dictation, Page 1 = Inline Settings
        self._stack = QStackedWidget(self)
        self._stack.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        # Page 0: Main Reader / Dictation overlay
        self._reader_page = QWidget(self._stack)
        self._reader_page.setMouseTracking(True)
        reader_layout = QVBoxLayout(self._reader_page)
        reader_layout.setContentsMargins(0, 0, 0, 0)
        reader_layout.setSpacing(0)

        editor_container = QWidget(self._reader_page)
        editor_container.setMouseTracking(True)
        editor_layout = QHBoxLayout(editor_container)
        editor_layout.setContentsMargins(16, 4, 14, 4)
        editor_layout.setSpacing(0)
        self._editor = ReadingEditor(
            font_size_px=self._settings.font_size_compact,
            parent=editor_container,
        )
        self._editor.setMouseTracking(True)
        self._editor.viewport().setMouseTracking(True)
        editor_layout.addWidget(self._editor)
        reader_layout.addWidget(editor_container, 1)

        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(16, 0, 6, 2)
        grip_row.setSpacing(6)
        self.word_jump_hint = QLabel(
            "Double-click or Ctrl+Click any word to jump",
            self._reader_page,
        )
        self.word_jump_hint.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.word_jump_hint.setStyleSheet(
            "color: rgba(148, 163, 184, 0.72); font-size: 10px; background: transparent;"
        )
        self.word_jump_hint.setVisible(False)
        grip_row.addWidget(
            self.word_jump_hint,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        grip_row.addStretch(1)
        self._size_grip = QSizeGrip(self._reader_page)
        self._size_grip.setFixedSize(14, 10)
        self._size_grip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        grip_row.addWidget(
            self._size_grip,
            0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
        )
        reader_layout.addLayout(grip_row)

        countdown_wrap = QHBoxLayout()
        countdown_wrap.setContentsMargins(6, 0, 6, 1)
        self.countdown_bar = CountdownBar(self._reader_page)
        countdown_wrap.addWidget(self.countdown_bar)
        reader_layout.addLayout(countdown_wrap)

        self._stack.addWidget(self._reader_page)

        # Page 1: Embedded scrollable Settings page
        self._settings_page = SettingsPage(
            self._settings,
            credential_store=self._credential_store,
            device_lister=self._device_lister,
            demo_mode=self._demo_mode,
            parent=self._stack,
        )
        self._stack.addWidget(self._settings_page)
        self._stack.setCurrentIndex(0)

        self._root_layout.addWidget(self._stack, 1)

        # Bottom horizontal action bar (all buttons NoFocus; blank areas drag window)
        self._bottom_bar = _TopBarDragArea(self)
        self._top_bar = self._bottom_bar
        bottom_layout = QHBoxLayout(self._bottom_bar)
        bottom_layout.setContentsMargins(12, 4, 10, 8)
        bottom_layout.setSpacing(4)

        self.language_pill = IridescentLanguagePill(self._bottom_bar)
        self.language_pill.setToolTip(
            "Voice / Dictation language (click to switch voice, right-click for voice list)"
        )
        self.language_pill.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        bottom_layout.addWidget(self.language_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        bottom_layout.addStretch(1)

        self.history_btn = self._make_top_button(
            "🕒",
            "Recent utterance history (Ctrl+H)",
            "control",
        )
        self.translate_btn = self._make_top_button(
            "🔤",
            "Translate displayed text (EN ⇄ FR-CA) using text auto-detection",
            "accent",
        )
        self.copy_btn = self._make_top_button("📋", "Copy transcript", "control")
        self.clear_btn = self._make_top_button("⌫", "Clear text", "control")
        self.speed_btn = self._make_top_button(
            f"{self._settings.speed:g}x", "Cycle playback speed", "pill"
        )
        self.play_pause_btn = self._make_top_button("▶", "Play / Pause (Ctrl+Space)", "control")
        self.engine_btn = self._make_top_button(
            _format_engine_label(self._settings.tts_engine),
            "Toggle TTS Engine (⚡ Neural / 💻 Offline)",
            "pill",
        )
        self.settings_btn = self._make_top_button("⚙", "Voice & Model Settings", "control")
        self.close_btn = self._make_top_button("✕", "Hide to tray (Esc)", "danger")
        self.close_btn.setObjectName("CloseButton")

        self._interactive_buttons: tuple[InteractiveGlassButton, ...] = (
            self.language_pill,
            self.history_btn,
            self.translate_btn,
            self.copy_btn,
            self.clear_btn,
            self.speed_btn,
            self.play_pause_btn,
            self.engine_btn,
            self.settings_btn,
            self.close_btn,
        )

        for btn in self._interactive_buttons[1:]:
            bottom_layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self._root_layout.addWidget(self._bottom_bar)

    @staticmethod
    def _make_top_button(label: str, tooltip: str, variant: str) -> InteractiveGlassButton:
        btn = InteractiveGlassButton(label, variant=variant)
        btn.setToolTip(tooltip)
        return btn

    def _install_interaction_filters(self) -> None:
        self.installEventFilter(self)
        self._drag_strip.installEventFilter(self)
        self._bottom_bar.installEventFilter(self)
        self._reader_page.installEventFilter(self)
        self._editor.installEventFilter(self)
        self._editor.viewport().installEventFilter(self)
        for btn in self._interactive_buttons:
            btn.installEventFilter(self)

    def _wire_signals(self) -> None:
        self.language_pill.clicked.connect(self._on_language_clicked)
        self.language_pill.customContextMenuRequested.connect(self._show_voice_menu)
        self.history_btn.clicked.connect(self.open_history_picker)
        self.translate_btn.clicked.connect(self._on_translate_clicked)
        self.copy_btn.clicked.connect(self._on_copy_clicked)
        self.clear_btn.clicked.connect(self._on_clear_clicked)
        self.speed_btn.clicked.connect(self._on_speed_clicked)
        self.play_pause_btn.clicked.connect(self._controller.toggle_play_pause)
        self.engine_btn.clicked.connect(self._on_engine_clicked)
        self.settings_btn.clicked.connect(self.toggle_settings_page)
        self.close_btn.clicked.connect(self.hide_to_tray)

        self._settings_page.back_requested.connect(self.close_settings_page)
        self._settings_page.settings_changed.connect(self.apply_settings)
        self.audio_level_received.connect(
            self._on_audio_level_received,
            Qt.ConnectionType.QueuedConnection,
        )

        self._editor.text_pasted.connect(self._on_editor_pasted)
        self._editor.user_typed.connect(self._on_editor_typed)
        self._editor.stt_click_to_clear.connect(self._controller.on_text_area_clicked)
        self._editor.word_jump_requested.connect(self._on_word_jump_requested)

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

        esc_sc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        esc_sc.activated.connect(self._on_escape_pressed)

        inc_sc = QShortcut(QKeySequence("Ctrl+="), self)
        inc_sc.activated.connect(lambda: self._adjust_font_size(2))

        inc_plus_sc = QShortcut(QKeySequence("Ctrl++"), self)
        inc_plus_sc.activated.connect(lambda: self._adjust_font_size(2))

        dec_sc = QShortcut(QKeySequence("Ctrl+-"), self)
        dec_sc.activated.connect(lambda: self._adjust_font_size(-2))

        history_sc = QShortcut(QKeySequence("Ctrl+H"), self)
        history_sc.activated.connect(self.open_history_picker)

    def _on_escape_pressed(self) -> None:
        if self.is_settings_open():
            self.close_settings_page()
        else:
            self.hide_to_tray()

    def open_settings_page(self) -> None:
        """Summon overlay if hidden and switch smoothly to inline Page 1."""
        if not self.isVisible() or self.isMinimized():
            self.summon(open_controller=False)
        self._controller.pause_idle_countdown()
        self._settings_page.sync_from_settings(self._settings)
        self._settings_page.refresh_devices()
        self._stack.setCurrentIndex(1)
        self.settings_btn.set_active_glow(True)
        self.settings_requested.emit()
        self.settings_page_toggled.emit(True)

    def close_settings_page(self) -> None:
        """Return from inline Settings Page 1 to main Reader Page 0."""
        if self._stack.currentIndex() != 0:
            self._stack.setCurrentIndex(0)
            self.settings_btn.set_active_glow(False)
            self.settings_page_toggled.emit(False)
            self._controller.resume_idle_countdown()
        self._editor.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def toggle_settings_page(self) -> None:
        """Toggle between Reader Page 0 and inline Settings Page 1."""
        if self.is_settings_open():
            self.close_settings_page()
        else:
            self.open_settings_page()

    def _restore_initial_geometry(self) -> None:
        w = self._settings.window_width
        h = self._settings.window_height
        x = self._settings.window_x
        y = self._settings.window_y

        primary = QGuiApplication.primaryScreen()
        if x is not None and y is not None:
            candidate = QRect(x, y, w, h)
            screens = QGuiApplication.screens()
            for scr in screens:
                avail = scr.availableGeometry()
                if candidate.intersects(avail):
                    max_w = max(420, avail.width() - 80)
                    max_h = max(170, avail.height() - 80)
                    clamped = QRect(candidate.x(), candidate.y(), min(w, max_w), min(h, max_h))
                    self._compact_rect = clamped
                    self.setGeometry(clamped)
                    return

        if primary is not None:
            avail = primary.availableGeometry()
            max_w = max(420, avail.width() - 80)
            max_h = max(170, avail.height() - 80)
            w = min(w, max_w)
            h = min(h, max_h)
            centered_x = avail.x() + max(0, (avail.width() - w) // 2)
            centered_y = avail.y() + max(0, (avail.height() - h) // 2)
            self._compact_rect = QRect(centered_x, centered_y, w, h)
        else:
            self._compact_rect = QRect(100, 100, w, h)
        self.setGeometry(self._compact_rect)

    def _start_anim_loop(self) -> None:
        if _is_offscreen():
            return
        self._last_frame_ts = time.monotonic()
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def _stop_anim_loop(self) -> None:
        self._anim_timer.stop()

    def _on_animation_tick(self) -> None:
        now = time.monotonic()
        dt = now - self._last_frame_ts
        self._last_frame_ts = now
        self._backdrop.step(dt)
        phase = self._backdrop._phase  # noqa: SLF001
        for btn in self._interactive_buttons:
            btn.advance_shimmer(phase)
        self.countdown_bar.advance_shimmer(phase)
        self._editor.advance_visuals(dt, phase)
        self.update()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        etype = event.type()
        if etype in (QEvent.Type.MouseMove, QEvent.Type.HoverMove):
            if isinstance(watched, QWidget):
                local_pos = event.position() if hasattr(event, "position") else QPointF(0.0, 0.0)
                mapped = watched.mapTo(self, local_pos.toPoint())
                self._backdrop.set_hover(QPointF(mapped))
        elif etype == QEvent.Type.MouseButtonPress and isinstance(event, QMouseEvent):
            if event.button() == Qt.MouseButton.LeftButton and isinstance(watched, QWidget):
                mapped = watched.mapTo(self, event.position().toPoint())
                self._backdrop.trigger_ripple(QPointF(mapped))
                self.update()
        elif watched is self and etype in (QEvent.Type.Leave, QEvent.Type.HoverLeave):
            self._backdrop.clear_hover()
        return super().eventFilter(watched, event)

    def changeEvent(self, event) -> None:  # noqa: N802
        if event.type() == QEvent.Type.WindowStateChange and not self.isMinimized():
            self._was_maximized = bool(self.windowState() & Qt.WindowState.WindowMaximized)
        super().changeEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._start_anim_loop()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._stop_anim_loop()
        self._backdrop.clear_hover()
        super().hideEvent(event)

    def summon(self, *, open_controller: bool = True) -> None:
        """Show, restore, raise, force-foreground, and focus the reading editor."""
        if self._hide_anim is not None:
            self._hide_anim.stop()
            self._hiding_animated = False

        if open_controller:
            self._controller.open_overlay()

        was_hidden = not self.isVisible() or self.isMinimized()
        if self.isMinimized():
            if self._was_maximized:
                self.showMaximized()
            else:
                self.showNormal()

        if _is_offscreen() or not was_hidden:
            self.setWindowOpacity(1.0)
            self.show()
            self.raise_()
            self.activateWindow()
            force_foreground_window(int(self.winId()))
            if not self.is_settings_open():
                self._editor.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
            return

        target_rect = QRect(self._compact_rect)
        start_rect = QRect(target_rect)
        start_rect.translate(0, 14)

        self._transitioning_geometry = True
        self.setGeometry(start_rect)
        self.setWindowOpacity(0.0)
        self.show()
        self.raise_()
        self.activateWindow()
        force_foreground_window(int(self.winId()))
        if not self.is_settings_open():
            self._editor.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

        group = QParallelAnimationGroup(self)
        fade = QPropertyAnimation(self, b"windowOpacity", group)
        fade.setDuration(220)
        fade.setStartValue(0.0)
        fade.setEndValue(1.0)
        fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        group.addAnimation(fade)

        slide = QPropertyAnimation(self, b"geometry", group)
        slide.setDuration(220)
        slide.setStartValue(start_rect)
        slide.setEndValue(target_rect)
        slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        group.addAnimation(slide)

        def on_finished() -> None:
            self._transitioning_geometry = False
            self.setWindowOpacity(1.0)
            self.activateWindow()
            force_foreground_window(int(self.winId()))
            if not self.is_settings_open():
                self._editor.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

        group.finished.connect(on_finished)
        self._summon_anim_group = group
        group.start()

    def hide_to_tray(self) -> None:
        """Stop active audio/mic, return to Page 0 if needed, persist, and hide overlay."""
        if self._summon_anim_group is not None:
            self._summon_anim_group.stop()
            self._transitioning_geometry = False
        if self.is_settings_open():
            self._stack.setCurrentIndex(0)
            self.settings_btn.set_active_glow(False)
            self.settings_page_toggled.emit(False)

        self._cancel_translation()
        self._ollama_controller.cancel_pending()
        self._controller.close_overlay()
        self._editor.clear_highlight()
        self.save_settings()

        if _is_offscreen() or not self.isVisible():
            self.hide()
            self.setWindowOpacity(1.0)
            self.closed_to_tray.emit()
            return

        if self._hiding_animated:
            return
        self._hiding_animated = True

        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(140)
        anim.setStartValue(self.windowOpacity())
        anim.setEndValue(0.0)
        anim.setEasingCurve(QEasingCurve.Type.InCubic)

        def finish_hide() -> None:
            self._hiding_animated = False
            self.hide()
            self.setWindowOpacity(1.0)
            self.closed_to_tray.emit()

        anim.finished.connect(finish_hide)
        self._hide_anim = anim
        anim.start()

    def toggle_visibility(self) -> None:
        """Hide/minimize if visible regardless of focus; otherwise show/restore & focus."""
        if self.isVisible() and not self.isMinimized() and not self._hiding_animated:
            self.hide_to_tray()
        else:
            self.summon(open_controller=True)

    def apply_settings(self, settings: OverlaySettings) -> None:
        """Apply updated settings from inline SettingsPage and notify listeners."""
        self._settings = settings
        self._controller.replace_on_paste = settings.replace_on_paste
        self._controller.set_idle_timeout_ms(settings.auto_stt_delay_seconds * 1000)
        self._sync_engine_button_state(fallback_active=False, reason="")
        self._editor.set_font_size(settings.font_size_compact)
        self._sync_translate_button_state()
        self.save_settings()
        self.settings_applied.emit(settings)

    def save_settings(self) -> None:
        """Persist current settings and compact window geometry."""
        self._settings.window_x = self._compact_rect.x()
        self._settings.window_y = self._compact_rect.y()
        self._settings.window_width = self._compact_rect.width()
        self._settings.window_height = self._compact_rect.height()
        self._settings_store.save(self._settings)

    def _on_audio_level_received(self, level: float) -> None:
        self.language_pill.set_audio_level(level)
        if self.is_settings_open():
            self._settings_page.set_audio_level(level)

    def _apply_snapshot(self, snapshot: OverlaySnapshot) -> None:
        is_translating = snapshot.status_notice == "Translating…"
        is_speaking_active = snapshot.state == OverlayState.TTS_SPEAKING and not snapshot.tts_paused

        self.language_pill.setText(snapshot.pill_badge)
        self.language_pill.set_listening(snapshot.state == OverlayState.STT_LISTENING)
        self.language_pill.set_translating(is_translating)
        self.translate_btn.set_active_glow(is_translating)
        self.speed_btn.setText(f"{snapshot.speed:g}x")
        self.play_pause_btn.setText("⏸" if is_speaking_active else "▶")
        self.play_pause_btn.set_active_glow(is_speaking_active)

        self._backdrop.set_visual_state(snapshot.state, translating=is_translating)
        self._editor.apply_snapshot(snapshot)
        self.word_jump_hint.setVisible(
            bool(snapshot.text.strip())
            and snapshot.state
            not in (OverlayState.STT_LISTENING, OverlayState.STT_CLEARED_WAIT_PASTE)
        )

        if snapshot.countdown_active and not self.is_settings_open():
            self.countdown_bar.start_countdown(
                snapshot.countdown_duration_ms,
                warm=snapshot.state == OverlayState.STT_CLEARED_WAIT_PASTE,
            )
        else:
            self.countdown_bar.stop_countdown()

        self.update()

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
        self.copy_btn.set_active_glow(True)
        self._copy_reset_timer.start(1200)

    def _reset_copy_button(self) -> None:
        self.copy_btn.setText("📋")
        self.copy_btn.set_active_glow(False)

    def _on_speed_clicked(self) -> None:
        snap = self._controller.cycle_speed()
        self._settings.speed = snap.speed
        self.save_settings()

    def _sync_engine_button_state(self, *, fallback_active: bool, reason: str) -> None:
        if fallback_active:
            self.engine_btn.setText("💻 Offline")
            self.engine_btn.set_active_glow(False)
            tip = "Using 💻 Offline TTS fallback"
            if reason:
                tip = f"{tip}: {reason}"
            self.engine_btn.setToolTip(tip)
            return

        is_neural = self._settings.tts_engine != "offline"
        self.engine_btn.setText("⚡ Neural" if is_neural else "💻 Offline")
        self.engine_btn.set_active_glow(is_neural)
        self.engine_btn.setToolTip(
            "Using ⚡ Neural TTS (click for 💻 Offline)"
            if is_neural
            else "Using 💻 Offline TTS (click for ⚡ Neural)"
        )

    def _on_engine_clicked(self) -> None:
        self._settings.tts_engine = (
            "offline" if self._settings.tts_engine == "neural" else "neural"
        )
        self._sync_engine_button_state(fallback_active=False, reason="")
        self.save_settings()
        self.engine_changed.emit(self._settings.tts_engine)
        self._controller.restart_active_tts()

    def set_offline_fallback_badge(self, active: bool, reason: str = "") -> None:
        """Reflect automatic neural->offline fallback on the engine pill."""
        self._sync_engine_button_state(fallback_active=active, reason=reason)

    def open_history_picker(self) -> QMenu:
        """Open an upward-anchored popup menu of recent history entries."""
        menu = QMenu(self)
        entries = (
            self._history_store.list_recent(limit=12)
            if self._history_store is not None
            else []
        )
        if not entries:
            empty_act = menu.addAction("No recent history")
            empty_act.setEnabled(False)
        else:
            for item in entries:
                raw_text = str(item.get("raw_text") or "")
                tr_text = str(item.get("translated_text") or "")
                locale = str(item.get("locale") or "en-CA")
                preview = " ".join(raw_text.split())
                if len(preview) > 48:
                    preview = preview[:47] + "…"
                label = f"[{locale[:2].upper()}] {preview}"
                if tr_text:
                    tr_preview = " ".join(tr_text.split())
                    if len(tr_preview) > 28:
                        tr_preview = tr_preview[:27] + "…"
                    label = f"{label} → {tr_preview}"
                act = QAction(label, menu)
                act.triggered.connect(
                    lambda _chk=False, txt=raw_text: self._controller.on_paste(
                        txt, force_replace=True
                    )
                )
                menu.addAction(act)

        anchor = self.history_btn.mapToGlobal(QPoint(0, -menu.sizeHint().height()))
        self._active_history_menu = menu
        menu.popup(anchor)
        return menu

    def _show_voice_menu(self, pos: QPoint) -> None:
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

        _ = pos
        anchor = self.language_pill.mapToGlobal(QPoint(0, -menu.sizeHint().height()))
        menu.exec(anchor)

    def _select_voice(self, lang: str, voice: str) -> None:
        if lang == "fr":
            self._settings.fr_voice = voice
        else:
            self._settings.en_voice = voice
        if self.is_settings_open():
            self._settings_page.sync_from_settings(self._settings)
        self.save_settings()
        self.voice_changed.emit(self._settings.en_voice, self._settings.fr_voice)

    def cancel_background_work(self) -> None:
        """Cancel and join any in-flight background translation or Ollama tasks."""
        self._cancel_translation(wait_ms=1500)
        self._settings_page.cancel_background_checks(wait_ms=1000)
        self._ollama_controller.cancel_pending(wait_ms=1500)

    def _sync_translate_button_state(self) -> None:
        disabled = self._settings.translation_provider == "disabled"
        self.translate_btn.setEnabled(not disabled)
        if disabled:
            self.translate_btn.setToolTip("Translation disabled (Offline Only)")
        else:
            self.translate_btn.setToolTip(
                "Translate displayed text (EN ⇄ FR-CA) using text auto-detection"
            )

    def _cancel_translation(self, *, wait_ms: int = 0) -> None:
        self._active_translation_gen = None
        if self._translation_runner is not None:
            self._translation_runner.cancel(wait_ms=wait_ms)

    def _on_clear_clicked(self) -> None:
        self._cancel_translation()
        self._ollama_controller.cancel_pending()
        if self.is_settings_open():
            self.close_settings_page()
        self._controller.clear_text()

    def _on_editor_pasted(self, text: str) -> None:
        self._cancel_translation()
        self._controller.on_paste(text)

    def _on_editor_typed(self, text: str) -> None:
        self._cancel_translation()
        self._controller.on_user_typing(text)

    def _on_word_jump_requested(self, offset: int) -> None:
        self._editor.reset_user_scrolling()
        self._controller.jump_to_offset(offset)

    def _on_translate_clicked(self) -> None:
        if self._translation_runner is None:
            return
        editor_text = self._editor.toPlainText()
        if not editor_text.strip():
            return
        if self.is_settings_open():
            self.close_settings_page()
        self._cancel_translation()
        source_lang = detect_language(editor_text)
        text, _ = self._controller.stop_for_translation(
            "Translating…",
            override_text=editor_text,
        )
        if not text.strip():
            self._controller.set_status_notice("")
            return
        target_lang: DetectedLanguage = "fr-CA" if source_lang == "en-CA" else "en-CA"
        if (
            self._history_store is not None
            and self._settings.translation_provider != "disabled"
        ):
            cached = self._history_store.lookup_cached_translation(
                text,
                source_lang,
                target_lang,
            )
            if cached is not None:
                self._controller.apply_translated_text(
                    cached[0],
                    target_lang,
                    auto_speak=self._settings.auto_speak_translation,
                    translate_provider=None,
                )
                self._controller.set_status_notice("Cached translation")
                self._settings.language_mode = self._controller.snapshot().language_mode.value
                self.save_settings()
                return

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
        provider_name = (
            self._translation_runner.pop_provider(generation)
            if self._translation_runner is not None
            else "unknown"
        )
        status_notice = (
            self._translation_runner.pop_status_notice(generation)
            if self._translation_runner is not None
            else ""
        )
        resolved: DetectedLanguage = "fr-CA" if target_lang == "fr-CA" else "en-CA"
        is_cached = provider_name == "cache"
        self._controller.apply_translated_text(
            translated_text,
            resolved,
            auto_speak=self._settings.auto_speak_translation,
            translate_provider=None if is_cached else provider_name,
        )
        if is_cached:
            self._controller.set_status_notice("Cached translation")
        elif status_notice:
            self._controller.set_status_notice(status_notice)
        self._settings.language_mode = self._controller.snapshot().language_mode.value
        self.save_settings()

    def _on_translation_failed(self, generation: int, error_msg: str) -> None:
        if generation != self._active_translation_gen:
            return
        self._active_translation_gen = None
        notice = error_msg.strip() or "Translation offline"
        if len(notice) > 56:
            notice = "Translation offline"
        self._controller.set_status_notice(notice)

    def _adjust_font_size(self, delta: int) -> None:
        updated = max(12, min(48, self._settings.font_size_compact + delta))
        self._settings.font_size_compact = updated
        self._editor.set_font_size(updated)
        self.save_settings()

    def _hit_test_edges(self, pos: QPoint) -> Qt.Edge:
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
        self._backdrop.set_hover(event.position())
        edges = self._hit_test_edges(event.position().toPoint())
        self.setCursor(self._cursor_for_edges(edges))
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            edges = self._hit_test_edges(event.position().toPoint())
            if edges != Qt.Edge(0):
                handle = self.windowHandle()
                if handle is not None:
                    handle.startSystemResize(edges)
                    event.accept()
                    return
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        # Fallback Ctrl+V handler only when on Page 0 and focus is outside ReadingEditor.
        if (
            not self.is_settings_open()
            and event.matches(QKeySequence.StandardKey.Paste)
            and not self._editor.hasFocus()
        ):
            clipboard = QGuiApplication.clipboard()
            if clipboard is not None:
                self._controller.on_paste(clipboard.text())
            self._editor.setFocus(Qt.FocusReason.ShortcutFocusReason)
            event.accept()
            return
        super().keyPressEvent(event)

    def moveEvent(self, event) -> None:  # noqa: N802
        super().moveEvent(event)
        if not self._transitioning_geometry and self.isVisible():
            self._compact_rect = self.geometry()
            self._geometry_save_timer.start()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._transitioning_geometry and self.isVisible():
            self._compact_rect = self.geometry()
            self._geometry_save_timer.start()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        self._backdrop.paint_backdrop(
            painter,
            self.rect(),
            float(COMPACT_RADIUS),
            halo_margin=NEON_HALO_MARGIN,
        )
