"""Frameless translucent always-on-top TTS/STT window with shimmering neon aura."""

from __future__ import annotations

import time

from PySide6.QtCore import (
    Property,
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
    QMenu,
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
from ui.effects import (
    NEON_HALO_MARGIN,
    InteractiveGlassButton,
    IridescentBackdropController,
    IridescentLanguagePill,
)
from ui.qt_bridge import OverlayQtBridge
from ui.reading_editor import ReadingEditor
from ui.styles import COMPACT_RADIUS, FULLSCREEN_RADIUS, TOP_CONTROLS_QSS

LanguagePillButton = IridescentLanguagePill

_RESIZE_MARGIN = NEON_HALO_MARGIN + 6


def _is_offscreen() -> bool:
    return QGuiApplication.platformName().lower() == "offscreen"


class _TopBarDragArea(QWidget):
    """Top bar container initiating native system move when dragged outside buttons."""

    def __init__(self, overlay: OverlayWindow) -> None:
        super().__init__(overlay)
        self._overlay = overlay
        self.setMouseTracking(True)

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
    """Frameless translucent always-on-top glass voice overlay with shimmering neon glow."""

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
        self._corner_radius: float = float(COMPACT_RADIUS)
        self._transitioning_geometry = False
        self._hiding_animated = False
        self._compact_rect = QRect(0, 0, settings.window_width, settings.window_height)

        self._backdrop = IridescentBackdropController()
        self._last_frame_ts = time.monotonic()
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._on_animation_tick)

        self._summon_anim_group: QParallelAnimationGroup | None = None
        self._hide_anim: QPropertyAnimation | None = None
        self._fullscreen_anim_group: QParallelAnimationGroup | None = None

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
        self.setMinimumSize(380, 150)

        self._build_ui()
        self._install_interaction_filters()
        self._wire_signals()
        self._setup_shortcuts()
        self._restore_initial_geometry()
        self._sync_translate_button_state()
        self._apply_snapshot(self._controller.snapshot())

    def _get_corner_radius(self) -> float:
        return self._corner_radius

    def _set_corner_radius(self, value: float) -> None:
        self._corner_radius = max(0.0, float(value))
        self.update()

    cornerRadius = Property(float, _get_corner_radius, _set_corner_radius)  # noqa: N815

    @property
    def is_fullscreen(self) -> bool:
        return self._fullscreen

    @property
    def editor(self) -> ReadingEditor:
        return self._editor

    @property
    def backdrop(self) -> IridescentBackdropController:
        return self._backdrop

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

        # Top bar
        self._top_bar = _TopBarDragArea(self)
        top_layout = QHBoxLayout(self._top_bar)
        top_layout.setContentsMargins(14, 10, 12, 6)
        top_layout.setSpacing(6)

        self.language_pill = IridescentLanguagePill(self._top_bar)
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
            "accent",
        )
        self.copy_btn = self._make_top_button("📋", "Copy transcript", "control")
        self.clear_btn = self._make_top_button("⌫", "Clear text", "control")
        self.speed_btn = self._make_top_button(
            f"{self._settings.speed:g}x", "Cycle playback speed", "pill"
        )
        self.play_pause_btn = self._make_top_button("▶", "Play / Pause (Ctrl+Space)", "control")
        self.engine_btn = self._make_top_button(
            "Neural" if self._settings.tts_engine == "neural" else "Offline",
            "Toggle TTS Engine (Neural / Offline)",
            "pill",
        )
        self.settings_btn = self._make_top_button("⚙", "Voice & Model Settings", "control")
        self.fullscreen_btn = self._make_top_button("⛶", "Toggle Fullscreen (F11)", "control")
        self.close_btn = self._make_top_button("✕", "Hide to tray (Esc)", "danger")
        self.close_btn.setObjectName("CloseButton")

        self._interactive_buttons: tuple[InteractiveGlassButton, ...] = (
            self.language_pill,
            self.translate_btn,
            self.copy_btn,
            self.clear_btn,
            self.speed_btn,
            self.play_pause_btn,
            self.engine_btn,
            self.settings_btn,
            self.fullscreen_btn,
            self.close_btn,
        )

        for btn in self._interactive_buttons[1:]:
            top_layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self._root_layout.addWidget(self._top_bar)

        # Main paste & reading editor
        editor_container = QWidget(self)
        editor_container.setMouseTracking(True)
        editor_layout = QHBoxLayout(editor_container)
        editor_layout.setContentsMargins(16, 2, 14, 6)
        editor_layout.setSpacing(0)
        self._editor = ReadingEditor(font_size_px=self._settings.font_size_compact, parent=self)
        self._editor.setMouseTracking(True)
        self._editor.viewport().setMouseTracking(True)
        editor_layout.addWidget(self._editor)
        self._root_layout.addWidget(editor_container, 1)

        # Bottom size-grip row + 3px shimmering countdown bar
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 6, 2)
        grip_row.addStretch(1)
        self._size_grip = QSizeGrip(self)
        self._size_grip.setFixedSize(14, 10)
        self._size_grip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        grip_row.addWidget(
            self._size_grip,
            0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
        )
        self._root_layout.addLayout(grip_row)

        countdown_wrap = QHBoxLayout()
        countdown_wrap.setContentsMargins(6, 0, 6, 1)
        self.countdown_bar = CountdownBar(self)
        countdown_wrap.addWidget(self.countdown_bar)
        self._root_layout.addLayout(countdown_wrap)

    @staticmethod
    def _make_top_button(label: str, tooltip: str, variant: str) -> InteractiveGlassButton:
        btn = InteractiveGlassButton(label, variant=variant)
        btn.setToolTip(tooltip)
        return btn

    def _install_interaction_filters(self) -> None:
        self.installEventFilter(self)
        self._top_bar.installEventFilter(self)
        self._editor.installEventFilter(self)
        self._editor.viewport().installEventFilter(self)
        for btn in self._interactive_buttons:
            btn.installEventFilter(self)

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

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._start_anim_loop()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._stop_anim_loop()
        self._backdrop.clear_hover()
        super().hideEvent(event)

    def summon(self, *, open_controller: bool = True) -> None:
        """Show, raise, activate, and focus the reading editor with smooth lift-in."""
        if self._hide_anim is not None:
            self._hide_anim.stop()
            self._hiding_animated = False

        if open_controller:
            self._controller.open_overlay()

        was_hidden = not self.isVisible()
        if _is_offscreen() or not was_hidden:
            self.setWindowOpacity(1.0)
            self.show()
            self.raise_()
            self.activateWindow()
            self._editor.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
            return

        target_rect = self.geometry() if self._fullscreen else QRect(self._compact_rect)
        start_rect = QRect(target_rect)
        if not self._fullscreen:
            start_rect.translate(0, 14)

        self._transitioning_geometry = True
        self.setGeometry(start_rect)
        self.setWindowOpacity(0.0)
        self.show()
        self.raise_()
        self.activateWindow()
        self._editor.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

        group = QParallelAnimationGroup(self)
        fade = QPropertyAnimation(self, b"windowOpacity", group)
        fade.setDuration(220)
        fade.setStartValue(0.0)
        fade.setEndValue(1.0)
        fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        group.addAnimation(fade)

        if not self._fullscreen:
            slide = QPropertyAnimation(self, b"geometry", group)
            slide.setDuration(220)
            slide.setStartValue(start_rect)
            slide.setEndValue(target_rect)
            slide.setEasingCurve(QEasingCurve.Type.OutCubic)
            group.addAnimation(slide)

        def on_finished() -> None:
            self._transitioning_geometry = False
            self.setWindowOpacity(1.0)

        group.finished.connect(on_finished)
        self._summon_anim_group = group
        group.start()

    def hide_to_tray(self) -> None:
        """Stop active audio/mic, persist settings, and hide overlay (fade-out on desktop)."""
        self._cancel_translation()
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
        """Hide if currently visible, otherwise summon overlay."""
        if self.isVisible():
            self.hide_to_tray()
        else:
            self.summon(open_controller=True)

    def toggle_fullscreen(self) -> None:
        """Morph smoothly between saved compact neon glass card and active monitor fullscreen."""
        if self._fullscreen_anim_group is not None:
            self._fullscreen_anim_group.stop()

        if not self._fullscreen:
            self._compact_rect = self.geometry()
            self._fullscreen = True
            screen = self.screen() or QGuiApplication.primaryScreen()
            target_rect = screen.geometry() if screen is not None else self.geometry()
            target_radius = float(FULLSCREEN_RADIUS)
            self._root_layout.setContentsMargins(0, 0, 0, 0)
            self._editor.set_font_size(self._settings.font_size_fullscreen)
            self._size_grip.hide()
            self.fullscreen_btn.setText("🗗")
        else:
            self._fullscreen = False
            target_rect = QRect(self._compact_rect)
            target_radius = float(COMPACT_RADIUS)
            self._root_layout.setContentsMargins(
                NEON_HALO_MARGIN,
                NEON_HALO_MARGIN,
                NEON_HALO_MARGIN,
                NEON_HALO_MARGIN,
            )
            self._editor.set_font_size(self._settings.font_size_compact)
            self._size_grip.show()
            self.fullscreen_btn.setText("⛶")

        if _is_offscreen() or not self.isVisible():
            self._corner_radius = target_radius
            self.setGeometry(target_rect)
            self.update()
            return

        self._transitioning_geometry = True
        group = QParallelAnimationGroup(self)

        geo_anim = QPropertyAnimation(self, b"geometry", group)
        geo_anim.setDuration(240)
        geo_anim.setStartValue(self.geometry())
        geo_anim.setEndValue(target_rect)
        geo_anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        group.addAnimation(geo_anim)

        rad_anim = QPropertyAnimation(self, b"cornerRadius", group)
        rad_anim.setDuration(240)
        rad_anim.setStartValue(self._corner_radius)
        rad_anim.setEndValue(target_radius)
        rad_anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        group.addAnimation(rad_anim)

        def on_done() -> None:
            self._transitioning_geometry = False
            self.update()

        group.finished.connect(on_done)
        self._fullscreen_anim_group = group
        group.start()

    def apply_settings(self, settings: OverlaySettings) -> None:
        """Apply updated settings from SettingsDialog."""
        self._settings = settings
        self._controller.replace_on_paste = settings.replace_on_paste
        self._controller.set_idle_timeout_ms(settings.auto_stt_delay_seconds * 1000)
        self.engine_btn.setText("Neural" if settings.tts_engine == "neural" else "Offline")
        target_font = (
            settings.font_size_fullscreen if self._fullscreen else settings.font_size_compact
        )
        self._editor.set_font_size(target_font)
        self._sync_translate_button_state()
        self.save_settings()

    def save_settings(self) -> None:
        """Persist current settings and compact window geometry."""
        self._settings.window_x = self._compact_rect.x()
        self._settings.window_y = self._compact_rect.y()
        self._settings.window_width = self._compact_rect.width()
        self._settings.window_height = self._compact_rect.height()
        self._settings_store.save(self._settings)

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

        if snapshot.countdown_active:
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

    def cancel_background_work(self) -> None:
        """Cancel any in-flight background translation task."""
        self._cancel_translation()

    def _sync_translate_button_state(self) -> None:
        disabled = self._settings.translation_provider == "disabled"
        self.translate_btn.setEnabled(not disabled)
        if disabled:
            self.translate_btn.setToolTip("Translation disabled (Offline Only)")
        else:
            self.translate_btn.setToolTip("Translate text (EN ⇄ FR-CA) and read aloud")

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
        self._controller.apply_translated_text(
            translated_text,
            resolved,
            auto_speak=self._settings.auto_speak_translation,
        )

    def _on_translation_failed(self, generation: int, error_msg: str) -> None:
        if generation != self._active_translation_gen:
            return
        self._active_translation_gen = None
        notice = error_msg.strip() or "Translation offline"
        if len(notice) > 36:
            notice = "Translation offline"
        self._controller.set_status_notice(notice)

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
        self._backdrop.set_hover(event.position())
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
        if not self._fullscreen and not self._transitioning_geometry and self.isVisible():
            self._compact_rect = self.geometry()
            self._geometry_save_timer.start()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._fullscreen and not self._transitioning_geometry and self.isVisible():
            self._compact_rect = self.geometry()
            self._geometry_save_timer.start()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        self._backdrop.paint_backdrop(
            painter,
            self.rect(),
            self._corner_radius,
            is_fullscreen=self._fullscreen,
            halo_margin=0.0 if self._fullscreen else NEON_HALO_MARGIN,
        )
