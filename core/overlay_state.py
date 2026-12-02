"""Strict 4-state controller for TTS/STT with zero Qt UI coupling."""

from __future__ import annotations

from collections.abc import Callable
import threading
from typing import Any, Protocol

from core.lang_detect import detect_language
from core.models import (
    SPEED_PRESETS,
    DetectedLanguage,
    LanguageMode,
    OverlaySnapshot,
    OverlayState,
    TextSource,
    format_language_badge,
    language_mode_to_stt_code,
    normalize_detected_language,
)
from services.stt.base import STTCallbacks, STTProvider
from services.tts.base import TTSCallbacks, TTSProvider

IDLE_PLACEHOLDER = "Paste text to read aloud… or listening in 5s"
CLEARED_WAIT_PLACEHOLDER = "Paste internet text now (5s)…"
LISTENING_PLACEHOLDER = "Listening…"


class TimerDriver(Protocol):
    """Injectable timer abstraction so core logic works with threading or QTimer."""

    def schedule(self, delay_ms: int, callback: Callable[[], None]) -> Any:
        """Schedule callback to run once after delay_ms milliseconds."""

    def cancel(self, handle: Any) -> None:
        """Cancel a previously scheduled timer handle."""


class ThreadingTimerDriver:
    """Pure-Python TimerDriver backed by daemon threading.Timer instances."""

    def schedule(self, delay_ms: int, callback: Callable[[], None]) -> threading.Timer:
        timer = threading.Timer(max(0.0, delay_ms / 1000.0), callback)
        timer.daemon = True
        timer.start()
        return timer

    def cancel(self, handle: Any) -> None:
        if handle is not None:
            handle.cancel()


class OverlayController:
    """Thread-safe 4-state orchestrator enforcing TTS/STT mutual exclusion."""

    def __init__(
        self,
        tts: TTSProvider,
        stt: STTProvider,
        *,
        detect_lang: Callable[[str], DetectedLanguage] = detect_language,
        idle_timeout_ms: int = 5000,
        replace_on_paste: bool = True,
        initial_speed: float = 1.0,
        initial_language_mode: LanguageMode | str = LanguageMode.AUTO,
        timer_driver: TimerDriver | None = None,
    ) -> None:
        if idle_timeout_ms <= 0:
            raise ValueError("idle_timeout_ms must be positive")

        if isinstance(initial_language_mode, LanguageMode):
            resolved_mode = initial_language_mode
        else:
            try:
                resolved_mode = LanguageMode(initial_language_mode)
            except ValueError:
                resolved_mode = LanguageMode.AUTO

        resolved_speed = (
            float(initial_speed)
            if float(initial_speed) in SPEED_PRESETS
            else SPEED_PRESETS[0]
        )

        self._tts = tts
        self._stt = stt
        self._detect_lang = detect_lang
        self._idle_timeout_ms = idle_timeout_ms
        self._replace_on_paste = replace_on_paste
        self._timer_driver: TimerDriver = timer_driver or ThreadingTimerDriver()

        self._lock = threading.RLock()
        self._listeners: list[Callable[[OverlaySnapshot], None]] = []
        self._word_boundary_listeners: list[Callable[[int, int], None]] = []

        self._state: OverlayState = OverlayState.IDLE_WAIT_PASTE
        self._text: str = ""
        self._text_source: TextSource = TextSource.NONE
        self._stashed_stt_text: str = ""
        self._stt_committed_segments: list[str] = []
        self._stt_interim_text: str = ""

        self._language_mode: LanguageMode = resolved_mode
        self._detected_language: DetectedLanguage = (
            "fr-CA" if resolved_mode == LanguageMode.FR_CA else "en-CA"
        )
        self._speed: float = resolved_speed
        self._stt_loading: bool = False
        self._tts_paused: bool = False
        self._status_notice: str = ""

        self._timer_handle: Any = None
        self._timer_token: int = 0
        self._countdown_active: bool = False

        self._tts.set_callbacks(
            TTSCallbacks(
                on_word_boundary=self._on_tts_word_boundary,
                on_finished=self._on_tts_finished,
                on_error=self._on_tts_error,
            )
        )
        self._stt.set_callbacks(
            STTCallbacks(
                on_loading=self._on_stt_loading,
                on_transcript=self._on_stt_transcript,
                on_error=self._on_stt_error,
            )
        )

    @property
    def stashed_stt_text(self) -> str:
        """Return currently stashed dictation text during click-to-clear window."""
        with self._lock:
            return self._stashed_stt_text

    @property
    def replace_on_paste(self) -> bool:
        """Whether pasting replaces existing overlay text."""
        with self._lock:
            return self._replace_on_paste

    @replace_on_paste.setter
    def replace_on_paste(self, value: bool) -> None:
        with self._lock:
            self._replace_on_paste = bool(value)

    @property
    def idle_timeout_ms(self) -> int:
        """Current Auto-STT / click-to-clear countdown duration in milliseconds."""
        with self._lock:
            return self._idle_timeout_ms

    def set_idle_timeout_ms(self, timeout_ms: int) -> OverlaySnapshot:
        """Update Auto-STT countdown duration live and restart active countdown if running."""
        if timeout_ms <= 0:
            raise ValueError("idle_timeout_ms must be positive")
        with self._lock:
            self._idle_timeout_ms = int(timeout_ms)
            if self._countdown_active:
                self._start_timer_locked()
            snap = self._build_snapshot_locked()
        self._notify(snap)
        return snap

    def subscribe(self, listener: Callable[[OverlaySnapshot], None]) -> None:
        """Register a listener notified on every state change."""
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def unsubscribe(self, listener: Callable[[OverlaySnapshot], None]) -> None:
        """Remove a previously registered listener."""
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def subscribe_word_boundary(self, listener: Callable[[int, int], None]) -> None:
        """Register a listener notified of spoken word boundaries (offset, length)."""
        with self._lock:
            if listener not in self._word_boundary_listeners:
                self._word_boundary_listeners.append(listener)

    def unsubscribe_word_boundary(self, listener: Callable[[int, int], None]) -> None:
        """Remove a previously registered word-boundary listener."""
        with self._lock:
            if listener in self._word_boundary_listeners:
                self._word_boundary_listeners.remove(listener)

    def snapshot(self) -> OverlaySnapshot:
        """Return an immutable snapshot of the current controller state."""
        with self._lock:
            return self._build_snapshot_locked()

    def open_overlay(self) -> OverlaySnapshot:
        """Enter IDLE_WAIT_PASTE; start 5s countdown only when box is empty."""
        with self._lock:
            self._cancel_timer_locked()
            self._stop_tts_locked()
            self._stop_stt_locked()
            self._stt_loading = False
            self._status_notice = ""
            self._state = OverlayState.IDLE_WAIT_PASTE

            if self._text.strip():
                # Non-empty reopen keeps text visible with countdown OFF.
                self._countdown_active = False
            else:
                self._text = ""
                self._text_source = TextSource.NONE
                self._stashed_stt_text = ""
                self._stt_committed_segments.clear()
                self._stt_interim_text = ""
                self._start_timer_locked()

            snap = self._build_snapshot_locked()
        self._notify(snap)
        return snap

    def clear_text(self) -> OverlaySnapshot:
        """Explicitly clear all text, stop audio/mic, and start 5s empty countdown."""
        with self._lock:
            self._cancel_timer_locked()
            self._stop_tts_locked()
            self._stop_stt_locked()
            self._stt_loading = False
            self._status_notice = ""
            self._text = ""
            self._text_source = TextSource.NONE
            self._stashed_stt_text = ""
            self._stt_committed_segments.clear()
            self._stt_interim_text = ""
            self._state = OverlayState.IDLE_WAIT_PASTE
            self._start_timer_locked()
            snap = self._build_snapshot_locked()
        self._notify(snap)
        return snap

    def close_overlay(self) -> OverlaySnapshot:
        """Stop active audio/mic, cancel timers, and restore any stashed STT text."""
        with self._lock:
            self._cancel_timer_locked()
            self._stop_tts_locked()
            self._stop_stt_locked()
            self._stt_loading = False
            self._status_notice = ""

            if self._state == OverlayState.STT_CLEARED_WAIT_PASTE and self._stashed_stt_text:
                restored = self._stashed_stt_text
                self._text = restored
                self._text_source = TextSource.STT
                self._stt_committed_segments = [restored]
                self._stt_interim_text = ""
                self._stashed_stt_text = ""

            self._state = OverlayState.IDLE_WAIT_PASTE
            self._countdown_active = False
            snap = self._build_snapshot_locked()
        self._notify(snap)
        return snap

    def on_paste(self, raw_text: str, *, force_replace: bool = False) -> bool:
        """Handle plain-text paste; blank input is a strict no-op."""
        if not raw_text or not raw_text.strip():
            return False

        with self._lock:
            self._cancel_timer_locked()
            self._status_notice = ""
            self._stashed_stt_text = ""
            self._stt_committed_segments.clear()
            self._stt_interim_text = ""

            if force_replace or self._replace_on_paste or not self._text.strip():
                new_text = raw_text
            else:
                new_text = f"{self._text.rstrip()}\n{raw_text}"

            self._text = new_text
            self._text_source = TextSource.PASTED
            target_lang = self._resolve_tts_language_locked(new_text)
            self._start_tts_locked(new_text, target_lang)
            snap = self._build_snapshot_locked()

        self._notify(snap)
        return True

    def speak_external(self, text: str) -> bool:
        """Entry point for external IPC callers; replaces text and auto-speaks."""
        return self.on_paste(text, force_replace=True)

    def on_user_typing(self, current_text: str) -> OverlaySnapshot:
        """Handle manual keyboard edits; cancels countdown and discards any stash."""
        with self._lock:
            self._cancel_timer_locked()
            self._status_notice = ""
            if self._state == OverlayState.STT_CLEARED_WAIT_PASTE:
                self._stashed_stt_text = ""
                self._stt_committed_segments.clear()
                self._stt_interim_text = ""

            if not current_text.strip():
                self._stop_tts_locked()
                self._stop_stt_locked()
                self._stt_loading = False
                self._text = ""
                self._text_source = TextSource.NONE
                self._stashed_stt_text = ""
                self._stt_committed_segments.clear()
                self._stt_interim_text = ""
                self._state = OverlayState.IDLE_WAIT_PASTE
                self._start_timer_locked()
            else:
                self._stop_tts_locked()
                self._stop_stt_locked()
                self._stt_loading = False
                self._text = current_text
                if self._text_source == TextSource.STT:
                    self._text_source = TextSource.NONE
                self._stt_committed_segments.clear()
                self._stt_interim_text = ""
                self._state = OverlayState.IDLE_WAIT_PASTE
                self._countdown_active = False

            snap = self._build_snapshot_locked()
        self._notify(snap)
        return snap

    def on_text_area_clicked(self) -> bool:
        """Trigger 5s click-to-clear paste window only when non-empty STT text exists."""
        with self._lock:
            if self._text_source != TextSource.STT or not self._text.strip():
                return False

            self._cancel_timer_locked()
            self._stop_stt_locked()
            self._stt_loading = False
            self._status_notice = ""
            self._stashed_stt_text = self._text
            self._text = ""
            self._text_source = TextSource.NONE
            self._stt_committed_segments.clear()
            self._stt_interim_text = ""
            self._state = OverlayState.STT_CLEARED_WAIT_PASTE
            self._start_timer_locked()
            snap = self._build_snapshot_locked()

        self._notify(snap)
        return True

    def get_copy_text(self) -> str:
        """Return visible text for clipboard copy without changing state or clearing."""
        with self._lock:
            return self._text

    def cycle_language_mode(self) -> OverlaySnapshot:
        """Cycle Auto -> English -> Français (CA) -> Auto and apply to active mode."""
        with self._lock:
            self._status_notice = ""
            order = (LanguageMode.AUTO, LanguageMode.EN_CA, LanguageMode.FR_CA)
            next_idx = (order.index(self._language_mode) + 1) % len(order)
            self._language_mode = order[next_idx]

            if self._text_source == TextSource.PASTED and self._text.strip():
                self._cancel_timer_locked()
                target_lang = self._resolve_tts_language_locked(self._text)
                self._start_tts_locked(self._text, target_lang)
            elif self._state == OverlayState.STT_LISTENING:
                self._stt.set_language(language_mode_to_stt_code(self._language_mode))

            snap = self._build_snapshot_locked()
        self._notify(snap)
        return snap

    def cycle_speed(self) -> OverlaySnapshot:
        """Cycle through SPEED_PRESETS and re-apply if currently speaking."""
        with self._lock:
            idx = SPEED_PRESETS.index(self._speed)
            self._speed = SPEED_PRESETS[(idx + 1) % len(SPEED_PRESETS)]
            if self._state == OverlayState.TTS_SPEAKING and self._text.strip():
                target_lang = self._resolve_tts_language_locked(self._text)
                self._start_tts_locked(self._text, target_lang)
            snap = self._build_snapshot_locked()
        self._notify(snap)
        return snap

    def toggle_play_pause(self) -> OverlaySnapshot:
        """Pause/resume active TTS, or read current non-empty text aloud."""
        with self._lock:
            self._status_notice = ""
            if self._state == OverlayState.TTS_SPEAKING:
                if self._tts.is_paused():
                    self._tts.resume()
                    self._tts_paused = False
                else:
                    self._tts.pause()
                    self._tts_paused = True
            elif self._text.strip():
                self._cancel_timer_locked()
                target_lang = self._resolve_tts_language_locked(self._text)
                self._start_tts_locked(self._text, target_lang)
            snap = self._build_snapshot_locked()
        self._notify(snap)
        return snap

    def set_status_notice(self, notice: str) -> OverlaySnapshot:
        """Update transient status badge text without altering editor text or stash."""
        with self._lock:
            self._status_notice = notice.strip()
            snap = self._build_snapshot_locked()
        self._notify(snap)
        return snap

    def stop_for_translation(
        self,
        notice: str = "Translating…",
    ) -> tuple[str, DetectedLanguage]:
        """Stop active audio/mic and detect current language before translating."""
        with self._lock:
            self._cancel_timer_locked()
            self._stop_stt_locked()
            self._stop_tts_locked()
            self._stt_loading = False
            self._tts_paused = False
            self._state = OverlayState.IDLE_WAIT_PASTE
            self._countdown_active = False
            self._status_notice = notice.strip()
            source_lang: DetectedLanguage = (
                self._detect_lang(self._text)
                if self._text.strip()
                else self._detected_language
            )
            text_snapshot = self._text
            snap = self._build_snapshot_locked()
        self._notify(snap)
        return text_snapshot, source_lang

    def apply_translated_text(
        self,
        translated_text: str,
        target_language: DetectedLanguage,
        *,
        auto_speak: bool = True,
    ) -> bool:
        """Replace editor text with translation, update badge, and optionally speak."""
        if not translated_text or not translated_text.strip():
            with self._lock:
                self._status_notice = ""
                snap = self._build_snapshot_locked()
            self._notify(snap)
            return False

        with self._lock:
            self._cancel_timer_locked()
            self._status_notice = ""
            self._stashed_stt_text = ""
            self._stt_committed_segments.clear()
            self._stt_interim_text = ""
            self._text = translated_text
            self._text_source = TextSource.PASTED
            self._detected_language = target_language
            if self._language_mode != LanguageMode.AUTO:
                self._language_mode = LanguageMode(target_language)
            if auto_speak:
                self._start_tts_locked(translated_text, target_language)
            else:
                self._stop_stt_locked()
                self._stop_tts_locked()
                self._state = OverlayState.IDLE_WAIT_PASTE
                self._countdown_active = False
            snap = self._build_snapshot_locked()
        self._notify(snap)
        return True

    def _on_timer_expired(self, token: int) -> None:
        with self._lock:
            if token != self._timer_token:
                return
            self._timer_handle = None
            self._countdown_active = False

            if self._state == OverlayState.IDLE_WAIT_PASTE:
                if self._text.strip():
                    return
                self._start_stt_locked()
            elif self._state == OverlayState.STT_CLEARED_WAIT_PASTE:
                restored = self._stashed_stt_text
                self._stashed_stt_text = ""
                self._text = restored
                self._text_source = TextSource.STT if restored.strip() else TextSource.NONE
                self._stt_committed_segments = [restored] if restored.strip() else []
                self._stt_interim_text = ""
                self._start_stt_locked()
            else:
                return

            snap = self._build_snapshot_locked()
        self._notify(snap)

    def _on_stt_loading(self, is_loading: bool) -> None:
        with self._lock:
            if self._state != OverlayState.STT_LISTENING and is_loading:
                return
            self._stt_loading = is_loading
            snap = self._build_snapshot_locked()
        self._notify(snap)

    def _on_stt_transcript(
        self,
        chunk: str,
        is_final: bool,
        detected_language: str | None = None,
    ) -> None:
        with self._lock:
            if self._state != OverlayState.STT_LISTENING:
                return

            cleaned = chunk.strip()
            if is_final:
                if cleaned:
                    self._stt_committed_segments.append(cleaned)
                self._stt_interim_text = ""
            else:
                self._stt_interim_text = cleaned

            parts = list(self._stt_committed_segments)
            if self._stt_interim_text:
                parts.append(self._stt_interim_text)
            self._text = " ".join(parts)
            if self._text:
                self._text_source = TextSource.STT

            if self._language_mode == LanguageMode.AUTO:
                norm = normalize_detected_language(detected_language)
                if norm is not None:
                    self._detected_language = norm

            snap = self._build_snapshot_locked()
        self._notify(snap)

    def _on_stt_error(self, _message: str) -> None:
        with self._lock:
            if self._state != OverlayState.STT_LISTENING:
                return
            self._stt_loading = False
            self._state = OverlayState.IDLE_WAIT_PASTE
            self._countdown_active = False
            snap = self._build_snapshot_locked()
        self._notify(snap)

    def _on_tts_word_boundary(self, char_offset: int, char_length: int) -> None:
        with self._lock:
            if self._state != OverlayState.TTS_SPEAKING:
                return
            listeners = list(self._word_boundary_listeners)
        for listener in listeners:
            listener(char_offset, char_length)

    def _on_tts_finished(self) -> None:
        with self._lock:
            if self._state != OverlayState.TTS_SPEAKING:
                return
            self._tts_paused = False
            self._state = OverlayState.IDLE_WAIT_PASTE
            self._countdown_active = False
            snap = self._build_snapshot_locked()
        self._notify(snap)

    def _on_tts_error(self, _message: str) -> None:
        with self._lock:
            if self._state != OverlayState.TTS_SPEAKING:
                return
            self._tts_paused = False
            self._state = OverlayState.IDLE_WAIT_PASTE
            self._countdown_active = False
            snap = self._build_snapshot_locked()
        self._notify(snap)

    def _start_timer_locked(self) -> None:
        self._cancel_timer_locked()
        self._timer_token += 1
        token = self._timer_token
        self._countdown_active = True
        self._timer_handle = self._timer_driver.schedule(
            self._idle_timeout_ms,
            lambda: self._on_timer_expired(token),
        )

    def _cancel_timer_locked(self) -> None:
        self._timer_token += 1
        self._countdown_active = False
        if self._timer_handle is not None:
            handle = self._timer_handle
            self._timer_handle = None
            self._timer_driver.cancel(handle)

    def _stop_stt_locked(self) -> None:
        if self._stt.is_listening():
            self._stt.stop()

    def _stop_tts_locked(self) -> None:
        if self._tts.is_speaking():
            self._tts.stop()
        self._tts_paused = False

    def _start_tts_locked(self, text: str, language: DetectedLanguage) -> None:
        self._cancel_timer_locked()
        self._stop_stt_locked()
        self._stop_tts_locked()
        assert not self._stt.is_listening(), "Mutual exclusion violated: STT still listening"
        self._stt_loading = False
        self._tts_paused = False
        self._state = OverlayState.TTS_SPEAKING
        self._tts.speak(text, language=language, rate=self._speed)

    def _start_stt_locked(self) -> None:
        self._cancel_timer_locked()
        self._stop_tts_locked()
        assert not self._tts.is_speaking(), "Mutual exclusion violated: TTS still speaking"
        self._state = OverlayState.STT_LISTENING
        self._stt.start(language=language_mode_to_stt_code(self._language_mode))

    def _resolve_tts_language_locked(self, text: str) -> DetectedLanguage:
        if self._language_mode == LanguageMode.EN_CA:
            self._detected_language = "en-CA"
            return "en-CA"
        if self._language_mode == LanguageMode.FR_CA:
            self._detected_language = "fr-CA"
            return "fr-CA"
        detected = self._detect_lang(text)
        self._detected_language = detected
        return detected

    def _placeholder_locked(self) -> str:
        seconds = max(1, int(round(self._idle_timeout_ms / 1000.0)))
        if self._state == OverlayState.STT_CLEARED_WAIT_PASTE:
            return f"Paste internet text now ({seconds}s)…"
        if self._state == OverlayState.STT_LISTENING:
            return LISTENING_PLACEHOLDER
        return f"Paste text to read aloud… or listening in {seconds}s"

    def _build_snapshot_locked(self) -> OverlaySnapshot:
        return OverlaySnapshot(
            state=self._state,
            text=self._text,
            text_source=self._text_source,
            placeholder=self._placeholder_locked(),
            language_mode=self._language_mode,
            detected_language=self._detected_language,
            language_badge_text=format_language_badge(
                self._language_mode,
                self._detected_language,
            ),
            speed=self._speed,
            countdown_active=self._countdown_active,
            countdown_duration_ms=self._idle_timeout_ms if self._countdown_active else 0,
            stt_loading=self._stt_loading,
            tts_paused=self._tts_paused,
            has_stashed_text=bool(self._stashed_stt_text),
            status_notice=self._status_notice,
        )

    def _notify(self, snap: OverlaySnapshot) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            listener(snap)
