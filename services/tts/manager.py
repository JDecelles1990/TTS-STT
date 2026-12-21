"""Dual TTS engine router managing neural primary with automatic offline fallback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from services.tts.base import TTSCallbacks, TTSProvider


@dataclass(frozen=True, slots=True)
class _PendingUtterance:
    text: str
    language: str
    rate: float
    voice: str | None
    base_offset: int = 0


class DualTTSManager(TTSProvider):
    """Routes speech to neural or offline TTS and auto-falls back on primary error."""

    def __init__(
        self,
        primary: TTSProvider,
        fallback: TTSProvider,
        *,
        preferred_engine: str = "neural",
        on_fallback_changed: Callable[[bool, str], None] | None = None,
    ) -> None:
        super().__init__()
        self._primary = primary
        self._fallback = fallback
        self._preferred_engine = (
            "offline" if preferred_engine == "offline" else "neural"
        )
        self._on_fallback_changed = on_fallback_changed

        self._active_engine: str = self._preferred_engine
        self._pending: _PendingUtterance | None = None
        self._fallback_active = False

        self._primary.set_callbacks(
            TTSCallbacks(
                on_started=self._on_primary_started,
                on_word_boundary=self._on_primary_word,
                on_finished=self._on_primary_finished,
                on_error=self._on_primary_error,
            )
        )
        self._fallback.set_callbacks(
            TTSCallbacks(
                on_started=self._on_fallback_started,
                on_word_boundary=self._on_fallback_word,
                on_finished=self._on_fallback_finished,
                on_error=self._on_fallback_error,
            )
        )

    @property
    def preferred_engine(self) -> str:
        return self._preferred_engine

    @property
    def fallback_active(self) -> bool:
        return self._fallback_active

    @property
    def engine_name(self) -> str:
        """Return canonical engine identifier for the currently routed TTS provider."""
        return self._current_provider().engine_name

    def set_fallback_callback(
        self,
        callback: Callable[[bool, str], None] | None,
    ) -> None:
        """Register callback invoked when neural TTS automatically falls back offline."""
        self._on_fallback_changed = callback

    def set_engine(self, engine: str, *, restart_active: bool = False) -> None:
        """Switch preferred engine between 'neural' and 'offline'."""
        normalized = "offline" if engine == "offline" else "neural"
        self._preferred_engine = normalized
        if normalized == "neural" and self._fallback_active:
            self._set_fallback_state(False, "")
        if restart_active and self._pending is not None and self.is_speaking():
            pending = self._pending
            self.stop()
            self.speak(
                pending.text,
                language=pending.language,
                rate=pending.rate,
                voice=pending.voice,
                base_offset=pending.base_offset,
            )

    def set_voices(self, en_voice: str, fr_voice: str) -> None:
        """Forward voice selection to providers that expose set_voices()."""
        if hasattr(self._primary, "set_voices"):
            self._primary.set_voices(en_voice, fr_voice)

    def speak(
        self,
        text: str,
        language: str,
        rate: float = 1.0,
        voice: str | None = None,
        base_offset: int = 0,
    ) -> None:
        if not text or not text.strip():
            return

        resolved_offset = max(0, int(base_offset))
        self.stop()
        self._pending = _PendingUtterance(
            text=text,
            language=language,
            rate=rate,
            voice=voice,
            base_offset=resolved_offset,
        )

        if self._preferred_engine == "offline":
            self._active_engine = "offline"
            self._set_fallback_state(False, "")
            self._fallback.speak(
                text,
                language=language,
                rate=rate,
                voice=None,
                base_offset=resolved_offset,
            )
        else:
            self._active_engine = "neural"
            self._set_fallback_state(False, "")
            self._primary.speak(
                text,
                language=language,
                rate=rate,
                voice=voice,
                base_offset=resolved_offset,
            )

    def pause(self) -> None:
        self._current_provider().pause()

    def resume(self) -> None:
        self._current_provider().resume()

    def stop(self) -> None:
        self._pending = None
        self._primary.stop()
        self._fallback.stop()

    def is_speaking(self) -> bool:
        return self._primary.is_speaking() or self._fallback.is_speaking()

    def is_paused(self) -> bool:
        return self._current_provider().is_paused()

    def _current_provider(self) -> TTSProvider:
        return self._fallback if self._active_engine == "offline" else self._primary

    def _set_fallback_state(self, active: bool, reason: str) -> None:
        if self._fallback_active == active and not active:
            return
        self._fallback_active = active
        if self._on_fallback_changed is not None:
            self._on_fallback_changed(active, reason)

    def _on_primary_started(self) -> None:
        if self._active_engine == "neural" and self._callbacks.on_started is not None:
            self._callbacks.on_started()

    def _on_primary_word(self, offset: int, length: int) -> None:
        if self._active_engine == "neural" and self._callbacks.on_word_boundary is not None:
            self._callbacks.on_word_boundary(offset, length)

    def _on_primary_finished(self) -> None:
        if self._active_engine != "neural":
            return
        self._pending = None
        if self._callbacks.on_finished is not None:
            self._callbacks.on_finished()

    def _on_primary_error(self, message: str) -> None:
        pending = self._pending
        if self._active_engine != "neural" or pending is None:
            return
        self._primary.stop()
        self._active_engine = "offline"
        self._set_fallback_state(True, message)
        # Re-route seamlessly to local offline voice without disturbing OverlayController
        self._fallback.speak(
            pending.text,
            language=pending.language,
            rate=pending.rate,
            voice=None,
            base_offset=pending.base_offset,
        )

    def _on_fallback_started(self) -> None:
        if (
            self._active_engine == "offline"
            and not self._fallback_active
            and self._callbacks.on_started is not None
        ):
            self._callbacks.on_started()

    def _on_fallback_word(self, offset: int, length: int) -> None:
        if self._active_engine == "offline" and self._callbacks.on_word_boundary is not None:
            self._callbacks.on_word_boundary(offset, length)

    def _on_fallback_finished(self) -> None:
        if self._active_engine != "offline":
            return
        self._pending = None
        if self._callbacks.on_finished is not None:
            self._callbacks.on_finished()

    def _on_fallback_error(self, message: str) -> None:
        if self._active_engine != "offline":
            return
        self._pending = None
        if self._callbacks.on_error is not None:
            self._callbacks.on_error(message)
