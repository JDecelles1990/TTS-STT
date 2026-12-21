"""Deterministic mock TTS provider for headless testing."""

from __future__ import annotations

from dataclasses import dataclass

from services.tts.base import TTSProvider


@dataclass(frozen=True, slots=True)
class SpeakCall:
    """Recorded invocation of MockTTSProvider.speak."""

    text: str
    language: str
    rate: float
    voice: str | None
    base_offset: int = 0


class MockTTSProvider(TTSProvider):
    """In-memory TTSProvider double with deterministic event logging."""

    def __init__(
        self,
        event_log: list[str] | None = None,
        *,
        engine_name: str = "edge-tts",
    ) -> None:
        super().__init__()
        self.event_log = event_log
        self._engine_name = engine_name
        self.speak_calls: list[SpeakCall] = []
        self.stop_count: int = 0
        self.pause_count: int = 0
        self.resume_count: int = 0
        self._speaking: bool = False
        self._paused: bool = False
        self._base_offset: int = 0

    @property
    def engine_name(self) -> str:
        return self._engine_name

    def _record(self, event: str) -> None:
        if self.event_log is not None:
            self.event_log.append(event)

    def speak(
        self,
        text: str,
        language: str,
        rate: float = 1.0,
        voice: str | None = None,
        base_offset: int = 0,
    ) -> None:
        resolved_offset = max(0, int(base_offset))
        self.speak_calls.append(
            SpeakCall(
                text=text,
                language=language,
                rate=rate,
                voice=voice,
                base_offset=resolved_offset,
            )
        )
        self._speaking = True
        self._paused = False
        self._base_offset = resolved_offset
        self._record("tts.speak")
        if self._callbacks.on_started is not None:
            self._callbacks.on_started()

    def pause(self) -> None:
        if self._speaking and not self._paused:
            self._paused = True
            self.pause_count += 1
            self._record("tts.pause")

    def resume(self) -> None:
        if self._speaking and self._paused:
            self._paused = False
            self.resume_count += 1
            self._record("tts.resume")

    def stop(self) -> None:
        self.stop_count += 1
        self._speaking = False
        self._paused = False
        self._base_offset = 0
        self._record("tts.stop")

    def is_speaking(self) -> bool:
        return self._speaking

    def is_paused(self) -> bool:
        return self._paused

    def emit_word_boundary(self, char_offset: int, char_length: int) -> None:
        """Simulate a word boundary tick during active playback."""
        if self._speaking and self._callbacks.on_word_boundary is not None:
            self._callbacks.on_word_boundary(self._base_offset + char_offset, char_length)

    def complete(self) -> None:
        """Simulate natural end of TTS playback."""
        if not self._speaking:
            return
        self._speaking = False
        self._paused = False
        self._record("tts.finished")
        if self._callbacks.on_finished is not None:
            self._callbacks.on_finished()

    def fail(self, message: str) -> None:
        """Simulate a synthesis or playback error."""
        self._speaking = False
        self._paused = False
        self._record("tts.error")
        if self._callbacks.on_error is not None:
            self._callbacks.on_error(message)
