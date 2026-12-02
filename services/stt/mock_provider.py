"""Deterministic mock STT provider for headless testing."""

from __future__ import annotations

from services.stt.base import STTProvider


class MockSTTProvider(STTProvider):
    """In-memory STTProvider double with deterministic event logging."""

    def __init__(self, event_log: list[str] | None = None) -> None:
        super().__init__()
        self.event_log = event_log
        self.start_calls: list[str | None] = []
        self.stop_count: int = 0
        self.language_updates: list[str | None] = []
        self.current_language: str | None = None
        self._listening: bool = False

    def _record(self, event: str) -> None:
        if self.event_log is not None:
            self.event_log.append(event)

    def start(self, language: str | None = None) -> None:
        self.current_language = language
        self.start_calls.append(language)
        self._listening = True
        self._record("stt.start")
        if self._callbacks.on_started is not None:
            self._callbacks.on_started()

    def stop(self) -> None:
        self.stop_count += 1
        self._listening = False
        self._record("stt.stop")
        if self._callbacks.on_stopped is not None:
            self._callbacks.on_stopped()

    def set_language(self, language: str | None) -> None:
        self.current_language = language
        self.language_updates.append(language)
        self._record("stt.set_language")

    def is_listening(self) -> bool:
        return self._listening

    def emit_loading(self, is_loading: bool) -> None:
        """Simulate model loading state changes."""
        if self._callbacks.on_loading is not None:
            self._callbacks.on_loading(is_loading)

    def emit_transcript(
        self,
        text: str,
        is_final: bool = True,
        detected_language: str | None = None,
    ) -> None:
        """Simulate an interim or committed dictation chunk."""
        if self._callbacks.on_transcript is not None:
            self._callbacks.on_transcript(text, is_final, detected_language)

    def fail(self, message: str) -> None:
        """Simulate a microphone or model error."""
        self._listening = False
        self._record("stt.error")
        if self._callbacks.on_error is not None:
            self._callbacks.on_error(message)
