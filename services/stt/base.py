"""Unified Speech-to-Text provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(slots=True)
class STTCallbacks:
    """Callbacks invoked by an STTProvider during dictation."""

    on_started: Callable[[], None] | None = None
    on_loading: Callable[[bool], None] | None = None
    on_status: Callable[[str], None] | None = None
    on_level: Callable[[float], None] | None = None
    on_transcript: Callable[[str, bool, str | None], None] | None = None
    on_stopped: Callable[[], None] | None = None
    on_error: Callable[[str], None] | None = None


class STTProvider(ABC):
    """Abstract base class for live microphone STT engines."""

    def __init__(self) -> None:
        self._callbacks = STTCallbacks()

    @property
    def engine_name(self) -> str:
        """Canonical engine identifier used for history logging."""
        return "faster-whisper"

    def set_callbacks(self, callbacks: STTCallbacks) -> None:
        """Register lifecycle and transcript callbacks."""
        self._callbacks = callbacks

    @abstractmethod
    def start(self, language: str | None = None) -> None:
        """Open audio capture and begin streaming dictation."""

    @abstractmethod
    def stop(self) -> None:
        """Stop audio capture and end streaming dictation."""

    @abstractmethod
    def set_language(self, language: str | None) -> None:
        """Update language lock ('en', 'fr', or None for auto-detect)."""

    @abstractmethod
    def is_listening(self) -> bool:
        """Return True while microphone capture is active."""
