"""Unified Text-to-Speech provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(slots=True)
class TTSCallbacks:
    """Callbacks invoked by a TTSProvider during playback."""

    on_started: Callable[[], None] | None = None
    on_word_boundary: Callable[[int, int], None] | None = None
    on_finished: Callable[[], None] | None = None
    on_error: Callable[[str], None] | None = None


class TTSProvider(ABC):
    """Abstract base class for neural and offline TTS engines."""

    def __init__(self) -> None:
        self._callbacks = TTSCallbacks()

    @property
    def engine_name(self) -> str:
        """Canonical engine identifier used for history logging."""
        return "edge-tts"

    def set_callbacks(self, callbacks: TTSCallbacks) -> None:
        """Register lifecycle and word-boundary callbacks."""
        self._callbacks = callbacks

    @abstractmethod
    def speak(
        self,
        text: str,
        language: str,
        rate: float = 1.0,
        voice: str | None = None,
        base_offset: int = 0,
    ) -> None:
        """Synthesize and play text asynchronously."""

    @abstractmethod
    def pause(self) -> None:
        """Pause active playback."""

    @abstractmethod
    def resume(self) -> None:
        """Resume paused playback."""

    @abstractmethod
    def stop(self) -> None:
        """Immediately stop playback and cancel any in-flight synthesis."""

    @abstractmethod
    def is_speaking(self) -> bool:
        """Return True when playback or synthesis is active (including paused)."""

    @abstractmethod
    def is_paused(self) -> bool:
        """Return True when playback is currently paused."""
