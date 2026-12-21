"""Neural edge-tts provider with in-memory QBuffer playback and WordBoundary sync."""

from __future__ import annotations

import asyncio
import logging
import threading

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QObject, QUrl, Qt, Signal, Slot
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
import edge_tts

from services.tts.base import TTSCallbacks, TTSProvider

logger = logging.getLogger(__name__)

_SYNTHESIS_TIMEOUT_S = 15.0


def rate_to_edge_str(rate: float) -> str:
    """Convert numeric playback multiplier (e.g. 1.25, 0.85) to edge-tts rate string."""
    pct = int(round((rate - 1.0) * 100))
    return f"{pct:+d}%"


def align_word_boundaries(
    source_text: str,
    word_events: list[tuple[int, str]],
) -> list[tuple[int, int, int]]:
    """Align (time_ms, word) boundaries to (time_ms, char_offset, char_length) spans."""
    if not source_text or not word_events:
        return []

    aligned: list[tuple[int, int, int]] = []
    lower_src = source_text.lower()
    cursor = 0

    for time_ms, raw_word in word_events:
        token = raw_word.strip()
        if not token:
            continue

        needle = token.lower()
        idx = lower_src.find(needle, cursor)
        match_len = len(token)

        if idx < 0:
            stripped = token.strip(".,!?;:\"'()[]{}-–—«»")
            if stripped:
                idx = lower_src.find(stripped.lower(), cursor)
                match_len = len(stripped)

        if idx >= 0 and match_len > 0:
            aligned.append((int(time_ms), idx, match_len))
            cursor = idx + match_len

    return aligned


class _EdgeMediaBridge(QObject):
    """Main-thread Qt multimedia player bridge for EdgeTTSProvider."""

    synthesis_ready = Signal(int, bytes, object)
    synthesis_failed = Signal(int, str)

    def __init__(self, owner: EdgeTTSProvider, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._owner = owner
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(1.0)
        self.player = QMediaPlayer(self)
        self.player.setAudioOutput(self.audio_output)

        self.synthesis_ready.connect(
            self._on_synthesis_ready,
            Qt.ConnectionType.QueuedConnection,
        )
        self.synthesis_failed.connect(
            self._on_synthesis_failed,
            Qt.ConnectionType.QueuedConnection,
        )
        self.player.positionChanged.connect(self._on_position_changed)
        self.player.mediaStatusChanged.connect(self._on_media_status_changed)
        self.player.errorOccurred.connect(self._on_player_error)

    @Slot(int, bytes, object)
    def _on_synthesis_ready(
        self,
        generation: int,
        audio_bytes: bytes,
        boundaries: object,
    ) -> None:
        self._owner._handle_synthesis_ready(generation, audio_bytes, boundaries)  # noqa: SLF001

    @Slot(int, str)
    def _on_synthesis_failed(self, generation: int, error_msg: str) -> None:
        self._owner._handle_synthesis_failed(generation, error_msg)  # noqa: SLF001

    @Slot(int)
    def _on_position_changed(self, position_ms: int) -> None:
        self._owner._handle_position_changed(position_ms)  # noqa: SLF001

    @Slot(object)
    def _on_media_status_changed(self, status: QMediaPlayer.MediaStatus) -> None:
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self._owner._handle_playback_finished()  # noqa: SLF001

    @Slot(object, str)
    def _on_player_error(self, _error: QMediaPlayer.Error, error_string: str) -> None:
        self._owner._handle_player_error(error_string)  # noqa: SLF001


class EdgeTTSProvider(TTSProvider):
    """Primary neural TTS engine backed by edge-tts and PySide6.QtMultimedia."""

    def __init__(
        self,
        en_voice: str = "en-CA-ClaraNeural",
        fr_voice: str = "fr-CA-SylvieNeural",
    ) -> None:
        super().__init__()
        self._en_voice = en_voice
        self._fr_voice = fr_voice

        self._lock = threading.Lock()
        self._generation = 0
        self._speaking = False
        self._paused = False

        self._boundaries: list[tuple[int, int, int]] = []
        self._boundary_idx = 0
        self._base_offset = 0
        self._active_bytes: QByteArray | None = None
        self._active_buffer: QBuffer | None = None
        self._bridge = _EdgeMediaBridge(self)

    @property
    def engine_name(self) -> str:
        """Canonical engine identifier used for history logging."""
        return "edge-tts"

    def set_voices(self, en_voice: str, fr_voice: str) -> None:
        """Update preferred Canadian English and Canadian French voice IDs."""
        self._en_voice = en_voice.strip() or "en-CA-ClaraNeural"
        self._fr_voice = fr_voice.strip() or "fr-CA-SylvieNeural"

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

        self.stop()
        with self._lock:
            self._generation += 1
            gen = self._generation
            self._speaking = True
            self._paused = False
            self._boundaries = []
            self._boundary_idx = 0
            self._base_offset = max(0, int(base_offset))

        chosen_voice = voice or (
            self._fr_voice if language.lower().startswith("fr") else self._en_voice
        )
        rate_str = rate_to_edge_str(rate)

        if self._callbacks.on_started is not None:
            self._callbacks.on_started()

        worker = threading.Thread(
            target=self._synthesize_worker,
            args=(gen, text, chosen_voice, rate_str),
            daemon=True,
        )
        worker.start()

    def pause(self) -> None:
        with self._lock:
            if not self._speaking or self._paused:
                return
            self._paused = True
        self._bridge.player.pause()

    def resume(self) -> None:
        with self._lock:
            if not self._speaking or not self._paused:
                return
            self._paused = False
        self._bridge.player.play()

    def stop(self) -> None:
        with self._lock:
            self._generation += 1
            self._speaking = False
            self._paused = False
            self._boundaries = []
            self._boundary_idx = 0
            self._base_offset = 0

        self._detach_buffer()

    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def _synthesize_worker(
        self,
        generation: int,
        text: str,
        voice: str,
        rate_str: str,
    ) -> None:
        try:
            audio_bytes, word_events = asyncio.run(
                asyncio.wait_for(
                    self._stream_edge_tts(text, voice, rate_str),
                    timeout=_SYNTHESIS_TIMEOUT_S,
                )
            )
            with self._lock:
                if generation != self._generation:
                    return

            if not audio_bytes:
                raise RuntimeError("Empty edge-tts audio stream")

            aligned = align_word_boundaries(text, word_events)
            with self._lock:
                if generation != self._generation:
                    return

            self._bridge.synthesis_ready.emit(generation, audio_bytes, aligned)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if generation != self._generation:
                    return
            self._bridge.synthesis_failed.emit(generation, str(exc) or "edge-tts failed")

    @staticmethod
    async def _stream_edge_tts(
        text: str,
        voice: str,
        rate_str: str,
    ) -> tuple[bytes, list[tuple[int, str]]]:
        communicate = edge_tts.Communicate(
            text,
            voice=voice,
            rate=rate_str,
            boundary="WordBoundary",
        )
        audio_buffer = bytearray()
        word_events: list[tuple[int, str]] = []
        async for chunk in communicate.stream():
            chunk_type = chunk.get("type")
            if chunk_type == "audio":
                data = chunk.get("data")
                if data:
                    audio_buffer.extend(data)
            elif chunk_type == "WordBoundary":
                offset_ticks = int(chunk.get("offset", 0))
                time_ms = offset_ticks // 10_000
                word_text = str(chunk.get("text", ""))
                word_events.append((time_ms, word_text))
        return bytes(audio_buffer), word_events

    def _handle_synthesis_ready(
        self,
        generation: int,
        audio_bytes: bytes,
        boundaries: object,
    ) -> None:
        with self._lock:
            if generation != self._generation or not self._speaking:
                return
            self._boundaries = list(boundaries) if isinstance(boundaries, list) else []
            self._boundary_idx = 0
            paused = self._paused

        self._detach_buffer()
        qbytes = QByteArray(audio_bytes)
        buf = QBuffer(self._bridge)
        buf.setData(qbytes)
        buf.open(QIODevice.OpenModeFlag.ReadOnly)
        self._active_bytes = qbytes
        self._active_buffer = buf

        self._bridge.player.setSourceDevice(buf, QUrl("memory://edge.mp3"))
        if not paused:
            self._bridge.player.play()

    def _handle_synthesis_failed(self, generation: int, error_msg: str) -> None:
        with self._lock:
            if generation != self._generation:
                return
            self._speaking = False
            self._paused = False
        logger.warning("EdgeTTS synthesis failed: %s", error_msg)
        if self._callbacks.on_error is not None:
            self._callbacks.on_error(error_msg)

    def _handle_position_changed(self, position_ms: int) -> None:
        to_emit: tuple[int, int] | None = None
        with self._lock:
            if not self._speaking:
                return
            base_offset = self._base_offset
            while (
                self._boundary_idx < len(self._boundaries)
                and self._boundaries[self._boundary_idx][0] <= position_ms
            ):
                _, offset, length = self._boundaries[self._boundary_idx]
                to_emit = (base_offset + offset, length)
                self._boundary_idx += 1
        if to_emit is not None and self._callbacks.on_word_boundary is not None:
            self._callbacks.on_word_boundary(to_emit[0], to_emit[1])

    def _handle_playback_finished(self) -> None:
        with self._lock:
            if not self._speaking:
                return
            self._speaking = False
            self._paused = False
            self._boundaries = []
            self._boundary_idx = 0

        self._detach_buffer()
        if self._callbacks.on_finished is not None:
            self._callbacks.on_finished()

    def _handle_player_error(self, error_string: str) -> None:
        with self._lock:
            if not self._speaking:
                return
            self._speaking = False
            self._paused = False
        self._detach_buffer()
        if self._callbacks.on_error is not None:
            self._callbacks.on_error(error_string or "Media playback error")

    def _detach_buffer(self) -> None:
        """Stop playback, detach source device, and close old QBuffer safely."""
        self._bridge.player.stop()
        self._bridge.player.setSourceDevice(None)
        old_buf = self._active_buffer
        self._active_buffer = None
        self._active_bytes = None
        if old_buf is not None:
            if old_buf.isOpen():
                old_buf.close()
            old_buf.deleteLater()
