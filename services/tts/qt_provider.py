"""Offline Windows TTS fallback powered by PySide6.QtTextToSpeech."""

from __future__ import annotations

import logging

from PySide6.QtCore import QLocale, QObject
from PySide6.QtTextToSpeech import QTextToSpeech, QVoice

from services.tts.base import TTSProvider

logger = logging.getLogger(__name__)


def select_best_qt_voice(voices: list[QVoice], target_lang: str) -> QVoice | None:
    """Select the best installed system voice matching fr-CA/fr or en-CA/en-US/en."""
    if not voices:
        return None

    want_french = target_lang.lower().startswith("fr")
    best_voice: QVoice | None = None
    best_score = -1

    for voice in voices:
        locale_name = voice.locale().name().lower().replace("_", "-")
        score = 0
        if want_french:
            if locale_name == "fr-ca":
                score = 100
            elif locale_name.startswith("fr-"):
                score = 80
            elif voice.locale().language() == QLocale.Language.French:
                score = 60
        else:
            if locale_name == "en-ca":
                score = 100
            elif locale_name == "en-us":
                score = 85
            elif locale_name.startswith("en-"):
                score = 70
            elif voice.locale().language() == QLocale.Language.English:
                score = 50
        if score > best_score:
            best_score = score
            best_voice = voice

    return best_voice if best_score > 0 else voices[0]


def _rate_to_qt(rate: float) -> float:
    """Map playback multiplier (0.85..1.75) to QtTextToSpeech rate (-1.0..1.0)."""
    return max(-1.0, min(1.0, (float(rate) - 1.0) * 0.75))


class QtOfflineTTSProvider(TTSProvider):
    """Offline TTS engine using Windows winrt (with sapi fallback) via QTextToSpeech."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__()
        engines = QTextToSpeech.availableEngines()
        if "winrt" in engines:
            self._engine = QTextToSpeech("winrt", parent)
            if not self._engine.availableVoices() and "sapi" in engines:
                sapi_engine = QTextToSpeech("sapi", parent)
                if sapi_engine.availableVoices():
                    self._engine.deleteLater()
                    self._engine = sapi_engine
        elif "sapi" in engines:
            self._engine = QTextToSpeech("sapi", parent)
        else:
            self._engine = QTextToSpeech(parent)

        self._speaking = False
        self._paused = False
        self._stop_requested = False
        self._base_offset = 0
        self._voices_by_name: dict[str, QVoice] = {}
        self._voice_cache: dict[str, QVoice | None] = {}
        self._current_voice_name: str | None = None

        self.refresh_voice_cache()
        self._engine.sayingWord.connect(self._on_saying_word)
        self._engine.stateChanged.connect(self._on_state_changed)

    @property
    def engine_name(self) -> str:
        """Canonical engine identifier used for history logging."""
        return "qt-tts"

    def refresh_voice_cache(self) -> None:
        """Cache installed system voices and pre-resolve en-CA / fr-CA handles."""
        voices = list(self._engine.availableVoices())
        self._voices_by_name = {v.name(): v for v in voices if v.name()}
        self._voice_cache = {
            "en-CA": select_best_qt_voice(voices, "en-CA"),
            "fr-CA": select_best_qt_voice(voices, "fr-CA"),
        }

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
        if not self._voices_by_name:
            self.refresh_voice_cache()
        if not self._voices_by_name:
            logger.warning("No Windows offline voice installed")
            if self._callbacks.on_error is not None:
                self._callbacks.on_error("No Windows offline voice installed")
            return

        chosen = self._voices_by_name.get(voice) if voice else None
        if chosen is None:
            cache_key = "fr-CA" if language.lower().startswith("fr") else "en-CA"
            chosen = self._voice_cache.get(cache_key)
        if chosen is not None and chosen.name() != self._current_voice_name:
            self._engine.setVoice(chosen)
            self._current_voice_name = chosen.name()

        self._engine.setRate(_rate_to_qt(rate))
        self._stop_requested = False
        self._speaking = True
        self._paused = False
        self._base_offset = max(0, int(base_offset))
        if self._callbacks.on_started is not None:
            self._callbacks.on_started()
        self._engine.say(text)

    def pause(self) -> None:
        if self._speaking and not self._paused:
            self._paused = True
            self._engine.pause()

    def resume(self) -> None:
        if self._speaking and self._paused:
            self._paused = False
            self._engine.resume()

    def stop(self) -> None:
        if self._speaking or self._engine.state() != QTextToSpeech.State.Ready:
            self._stop_requested = True
            self._speaking = False
            self._paused = False
            self._base_offset = 0
            self._engine.stop()
        else:
            self._base_offset = 0

    def is_speaking(self) -> bool:
        return self._speaking

    def is_paused(self) -> bool:
        return self._paused

    def _on_saying_word(
        self,
        _word: str,
        _utterance_id: int,
        start: int,
        length: int,
    ) -> None:
        if self._speaking and self._callbacks.on_word_boundary is not None:
            self._callbacks.on_word_boundary(self._base_offset + int(start), int(length))

    def _on_state_changed(self, state: QTextToSpeech.State) -> None:
        if state == QTextToSpeech.State.Paused:
            self._paused = True
            return
        if state in (QTextToSpeech.State.Speaking, QTextToSpeech.State.Synthesizing):
            self._paused = False
            return
        if state == QTextToSpeech.State.Ready:
            was_speaking = self._speaking
            was_stopped = self._stop_requested
            self._speaking = False
            self._paused = False
            self._stop_requested = False
            if was_speaking and not was_stopped and self._callbacks.on_finished is not None:
                self._callbacks.on_finished()
        elif state == QTextToSpeech.State.Error:
            was_speaking = self._speaking
            self._speaking = False
            self._paused = False
            self._stop_requested = False
            err = self._engine.errorString() or "Offline TTS error"
            logger.warning("QtOfflineTTSProvider error: %s", err)
            if was_speaking and self._callbacks.on_error is not None:
                self._callbacks.on_error(err)
