"""Live zero-API-key EN <-> FR translation via Google Translate with MyMemory fallback."""

from __future__ import annotations

from collections.abc import Callable
import html
import logging
import time
from typing import Any

from deep_translator import GoogleTranslator, MyMemoryTranslator
from deep_translator.exceptions import RequestError, TooManyRequests

from services.translate.base import TranslatorProvider

logger = logging.getLogger(__name__)

_MAX_GOOGLE_CHUNK_CHARS = 4500
_MAX_MYMEMORY_CHUNK_CHARS = 450
_DEFAULT_GOOGLE_COOLDOWN_S = 600.0


def _to_google_code(lang: str) -> str:
    lowered = lang.strip().lower()
    if lowered.startswith("fr"):
        return "fr"
    if lowered.startswith("en"):
        return "en"
    return lowered or "auto"


def _to_mymemory_code(lang: str) -> str:
    lowered = lang.strip().lower()
    if lowered.startswith("fr"):
        return "fr-CA"
    if lowered.startswith("en"):
        return "en-CA"
    return lowered or "en-CA"


def _split_chunks(text: str, max_chars: int = _MAX_GOOGLE_CHUNK_CHARS) -> list[str]:
    """Split text along paragraph/sentence/word boundaries so chunks stay <= max_chars."""
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_chars:
        split_at = remaining.rfind("\n", 0, max_chars)
        if split_at <= 0:
            split_at = remaining.rfind(". ", 0, max_chars)
            if split_at > 0:
                split_at += 1
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_chars)
        if split_at <= 0:
            split_at = max_chars
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return [c for c in chunks if c]


class DeepTranslatorProvider(TranslatorProvider):
    """Free zero-API-key EN <-> FR translator (Google Translate -> MyMemory fallback)."""

    def __init__(
        self,
        *,
        google_factory: Callable[[str, str], Any] | None = None,
        mymemory_factory: Callable[[str, str], Any] | None = None,
        google_cooldown_s: float = _DEFAULT_GOOGLE_COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._google_factory = google_factory or (
            lambda src, dst: GoogleTranslator(source=src, target=dst)
        )
        self._mymemory_factory = mymemory_factory or (
            lambda src, dst: MyMemoryTranslator(source=src, target=dst)
        )
        self._google_cooldown_s = google_cooldown_s
        self._clock = clock
        self._google_blocked_until: float = float("-inf")

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return ""

        last_exc: Exception | None = None

        if self._clock() >= self._google_blocked_until:
            try:
                google_result = self._translate_via_google(text, source_lang, target_lang)
                if google_result:
                    return google_result
            except (TooManyRequests, RequestError) as exc:
                self._google_blocked_until = self._clock() + self._google_cooldown_s
                last_exc = exc
                logger.warning(
                    "GoogleTranslator rate-limited/unavailable (%s); falling back to MyMemory",
                    exc,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                logger.warning("GoogleTranslator failed (%s); falling back to MyMemory", exc)

        try:
            mymemory_result = self._translate_via_mymemory(text, source_lang, target_lang)
            if not mymemory_result:
                raise RuntimeError("Translation offline")
            return mymemory_result
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("Translation offline") from (exc if last_exc is None else exc)

    def _translate_via_google(self, text: str, source_lang: str, target_lang: str) -> str:
        translator = self._google_factory(
            _to_google_code(source_lang),
            _to_google_code(target_lang),
        )
        pieces = [
            html.unescape(str(translator.translate(chunk) or "")).strip()
            for chunk in _split_chunks(text, _MAX_GOOGLE_CHUNK_CHARS)
        ]
        result = "\n".join(p for p in pieces if p).strip()
        if not result:
            raise RuntimeError("Empty Google translation")
        if len(text.split()) >= 2 and result.lower() == text.strip().lower():
            raise RuntimeError("Google returned untranslated echo")
        return result

    def _translate_via_mymemory(self, text: str, source_lang: str, target_lang: str) -> str:
        translator = self._mymemory_factory(
            _to_mymemory_code(source_lang),
            _to_mymemory_code(target_lang),
        )
        pieces = [
            html.unescape(str(translator.translate(chunk) or "")).strip()
            for chunk in _split_chunks(text, _MAX_MYMEMORY_CHUNK_CHARS)
        ]
        return "\n".join(p for p in pieces if p).strip()
