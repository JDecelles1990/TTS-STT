"""Multi-provider EN <-> FR translation router (Google Free/MyMemory, Azure, Google Cloud)."""

from __future__ import annotations

from collections.abc import Callable
import html
import json
import logging
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from deep_translator import GoogleTranslator, MyMemoryTranslator
from deep_translator.exceptions import RequestError, TooManyRequests

from services.credentials import (
    AZURE_TRANSLATOR_KEY,
    GOOGLE_CLOUD_TRANSLATE_KEY,
    CredentialStore,
)
from services.translate.base import MockTranslatorProvider, TranslatorProvider

__all__ = [
    "AzureTranslatorProvider",
    "DeepTranslatorProvider",
    "GoogleCloudTranslatorProvider",
    "MockTranslatorProvider",
    "TranslationManager",
    "TranslatorProvider",
]

logger = logging.getLogger(__name__)

_MAX_GOOGLE_CHUNK_CHARS = 4500
_MAX_MYMEMORY_CHUNK_CHARS = 450
_DEFAULT_GOOGLE_COOLDOWN_S = 600.0
_HTTP_TIMEOUT_S = 10.0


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


def _to_azure_target_code(lang: str) -> str:
    lowered = lang.strip().lower()
    if lowered.startswith("fr"):
        return "fr-ca"
    if lowered.startswith("en"):
        return "en"
    return lowered or "en"


def _split_chunks(text: str, max_chars: int = _MAX_GOOGLE_CHUNK_CHARS) -> list[str]:
    """Split text along paragraph, sentence, or space boundaries, with hard split fallback."""
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_chars:
        split_at = remaining.rfind("\n", 0, max_chars)
        if split_at <= 0:
            best_sentence = -1
            for punct in (". ", "! ", "? "):
                pos = remaining.rfind(punct, 0, max_chars)
                if pos > best_sentence:
                    best_sentence = pos + 1
            split_at = best_sentence
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_chars)
        if split_at <= 0:
            split_at = max_chars

        piece = remaining[:split_at].strip()
        if piece:
            chunks.append(piece)
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)
    return chunks


class DeepTranslatorProvider(TranslatorProvider):
    """Free zero-API-key EN <-> FR translator (cached Google Translate -> MyMemory fallback)."""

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
        self._lock = threading.Lock()
        self._google_cache: dict[tuple[str, str], Any] = {}
        self._google_blocked_until: float = float("-inf")

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return ""

        last_exc: Exception | None = None
        with self._lock:
            can_try_google = self._clock() >= self._google_blocked_until

        if can_try_google:
            try:
                google_result = self._translate_via_google(text, source_lang, target_lang)
                if google_result:
                    return google_result
            except (TooManyRequests, RequestError) as exc:
                with self._lock:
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
            raise RuntimeError("Translation offline") from (exc if last_exc is None else last_exc)

    def _get_google_translator(self, src: str, dst: str) -> Any:
        key = (src, dst)
        with self._lock:
            cached = self._google_cache.get(key)
            if cached is None:
                cached = self._google_factory(src, dst)
                self._google_cache[key] = cached
            return cached

    def _translate_via_google(self, text: str, source_lang: str, target_lang: str) -> str:
        translator = self._get_google_translator(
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


class AzureTranslatorProvider(TranslatorProvider):
    """Official Azure AI Translator v3.0 client using native to=fr-ca / to=en."""

    _ENDPOINT = "https://api.cognitive.microsofttranslator.com/translate"

    def __init__(
        self,
        api_key: str,
        region: str = "canadacentral",
        *,
        urlopen: Callable[..., Any] | None = None,
        timeout_s: float = _HTTP_TIMEOUT_S,
    ) -> None:
        self._api_key = api_key.strip()
        self._region = region.strip() or "canadacentral"
        self._urlopen = urlopen or urllib.request.urlopen
        self._timeout_s = timeout_s

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return ""
        if not self._api_key:
            raise RuntimeError("Missing Azure API key")

        params = urllib.parse.urlencode(
            {
                "api-version": "3.0",
                "from": _to_google_code(source_lang),
                "to": _to_azure_target_code(target_lang),
            }
        )
        url = f"{self._ENDPOINT}?{params}"
        chunks = _split_chunks(text, _MAX_GOOGLE_CHUNK_CHARS)
        body = json.dumps([{"Text": chunk} for chunk in chunks]).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Ocp-Apim-Subscription-Key": self._api_key,
                "Ocp-Apim-Subscription-Region": self._region,
                "Content-Type": "application/json; charset=utf-8",
            },
        )
        try:
            with self._urlopen(request, timeout=self._timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Azure translation error ({exc.code})") from exc
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("Azure translation offline") from exc

        if not isinstance(data, list) or not data:
            raise RuntimeError("Azure translation invalid response")

        translated_parts: list[str] = []
        for item in data:
            translations = item.get("translations") if isinstance(item, dict) else None
            if translations and isinstance(translations, list):
                txt = str(translations[0].get("text", "")).strip()
                if txt:
                    translated_parts.append(txt)
        result = "\n".join(translated_parts).strip()
        if not result:
            raise RuntimeError("Azure translation empty")
        return result


class GoogleCloudTranslatorProvider(TranslatorProvider):
    """Official Google Cloud Translation API v2 client using X-goog-api-key header."""

    _ENDPOINT = "https://translation.googleapis.com/language/translate/v2"

    def __init__(
        self,
        api_key: str,
        *,
        urlopen: Callable[..., Any] | None = None,
        timeout_s: float = _HTTP_TIMEOUT_S,
    ) -> None:
        self._api_key = api_key.strip()
        self._urlopen = urlopen or urllib.request.urlopen
        self._timeout_s = timeout_s

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return ""
        if not self._api_key:
            raise RuntimeError("Missing Google Cloud API key")

        chunks = _split_chunks(text, _MAX_GOOGLE_CHUNK_CHARS)
        payload = {
            "q": chunks,
            "source": _to_google_code(source_lang),
            "target": _to_google_code(target_lang),
            "format": "text",
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self._ENDPOINT,
            data=body,
            method="POST",
            headers={
                "X-goog-api-key": self._api_key,
                "Content-Type": "application/json; charset=utf-8",
            },
        )
        try:
            with self._urlopen(request, timeout=self._timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Google Cloud error ({exc.code})") from exc
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("Google Cloud translation offline") from exc

        translations = (
            data.get("data", {}).get("translations")
            if isinstance(data, dict)
            else None
        )
        if not isinstance(translations, list) or not translations:
            raise RuntimeError("Google Cloud invalid response")

        pieces = [
            html.unescape(str(item.get("translatedText", ""))).strip()
            for item in translations
            if isinstance(item, dict)
        ]
        result = "\n".join(p for p in pieces if p).strip()
        if not result:
            raise RuntimeError("Google Cloud translation empty")
        return result


class TranslationManager(TranslatorProvider):
    """Routes translation requests across google_free, azure, google_cloud, or disabled."""

    def __init__(
        self,
        credential_store: CredentialStore,
        *,
        provider_id: str = "google_free",
        azure_region: str = "canadacentral",
        google_free_provider: TranslatorProvider | None = None,
        azure_urlopen: Callable[..., Any] | None = None,
        google_cloud_urlopen: Callable[..., Any] | None = None,
    ) -> None:
        self._credential_store = credential_store
        self._lock = threading.Lock()
        self._provider_id = provider_id
        self._azure_region = azure_region.strip() or "canadacentral"
        self._google_free = google_free_provider or DeepTranslatorProvider()
        self._azure_urlopen = azure_urlopen
        self._google_cloud_urlopen = google_cloud_urlopen

    @property
    def provider_id(self) -> str:
        with self._lock:
            return self._provider_id

    @property
    def azure_region(self) -> str:
        with self._lock:
            return self._azure_region

    def configure(self, provider_id: str, azure_region: str = "canadacentral") -> None:
        """Update active provider ID and Azure region live."""
        with self._lock:
            self._provider_id = provider_id
            self._azure_region = azure_region.strip() or "canadacentral"

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return ""

        with self._lock:
            provider_id = self._provider_id
            azure_region = self._azure_region

        if provider_id == "disabled":
            raise RuntimeError("Translation disabled")

        if provider_id == "azure":
            api_key = self._credential_store.get_key(AZURE_TRANSLATOR_KEY)
            if not api_key:
                raise RuntimeError("Missing Azure API key")
            azure = AzureTranslatorProvider(
                api_key,
                azure_region,
                urlopen=self._azure_urlopen,
            )
            return azure.translate(text, source_lang, target_lang)

        if provider_id == "google_cloud":
            api_key = self._credential_store.get_key(GOOGLE_CLOUD_TRANSLATE_KEY)
            if not api_key:
                raise RuntimeError("Missing Google Cloud API key")
            gcloud = GoogleCloudTranslatorProvider(
                api_key,
                urlopen=self._google_cloud_urlopen,
            )
            return gcloud.translate(text, source_lang, target_lang)

        return self._google_free.translate(text, source_lang, target_lang)
