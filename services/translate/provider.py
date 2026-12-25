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
import requests
from requests.adapters import HTTPAdapter

from services.credentials import (
    AZURE_TRANSLATOR_KEY,
    GOOGLE_CLOUD_TRANSLATE_KEY,
    CredentialStore,
)
from services.translate.base import MockTranslatorProvider, TranslatorProvider
from services.translate.ollama_provider import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    OllamaConnectionError,
    OllamaTimeoutError,
    OllamaTranslationError,
    OllamaTranslatorProvider,
)

__all__ = [
    "AzureTranslatorProvider",
    "DeepTranslatorProvider",
    "GoogleCloudTranslatorProvider",
    "MockTranslatorProvider",
    "OllamaTranslatorProvider",
    "TranslationManager",
    "TranslatorProvider",
    "is_untranslated_echo",
]

logger = logging.getLogger(__name__)

_MAX_GOOGLE_CHUNK_CHARS = 4500
_MAX_MYMEMORY_CHUNK_CHARS = 450
_DEFAULT_GOOGLE_COOLDOWN_S = 600.0
_HTTP_TIMEOUT_S = 5.0


class _TimeoutHTTPAdapter(HTTPAdapter):
    """Requests HTTPAdapter enforcing a bounded default timeout."""

    def __init__(self, timeout_s: float = _HTTP_TIMEOUT_S, **kwargs: Any) -> None:
        self._timeout_s = timeout_s
        super().__init__(**kwargs)

    def send(self, request, *args: Any, **kwargs: Any):  # type: ignore[override]
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self._timeout_s
        return super().send(request, *args, **kwargs)


class _UntranslatedEchoError(RuntimeError):
    """Raised internally when a provider echoes the input text unchanged."""


def is_untranslated_echo(source_text: str, translated_text: str) -> bool:
    """Return True when lexical input (>3 chars) is returned unchanged ignoring case/whitespace."""
    src = source_text.strip()
    dst = translated_text.strip()
    if len(src) <= 3 or not any(ch.isalpha() for ch in src):
        return False
    return dst.casefold() == src.casefold()


def _to_google_code(lang: str) -> str:
    lowered = lang.strip().lower()
    if lowered.startswith("fr"):
        return "fr"
    if lowered.startswith("en"):
        return "en"
    return lowered or "auto"


def _to_mymemory_code(
    lang: str,
    supported: dict[str, str] | None = None,
) -> str:
    lowered = lang.strip().lower().replace("_", "-")
    want_french = lowered.startswith("fr")
    candidates = (
        ("fr-ca", "fr-fr", "fr-be", "fr-ch", "french canada", "french")
        if want_french
        else ("en-ca", "en-us", "en-gb", "english canada", "english us", "english")
    )
    if supported:
        by_lower_value = {str(v).strip().lower(): str(v).strip() for v in supported.values() if v}
        by_lower_key = {str(k).strip().lower(): str(v).strip() for k, v in supported.items() if k and v}
        for cand in candidates:
            if cand in by_lower_value:
                return by_lower_value[cand]
            if cand in by_lower_key:
                return by_lower_key[cand]
    if want_french:
        return "fr-CA"
    if lowered.startswith("en"):
        return "en-CA"
    return lang.strip() or "en-CA"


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
        timeout_s: float = _HTTP_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._google_factory = google_factory or (
            lambda src, dst: GoogleTranslator(source=src, target=dst)
        )
        self._mymemory_factory = mymemory_factory or (
            lambda src, dst: MyMemoryTranslator(source=src, target=dst)
        )
        self._google_cooldown_s = google_cooldown_s
        self._timeout_s = timeout_s
        self._clock = clock
        self._lock = threading.Lock()
        self._google_cache: dict[tuple[str, str], Any] = {}
        self._mymemory_cache: dict[tuple[str, str], Any] = {}
        self._mymemory_supported: dict[str, str] | None = None
        self._mymemory_supported_checked = False
        self._google_blocked_until: float = float("-inf")
        self._last_provider_name: str = "google_free"

        self._session = requests.Session()
        adapter = _TimeoutHTTPAdapter(
            timeout_s=timeout_s,
            pool_connections=4,
            pool_maxsize=8,
        )
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    @property
    def http_session(self) -> requests.Session:
        """Persistent HTTP keep-alive session configured with short timeouts."""
        return self._session

    @property
    def last_provider_name(self) -> str:
        """Return actual provider used on the most recent translation ('google_free' or 'mymemory')."""
        with self._lock:
            return self._last_provider_name

    def close(self) -> None:
        """Close the persistent keep-alive HTTP session."""
        self._session.close()

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return ""

        last_exc: Exception | None = None
        saw_echo = False
        with self._lock:
            can_try_google = self._clock() >= self._google_blocked_until

        if can_try_google:
            try:
                google_result = self._translate_via_google(text, source_lang, target_lang)
                if google_result:
                    with self._lock:
                        self._last_provider_name = "google_free"
                    return google_result
            except _UntranslatedEchoError as exc:
                saw_echo = True
                last_exc = exc
                logger.warning(
                    "GoogleTranslator returned untranslated echo; falling back to MyMemory"
                )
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
            with self._lock:
                self._last_provider_name = "mymemory"
            return mymemory_result
        except _UntranslatedEchoError as exc:
            logger.warning("MyMemoryTranslator returned untranslated echo")
            raise RuntimeError("Translation failed (unchanged)") from exc
        except Exception as exc:  # noqa: BLE001
            logger.warning("MyMemoryTranslator failed: %s", exc)
            if saw_echo:
                raise RuntimeError("Translation failed (unchanged)") from exc
            raise RuntimeError("Translation offline") from (
                exc if last_exc is None else last_exc
            )

    def _get_google_translator(self, src: str, dst: str) -> Any:
        key = (src, dst)
        with self._lock:
            cached = self._google_cache.get(key)
            if cached is None:
                cached = self._google_factory(src, dst)
                self._google_cache[key] = cached
            return cached

    def _get_mymemory_supported(self) -> dict[str, str] | None:
        with self._lock:
            if self._mymemory_supported_checked:
                return self._mymemory_supported
            self._mymemory_supported_checked = True
            existing = next(iter(self._mymemory_cache.values()), None)

        supported: dict[str, str] | None = None
        try:
            probe = existing or self._mymemory_factory("en-CA", "fr-CA")
            if existing is None:
                with self._lock:
                    self._mymemory_cache.setdefault(("en-CA", "fr-CA"), probe)
            getter = getattr(probe, "get_supported_languages", None)
            if callable(getter):
                raw = getter(as_dict=True)
                if isinstance(raw, dict):
                    supported = {str(k): str(v) for k, v in raw.items()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not query MyMemory supported locales: %s", exc)
            supported = None

        with self._lock:
            self._mymemory_supported = supported
        return supported

    def _get_mymemory_translator(self, src: str, dst: str) -> Any:
        key = (src, dst)
        with self._lock:
            cached = self._mymemory_cache.get(key)
            if cached is None:
                cached = self._mymemory_factory(src, dst)
                self._mymemory_cache[key] = cached
            return cached

    def _translate_via_google(self, text: str, source_lang: str, target_lang: str) -> str:
        src_code = _to_google_code(source_lang)
        dst_code = _to_google_code(target_lang)
        translator = self._get_google_translator(src_code, dst_code)
        pieces = [
            html.unescape(str(translator.translate(chunk) or "")).strip()
            for chunk in _split_chunks(text, _MAX_GOOGLE_CHUNK_CHARS)
        ]
        result = "\n".join(p for p in pieces if p).strip()
        if not result:
            raise RuntimeError("Empty Google translation")
        if is_untranslated_echo(text, result):
            raise _UntranslatedEchoError("Google returned untranslated echo")
        return result

    def _translate_via_mymemory(self, text: str, source_lang: str, target_lang: str) -> str:
        supported = self._get_mymemory_supported()
        src_code = _to_mymemory_code(source_lang, supported)
        dst_code = _to_mymemory_code(target_lang, supported)
        translator = self._get_mymemory_translator(src_code, dst_code)
        pieces = [
            html.unescape(str(translator.translate(chunk) or "")).strip()
            for chunk in _split_chunks(text, _MAX_MYMEMORY_CHUNK_CHARS)
        ]
        result = "\n".join(p for p in pieces if p).strip()
        if not result:
            raise RuntimeError("Empty MyMemory translation")
        if is_untranslated_echo(text, result):
            raise _UntranslatedEchoError("MyMemory returned untranslated echo")
        return result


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
            logger.warning("Azure translation HTTP error: %s", exc.code)
            raise RuntimeError(f"Azure translation error ({exc.code})") from exc
        except Exception as exc:  # noqa: BLE001
            logger.warning("Azure translation request failed: %s", exc)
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
        if is_untranslated_echo(text, result):
            logger.warning("Azure Translator returned untranslated echo")
            raise RuntimeError("Translation failed (unchanged)")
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
            logger.warning("Google Cloud translation HTTP error: %s", exc.code)
            raise RuntimeError(f"Google Cloud error ({exc.code})") from exc
        except Exception as exc:  # noqa: BLE001
            logger.warning("Google Cloud translation request failed: %s", exc)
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
        if is_untranslated_echo(text, result):
            logger.warning("Google Cloud Translator returned untranslated echo")
            raise RuntimeError("Translation failed (unchanged)")
        return result


class TranslationManager(TranslatorProvider):
    """Routes translation requests across google_free, ollama, azure, google_cloud, or disabled."""

    def __init__(
        self,
        credential_store: CredentialStore,
        *,
        provider_id: str = "google_free",
        azure_region: str = "canadacentral",
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_allow_cloud_fallback: bool = False,
        google_free_provider: TranslatorProvider | None = None,
        ollama_provider: TranslatorProvider | None = None,
        azure_urlopen: Callable[..., Any] | None = None,
        google_cloud_urlopen: Callable[..., Any] | None = None,
        history_store: Any | None = None,
    ) -> None:
        self._credential_store = credential_store
        self._lock = threading.Lock()
        self._provider_id = provider_id
        self._azure_region = azure_region.strip() or "canadacentral"
        self._ollama_base_url = (
            ollama_base_url.strip().rstrip("/") or DEFAULT_OLLAMA_BASE_URL
        )
        self._ollama_model = ollama_model.strip() or DEFAULT_OLLAMA_MODEL
        self._ollama_allow_cloud_fallback = bool(ollama_allow_cloud_fallback)
        self._google_free = google_free_provider or DeepTranslatorProvider()
        self._injected_ollama_provider = ollama_provider
        self._ollama_instance: OllamaTranslatorProvider | None = None
        self._azure_urlopen = azure_urlopen
        self._google_cloud_urlopen = google_cloud_urlopen
        self._history_store = history_store
        self._last_provider_name: str = provider_id
        self._last_status_notice: str = ""

    @property
    def provider_id(self) -> str:
        with self._lock:
            return self._provider_id

    @property
    def last_provider_name(self) -> str:
        """Return the concrete provider used on the most recent translation."""
        with self._lock:
            return self._last_provider_name

    @property
    def last_status_notice(self) -> str:
        """Return an optional status notice from the most recent translation (e.g. fallback)."""
        with self._lock:
            return self._last_status_notice

    @property
    def azure_region(self) -> str:
        with self._lock:
            return self._azure_region

    @property
    def ollama_base_url(self) -> str:
        with self._lock:
            return self._ollama_base_url

    @property
    def ollama_model(self) -> str:
        with self._lock:
            return self._ollama_model

    @property
    def ollama_allow_cloud_fallback(self) -> bool:
        with self._lock:
            return self._ollama_allow_cloud_fallback

    def configure(
        self,
        provider_id: str,
        azure_region: str = "canadacentral",
        *,
        ollama_base_url: str | None = None,
        ollama_model: str | None = None,
        ollama_allow_cloud_fallback: bool | None = None,
    ) -> None:
        """Update active provider ID, Azure region, and Ollama options live."""
        stale_ollama: OllamaTranslatorProvider | None = None
        with self._lock:
            self._provider_id = provider_id
            self._azure_region = azure_region.strip() or "canadacentral"
            new_url = (
                ollama_base_url.strip().rstrip("/") or DEFAULT_OLLAMA_BASE_URL
                if ollama_base_url is not None
                else self._ollama_base_url
            )
            new_model = (
                ollama_model.strip() or DEFAULT_OLLAMA_MODEL
                if ollama_model is not None
                else self._ollama_model
            )
            if new_url != self._ollama_base_url or new_model != self._ollama_model:
                stale_ollama = self._ollama_instance
                self._ollama_instance = None
            self._ollama_base_url = new_url
            self._ollama_model = new_model
            if ollama_allow_cloud_fallback is not None:
                self._ollama_allow_cloud_fallback = bool(ollama_allow_cloud_fallback)
        if stale_ollama is not None:
            stale_ollama.close()

    def _get_ollama_provider(self, base_url: str, model: str) -> TranslatorProvider:
        with self._lock:
            if self._injected_ollama_provider is not None:
                return self._injected_ollama_provider
            if (
                self._ollama_instance is None
                or self._ollama_instance.base_url != base_url
                or self._ollama_instance.model != model
            ):
                self._ollama_instance = OllamaTranslatorProvider(
                    base_url=base_url,
                    model=model,
                )
            return self._ollama_instance

    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        *,
        force_refresh: bool = False,
    ) -> str:
        if not text or not text.strip():
            return ""

        with self._lock:
            provider_id = self._provider_id
            azure_region = self._azure_region
            ollama_base_url = self._ollama_base_url
            ollama_model = self._ollama_model
            ollama_allow_cloud_fallback = self._ollama_allow_cloud_fallback
            self._last_status_notice = ""

        if provider_id == "disabled":
            raise RuntimeError("Translation disabled")

        if not force_refresh and self._history_store is not None:
            cached = self._history_store.lookup_cached_translation(
                text,
                source_lang,
                target_lang,
            )
            if cached is not None:
                cached_text, cached_provider = cached
                with self._lock:
                    self._last_provider_name = cached_provider
                    self._last_status_notice = ""
                return cached_text

        if provider_id == "ollama":
            ollama_provider = self._get_ollama_provider(ollama_base_url, ollama_model)
            try:
                result = ollama_provider.translate(text, source_lang, target_lang)
            except Exception as exc:  # noqa: BLE001
                if not ollama_allow_cloud_fallback:
                    if isinstance(exc, OllamaTranslationError):
                        raise
                    if isinstance(
                        exc, (ConnectionError, requests.exceptions.ConnectionError)
                    ):
                        raise OllamaConnectionError(
                            "Ollama offline — local translation skipped"
                        ) from exc
                    if isinstance(exc, (TimeoutError, requests.exceptions.Timeout)):
                        raise OllamaTimeoutError(
                            "Ollama timeout — local translation skipped"
                        ) from exc
                    raise OllamaTranslationError(
                        "Ollama offline — local translation skipped"
                    ) from exc

                logger.warning(
                    "Ollama translation failed (%s); falling back to cloud/free provider",
                    exc,
                )
                result = self._google_free.translate(text, source_lang, target_lang)
                actual = (
                    getattr(self._google_free, "last_provider_name", None)
                    or getattr(self._google_free, "provider_name", "google_free")
                )
                if actual == "google_free":
                    notice = "Fallback: Google Free"
                elif actual == "mymemory":
                    notice = "Fallback: MyMemory"
                else:
                    notice = f"Fallback: {actual}"
                with self._lock:
                    self._last_provider_name = str(actual)
                    self._last_status_notice = notice
                return result

            provider_label = str(
                getattr(ollama_provider, "provider_name", "") or ""
            ).strip()
            if not provider_label or provider_label == "unknown":
                provider_label = f"ollama:{ollama_model}"
            with self._lock:
                self._last_provider_name = provider_label
                self._last_status_notice = ""
            return result

        if provider_id == "azure":
            api_key = self._credential_store.get_key(AZURE_TRANSLATOR_KEY)
            if not api_key:
                raise RuntimeError("Missing Azure API key")
            azure = AzureTranslatorProvider(
                api_key,
                azure_region,
                urlopen=self._azure_urlopen,
            )
            result = azure.translate(text, source_lang, target_lang)
            with self._lock:
                self._last_provider_name = "azure"
            return result

        if provider_id == "google_cloud":
            api_key = self._credential_store.get_key(GOOGLE_CLOUD_TRANSLATE_KEY)
            if not api_key:
                raise RuntimeError("Missing Google Cloud API key")
            gcloud = GoogleCloudTranslatorProvider(
                api_key,
                urlopen=self._google_cloud_urlopen,
            )
            result = gcloud.translate(text, source_lang, target_lang)
            with self._lock:
                self._last_provider_name = "google_cloud"
            return result

        result = self._google_free.translate(text, source_lang, target_lang)
        actual = getattr(self._google_free, "last_provider_name", "google_free")
        with self._lock:
            self._last_provider_name = actual
        return result
