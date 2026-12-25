"""Local privacy-first Ollama EN <-> FR-CA translation provider."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from typing import Any

import requests

from core.lang_detect import detect_language
from services.translate.base import TranslatorProvider

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_OLLAMA_CONNECT_TIMEOUT_S = 2.0
DEFAULT_OLLAMA_READ_TIMEOUT_S = 20.0
DEFAULT_OLLAMA_HEALTH_TIMEOUT_S = 1.5
OLLAMA_TRANSLATE_NUM_CTX = 4096

_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:'[A-Za-zÀ-ÖØ-öø-ÿ]+)*")
_NO_THINK_TRAILING_RE = re.compile(r"(?:\s*/no_think\s*)+$", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```$", re.DOTALL)
_WRAP_TAG_RE = re.compile(
    r"^\s*<(text|source|translation)>\s*(.*?)\s*</\1>\s*$",
    re.DOTALL | re.IGNORECASE,
)
_STRAY_LEADING_TAG_RE = re.compile(r"^\s*</?(?:text|source|translation)>\s*", re.IGNORECASE)
_STRAY_TRAILING_TAG_RE = re.compile(r"\s*</?(?:text|source|translation)>\s*$", re.IGNORECASE)
_PREAMBLE_RE = re.compile(
    r"^(?:"
    r"here\s+is\s+the\s+translation\s*:|"
    r"here's\s+the\s+translation\s*:|"
    r"translation\s*:|"
    r"voici\s+la\s+traduction\s*:|"
    r"traduction\s*:"
    r")\s*",
    re.IGNORECASE,
)
_DRIFT_OPENERS: tuple[str, ...] = (
    "sure,",
    "sure!",
    "of course,",
    "of course!",
    "certainly,",
    "certainly!",
    "bien sur,",
    "bien sûr,",
    "bien sur!",
    "bien sûr!",
    "i'm sorry,",
    "i cannot ",
    "i can't ",
    "as an ai",
)

_SYSTEM_PROMPT_FR_CA = (
    "Translate only the text inside <text>...</text> into natural Canadian French "
    "(Quebec IT terminology: courriel, poste de travail, jeton, authentification multifacteur). "
    "Keep PowerShell cmdlets, CLI flags, file paths, registry keys, URLs, error codes, "
    "and Microsoft product names (Entra ID, Intune, Exchange Online, HaloPSA, NinjaRMM) "
    "verbatim. Output ONLY the translated text with no preamble, quotes, XML tags, "
    "or explanation."
)

_SYSTEM_PROMPT_EN_CA = (
    "Translate only the text inside <text>...</text> into clear Canadian English. "
    "Keep code, commands, PowerShell cmdlets, CLI flags, file paths, registry keys, "
    "URLs, error codes, and product names (Entra ID, Intune, Exchange Online, HaloPSA, "
    "NinjaRMM) verbatim. Output ONLY the translated text with no preamble, quotes, "
    "XML tags, or explanation."
)


class OllamaTranslationError(RuntimeError):
    """Base error for local Ollama translation failures."""


class OllamaConnectionError(OllamaTranslationError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaTranslationError):
    """Raised when a local Ollama translation request times out."""


class OllamaModelNotFoundError(OllamaTranslationError):
    """Raised when the configured Ollama model is not installed."""


class OllamaDriftError(OllamaTranslationError):
    """Raised when Ollama returns empty, echoed, conversational, or drifting output."""


@dataclass(frozen=True, slots=True)
class OllamaHealthStatus:
    """Result of a lightweight local Ollama reachability and model check."""

    reachable: bool
    model_installed: bool
    installed_models: tuple[str, ...] = ()
    message: str = ""


def build_system_prompt(target_lang: str) -> str:
    """Return the strict bilingual IT translation system prompt for target_lang."""
    if target_lang.strip().lower().startswith("fr"):
        return _SYSTEM_PROMPT_FR_CA
    return _SYSTEM_PROMPT_EN_CA


def _normalize_locale(lang: str) -> str:
    return "fr-CA" if lang.strip().lower().startswith("fr") else "en-CA"


def _model_matches(target_model: str, installed_models: tuple[str, ...]) -> bool:
    target = target_model.strip().lower()
    if not target:
        return False
    candidates = {target}
    if ":" not in target:
        candidates.add(f"{target}:latest")
    for name in installed_models:
        if name.strip().lower() in candidates:
            return True
    return False


def clean_and_validate_translation(
    source_text: str,
    raw_output: Any,
    source_lang: str,
    target_lang: str,
) -> str:
    """Clean minor formatting artifacts and reject empty, drifted, or echoed output."""
    if not isinstance(raw_output, str):
        raise OllamaDriftError("Ollama output empty — skipped")

    src_stripped = source_text.strip()
    source_has_fences = "```" in source_text
    cleaned = raw_output

    for _ in range(3):
        previous = cleaned
        cleaned = cleaned.strip()
        cleaned = _NO_THINK_TRAILING_RE.sub("", cleaned).strip()
        cleaned = _PREAMBLE_RE.sub("", cleaned).strip()

        if not source_has_fences:
            fence_match = _CODE_FENCE_RE.match(cleaned)
            if fence_match is not None:
                cleaned = fence_match.group(1).strip()

        tag_match = _WRAP_TAG_RE.match(cleaned)
        if tag_match is not None:
            cleaned = tag_match.group(2).strip()
        else:
            cleaned = _STRAY_LEADING_TAG_RE.sub("", cleaned)
            cleaned = _STRAY_TRAILING_TAG_RE.sub("", cleaned).strip()

        if cleaned == previous:
            break

    cleaned = cleaned.strip()
    if not cleaned:
        raise OllamaDriftError("Ollama output empty — skipped")

    lowered = cleaned.casefold()
    if any(lowered.startswith(opener) for opener in _DRIFT_OPENERS):
        raise OllamaDriftError("Ollama output drift — skipped")

    max_allowed = max(len(src_stripped) * 3, len(src_stripped) + 200)
    if len(cleaned) > max_allowed:
        raise OllamaDriftError("Ollama output too long — skipped")

    src_words = _WORD_RE.findall(src_stripped)
    if len(src_words) >= 4:
        norm_src = " ".join(src_stripped.split()).casefold()
        norm_dst = " ".join(cleaned.split()).casefold()
        if norm_src == norm_dst:
            raise OllamaDriftError("Ollama untranslated echo — skipped")

        src_locale = _normalize_locale(source_lang)
        dst_locale = _normalize_locale(target_lang)
        if src_locale != dst_locale:
            detected_dst = detect_language(
                cleaned,
                default="fr-CA" if dst_locale == "fr-CA" else "en-CA",
            )
            if detected_dst != dst_locale:
                raise OllamaDriftError("Ollama untranslated echo — skipped")

    return cleaned


def check_ollama_health(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    *,
    timeout_s: float = DEFAULT_OLLAMA_HEALTH_TIMEOUT_S,
    session: requests.Session | None = None,
) -> OllamaHealthStatus:
    """Ping GET {base_url}/api/tags and verify whether model is installed."""
    clean_url = (base_url or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    clean_model = (model or DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
    url = f"{clean_url}/api/tags"
    timeout = (min(float(timeout_s), DEFAULT_OLLAMA_HEALTH_TIMEOUT_S), float(timeout_s))
    owns_session = session is None
    http = session or requests.Session()
    try:
        resp = http.get(url, timeout=timeout)
        if resp.status_code >= 400:
            return OllamaHealthStatus(
                reachable=False,
                model_installed=False,
                message=f"Offline — HTTP {resp.status_code}",
            )
        data = resp.json()
        raw_models = data.get("models") if isinstance(data, dict) else None
        names: list[str] = []
        if isinstance(raw_models, list):
            for entry in raw_models:
                if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                    name = entry["name"].strip()
                    if name:
                        names.append(name)
        installed = tuple(names)
        if _model_matches(clean_model, installed):
            return OllamaHealthStatus(
                reachable=True,
                model_installed=True,
                installed_models=installed,
                message=f"Connected — {clean_model} ready",
            )
        return OllamaHealthStatus(
            reachable=True,
            model_installed=False,
            installed_models=installed,
            message=f"Reachable — {clean_model} not installed",
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Ollama health check failed for %s: %s", url, exc)
        return OllamaHealthStatus(
            reachable=False,
            model_installed=False,
            message="Offline — Ollama unreachable",
        )
    finally:
        if owns_session:
            http.close()


class OllamaTranslatorProvider(TranslatorProvider):
    """Privacy-first local Ollama /api/chat EN <-> FR-CA translator."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        connect_timeout_s: float = DEFAULT_OLLAMA_CONNECT_TIMEOUT_S,
        read_timeout_s: float = DEFAULT_OLLAMA_READ_TIMEOUT_S,
        num_ctx: int = OLLAMA_TRANSLATE_NUM_CTX,
        session: requests.Session | None = None,
        demo_mode: bool = False,
    ) -> None:
        self._base_url = (base_url or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
        self._model = (model or DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
        self._connect_timeout_s = float(connect_timeout_s)
        self._read_timeout_s = float(read_timeout_s)
        self._num_ctx = int(num_ctx)
        self._owns_session = session is None
        self._session = session or requests.Session()
        self._demo_mode = bool(demo_mode)

    @property
    def provider_name(self) -> str:
        return f"ollama:{self._model}"

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def model(self) -> str:
        return self._model

    def close(self) -> None:
        """Close the internally owned HTTP session if present."""
        if self._owns_session:
            self._session.close()

    def build_chat_payload(self, source_text: str, target_lang: str) -> dict[str, Any]:
        """Build native /api/chat JSON payload with top-level stream=False and think=False."""
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": build_system_prompt(target_lang)},
                {"role": "user", "content": f"<text>\n{source_text}\n</text>"},
            ],
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "num_ctx": self._num_ctx,
            },
        }

    def check_health(
        self,
        *,
        timeout_s: float = DEFAULT_OLLAMA_HEALTH_TIMEOUT_S,
    ) -> OllamaHealthStatus:
        """Check whether local Ollama is reachable and the configured model is installed."""
        if self._demo_mode:
            return OllamaHealthStatus(
                reachable=True,
                model_installed=True,
                installed_models=(self._model,),
                message="Demo mode — live check skipped",
            )
        return check_ollama_health(
            self._base_url,
            self._model,
            timeout_s=timeout_s,
            session=self._session,
        )

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return ""

        if self._demo_mode:
            short = "FR" if target_lang.strip().lower().startswith("fr") else "EN"
            return f"[{short}] {text.strip()}"

        url = f"{self._base_url}/api/chat"
        payload = self.build_chat_payload(text, target_lang)
        timeout = (self._connect_timeout_s, self._read_timeout_s)

        try:
            resp = self._session.post(url, json=payload, timeout=timeout)
        except (requests.exceptions.Timeout, TimeoutError) as exc:
            logger.warning("Ollama translation timed out on %s: %s", url, exc)
            raise OllamaTimeoutError("Ollama timeout — local translation skipped") from exc
        except (requests.exceptions.ConnectionError, ConnectionError, OSError) as exc:
            logger.warning("Ollama translation connection failed on %s: %s", url, exc)
            raise OllamaConnectionError("Ollama offline — local translation skipped") from exc
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ollama translation request failed on %s: %s", url, exc)
            raise OllamaConnectionError("Ollama offline — local translation skipped") from exc

        if resp.status_code >= 400:
            err_detail = ""
            try:
                err_json = resp.json()
                if isinstance(err_json, dict) and err_json.get("error"):
                    err_detail = str(err_json["error"])
            except Exception:  # noqa: BLE001
                err_detail = ""
            if resp.status_code == 404 or "not found" in err_detail.lower():
                logger.warning("Ollama model not found: %s (%s)", self._model, err_detail)
                raise OllamaModelNotFoundError(f"Ollama model missing ({self._model})")
            logger.warning("Ollama HTTP error %s on %s: %s", resp.status_code, url, err_detail)
            raise OllamaTranslationError(f"Ollama HTTP error ({resp.status_code})")

        try:
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ollama returned invalid JSON on %s: %s", url, exc)
            raise OllamaDriftError("Ollama invalid response — skipped") from exc

        if not isinstance(data, dict):
            raise OllamaDriftError("Ollama invalid response — skipped")
        if data.get("error"):
            err_text = str(data["error"])
            if "not found" in err_text.lower():
                raise OllamaModelNotFoundError(f"Ollama model missing ({self._model})")
            raise OllamaTranslationError(f"Ollama error: {err_text}")

        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise OllamaDriftError("Ollama invalid response — skipped")

        return clean_and_validate_translation(text, content, source_lang, target_lang)
