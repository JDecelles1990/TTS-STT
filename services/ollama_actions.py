"""Native local Ollama client and voice-focused action registry (zero PySide6 coupling)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
from typing import Any, Literal
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
OLLAMA_NUM_CTX = 16384
MAX_DOCUMENT_CHARS = 24000
DEFAULT_TIMEOUT_S = 60.0

TEXT_ONLY_SUFFIX = (
    "Return ONLY the final text. No preamble, no quotes, no markdown code fences, "
    "and no closing remarks."
)

ActionScope = Literal["selection", "document", "clipboard_text", "clipboard_image"]
ActionMode = Literal["replace", "preview", "insert_below", "insert_at_cursor"]
OllamaTransport = Callable[[str, dict[str, Any] | None, float], dict[str, Any]]


class OllamaClientError(RuntimeError):
    """Raised when local Ollama is unreachable, times out, or returns invalid data."""


def normalize_qt_text(text: str) -> str:
    """Normalize Qt paragraph separators and CRLF line endings to LF."""
    return text.replace("\u2029", "\n").replace("\r\n", "\n").replace("\r", "\n")


@dataclass(frozen=True, slots=True)
class OllamaActionSpec:
    """Declarative specification for a right-click Ollama action."""

    action_id: str
    label: str
    scope: ActionScope
    mode: ActionMode
    temperature: float
    system_prompt: str
    max_input_chars: int | None = None


SELECTION_ACTIONS: tuple[OllamaActionSpec, ...] = (
    OllamaActionSpec(
        action_id="clean_dictation",
        label="Clean Dictation & Punctuation",
        scope="selection",
        mode="replace",
        temperature=0.0,
        system_prompt=(
            "You clean speech-to-text dictation transcripts. Fix punctuation, capitalization, "
            "run-on sentence boundaries, and spoken filler words (such as 'um', 'uh', 'er', "
            "'euh', 'ben'). Preserve the exact meaning, technical terms, identifiers, and "
            "original language (Canadian English en-CA or Canadian French fr-CA, never fr-FR). "
            + TEXT_ONLY_SUFFIX
        ),
    ),
    OllamaActionSpec(
        action_id="translate_selection",
        label="Translate (EN ⇄ FR-CA)",
        scope="selection",
        mode="preview",
        temperature=0.1,
        system_prompt=(
            "You are a bilingual Canadian translator. Auto-detect whether the user text is "
            "English or French and translate it naturally into the other language: use natural "
            "Canadian English (en-CA) or natural Canadian French (fr-CA, never metropolitan "
            "fr-FR idioms). Preserve technical terms, code identifiers, and numbers accurately. "
            + TEXT_ONLY_SUFFIX
        ),
    ),
    OllamaActionSpec(
        action_id="speech_friendly",
        label="Make Speech-Friendly (TTS Polish)",
        scope="selection",
        mode="replace",
        temperature=0.1,
        system_prompt=(
            "You rewrite text into smooth, natural spoken prose suitable for neural "
            "text-to-speech playback. Expand awkward shorthand, strip markdown symbols, and "
            "smooth choppy phrasing without changing any facts, numbers, or language "
            "(Canadian English en-CA or Canadian French fr-CA). "
            + TEXT_ONLY_SUFFIX
        ),
    ),
    OllamaActionSpec(
        action_id="polish_client",
        label="Polish for Client / Email",
        scope="selection",
        mode="preview",
        temperature=0.2,
        system_prompt=(
            "You polish rough dictated notes into a clear, polite, professional message "
            "suitable for a client or email. Match the input language (Canadian English en-CA "
            "or Canadian French fr-CA) and never invent facts or details not present in the "
            "source text. "
            + TEXT_ONLY_SUFFIX
        ),
    ),
    OllamaActionSpec(
        action_id="summarize_bullets",
        label="Summarize to Bullets",
        scope="selection",
        mode="insert_below",
        temperature=0.1,
        system_prompt=(
            "Summarize the user text into 3 to 5 concise bullet points, each starting with "
            "'- '. Match the input language (Canadian English en-CA or Canadian French fr-CA). "
            + TEXT_ONLY_SUFFIX
        ),
    ),
    OllamaActionSpec(
        action_id="redact_sensitive",
        label="Redact Sensitive Info",
        scope="selection",
        mode="replace",
        temperature=0.0,
        system_prompt=(
            "Replace sensitive personal or secret information in the text with uppercase "
            "bracketed placeholders such as [REDACTED_EMAIL], [REDACTED_PHONE], "
            "[REDACTED_NAME], [REDACTED_IP], [REDACTED_PASSWORD], and [REDACTED_TOKEN]. "
            "Keep all surrounding wording, formatting, and language (en-CA or fr-CA) intact. "
            + TEXT_ONLY_SUFFIX
        ),
    ),
)

NO_SELECTION_ACTIONS: tuple[OllamaActionSpec, ...] = (
    OllamaActionSpec(
        action_id="clean_full_dictation",
        label="Clean Full Dictation",
        scope="document",
        mode="replace",
        temperature=0.0,
        max_input_chars=MAX_DOCUMENT_CHARS,
        system_prompt=(
            "You clean full speech-to-text dictation transcripts. Fix punctuation, "
            "capitalization, paragraph flow, run-on speech, and spoken filler words ('um', "
            "'uh', 'euh'). Preserve meaning, technical terms, and the input language "
            "(Canadian English en-CA or Canadian French fr-CA, never fr-FR). "
            + TEXT_ONLY_SUFFIX
        ),
    ),
    OllamaActionSpec(
        action_id="summarize_full_text",
        label="Summarize Full Text",
        scope="document",
        mode="preview",
        temperature=0.1,
        max_input_chars=MAX_DOCUMENT_CHARS,
        system_prompt=(
            "Provide a concise, spoken-friendly summary paragraph followed by up to 5 key "
            "bullet points starting with '- '. Match the note's language (Canadian English "
            "en-CA or Canadian French fr-CA). "
            + TEXT_ONLY_SUFFIX
        ),
    ),
    OllamaActionSpec(
        action_id="translate_full_text",
        label="Translate Full Text (EN ⇄ FR-CA)",
        scope="document",
        mode="preview",
        temperature=0.1,
        max_input_chars=MAX_DOCUMENT_CHARS,
        system_prompt=(
            "You are a bilingual Canadian translator. Auto-detect whether the full note is "
            "English or French and translate it naturally into the other language (en-CA or "
            "fr-CA, never fr-FR), preserving paragraph structure and technical terms. "
            + TEXT_ONLY_SUFFIX
        ),
    ),
    OllamaActionSpec(
        action_id="clean_paste_clipboard",
        label="Clean & Paste Clipboard",
        scope="clipboard_text",
        mode="insert_at_cursor",
        temperature=0.0,
        system_prompt=(
            "Clean copied text for smooth reading and text-to-speech playback. Remove email "
            "signatures, confidentiality footers, broken hard line wraps, and redundant URL "
            "tracking clutter while preserving the core message and language (en-CA or fr-CA). "
            + TEXT_ONLY_SUFFIX
        ),
    ),
    OllamaActionSpec(
        action_id="explain_clipboard_image",
        label="Read & Explain Clipboard Screenshot",
        scope="clipboard_image",
        mode="preview",
        temperature=0.1,
        system_prompt=(
            "Read the attached screenshot image carefully. Extract key visible text and "
            "explain what the screenshot shows in clear, spoken-friendly prose (Canadian "
            "English en-CA, or Canadian French fr-CA if the screenshot text is in French). "
            "If the image is blank or unreadable, state that clearly without guessing. "
            + TEXT_ONLY_SUFFIX
        ),
    ),
)

ALL_ACTIONS: tuple[OllamaActionSpec, ...] = SELECTION_ACTIONS + NO_SELECTION_ACTIONS
ACTIONS_BY_ID: dict[str, OllamaActionSpec] = {spec.action_id: spec for spec in ALL_ACTIONS}


def _default_http_transport(
    url: str,
    payload: dict[str, Any] | None,
    timeout_s: float,
) -> dict[str, Any]:
    """Perform a native JSON HTTP request to local Ollama via urllib.request."""
    if payload is None:
        request = urllib.request.Request(url, method="GET")
    else:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json; charset=utf-8"},
        )

    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        logger.warning("Ollama HTTP error %s on %s", exc.code, url)
        raise OllamaClientError(f"Ollama HTTP error ({exc.code})") from exc
    except TimeoutError as exc:
        logger.warning("Ollama request timed out on %s", url)
        raise OllamaClientError("Ollama request timed out") from exc
    except urllib.error.URLError as exc:
        logger.warning("Ollama connection error on %s: %s", url, exc.reason)
        raise OllamaClientError("Ollama offline") from exc
    except OSError as exc:
        logger.warning("Ollama I/O error on %s: %s", url, exc)
        raise OllamaClientError("Ollama offline") from exc

    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise OllamaClientError("Ollama returned invalid JSON") from exc

    if not isinstance(parsed, dict):
        raise OllamaClientError("Ollama returned unexpected payload type")
    return parsed


class OllamaActionClient:
    """Native /api/chat and /api/tags client pinned to a single num_ctx to avoid VRAM reloads."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        num_ctx: int = OLLAMA_NUM_CTX,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: OllamaTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._num_ctx = int(num_ctx)
        self._timeout_s = float(timeout_s)
        self._transport: OllamaTransport = transport or _default_http_transport

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def model(self) -> str:
        return self._model

    @property
    def num_ctx(self) -> int:
        return self._num_ctx

    def build_chat_payload(
        self,
        spec: OllamaActionSpec,
        user_text: str,
        *,
        images_b64: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build a native Ollama /api/chat request payload with static system prompt."""
        clean_text = normalize_qt_text(user_text)
        if spec.max_input_chars is not None and len(clean_text) > spec.max_input_chars:
            clean_text = clean_text[: spec.max_input_chars]

        if not clean_text.strip() and images_b64:
            clean_text = "Read and explain the attached clipboard screenshot."

        user_message: dict[str, Any] = {
            "role": "user",
            "content": clean_text,
        }
        if images_b64:
            user_message["images"] = list(images_b64)

        return {
            "model": self._model,
            "stream": False,
            "think": False,
            "options": {
                "num_ctx": self._num_ctx,
                "temperature": spec.temperature,
            },
            "messages": [
                {"role": "system", "content": spec.system_prompt},
                user_message,
            ],
        }

    def run_action(
        self,
        spec: OllamaActionSpec,
        user_text: str = "",
        *,
        images_b64: list[str] | None = None,
    ) -> str:
        """Execute an Ollama action via POST /api/chat and return trimmed response text."""
        normalized = normalize_qt_text(user_text)
        if not normalized.strip() and not images_b64:
            raise OllamaClientError("Nothing to process")

        payload = self.build_chat_payload(spec, normalized, images_b64=images_b64)
        url = f"{self._base_url}/api/chat"
        try:
            data = self._transport(url, payload, self._timeout_s)
        except OllamaClientError:
            raise
        except TimeoutError as exc:
            raise OllamaClientError("Ollama request timed out") from exc
        except (json.JSONDecodeError, ValueError) as exc:
            raise OllamaClientError("Ollama returned invalid JSON") from exc
        except Exception as exc:  # noqa: BLE001
            raise OllamaClientError(str(exc) or "Ollama offline") from exc

        if not isinstance(data, dict):
            raise OllamaClientError("Ollama returned invalid JSON")

        if data.get("error"):
            raise OllamaClientError(str(data["error"]))

        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise OllamaClientError("Ollama returned an empty response")
        return content.strip()

    def list_models(self, *, timeout_s: float = 3.0) -> list[str]:
        """Query installed local Ollama models via GET /api/tags."""
        url = f"{self._base_url}/api/tags"
        try:
            data = self._transport(url, None, timeout_s)
        except OllamaClientError:
            raise
        except TimeoutError as exc:
            raise OllamaClientError("Ollama request timed out") from exc
        except (json.JSONDecodeError, ValueError) as exc:
            raise OllamaClientError("Ollama returned invalid JSON") from exc
        except Exception as exc:  # noqa: BLE001
            raise OllamaClientError(str(exc) or "Ollama offline") from exc

        if not isinstance(data, dict):
            raise OllamaClientError("Ollama returned invalid JSON")
        models = data.get("models")
        if not isinstance(models, list):
            return []
        return [
            str(entry["name"])
            for entry in models
            if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"]
        ]
