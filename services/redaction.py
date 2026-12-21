"""Pure-Python, Qt-free pre-insert secret redaction for utterance logging."""

from __future__ import annotations

import math
import re

REDACTED_PLACEHOLDER = "[REDACTED]"

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_BEARER_TOKEN_RE = re.compile(
    r"(?i)(\bBearer\s+)(?!\[REDACTED\])[A-Za-z0-9\-._~+/]{12,}=*"
)
_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*\b"
)
_AZURE_SAS_SIG_RE = re.compile(
    r"(?i)([?&]sig=)(?!\[REDACTED\])[^&\s\"'<>]+"
)
_KV_SECRET_RE = re.compile(
    r"(?i)(\b(?:[a-z0-9_-]*?(?:password|passwd|pwd|secret|token|api[-_]?key|access[-_]?key|private[-_]?key|accountkey|sharedaccesskey|sharedaccesssignature))\s*[:=]\s*)(?!\[REDACTED\])(?:\"[^\"\r\n]+\"|'[^'\r\n]+'|[^\s;,&\"'<>]+)"
)

_CLOUD_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b"),
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9\-_]{20,}\b"),
)

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$"
)
_SECRET_TOKEN_CHARS_RE = re.compile(r"^[A-Za-z0-9+/=_-]+$")
_NON_SPACE_RE = re.compile(r"\S+")
_STRIP_DELIMS = "()[]{}<>\"',;."


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    length = len(value)
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _is_high_entropy_credential(token: str) -> bool:
    if (
        not token
        or REDACTED_PLACEHOLDER in token
        or "://" in token
        or "\\" in token
        or token.startswith(("/", "~", "./"))
        or "." in token
        or token.count("/") > 3
        or _UUID_RE.match(token)
        or not _SECRET_TOKEN_CHARS_RE.match(token)
    ):
        return False

    has_upper = any("A" <= ch <= "Z" for ch in token)
    has_lower = any("a" <= ch <= "z" for ch in token)
    has_digit = any("0" <= ch <= "9" for ch in token)
    has_symbol = any(ch in "+/=_" or ch == "-" for ch in token)
    has_alpha = has_upper or has_lower

    # Require both letters and digits so CamelCase class names or pure numbers stay intact.
    if not (has_alpha and has_digit):
        return False

    classes = int(has_upper) + int(has_lower) + int(has_digit) + int(has_symbol)
    entropy = _shannon_entropy(token)

    if len(token) >= 24 and classes >= 3 and entropy >= 3.8:
        return True
    if len(token) >= 32 and entropy >= 3.3:
        return True
    return False


def _scrub_high_entropy_tokens(text: str) -> tuple[str, bool]:
    parts: list[str] = []
    last_end = 0
    changed = False

    for match in _NON_SPACE_RE.finditer(text):
        start, end = match.span()
        raw_tok = match.group(0)

        lead_len = len(raw_tok) - len(raw_tok.lstrip(_STRIP_DELIMS))
        core_after_lead = raw_tok[lead_len:]
        trail_len = len(core_after_lead) - len(core_after_lead.rstrip(_STRIP_DELIMS))
        core = core_after_lead[: len(core_after_lead) - trail_len] if trail_len else core_after_lead

        if _is_high_entropy_credential(core):
            parts.append(text[last_end:start])
            parts.append(raw_tok[:lead_len])
            parts.append(REDACTED_PLACEHOLDER)
            if trail_len:
                parts.append(raw_tok[len(raw_tok) - trail_len :])
            last_end = end
            changed = True

    if not changed:
        return text, False
    parts.append(text[last_end:])
    return "".join(parts), True


def redact_secrets(text: str) -> tuple[str, bool]:
    """Scrub common IT/MSP secrets and high-entropy tokens with [REDACTED]."""
    if not text:
        return text, False

    current = text
    was_redacted = False

    for pattern, repl in (
        (_PEM_PRIVATE_KEY_RE, REDACTED_PLACEHOLDER),
        (_BEARER_TOKEN_RE, rf"\g<1>{REDACTED_PLACEHOLDER}"),
        (_JWT_RE, REDACTED_PLACEHOLDER),
        (_AZURE_SAS_SIG_RE, rf"\g<1>{REDACTED_PLACEHOLDER}"),
        (_KV_SECRET_RE, rf"\g<1>{REDACTED_PLACEHOLDER}"),
    ):
        updated, count = pattern.subn(repl, current)
        if count > 0 and updated != current:
            current = updated
            was_redacted = True

    for pattern in _CLOUD_KEY_PATTERNS:
        updated, count = pattern.subn(REDACTED_PLACEHOLDER, current)
        if count > 0 and updated != current:
            current = updated
            was_redacted = True

    updated, token_changed = _scrub_high_entropy_tokens(current)
    if token_changed:
        current = updated
        was_redacted = True

    return current, was_redacted
