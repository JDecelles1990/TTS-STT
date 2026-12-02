"""Pure-Python domain models, enums, and state snapshots for QuickVoiceOverlay."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

DetectedLanguage = Literal["en-CA", "fr-CA"]

SPEED_PRESETS: tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 0.85)


class OverlayState(str, Enum):
    """Strict 4-state overlay lifecycle."""

    IDLE_WAIT_PASTE = "IDLE_WAIT_PASTE"
    STT_LISTENING = "STT_LISTENING"
    STT_CLEARED_WAIT_PASTE = "STT_CLEARED_WAIT_PASTE"
    TTS_SPEAKING = "TTS_SPEAKING"


class TextSource(str, Enum):
    """Origin of text currently displayed in the overlay."""

    NONE = "none"
    STT = "stt"
    PASTED = "pasted"


class LanguageMode(str, Enum):
    """User-selected language mode on the top-left pill."""

    AUTO = "auto"
    EN_CA = "en-CA"
    FR_CA = "fr-CA"


def format_language_badge(mode: LanguageMode, detected: DetectedLanguage) -> str:
    """Format the top-left language pill label."""
    if mode == LanguageMode.EN_CA:
        return "English"
    if mode == LanguageMode.FR_CA:
        return "Français (CA)"
    short = "FR-CA" if detected == "fr-CA" else "EN"
    return f"Auto · {short}"


def language_mode_to_stt_code(mode: LanguageMode) -> str | None:
    """Map LanguageMode to Whisper language parameter (None = auto-detect)."""
    if mode == LanguageMode.EN_CA:
        return "en"
    if mode == LanguageMode.FR_CA:
        return "fr"
    return None


def normalize_detected_language(lang: str | None) -> DetectedLanguage | None:
    """Normalize Whisper/provider language tags to 'en-CA' or 'fr-CA'."""
    if not lang:
        return None
    normalized = lang.strip().lower().replace("_", "-")
    if normalized == "fr" or normalized.startswith("fr-"):
        return "fr-CA"
    if normalized == "en" or normalized.startswith("en-"):
        return "en-CA"
    return None


@dataclass(frozen=True, slots=True)
class OverlaySnapshot:
    """Immutable snapshot of overlay state emitted to UI subscribers."""

    state: OverlayState
    text: str
    text_source: TextSource
    placeholder: str
    language_mode: LanguageMode
    detected_language: DetectedLanguage
    language_badge_text: str
    speed: float
    countdown_active: bool
    countdown_duration_ms: int
    stt_loading: bool
    tts_paused: bool
    has_stashed_text: bool
    status_notice: str = ""

    @property
    def pill_badge(self) -> str:
        """Text shown inside the top-left language/status pill."""
        if self.status_notice:
            return self.status_notice
        if self.stt_loading:
            return "Loading voice model…"
        return self.language_badge_text
