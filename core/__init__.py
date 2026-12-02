"""Core domain models, state controller, and bilingual language detection."""

from core.lang_detect import detect_language
from core.models import (
    SPEED_PRESETS,
    DetectedLanguage,
    LanguageMode,
    OverlaySnapshot,
    OverlayState,
    TextSource,
    format_language_badge,
    language_mode_to_stt_code,
    normalize_detected_language,
)
from core.settings import OverlaySettings, SettingsStore
from core.overlay_state import (
    CLEARED_WAIT_PLACEHOLDER,
    IDLE_PLACEHOLDER,
    LISTENING_PLACEHOLDER,
    OverlayController,
    ThreadingTimerDriver,
    TimerDriver,
)

__all__ = [
    "CLEARED_WAIT_PLACEHOLDER",
    "DetectedLanguage",
    "IDLE_PLACEHOLDER",
    "LISTENING_PLACEHOLDER",
    "LanguageMode",
    "OverlayController",
    "OverlaySettings",
    "OverlaySnapshot",
    "OverlayState",
    "SPEED_PRESETS",
    "SettingsStore",
    "TextSource",
    "ThreadingTimerDriver",
    "TimerDriver",
    "detect_language",
    "format_language_badge",
    "language_mode_to_stt_code",
    "normalize_detected_language",
]
