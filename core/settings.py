"""Pure-Python JSON settings persistence for TTS/STT."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile

from core.models import SPEED_PRESETS, LanguageMode

_VALID_LANGUAGE_MODES = frozenset(mode.value for mode in LanguageMode)
_VALID_ENGINES = frozenset({"neural", "offline"})
_VALID_STT_AUDIO_SOURCES = frozenset({"system_loopback", "microphone"})
_VALID_TRANSLATION_PROVIDERS = frozenset(
    {"google_free", "ollama", "azure", "google_cloud", "disabled"}
)


@dataclass(slots=True)
class OverlaySettings:
    """User preferences persisted between sessions."""

    replace_on_paste: bool = True
    speed: float = 1.0
    language_mode: str = "auto"
    tts_engine: str = "neural"
    en_voice: str = "en-CA-ClaraNeural"
    fr_voice: str = "fr-CA-SylvieNeural"
    whisper_model: str = "base.en"
    stt_audio_source: str = "system_loopback"
    stt_device_name: str = ""
    auto_stt_delay_seconds: int = 5
    font_size_compact: int = 20
    hotkey_auto_paste: bool = False
    translation_provider: str = "google_free"
    azure_translator_region: str = "canadacentral"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:4b"
    ollama_allow_cloud_fallback: bool = False
    auto_speak_translation: bool = True
    history_logging_enabled: bool = True
    window_x: int | None = None
    window_y: int | None = None
    window_width: int = 680
    window_height: int = 220


def default_settings_path() -> Path:
    """Return %LOCALAPPDATA%\\TTS-STT\\settings.json with home fallback."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "TTS-STT" / "settings.json"
    return Path.home() / ".tts-stt" / "settings.json"


def _clamp_int(value: object, default: int, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return max(minimum, min(maximum, int(value)))


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _clean_str(value: object, default: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default


class SettingsStore:
    """Atomic JSON loader/saver for OverlaySettings."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else default_settings_path()

    def load(self) -> OverlaySettings:
        """Load settings from disk, falling back cleanly to defaults if missing or corrupt."""
        if not self.path.exists():
            return OverlaySettings()
        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, ValueError, TypeError):
            return OverlaySettings()

        if not isinstance(data, dict):
            return OverlaySettings()

        defaults = OverlaySettings()
        raw_speed = data.get("speed", defaults.speed)
        speed = (
            float(raw_speed)
            if not isinstance(raw_speed, bool)
            and isinstance(raw_speed, (int, float))
            and float(raw_speed) in SPEED_PRESETS
            else defaults.speed
        )

        lang_mode = data.get("language_mode", defaults.language_mode)
        if not isinstance(lang_mode, str) or lang_mode not in _VALID_LANGUAGE_MODES:
            lang_mode = defaults.language_mode

        tts_engine = data.get("tts_engine", defaults.tts_engine)
        if not isinstance(tts_engine, str) or tts_engine not in _VALID_ENGINES:
            tts_engine = defaults.tts_engine

        stt_audio_source = data.get("stt_audio_source", defaults.stt_audio_source)
        if (
            not isinstance(stt_audio_source, str)
            or stt_audio_source not in _VALID_STT_AUDIO_SOURCES
        ):
            stt_audio_source = defaults.stt_audio_source

        raw_device_name = data.get("stt_device_name", defaults.stt_device_name)
        stt_device_name = (
            raw_device_name.strip() if isinstance(raw_device_name, str) else ""
        )

        replace_on_paste = data.get("replace_on_paste", defaults.replace_on_paste)
        hotkey_auto_paste = data.get("hotkey_auto_paste", defaults.hotkey_auto_paste)
        translation_provider = data.get(
            "translation_provider", defaults.translation_provider
        )
        if (
            not isinstance(translation_provider, str)
            or translation_provider not in _VALID_TRANSLATION_PROVIDERS
        ):
            translation_provider = defaults.translation_provider
        raw_ollama_fallback = data.get(
            "ollama_allow_cloud_fallback", defaults.ollama_allow_cloud_fallback
        )
        auto_speak_translation = data.get(
            "auto_speak_translation", defaults.auto_speak_translation
        )
        history_logging_enabled = data.get(
            "history_logging_enabled", defaults.history_logging_enabled
        )

        return OverlaySettings(
            replace_on_paste=(
                replace_on_paste
                if isinstance(replace_on_paste, bool)
                else defaults.replace_on_paste
            ),
            speed=speed,
            language_mode=lang_mode,
            tts_engine=tts_engine,
            en_voice=_clean_str(data.get("en_voice"), defaults.en_voice),
            fr_voice=_clean_str(data.get("fr_voice"), defaults.fr_voice),
            whisper_model=_clean_str(data.get("whisper_model"), defaults.whisper_model),
            stt_audio_source=stt_audio_source,
            stt_device_name=stt_device_name,
            auto_stt_delay_seconds=_clamp_int(
                data.get("auto_stt_delay_seconds"),
                defaults.auto_stt_delay_seconds,
                1,
                60,
            ),
            font_size_compact=_clamp_int(
                data.get("font_size_compact"), defaults.font_size_compact, 12, 48
            ),
            hotkey_auto_paste=(
                hotkey_auto_paste
                if isinstance(hotkey_auto_paste, bool)
                else defaults.hotkey_auto_paste
            ),
            translation_provider=translation_provider,
            azure_translator_region=_clean_str(
                data.get("azure_translator_region"),
                defaults.azure_translator_region,
            ),
            ollama_base_url=_clean_str(
                data.get("ollama_base_url"),
                defaults.ollama_base_url,
            ),
            ollama_model=_clean_str(
                data.get("ollama_model"),
                defaults.ollama_model,
            ),
            ollama_allow_cloud_fallback=(
                raw_ollama_fallback
                if isinstance(raw_ollama_fallback, bool)
                else defaults.ollama_allow_cloud_fallback
            ),
            auto_speak_translation=(
                auto_speak_translation
                if isinstance(auto_speak_translation, bool)
                else defaults.auto_speak_translation
            ),
            history_logging_enabled=(
                history_logging_enabled
                if isinstance(history_logging_enabled, bool)
                else defaults.history_logging_enabled
            ),
            window_x=_optional_int(data.get("window_x")),
            window_y=_optional_int(data.get("window_y")),
            window_width=_clamp_int(
                data.get("window_width"), defaults.window_width, 360, 3840
            ),
            window_height=_clamp_int(
                data.get("window_height"), defaults.window_height, 120, 2160
            ),
        )

    def save(self, settings: OverlaySettings) -> None:
        """Persist settings atomically using a temporary file in the target folder."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(asdict(settings), indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=".settings_",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
