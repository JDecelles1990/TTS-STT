"""Contract and import-isolation tests for Phase 1 mock providers."""

from __future__ import annotations

import subprocess
import sys

from services.stt.mock_provider import MockSTTProvider
from services.tts.base import TTSCallbacks
from services.tts.mock_provider import MockTTSProvider


def test_phase1_modules_have_zero_pyside6_imports() -> None:
    code = (
        "import sys, core, core.lang_detect, core.models, core.overlay_state, "
        "core.settings, services.stt.base, services.stt.mock_provider, "
        "services.tts.base, services.tts.mock_provider; "
        "assert 'PySide6' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_mock_tts_provider_lifecycle() -> None:
    events: list[str] = []
    boundaries: list[tuple[int, int]] = []
    errors: list[str] = []
    tts = MockTTSProvider(event_log=events)
    tts.set_callbacks(
        TTSCallbacks(
            on_started=lambda: events.append("cb.started"),
            on_word_boundary=lambda off, ln: boundaries.append((off, ln)),
            on_finished=lambda: events.append("cb.finished"),
            on_error=errors.append,
        )
    )

    tts.speak("Hello world", language="en-CA", rate=1.25, voice="en-CA-ClaraNeural")
    assert tts.is_speaking() is True
    assert tts.is_paused() is False
    tts.emit_word_boundary(0, 5)
    tts.pause()
    assert tts.is_paused() is True
    tts.resume()
    assert tts.is_paused() is False
    tts.complete()
    assert tts.is_speaking() is False
    assert boundaries == [(0, 5)]
    assert events == [
        "tts.speak",
        "cb.started",
        "tts.pause",
        "tts.resume",
        "tts.finished",
        "cb.finished",
    ]

    tts.speak("Fail test", language="en-CA")
    tts.fail("network error")
    assert tts.is_speaking() is False
    assert errors == ["network error"]


def test_mock_stt_provider_lifecycle() -> None:
    from services.stt.base import STTCallbacks

    events: list[str] = []
    loading_states: list[bool] = []
    transcripts: list[tuple[str, bool, str | None]] = []
    errors: list[str] = []
    stt = MockSTTProvider(event_log=events)
    stt.set_callbacks(
        STTCallbacks(
            on_started=lambda: events.append("cb.started"),
            on_loading=loading_states.append,
            on_transcript=lambda t, f, l: transcripts.append((t, f, l)),
            on_stopped=lambda: events.append("cb.stopped"),
            on_error=errors.append,
        )
    )

    stt.start(language=None)
    assert stt.is_listening() is True
    stt.emit_loading(True)
    stt.emit_loading(False)
    stt.emit_transcript("Allô", is_final=False, detected_language="fr")
    stt.set_language("fr")
    stt.stop()
    assert stt.is_listening() is False
    assert loading_states == [True, False]
    assert transcripts == [("Allô", False, "fr")]
    assert stt.language_updates == ["fr"]
    assert events == [
        "stt.start",
        "cb.started",
        "stt.set_language",
        "stt.stop",
        "cb.stopped",
    ]

    stt.start()
    stt.fail("mic unavailable")
    assert stt.is_listening() is False
    assert errors == ["mic unavailable"]
