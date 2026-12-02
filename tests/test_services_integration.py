"""Offline Phase 3 + Section 8 integration tests (TTS fallback, VAD, Translate, Gear, Play/Pause)."""

from __future__ import annotations

from pathlib import Path
import time

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QApplication
import numpy as np
import pytest

from deep_translator.exceptions import TooManyRequests

from core.models import OverlayState
from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
from services.stt.mock_provider import MockSTTProvider
from services.stt.whisper_provider import EnergyVADChunker
from services.translate.base import MockTranslatorProvider
from services.translate.provider import DeepTranslatorProvider
from services.tts.base import TTSCallbacks
from services.tts.edge_provider import align_word_boundaries, rate_to_edge_str
from services.tts.manager import DualTTSManager
from services.tts.mock_provider import MockTTSProvider
from ui.overlay_window import OverlayWindow
from ui.qt_bridge import OverlayQtBridge, QTimerDriver
from ui.tray_manager import SettingsDialog


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["pytest-offscreen"])
    app.setQuitOnLastWindowClosed(False)
    return app


def _pump_until(predicate, timeout: float = 1.5) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    QCoreApplication.processEvents()
    assert predicate()


def test_dual_tts_manager_auto_fallback_and_controls() -> None:
    primary = MockTTSProvider()
    fallback = MockTTSProvider()
    fallback_events: list[tuple[bool, str]] = []
    lifecycle_events: list[str] = []
    word_events: list[tuple[int, int]] = []

    manager = DualTTSManager(
        primary=primary,
        fallback=fallback,
        preferred_engine="neural",
        on_fallback_changed=lambda active, reason: fallback_events.append((active, reason)),
    )
    manager.set_callbacks(
        TTSCallbacks(
            on_started=lambda: lifecycle_events.append("started"),
            on_word_boundary=lambda off, ln: word_events.append((off, ln)),
            on_finished=lambda: lifecycle_events.append("finished"),
            on_error=lambda msg: lifecycle_events.append(f"error:{msg}"),
        )
    )

    manager.speak("Bonjour Montréal", language="fr-CA", rate=1.25)
    assert primary.is_speaking() is True
    assert manager.is_speaking() is True

    # Simulate primary edge-tts failure -> automatic fallback to offline provider
    primary.fail("network timeout")
    assert fallback_events == [(True, "network timeout")]
    assert manager.fallback_active is True
    assert fallback.is_speaking() is True
    assert fallback.speak_calls[-1].text == "Bonjour Montréal"
    assert fallback.speak_calls[-1].language == "fr-CA"
    assert fallback.speak_calls[-1].rate == 1.25

    fallback.emit_word_boundary(8, 8)
    assert word_events == [(8, 8)]

    manager.pause()
    assert manager.is_paused() is True
    manager.resume()
    assert manager.is_paused() is False

    fallback.complete()
    assert manager.is_speaking() is False
    assert lifecycle_events == ["started", "finished"]

    # Explicit offline mode routes directly without fallback error banner
    manager.set_engine("offline")
    manager.speak("Offline direct", language="en-CA", rate=1.0)
    assert fallback.speak_calls[-1].text == "Offline direct"
    manager.stop()
    assert manager.is_speaking() is False


def test_edge_helpers_rate_and_word_boundary_alignment() -> None:
    assert rate_to_edge_str(1.0) == "+0%"
    assert rate_to_edge_str(1.25) == "+25%"
    assert rate_to_edge_str(0.85) == "-15%"

    text = "Allô Montréal, ça va bien!"
    aligned = align_word_boundaries(
        text,
        [(10, "Allô"), (120, "Montréal,"), (260, "ça"), (340, "va"), (420, "bien")],
    )
    assert [(text[off : off + ln], ms) for ms, off, ln in aligned] == [
        ("Allô", 10),
        ("Montréal,", 120),
        ("ça", 260),
        ("va", 340),
        ("bien", 420),
    ]


def test_energy_vad_chunker_pause_max_segment_and_blip_filter() -> None:
    chunker = EnergyVADChunker(
        sample_rate=16000,
        rms_threshold=0.012,
        silence_ms=600,
        max_segment_s=2.0,
        min_speech_ms=250,
    )
    silence = np.zeros(1600, dtype=np.float32)  # 100 ms
    speech = np.full(1600, 0.08, dtype=np.float32)  # 100 ms

    # Pure silence emits nothing
    for _ in range(10):
        assert chunker.push(silence) == []

    # 100ms tiny blip + 600ms silence is discarded (< 250ms min_speech_ms)
    assert chunker.push(speech) == []
    emitted_blip: list[np.ndarray] = []
    for _ in range(6):
        emitted_blip.extend(chunker.push(silence))
    assert emitted_blip == []

    # 400ms speech + 600ms silence flushes one clean segment
    emitted: list[np.ndarray] = []
    for _ in range(4):
        emitted.extend(chunker.push(speech))
    for _ in range(6):
        emitted.extend(chunker.push(silence))
    assert len(emitted) == 1
    assert emitted[0].dtype == np.float32
    assert emitted[0].size == 10 * 1600

    # Continuous speech forces flush at max_segment_s (2.0s = 20 frames)
    forced: list[np.ndarray] = []
    for _ in range(20):
        forced.extend(chunker.push(speech))
    assert len(forced) == 1
    assert forced[0].size == 32000


def _make_window(
    tmp_path: Path,
    translator: MockTranslatorProvider,
) -> tuple[OverlayWindow, OverlayController, MockTTSProvider, MockSTTProvider, OverlayQtBridge, QTimerDriver]:
    store = SettingsStore(path=tmp_path / "settings.json")
    cfg = OverlaySettings()
    timer_driver = QTimerDriver()
    tts = MockTTSProvider()
    stt = MockSTTProvider()
    ctrl = OverlayController(
        tts=tts,
        stt=stt,
        idle_timeout_ms=5000,
        replace_on_paste=cfg.replace_on_paste,
        timer_driver=timer_driver,
    )
    bridge = OverlayQtBridge(ctrl)
    win = OverlayWindow(
        controller=ctrl,
        bridge=bridge,
        settings_store=store,
        settings=cfg,
        translator=translator,
    )
    return win, ctrl, tts, stt, bridge, timer_driver


def test_translate_button_en_to_fr_and_fr_to_en_and_stt_stop(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    translator = MockTranslatorProvider(
        translations={
            ("Hello everyone today", "fr-CA"): "Bonjour tout le monde aujourd'hui",
            ("Bonjour tout le monde aujourd'hui", "en-CA"): "Hello everyone today",
            ("Dictated English phrase", "fr-CA"): "Phrase dictée en français",
        }
    )
    win, ctrl, tts, stt, bridge, timer_driver = _make_window(tmp_path, translator)
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()

        # 1) Paste English text, translate EN -> FR-CA and auto-speak FR-CA
        ctrl.on_paste("Hello everyone today")
        _pump_until(lambda: win.editor.toPlainText() == "Hello everyone today")

        assert win.translate_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        win.translate_btn.click()

        _pump_until(
            lambda: win.editor.toPlainText() == "Bonjour tout le monde aujourd'hui"
            and ctrl.snapshot().state == OverlayState.TTS_SPEAKING
        )
        assert ctrl.snapshot().detected_language == "fr-CA"
        assert win.language_pill.text() == "Auto · FR-CA"
        assert tts.speak_calls[-1].language == "fr-CA"

        # 2) Translate back FR-CA -> EN-CA and auto-speak EN-CA
        win.translate_btn.click()
        _pump_until(
            lambda: win.editor.toPlainText() == "Hello everyone today"
            and ctrl.snapshot().detected_language == "en-CA"
        )
        assert win.language_pill.text() == "Auto · EN"
        assert tts.speak_calls[-1].language == "en-CA"

        # 3) Translate during active STT_LISTENING stops STT before speaking translation
        ctrl._idle_timeout_ms = 40
        ctrl.clear_text()
        _pump_until(lambda: ctrl.snapshot().state == OverlayState.STT_LISTENING)
        stt.emit_transcript("Dictated English phrase", is_final=True, detected_language="en")
        _pump_until(lambda: win.editor.toPlainText() == "Dictated English phrase")

        win.translate_btn.click()
        _pump_until(
            lambda: win.editor.toPlainText() == "Phrase dictée en français"
            and ctrl.snapshot().state == OverlayState.TTS_SPEAKING
        )
        assert stt.is_listening() is False
        assert tts.is_speaking() is True
        assert tts.speak_calls[-1].language == "fr-CA"
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_translate_error_preserves_original_text_and_shows_offline_notice(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    translator = MockTranslatorProvider(error=RuntimeError("Translation offline"))
    win, ctrl, _tts, _stt, bridge, timer_driver = _make_window(tmp_path, translator)
    try:
        win.summon(open_controller=True)
        ctrl.on_paste("Keep this original English sentence intact.")
        _pump_until(
            lambda: win.editor.toPlainText() == "Keep this original English sentence intact."
        )

        win.translate_btn.click()
        _pump_until(lambda: win.language_pill.text() == "Translation offline")

        assert win.editor.toPlainText() == "Keep this original English sentence intact."
        assert ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_settings_gear_and_play_pause_replay_polish(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    translator = MockTranslatorProvider()
    win, ctrl, tts, _stt, bridge, timer_driver = _make_window(tmp_path, translator)
    opened_dialogs: list[SettingsDialog] = []

    def open_settings() -> None:
        dlg = SettingsDialog(win._settings, parent=win)
        dlg.replace_checkbox.setChecked(False)
        opened_dialogs.append(dlg)
        updated = dlg.apply_to_settings()
        win.apply_settings(updated)
        dlg.close()

    win.settings_requested.connect(open_settings)
    try:
        assert win.settings_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert win.play_pause_btn.focusPolicy() == Qt.FocusPolicy.NoFocus

        win.summon(open_controller=True)
        QCoreApplication.processEvents()

        # Gear button opens shared SettingsDialog flow and applies settings live
        win.settings_btn.click()
        QCoreApplication.processEvents()
        assert len(opened_dialogs) == 1
        assert ctrl.replace_on_paste is False

        # Play/Pause swaps clearly across speaking -> paused -> resumed -> finished -> replay
        ctrl.on_paste("Replay test sentence.")
        _pump_until(lambda: win.play_pause_btn.text() == "⏸")

        win.play_pause_btn.click()
        _pump_until(lambda: win.play_pause_btn.text() == "▶")
        assert tts.is_paused() is True

        win.play_pause_btn.click()
        _pump_until(lambda: win.play_pause_btn.text() == "⏸")
        assert tts.is_paused() is False

        tts.complete()
        _pump_until(
            lambda: ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE
            and win.play_pause_btn.text() == "▶"
        )

        # Clicking ▶ on finished IDLE_WAIT_PASTE text replays TTS cleanly
        speak_count_before = len(tts.speak_calls)
        win.play_pause_btn.click()
        _pump_until(
            lambda: ctrl.snapshot().state == OverlayState.TTS_SPEAKING
            and win.play_pause_btn.text() == "⏸"
        )
        assert len(tts.speak_calls) == speak_count_before + 1
        assert tts.speak_calls[-1].text == "Replay test sentence."
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_deep_translator_google_429_fallback_cooldown_chunking_and_unescape() -> None:
    google_calls: list[tuple[str, str, str]] = []
    mymemory_calls: list[tuple[str, str, str]] = []
    now = [100.0]

    class FakeGoogle:
        def __init__(self, src: str, dst: str) -> None:
            self.src = src
            self.dst = dst

        def translate(self, chunk: str) -> str:
            google_calls.append((self.src, self.dst, chunk))
            raise TooManyRequests()

    class FakeMyMemory:
        def __init__(self, src: str, dst: str) -> None:
            self.src = src
            self.dst = dst

        def translate(self, chunk: str) -> str:
            mymemory_calls.append((self.src, self.dst, chunk))
            return f"C&#39;est traduit: {chunk}"

    provider = DeepTranslatorProvider(
        google_factory=FakeGoogle,
        mymemory_factory=FakeMyMemory,
        google_cooldown_s=600.0,
        clock=lambda: now[0],
    )

    # First call hits Google 429, falls back to MyMemory, and unescapes HTML entities
    first = provider.translate("Hello world today", "en-CA", "fr-CA")
    assert first == "C'est traduit: Hello world today"
    assert len(google_calls) == 1
    assert mymemory_calls == [("en-CA", "fr-CA", "Hello world today")]

    # Second call during 600s cooldown skips Google completely and chunks > 450 chars
    long_text = ("This is a long sentence for chunking. " * 20).strip()
    second = provider.translate(long_text, "en-CA", "fr-CA")
    assert len(google_calls) == 1
    assert len(mymemory_calls) >= 3
    assert all(len(chunk) <= 450 for _s, _d, chunk in mymemory_calls[1:])
    assert "C'est traduit:" in second

    # Both failing raises RuntimeError("Translation offline")
    class FailingMyMemory:
        def __init__(self, _src: str, _dst: str) -> None:
            pass

        def translate(self, _chunk: str) -> str:
            raise OSError("no internet")

    offline = DeepTranslatorProvider(
        google_factory=FakeGoogle,
        mymemory_factory=FailingMyMemory,
    )
    with pytest.raises(RuntimeError, match="Translation offline"):
        offline.translate("Hello world", "en-CA", "fr-CA")
