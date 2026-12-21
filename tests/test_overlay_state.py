"""Headless tests for core.overlay_state.OverlayController."""

from __future__ import annotations

import threading
import time

from core.models import LanguageMode, OverlaySnapshot, OverlayState, TextSource
from core.overlay_state import (
    CLEARED_WAIT_PLACEHOLDER,
    IDLE_PLACEHOLDER,
    OverlayController,
    ThreadingTimerDriver,
)
from services.stt.mock_provider import MockSTTProvider
from services.tts.mock_provider import MockTTSProvider
from tests.fakes import FakeTimerDriver


def _wait_until(predicate, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("Timed out waiting for condition")


def _make_deterministic(
    *,
    idle_timeout_ms: int = 5000,
    replace_on_paste: bool = True,
) -> tuple[OverlayController, MockTTSProvider, MockSTTProvider, FakeTimerDriver, list[str]]:
    event_log: list[str] = []
    tts = MockTTSProvider(event_log=event_log)
    stt = MockSTTProvider(event_log=event_log)
    timer = FakeTimerDriver()
    ctrl = OverlayController(
        tts=tts,
        stt=stt,
        idle_timeout_ms=idle_timeout_ms,
        replace_on_paste=replace_on_paste,
        timer_driver=timer,
    )
    ctrl.subscribe(lambda _snap: _assert_mutual_exclusion(tts, stt))
    return ctrl, tts, stt, timer, event_log


def _assert_mutual_exclusion(tts: MockTTSProvider, stt: MockSTTProvider) -> None:
    assert not (tts.is_speaking() and stt.is_listening())


def test_empty_open_starts_countdown_and_transitions_to_stt_on_expiry() -> None:
    ctrl, tts, stt, timer, _ = _make_deterministic()
    snap = ctrl.open_overlay()

    assert snap.state == OverlayState.IDLE_WAIT_PASTE
    assert snap.placeholder == IDLE_PLACEHOLDER
    assert snap.countdown_active is True
    assert snap.countdown_duration_ms == 5000
    assert timer.pending_count == 1
    assert not stt.is_listening()

    assert timer.fire() is True
    after = ctrl.snapshot()
    assert after.state == OverlayState.STT_LISTENING
    assert after.countdown_active is False
    assert stt.is_listening() is True
    assert not tts.is_speaking()


def test_non_empty_reopen_keeps_text_without_countdown_and_clear_restarts_countdown() -> None:
    ctrl, tts, stt, timer, _ = _make_deterministic()
    ctrl.open_overlay()
    assert ctrl.on_paste("Bonjour tout le monde.") is True
    tts.complete()
    assert ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE
    assert ctrl.snapshot().countdown_active is False

    ctrl.close_overlay()
    reopened = ctrl.open_overlay()
    assert reopened.state == OverlayState.IDLE_WAIT_PASTE
    assert reopened.text == "Bonjour tout le monde."
    assert reopened.text_source == TextSource.PASTED
    assert reopened.countdown_active is False
    assert timer.pending_count == 0

    cleared = ctrl.clear_text()
    assert cleared.state == OverlayState.IDLE_WAIT_PASTE
    assert cleared.text == ""
    assert cleared.text_source == TextSource.NONE
    assert cleared.countdown_active is True
    assert timer.pending_count == 1
    assert not stt.is_listening()
    assert not tts.is_speaking()


def test_blank_paste_guard_is_strict_noop_across_all_states() -> None:
    ctrl, tts, stt, timer, _ = _make_deterministic()
    ctrl.open_overlay()

    # 1) IDLE_WAIT_PASTE
    assert ctrl.on_paste("") is False
    assert ctrl.on_paste("   \t\n ") is False
    assert timer.pending_count == 1
    assert ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE

    # 2) STT_LISTENING
    timer.fire()
    stt.emit_transcript("Dictated sentence.", is_final=True, detected_language="en")
    assert ctrl.on_paste("   \n") is False
    assert ctrl.snapshot().state == OverlayState.STT_LISTENING
    assert ctrl.snapshot().text == "Dictated sentence."
    assert stt.is_listening() is True

    # 3) STT_CLEARED_WAIT_PASTE
    assert ctrl.on_text_area_clicked() is True
    assert ctrl.on_paste("") is False
    assert ctrl.on_paste("  \t ") is False
    assert ctrl.snapshot().state == OverlayState.STT_CLEARED_WAIT_PASTE
    assert ctrl.stashed_stt_text == "Dictated sentence."
    assert timer.pending_count == 1

    # 4) TTS_SPEAKING
    assert ctrl.on_paste("Reading real content now.") is True
    speak_count_before = len(tts.speak_calls)
    assert ctrl.on_paste("   ") is False
    assert len(tts.speak_calls) == speak_count_before
    assert ctrl.snapshot().text == "Reading real content now."


def test_typing_cancels_idle_timer_and_discards_stash_in_cleared_wait() -> None:
    ctrl, tts, stt, timer, _ = _make_deterministic()
    ctrl.open_overlay()
    assert timer.pending_count == 1

    typed = ctrl.on_user_typing("Drafting manually")
    assert timer.pending_count == 0
    assert typed.state == OverlayState.IDLE_WAIT_PASTE
    assert typed.countdown_active is False
    assert typed.text == "Drafting manually"

    # Clearing via typing restarts the 5s countdown
    emptied = ctrl.on_user_typing("")
    assert emptied.state == OverlayState.IDLE_WAIT_PASTE
    assert emptied.countdown_active is True
    assert timer.pending_count == 1

    # Enter STT, dictate, click-to-clear, then type manually -> discards stash, countdown off
    timer.fire()
    stt.emit_transcript("Dictated note", is_final=True)
    assert ctrl.on_text_area_clicked() is True
    assert ctrl.stashed_stt_text == "Dictated note"

    manual = ctrl.on_user_typing("a")
    assert manual.state == OverlayState.IDLE_WAIT_PASTE
    assert manual.countdown_active is False
    assert manual.text == "a"
    assert ctrl.stashed_stt_text == ""
    assert not tts.is_speaking()
    assert not stt.is_listening()


def test_click_to_clear_paste_within_window_discards_stash_and_speaks() -> None:
    ctrl, tts, stt, timer, event_log = _make_deterministic()
    ctrl.open_overlay()
    timer.fire()
    stt.emit_transcript("Original speech", is_final=True, detected_language="en")

    assert ctrl.on_text_area_clicked() is True
    cleared = ctrl.snapshot()
    assert cleared.state == OverlayState.STT_CLEARED_WAIT_PASTE
    assert cleared.placeholder == CLEARED_WAIT_PLACEHOLDER
    assert cleared.text == ""
    assert cleared.countdown_active is True
    assert ctrl.stashed_stt_text == "Original speech"
    assert stt.is_listening() is False

    assert ctrl.on_paste("Bonjour, ceci est un texte collé.") is True
    speaking = ctrl.snapshot()
    assert speaking.state == OverlayState.TTS_SPEAKING
    assert speaking.text == "Bonjour, ceci est un texte collé."
    assert speaking.text_source == TextSource.PASTED
    assert speaking.detected_language == "fr-CA"
    assert ctrl.stashed_stt_text == ""
    assert timer.pending_count == 0
    assert tts.speak_calls[-1].language == "fr-CA"
    assert event_log.index("stt.stop") < event_log.index("tts.speak")


def test_click_to_clear_expiry_restores_stash_and_resumes_stt() -> None:
    ctrl, tts, stt, timer, _ = _make_deterministic()
    ctrl.open_overlay()
    timer.fire()
    stt.emit_transcript("Premier segment", is_final=True, detected_language="fr")

    assert ctrl.on_text_area_clicked() is True
    assert ctrl.snapshot().text == ""
    assert stt.is_listening() is False

    assert timer.fire() is True
    restored = ctrl.snapshot()
    assert restored.state == OverlayState.STT_LISTENING
    assert restored.text == "Premier segment"
    assert restored.text_source == TextSource.STT
    assert restored.countdown_active is False
    assert ctrl.stashed_stt_text == ""
    assert stt.is_listening() is True
    assert not tts.is_speaking()

    # Subsequent dictation continues cleanly without losing restored text
    stt.emit_transcript("deuxième segment", is_final=True)
    assert ctrl.snapshot().text == "Premier segment deuxième segment"


def test_click_to_clear_ignored_when_pasted_or_empty() -> None:
    ctrl, tts, _stt, _timer, _ = _make_deterministic()
    ctrl.open_overlay()
    assert ctrl.on_text_area_clicked() is False

    ctrl.on_paste("Already pasted text.")
    assert ctrl.on_text_area_clicked() is False
    assert ctrl.snapshot().state == OverlayState.TTS_SPEAKING
    assert ctrl.snapshot().text == "Already pasted text."
    assert tts.is_speaking() is True


def test_close_during_cleared_wait_restores_stashed_stt_text() -> None:
    ctrl, tts, stt, timer, _ = _make_deterministic()
    ctrl.open_overlay()
    timer.fire()
    stt.emit_transcript("Keep my dictation safe", is_final=True)

    assert ctrl.on_text_area_clicked() is True
    assert ctrl.snapshot().text == ""

    closed = ctrl.close_overlay()
    assert closed.state == OverlayState.IDLE_WAIT_PASTE
    assert closed.countdown_active is False
    assert closed.text == "Keep my dictation safe"
    assert closed.text_source == TextSource.STT
    assert ctrl.stashed_stt_text == ""
    assert timer.pending_count == 0
    assert not stt.is_listening()
    assert not tts.is_speaking()


def test_tts_finished_enters_idle_with_countdown_off() -> None:
    ctrl, tts, _stt, timer, _ = _make_deterministic()
    ctrl.open_overlay()
    ctrl.on_paste("Finished text remains visible.")
    assert ctrl.snapshot().state == OverlayState.TTS_SPEAKING

    tts.complete()
    done = ctrl.snapshot()
    assert done.state == OverlayState.IDLE_WAIT_PASTE
    assert done.countdown_active is False
    assert done.text == "Finished text remains visible."
    assert timer.pending_count == 0


def test_stt_partial_vs_final_merging_and_late_chunk_rejection() -> None:
    ctrl, _tts, stt, timer, _ = _make_deterministic()
    ctrl.open_overlay()
    timer.fire()

    stt.emit_transcript("Hello", is_final=False, detected_language="en")
    assert ctrl.snapshot().text == "Hello"

    stt.emit_transcript("Hello world", is_final=False)
    assert ctrl.snapshot().text == "Hello world"

    stt.emit_transcript("Hello world.", is_final=True)
    assert ctrl.snapshot().text == "Hello world."

    stt.emit_transcript("Comment ça", is_final=False, detected_language="fr")
    assert ctrl.snapshot().text == "Hello world. Comment ça"
    assert ctrl.snapshot().detected_language == "fr-CA"

    stt.emit_transcript("Comment ça va?", is_final=True)
    assert ctrl.snapshot().text == "Hello world. Comment ça va?"

    # Late interim/final emitted after paste must be ignored
    ctrl.on_paste("Override with pasted text.")
    stt.emit_transcript("Ghost transcript", is_final=True)
    assert ctrl.snapshot().text == "Override with pasted text."
    assert ctrl.snapshot().text_source == TextSource.PASTED


def test_mutual_exclusion_event_ordering_and_rapid_repaste() -> None:
    ctrl, tts, stt, timer, event_log = _make_deterministic()
    ctrl.open_overlay()
    timer.fire()
    assert stt.is_listening()

    # Pasting during STT must stop STT before starting TTS
    ctrl.on_paste("First pasted paragraph.")
    assert event_log == ["stt.start", "stt.stop", "tts.speak"]
    assert tts.is_speaking() and not stt.is_listening()

    # Rapid re-paste during TTS must stop prior TTS before starting next TTS
    ctrl.on_paste("Second pasted paragraph.")
    assert event_log == ["stt.start", "stt.stop", "tts.speak", "tts.stop", "tts.speak"]
    assert len(tts.speak_calls) == 2

    # Clearing then timing out back into STT must stop TTS before starting STT
    ctrl.clear_text()
    assert event_log[-1] == "tts.stop"
    timer.fire()
    assert event_log[-1] == "stt.start"
    assert stt.is_listening() and not tts.is_speaking()


def test_speak_external_force_replaces_and_obeys_blank_guard() -> None:
    ctrl, tts, stt, timer, event_log = _make_deterministic(replace_on_paste=False)
    ctrl.open_overlay()
    timer.fire()
    stt.emit_transcript("Background dictation", is_final=True)

    assert ctrl.speak_external("   \n\t ") is False
    assert ctrl.snapshot().state == OverlayState.STT_LISTENING

    assert ctrl.speak_external("Urgent external text.") is True
    snap = ctrl.snapshot()
    assert snap.state == OverlayState.TTS_SPEAKING
    assert snap.text == "Urgent external text."
    assert snap.text_source == TextSource.PASTED
    assert event_log == ["stt.start", "stt.stop", "tts.speak"]
    assert tts.is_speaking() is True


def test_language_cycling_speed_play_pause_and_copy() -> None:
    ctrl, tts, stt, timer, _ = _make_deterministic()
    ctrl.open_overlay()
    timer.fire()

    # Language cycling while listening updates STT lock
    s1 = ctrl.cycle_language_mode()
    assert s1.language_mode == LanguageMode.EN_CA
    assert s1.language_badge_text == "👄 EN"
    assert stt.current_language == "en"

    s2 = ctrl.cycle_language_mode()
    assert s2.language_mode == LanguageMode.FR_CA
    assert s2.language_badge_text == "👄 FR"
    assert stt.current_language == "fr"

    s3 = ctrl.cycle_language_mode()
    assert s3.language_mode == LanguageMode.AUTO
    assert s3.language_badge_text == "👄 Auto · EN"
    assert stt.current_language is None

    # Copy does not alter STT state or trigger click-to-clear
    stt.emit_transcript("Dictation kept", is_final=True)
    assert ctrl.get_copy_text() == "Dictation kept"
    assert ctrl.snapshot().state == OverlayState.STT_LISTENING

    # Language cycling on pasted text re-speaks with new language
    ctrl.on_paste("Bonjour")
    assert tts.speak_calls[-1].language == "fr-CA"
    ctrl.cycle_language_mode()  # -> EN_CA
    assert tts.speak_calls[-1].language == "en-CA"

    # Speed cycling updates TTS rate
    speed_snap = ctrl.cycle_speed()
    assert speed_snap.speed == 1.25
    assert tts.speak_calls[-1].rate == 1.25

    # Play/pause toggle
    paused = ctrl.toggle_play_pause()
    assert paused.tts_paused is True
    assert tts.is_paused() is True
    resumed = ctrl.toggle_play_pause()
    assert resumed.tts_paused is False
    assert tts.is_paused() is False


def test_stale_timer_callback_is_rejected() -> None:
    ctrl, _tts, stt, timer, _ = _make_deterministic()
    ctrl.open_overlay()
    stale_handle = timer.scheduled[-1]

    ctrl.on_paste("Valid pasted text")
    tts_state = ctrl.snapshot().state
    assert tts_state == OverlayState.TTS_SPEAKING

    # Simulate a race where the old timer callback still fires after cancellation
    timer.fire_stale(stale_handle)
    assert ctrl.snapshot().state == OverlayState.TTS_SPEAKING
    assert not stt.is_listening()


def test_threaded_50ms_empty_timeout_and_click_to_clear_restore() -> None:
    event_log: list[str] = []
    tts = MockTTSProvider(event_log=event_log)
    stt = MockSTTProvider(event_log=event_log)
    ctrl = OverlayController(
        tts=tts,
        stt=stt,
        idle_timeout_ms=50,
        timer_driver=ThreadingTimerDriver(),
    )
    snapshots: list[OverlaySnapshot] = []
    ctrl.subscribe(snapshots.append)

    ctrl.open_overlay()
    _wait_until(lambda: ctrl.snapshot().state == OverlayState.STT_LISTENING, timeout=1.0)
    assert stt.is_listening()

    stt.emit_transcript("Restored after 50ms", is_final=True, detected_language="en")
    assert ctrl.on_text_area_clicked() is True
    assert ctrl.snapshot().state == OverlayState.STT_CLEARED_WAIT_PASTE

    _wait_until(
        lambda: ctrl.snapshot().state == OverlayState.STT_LISTENING
        and ctrl.snapshot().text == "Restored after 50ms",
        timeout=1.0,
    )
    ctrl.close_overlay()
    assert all(
        not (s.state == OverlayState.TTS_SPEAKING and stt.is_listening()) for s in snapshots
    )


def test_threaded_50ms_paste_within_window_cancels_restore() -> None:
    tts = MockTTSProvider()
    stt = MockSTTProvider()
    ctrl = OverlayController(
        tts=tts,
        stt=stt,
        idle_timeout_ms=50,
        timer_driver=ThreadingTimerDriver(),
    )
    ctrl.open_overlay()
    _wait_until(lambda: ctrl.snapshot().state == OverlayState.STT_LISTENING, timeout=1.0)
    stt.emit_transcript("Should be discarded", is_final=True)

    assert ctrl.on_text_area_clicked() is True
    assert ctrl.on_paste("Pasted before timeout.") is True
    time.sleep(0.12)

    snap = ctrl.snapshot()
    assert snap.state == OverlayState.TTS_SPEAKING
    assert snap.text == "Pasted before timeout."
    assert snap.text_source == TextSource.PASTED
    assert not stt.is_listening()
    ctrl.close_overlay()


def test_threaded_rlock_race_stress() -> None:
    tts = MockTTSProvider()
    stt = MockSTTProvider()
    ctrl = OverlayController(
        tts=tts,
        stt=stt,
        idle_timeout_ms=15,
        timer_driver=ThreadingTimerDriver(),
    )
    errors: list[BaseException] = []

    def invariant_listener(_snap: OverlaySnapshot) -> None:
        if tts.is_speaking() and stt.is_listening():
            errors.append(AssertionError("TTS and STT active concurrently"))

    ctrl.subscribe(invariant_listener)

    def worker(worker_id: int) -> None:
        try:
            for i in range(15):
                ctrl.open_overlay()
                time.sleep(0.005)
                if i % 3 == 0:
                    ctrl.on_paste(f"Worker {worker_id} item {i}")
                elif i % 3 == 1:
                    ctrl.clear_text()
                else:
                    ctrl.close_overlay()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    ctrl.close_overlay()
    time.sleep(0.03)

    assert not errors
    assert not (tts.is_speaking() and stt.is_listening())
