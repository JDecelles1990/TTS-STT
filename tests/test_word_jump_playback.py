"""Headless offscreen tests for double-click and Ctrl+Click word-jump TTS playback."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import time

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QMouseEvent, QTextCursor, QWheelEvent
from PySide6.QtWidgets import QApplication
import pytest

from core.models import OverlayState, TextSource
from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
from services.history_store import HistoryStore
from services.stt.mock_provider import MockSTTProvider
from services.tts.manager import DualTTSManager
from services.tts.mock_provider import MockTTSProvider
from ui.overlay_window import OverlayWindow
from ui.qt_bridge import OverlayQtBridge, QTimerDriver
from ui.reading_editor import ReadingEditor, snap_to_word_start
from ui.styles import HIGHLIGHT_COLOR


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["pytest-offscreen"])
    app.setQuitOnLastWindowClosed(False)
    return app


def _pump_events(rounds: int = 4) -> None:
    for _ in range(rounds):
        QCoreApplication.processEvents()


def _char_point(editor: ReadingEditor, char_idx: int) -> QPoint:
    cursor = QTextCursor(editor.document())
    cursor.setPosition(char_idx)
    rect = editor.cursorRect(cursor)
    return QPoint(rect.left() + 2, rect.center().y())


def _send_mouse(
    editor: ReadingEditor,
    event_type: QEvent.Type,
    pos: QPoint,
    *,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> None:
    pos_f = QPointF(float(pos.x()), float(pos.y()))
    ev = QMouseEvent(
        event_type,
        pos_f,
        pos_f,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        modifiers,
    )
    if event_type == QEvent.Type.MouseButtonDblClick:
        editor.mouseDoubleClickEvent(ev)
    else:
        editor.mousePressEvent(ev)


def _make_harness(
    tmp_path: Path,
    *,
    idle_timeout_ms: int = 5000,
    with_history: bool = False,
):
    settings_store = SettingsStore(path=tmp_path / "settings.json")
    settings = OverlaySettings()
    timer_driver = QTimerDriver()
    tts = MockTTSProvider()
    stt = MockSTTProvider()
    history = HistoryStore(db_path=tmp_path / "history.db") if with_history else None
    ctrl = OverlayController(
        tts=tts,
        stt=stt,
        idle_timeout_ms=idle_timeout_ms,
        timer_driver=timer_driver,
        history_logger=history,
    )
    bridge = OverlayQtBridge(ctrl)
    win = OverlayWindow(
        controller=ctrl,
        bridge=bridge,
        settings_store=settings_store,
        settings=settings,
    )
    return win, ctrl, tts, stt, bridge, timer_driver, history


def _count_history_rows(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return int(conn.execute("SELECT COUNT(*) FROM utterances").fetchone()[0])
    finally:
        conn.close()


def test_word_start_snapping_and_empty_text(qapp: QApplication, tmp_path: Path) -> None:
    assert snap_to_word_start("", 0) is None
    assert snap_to_word_start("   \t\n ", 2) is None
    sample = "Alpha   bravo charlie  "
    # Mid-word indices snap backward to the word start
    assert snap_to_word_start(sample, 2) == 0  # 'p' in Alpha
    assert snap_to_word_start(sample, 10) == 8  # 'a' in bravo
    assert snap_to_word_start(sample, 16) == 14  # 'a' in charlie
    # Trailing whitespace snaps to last word start
    assert snap_to_word_start(sample, len(sample)) == 14
    assert snap_to_word_start(sample, len(sample) - 1) == 14

    win, _ctrl, _tts, _stt, bridge, timer_driver, _ = _make_harness(tmp_path)
    try:
        win.summon(open_controller=True)
        _pump_events()
        assert win.editor.word_start_offset_at(QPoint(5, 5)) is None

        win.editor.setPlainText("Alpha bravo charlie")
        _pump_events()
        mid_bravo_pt = _char_point(win.editor, 8)  # inside "bravo" (starts at 6)
        assert win.editor.word_start_offset_at(mid_bravo_pt) == 6
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_double_click_jump_during_tts_paused_idle_and_zero_history_duplicates(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    win, ctrl, tts, _stt, bridge, timer_driver, history = _make_harness(
        tmp_path,
        with_history=True,
    )
    assert history is not None
    try:
        text = "First sentence here. Second target word appears next."
        win.summon(open_controller=True)
        _pump_events()

        assert ctrl.on_paste(text) is True
        _pump_events()
        assert len(tts.speak_calls) == 1
        history.flush(timeout=2.0)
        assert _count_history_rows(history.db_path) == 1

        jumped_offsets: list[int] = []
        win.editor.word_jump_requested.connect(jumped_offsets.append)

        # 1) Double-click mid-"target" during active TTS playback
        target_start = text.index("target")
        mid_target_pt = _char_point(win.editor, target_start + 3)
        _send_mouse(win.editor, QEvent.Type.MouseButtonPress, mid_target_pt)
        _send_mouse(win.editor, QEvent.Type.MouseButtonDblClick, mid_target_pt)
        _pump_events()

        assert jumped_offsets == [target_start]
        assert win.editor.textCursor().hasSelection() is False
        assert ctrl.snapshot().state == OverlayState.TTS_SPEAKING
        assert ctrl.current_char_offset == target_start
        assert tts.speak_calls[-1].text == text[target_start:]
        assert tts.speak_calls[-1].base_offset == target_start

        # Local boundary emitted by provider aligns to base_offset + local_start
        tts.emit_word_boundary(0, len("target"))
        _pump_events()
        selections = win.editor.extraSelections()
        assert len(selections) == 1
        assert selections[0].cursor.selectedText() == "target"
        assert selections[0].cursor.selectionStart() == target_start
        assert selections[0].format.background().color() == QColor(HIGHLIGHT_COLOR)

        # 2) Double-click while TTS is paused jumps and resumes from new word
        ctrl.toggle_play_pause()
        assert ctrl.snapshot().tts_paused is True
        appears_start = text.index("appears")
        appears_pt = _char_point(win.editor, appears_start + 2)
        _send_mouse(win.editor, QEvent.Type.MouseButtonPress, appears_pt)
        _send_mouse(win.editor, QEvent.Type.MouseButtonDblClick, appears_pt)
        _pump_events()
        assert ctrl.snapshot().tts_paused is False
        assert tts.speak_calls[-1].text == text[appears_start:]
        assert tts.speak_calls[-1].base_offset == appears_start

        # 3) Double-click while idle with pasted text starts playback at clicked word
        tts.complete()
        _pump_events()
        assert ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE
        second_start = text.index("Second")
        second_pt = _char_point(win.editor, second_start + 1)
        _send_mouse(win.editor, QEvent.Type.MouseButtonPress, second_pt)
        _send_mouse(win.editor, QEvent.Type.MouseButtonDblClick, second_pt)
        _pump_events()
        assert ctrl.snapshot().state == OverlayState.TTS_SPEAKING
        assert tts.speak_calls[-1].text == text[second_start:]
        assert tts.speak_calls[-1].base_offset == second_start

        # Zero duplicate or partial rows emitted to history.db
        history.flush(timeout=2.0)
        assert _count_history_rows(history.db_path) == 1
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        history.close()


def test_dual_tts_manager_forwards_base_offset_across_fallback(tmp_path: Path) -> None:
    primary = MockTTSProvider(engine_name="edge-tts")
    fallback = MockTTSProvider(engine_name="qt-tts")
    manager = DualTTSManager(primary=primary, fallback=fallback, preferred_engine="neural")
    ctrl = OverlayController(tts=manager, stt=MockSTTProvider())

    full_text = "Alpha bravo charlie delta"
    ctrl.on_paste(full_text)
    offset = full_text.index("charlie")
    assert ctrl.jump_to_offset(offset) is True
    assert primary.speak_calls[-1].text == "charlie delta"
    assert primary.speak_calls[-1].base_offset == offset

    # Simulate primary error -> automatic offline fallback keeps base_offset
    primary.fail("network down")
    assert fallback.is_speaking() is True
    assert fallback.speak_calls[-1].text == "charlie delta"
    assert fallback.speak_calls[-1].base_offset == offset


def test_click_to_clear_preserved_and_active_stt_ignores_jumps(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    win, ctrl, tts, stt, bridge, timer_driver, _ = _make_harness(
        tmp_path,
        idle_timeout_ms=60,
    )
    try:
        win.summon(open_controller=True)
        _pump_events()

        deadline = time.monotonic() + 1.5
        while ctrl.snapshot().state != OverlayState.STT_LISTENING and time.monotonic() < deadline:
            _pump_events(1)
            time.sleep(0.01)
        assert ctrl.snapshot().state == OverlayState.STT_LISTENING

        stt.emit_transcript("Dictated technical troubleshooting phrase", is_final=True, detected_language="en")
        _pump_events()

        jumped: list[int] = []
        win.editor.word_jump_requested.connect(jumped.append)

        # Active STT_LISTENING ignores both double-click and Ctrl+Click
        mid_pt = _char_point(win.editor, 12)
        _send_mouse(win.editor, QEvent.Type.MouseButtonDblClick, mid_pt)
        _send_mouse(
            win.editor,
            QEvent.Type.MouseButtonPress,
            mid_pt,
            modifiers=Qt.KeyboardModifier.ControlModifier,
        )
        _pump_events()
        assert jumped == []
        assert not tts.is_speaking()
        assert ctrl.snapshot().state == OverlayState.STT_LISTENING

        # Plain single-click on freshly dictated STT text triggers 5s click-to-clear stash
        _send_mouse(win.editor, QEvent.Type.MouseButtonPress, mid_pt)
        _pump_events()
        assert jumped == []
        assert ctrl.snapshot().state == OverlayState.STT_CLEARED_WAIT_PASTE
        assert ctrl.stashed_stt_text == "Dictated technical troubleshooting phrase"
        assert win.editor.toPlainText() == ""

        # Double-click while in STT_CLEARED_WAIT_PASTE is ignored
        _send_mouse(win.editor, QEvent.Type.MouseButtonDblClick, QPoint(10, 10))
        _pump_events()
        assert jumped == []

        # Expiry restores stashed text cleanly
        deadline = time.monotonic() + 1.5
        while (
            (
                ctrl.snapshot().state != OverlayState.STT_LISTENING
                or win.editor.toPlainText() != "Dictated technical troubleshooting phrase"
            )
            and time.monotonic() < deadline
        ):
            _pump_events(1)
            time.sleep(0.01)
        _pump_events()
        assert ctrl.snapshot().state == OverlayState.STT_LISTENING
        assert win.editor.toPlainText() == "Dictated technical troubleshooting phrase"
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_ctrl_click_jumps_on_freshly_dictated_text_without_clearing(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    win, ctrl, tts, stt, bridge, timer_driver, history = _make_harness(
        tmp_path,
        idle_timeout_ms=50,
        with_history=True,
    )
    assert history is not None
    try:
        win.summon(open_controller=True)
        _pump_events()

        deadline = time.monotonic() + 1.5
        while ctrl.snapshot().state != OverlayState.STT_LISTENING and time.monotonic() < deadline:
            _pump_events(1)
            time.sleep(0.01)

        dictated = "Check firewall rules on port 443"
        stt.emit_transcript(dictated, is_final=True, detected_language="en")
        _pump_events()

        # Pause STT into idle (e.g. via settings pause) leaving TextSource.STT displayed
        ctrl.pause_idle_countdown()
        _pump_events()
        assert ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE
        assert ctrl.snapshot().text_source == TextSource.STT

        jumped: list[int] = []
        win.editor.word_jump_requested.connect(jumped.append)

        rules_start = dictated.index("rules")
        rules_pt = _char_point(win.editor, rules_start + 2)
        _send_mouse(
            win.editor,
            QEvent.Type.MouseButtonPress,
            rules_pt,
            modifiers=Qt.KeyboardModifier.ControlModifier,
        )
        _pump_events()

        assert jumped == [rules_start]
        assert ctrl.stashed_stt_text == ""
        assert win.editor.toPlainText() == dictated
        assert ctrl.snapshot().state == OverlayState.TTS_SPEAKING
        assert tts.speak_calls[-1].text == dictated[rules_start:]
        assert tts.speak_calls[-1].base_offset == rules_start
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        history.close()


def test_word_jump_resets_user_scrolling_pause(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    win, ctrl, tts, _stt, bridge, timer_driver, _ = _make_harness(tmp_path)
    try:
        lines = [f"Line {i:02d} troubleshooting verification token{i}" for i in range(30)]
        full_text = "\n".join(lines)

        win.summon(open_controller=True)
        _pump_events()
        ctrl.on_paste(full_text)
        _pump_events()

        # Simulate manual wheel scroll during TTS -> sets _user_scrolling = True
        wheel_ev = QWheelEvent(
            QPointF(20.0, 20.0),
            QPointF(20.0, 20.0),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        win.editor.wheelEvent(wheel_ev)
        assert win.editor.user_scrolling is True

        # While _user_scrolling is True, highlight_word leaves cursor untouched
        cursor_before = win.editor.textCursor().position()
        tts.emit_word_boundary(0, 4)
        _pump_events()
        assert win.editor.textCursor().position() == cursor_before

        # Double-clicking a word resets _user_scrolling and tracks highlights again
        jump_start = full_text.index("token15")
        jump_pt = _char_point(win.editor, jump_start + 2)
        _send_mouse(win.editor, QEvent.Type.MouseButtonDblClick, jump_pt)
        _pump_events()

        assert win.editor.user_scrolling is False
        assert ctrl.current_char_offset == jump_start
        tts.emit_word_boundary(0, len("token15"))
        _pump_events()
        selections = win.editor.extraSelections()
        assert len(selections) == 1
        assert selections[0].cursor.selectedText() == "token15"
        assert win.editor.textCursor().position() == jump_start + len("token15")
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
