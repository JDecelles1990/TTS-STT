"""Offline mocked pytest coverage for local Ollama right-click actions and UI guardrails."""

from __future__ import annotations

import base64
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from PySide6.QtCore import QCoreApplication, QEvent, QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QKeyEvent, QMouseEvent, QTextCursor
from PySide6.QtWidgets import QApplication
import pytest

from core.models import OverlayState, TextSource
from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
from services.history_store import HistoryStore
from services.ollama_actions import (
    ACTIONS_BY_ID,
    ALL_ACTIONS,
    DEFAULT_OLLAMA_MODEL,
    NO_SELECTION_ACTIONS,
    OLLAMA_NUM_CTX,
    SELECTION_ACTIONS,
    TEXT_ONLY_SUFFIX,
    OllamaActionClient,
    OllamaClientError,
    normalize_qt_text,
)
from services.stt.mock_provider import MockSTTProvider
from services.tts.mock_provider import MockTTSProvider
from ui.ollama_preview_dialog import OllamaPreviewDialog
from ui.overlay_window import OverlayWindow
from ui.qt_bridge import OverlayQtBridge, QTimerDriver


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


def _pump_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    QCoreApplication.processEvents()
    assert predicate()


def _count_history_rows(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return int(conn.execute("SELECT COUNT(*) FROM utterances").fetchone()[0])
    finally:
        conn.close()


def _make_overlay_harness(
    tmp_path: Path,
    *,
    transport=None,
    with_history: bool = False,
    idle_timeout_ms: int = 5000,
):
    store = SettingsStore(path=tmp_path / "settings.json")
    cfg = OverlaySettings()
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
    client = OllamaActionClient(transport=transport)
    win = OverlayWindow(
        controller=ctrl,
        bridge=bridge,
        settings_store=store,
        settings=cfg,
        ollama_client=client,
    )
    return win, ctrl, tts, stt, bridge, timer_driver, history, client


def test_context_menu_switches_between_selection_and_no_selection_and_clipboard(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    clipboard.clear()

    win, _ctrl, _tts, _stt, bridge, timer_driver, _history, _client = _make_overlay_harness(
        tmp_path
    )
    try:
        win.summon(open_controller=True)
        _pump_events()
        win.editor.setPlainText("First line\nSecond line")
        _pump_events()

        # 1. No selection, empty clipboard: document actions present, clipboard actions omitted
        cursor = win.editor.textCursor()
        cursor.clearSelection()
        win.editor.setTextCursor(cursor)

        menu_empty_clip = win.ollama_controller.build_context_menu()
        action_ids = [a.data() for a in menu_empty_clip.actions() if a.data()]
        action_texts = [a.text() for a in menu_empty_clip.actions()]
        assert "Undo" in action_texts or any("Undo" in t for t in action_texts)
        assert any("Select All" in t for t in action_texts)
        assert action_ids == [
            "clean_full_dictation",
            "summarize_full_text",
            "translate_full_text",
        ]
        assert "clean_paste_clipboard" not in action_ids
        assert "explain_clipboard_image" not in action_ids

        # 2. No selection, clipboard has text
        clipboard.setText("   Copied email body\n-- \nSent from phone")
        menu_text_clip = win.ollama_controller.build_context_menu()
        action_ids = [a.data() for a in menu_text_clip.actions() if a.data()]
        assert action_ids == [
            "clean_full_dictation",
            "summarize_full_text",
            "translate_full_text",
            "clean_paste_clipboard",
        ]

        # 3. No selection, clipboard has non-null QImage
        img = QImage(12, 12, QImage.Format.Format_ARGB32)
        img.fill(QColor("#38BDF8"))
        clipboard.setImage(img)
        menu_img_clip = win.ollama_controller.build_context_menu()
        action_ids = [a.data() for a in menu_img_clip.actions() if a.data()]
        assert "explain_clipboard_image" in action_ids
        assert "clean_paste_clipboard" not in action_ids

        # 4. With selection: shows all 6 selection actions and hides no-selection actions
        cursor = win.editor.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
        win.editor.setTextCursor(cursor)

        menu_sel = win.ollama_controller.build_context_menu()
        sel_ids = [a.data() for a in menu_sel.actions() if a.data()]
        assert sel_ids == [spec.action_id for spec in SELECTION_ACTIONS]
        for spec in NO_SELECTION_ACTIONS:
            assert spec.action_id not in sel_ids
    finally:
        clipboard.clear()
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        _pump_events()


def test_right_click_does_not_trigger_click_to_clear_or_word_jump(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    win, ctrl, _tts, stt, bridge, timer_driver, _history, _client = _make_overlay_harness(
        tmp_path,
        idle_timeout_ms=50,
    )
    try:
        win.summon(open_controller=True)
        _pump_until(lambda: ctrl.snapshot().state == OverlayState.STT_LISTENING)
        stt.emit_transcript("Dictated alpha bravo charlie", is_final=True)
        _pump_until(lambda: win.editor.toPlainText() == "Dictated alpha bravo charlie")

        # Stop STT while keeping TextSource.STT active
        ctrl.pause_idle_countdown()
        _pump_events()
        assert ctrl.snapshot().text_source == TextSource.STT

        stt_clear_signals: list[bool] = []
        word_jumps: list[int] = []
        win.editor.stt_click_to_clear.connect(lambda: stt_clear_signals.append(True))
        win.editor.word_jump_requested.connect(word_jumps.append)

        # Right-click press inside viewport
        pos = QPointF(16.0, 14.0)
        right_ev = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            pos,
            pos,
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.editor.mousePressEvent(right_ev)
        win.editor.customContextMenuRequested.emit(pos.toPoint())
        _pump_events()

        assert stt_clear_signals == []
        assert word_jumps == []
        assert ctrl.stashed_stt_text == ""
        assert ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE
        assert win.editor.toPlainText() == "Dictated alpha bravo charlie"
        assert win.ollama_controller.active_menu is not None
        win.ollama_controller.active_menu.close()
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        _pump_events()


def test_ollama_payload_contract_and_qt_paragraph_normalization() -> None:
    captured: list[tuple[str, dict[str, Any] | None, float]] = []

    def fake_transport(url: str, payload: dict[str, Any] | None, timeout_s: float):
        captured.append((url, payload, timeout_s))
        if url.endswith("/api/tags"):
            return {"models": [{"name": "qwen3.5:4b"}]}
        return {"message": {"role": "assistant", "content": "  Cleaned output\nLine two  "}}

    client = OllamaActionClient(transport=fake_transport)
    assert client.list_models() == ["qwen3.5:4b"]
    assert captured[0][0] == "http://127.0.0.1:11434/api/tags"
    assert captured[0][1] is None

    for spec in ALL_ACTIONS:
        assert spec.system_prompt.endswith(TEXT_ONLY_SUFFIX)

    spec = ACTIONS_BY_ID["clean_dictation"]
    result = client.run_action(spec, "um hello\u2029uh world\r\nnext")
    assert result == "Cleaned output\nLine two"

    url, payload, _timeout = captured[1]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert "/v1/chat/completions" not in url
    assert payload is not None
    assert payload["model"] == DEFAULT_OLLAMA_MODEL
    assert payload["think"] is False
    assert payload["stream"] is False
    assert payload["options"]["num_ctx"] == OLLAMA_NUM_CTX
    assert payload["options"]["temperature"] == spec.temperature
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][0]["content"] == spec.system_prompt
    assert payload["messages"][1]["role"] == "user"
    assert payload["messages"][1]["content"] == "um hello\nuh world\nnext"
    assert "\u2029" not in payload["messages"][1]["content"]
    assert normalize_qt_text("a\u2029b\r\nc") == "a\nb\nc"


def test_clipboard_screenshot_triage_encodes_png_base64_in_user_images(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    captured: list[tuple[str, dict[str, Any] | None]] = []

    def fake_transport(url: str, payload: dict[str, Any] | None, _timeout: float):
        captured.append((url, payload))
        return {"message": {"role": "assistant", "content": "Screenshot shows a blue test tile."}}

    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    img = QImage(16, 16, QImage.Format.Format_ARGB32)
    img.fill(QColor("#38BDF8"))
    clipboard.setImage(img)

    win, _ctrl, _tts, _stt, bridge, timer_driver, _history, _client = _make_overlay_harness(
        tmp_path,
        transport=fake_transport,
    )
    try:
        win.summon(open_controller=True)
        _pump_events()
        req_id = win.ollama_controller.trigger_action(ACTIONS_BY_ID["explain_clipboard_image"])
        assert req_id is not None

        _pump_until(lambda: win.ollama_controller.active_dialog is not None)
        dialog = win.ollama_controller.active_dialog
        assert isinstance(dialog, OllamaPreviewDialog)
        assert dialog.output_text() == "Screenshot shows a blue test tile."

        assert len(captured) == 1
        url, payload = captured[0]
        assert url == "http://127.0.0.1:11434/api/chat"
        assert payload is not None
        images = payload["messages"][1]["images"]
        assert isinstance(images, list) and len(images) == 1
        decoded = base64.b64decode(images[0])
        assert decoded.startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        clipboard.clear()
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        _pump_events()


def test_replace_and_insert_below_undo_cleanly_in_single_ctrl_z(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    responses: dict[str, str] = {
        "clean_dictation": "Alpha clean",
        "clean_full_dictation": "Full document cleaned.",
        "summarize_bullets": "- Bullet one\n- Bullet two",
        "clean_paste_clipboard": "Cleaned clipboard text",
    }

    def fake_transport(_url: str, payload: dict[str, Any] | None, _timeout: float):
        assert payload is not None
        sys_prompt = payload["messages"][0]["content"]
        for aid, text in responses.items():
            if ACTIONS_BY_ID[aid].system_prompt == sys_prompt:
                return {"message": {"role": "assistant", "content": text}}
        return {"message": {"role": "assistant", "content": "Fallback"}}

    win, _ctrl, _tts, _stt, bridge, timer_driver, _history, _client = _make_overlay_harness(
        tmp_path,
        transport=fake_transport,
    )
    try:
        win.summon(open_controller=True)
        _pump_events()

        # 1. Selection replace + single undo
        original_doc = "um alpha messy.\nSecond sentence stays."
        win.editor.setPlainText(original_doc)
        _pump_events()

        cursor = win.editor.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(15, QTextCursor.MoveMode.KeepAnchor)
        win.editor.setTextCursor(cursor)

        win.ollama_controller.trigger_action(ACTIONS_BY_ID["clean_dictation"])
        _pump_until(lambda: win.editor.toPlainText() == "Alpha clean\nSecond sentence stays.")

        win.editor.undo()
        _pump_events()
        assert win.editor.toPlainText() == original_doc

        # 2. Full document replace + single undo
        win.ollama_controller.trigger_action(ACTIONS_BY_ID["clean_full_dictation"])
        _pump_until(lambda: win.editor.toPlainText() == "Full document cleaned.")

        win.editor.undo()
        _pump_events()
        assert win.editor.toPlainText() == original_doc

        # 3. Insert below selection + single undo
        cursor = win.editor.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(15, QTextCursor.MoveMode.KeepAnchor)
        win.editor.setTextCursor(cursor)

        win.ollama_controller.trigger_action(ACTIONS_BY_ID["summarize_bullets"])
        _pump_until(lambda: "- Bullet one\n- Bullet two" in win.editor.toPlainText())
        assert (
            win.editor.toPlainText()
            == "um alpha messy.\n\n- Bullet one\n- Bullet two\nSecond sentence stays."
        )

        win.editor.undo()
        _pump_events()
        assert win.editor.toPlainText() == original_doc

        # 4. Clean & Paste Clipboard insert_at_cursor + single undo
        clipboard = QGuiApplication.clipboard()
        assert clipboard is not None
        clipboard.setText("Dirty clipboard\n-- \nSignature")
        cursor = win.editor.textCursor()
        cursor.setPosition(len(original_doc))
        win.editor.setTextCursor(cursor)

        win.ollama_controller.trigger_action(ACTIONS_BY_ID["clean_paste_clipboard"])
        _pump_until(lambda: "Cleaned clipboard text" in win.editor.toPlainText())
        assert win.editor.toPlainText() == original_doc + "Cleaned clipboard text"

        win.editor.undo()
        _pump_events()
        assert win.editor.toPlainText() == original_doc
        clipboard.clear()
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        _pump_events()


def test_stale_edit_and_midflight_stt_route_to_preview_with_zero_history_writes(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    gate = threading.Event()

    def slow_transport(_url: str, _payload: dict[str, Any] | None, _timeout: float):
        gate.wait(timeout=2.0)
        return {"message": {"role": "assistant", "content": "Cleaned mid-flight output"}}

    win, ctrl, _tts, stt, bridge, timer_driver, history, _client = _make_overlay_harness(
        tmp_path,
        transport=slow_transport,
        with_history=True,
        idle_timeout_ms=50,
    )
    assert history is not None
    db_path = tmp_path / "history.db"
    try:
        win.summon(open_controller=True)
        _pump_events()
        win.editor.setPlainText("Initial draft text")
        _pump_events()

        # Case A: User edits mid-flight while replace action runs
        gate.clear()
        win.ollama_controller.trigger_action(ACTIONS_BY_ID["clean_full_dictation"])
        _pump_events()
        win.editor.setPlainText("User edited mid-flight!")
        _pump_events()
        gate.set()

        _pump_until(lambda: win.ollama_controller.active_dialog is not None)
        dialog = win.ollama_controller.active_dialog
        assert dialog is not None
        assert win.editor.toPlainText() == "User edited mid-flight!"
        assert dialog.output_text() == "Cleaned mid-flight output"
        assert dialog.notice_label.isVisible() is True
        assert dialog.replace_btn.isEnabled() is False
        dialog.close()
        _pump_events()

        # Case B: Preview-only action creates zero history.db rows
        gate.clear()
        win.ollama_controller.trigger_action(ACTIONS_BY_ID["summarize_full_text"])
        gate.set()
        _pump_until(
            lambda: win.ollama_controller.active_dialog is not None
            and win.ollama_controller.active_dialog.isVisible()
        )
        assert _count_history_rows(db_path) == 0
        win.ollama_controller.active_dialog.close()
        _pump_events()

        # Case C: Mid-flight Whisper STT append causes stale fallback to preview without corrupting
        ctrl.clear_text()
        _pump_until(lambda: ctrl.snapshot().state == OverlayState.STT_LISTENING)
        stt.emit_transcript("Dictated start", is_final=True)
        _pump_until(lambda: win.editor.toPlainText() == "Dictated start")

        gate.clear()
        win.ollama_controller.trigger_action(ACTIONS_BY_ID["clean_full_dictation"])
        _pump_events()
        stt.emit_transcript("and more words", is_final=True)
        _pump_until(lambda: win.editor.toPlainText() == "Dictated start and more words")
        gate.set()

        _pump_until(
            lambda: win.ollama_controller.active_dialog is not None
            and win.ollama_controller.active_dialog.isVisible()
        )
        assert win.editor.toPlainText() == "Dictated start and more words"
        assert win.ollama_controller.active_dialog.notice_label.isVisible() is True
        assert _count_history_rows(db_path) == 0
    finally:
        gate.set()
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        _pump_events()


def test_offline_ollama_error_reports_status_without_altering_audio_state_or_history(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    def offline_transport(_url: str, _payload: dict[str, Any] | None, _timeout: float):
        raise OllamaClientError("Ollama offline")

    win, ctrl, _tts, _stt, bridge, timer_driver, history, _client = _make_overlay_harness(
        tmp_path,
        transport=offline_transport,
        with_history=True,
    )
    assert history is not None
    db_path = tmp_path / "history.db"
    try:
        win.summon(open_controller=True)
        _pump_events()
        ctrl.on_paste("Active TTS reading text", force_replace=True)
        _pump_until(lambda: ctrl.snapshot().state == OverlayState.TTS_SPEAKING)
        rows_before = _count_history_rows(db_path)

        win.ollama_controller.trigger_action(ACTIONS_BY_ID["summarize_full_text"])
        _pump_until(lambda: "Ollama offline" in ctrl.snapshot().status_notice)

        snap = ctrl.snapshot()
        assert snap.state == OverlayState.TTS_SPEAKING
        assert win.editor.toPlainText() == "Active TTS reading text"
        assert _count_history_rows(db_path) == rows_before
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        _pump_events()


def test_preview_dialog_stays_on_top_and_speak_result_respects_mutual_exclusion(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    def fake_transport(_url: str, _payload: dict[str, Any] | None, _timeout: float):
        return {"message": {"role": "assistant", "content": "Bonjour le Canada"}}

    win, ctrl, tts, stt, bridge, timer_driver, _history, _client = _make_overlay_harness(
        tmp_path,
        transport=fake_transport,
        idle_timeout_ms=50,
    )
    try:
        win.summon(open_controller=True)
        _pump_until(lambda: ctrl.snapshot().state == OverlayState.STT_LISTENING)
        stt.emit_transcript("Hello Canada", is_final=True)
        _pump_until(lambda: win.editor.toPlainText() == "Hello Canada")

        win.ollama_controller.trigger_action(ACTIONS_BY_ID["translate_full_text"])
        _pump_until(lambda: win.ollama_controller.active_dialog is not None)
        dialog = win.ollama_controller.active_dialog
        assert dialog is not None
        assert bool(dialog.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)

        # Clicking Speak Result routes through OverlayController and stops STT before TTS
        dialog.speak_btn.click()
        _pump_until(lambda: ctrl.snapshot().state == OverlayState.TTS_SPEAKING)
        assert stt.is_listening() is False
        assert tts.is_speaking() is True
        assert ctrl.snapshot().text == "Bonjour le Canada"

        # Esc on preview dialog closes only the dialog, not the parent overlay
        esc_event = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_Escape,
            Qt.KeyboardModifier.NoModifier,
        )
        QCoreApplication.sendEvent(dialog, esc_event)
        _pump_events()
        assert dialog.isVisible() is False
        assert win.isVisible() is True
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        _pump_events()
