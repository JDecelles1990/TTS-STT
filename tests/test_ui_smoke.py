"""Headless offscreen PySide6 smoke tests for Phase 2 UI, settings, bridge, and IPC."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import threading
import time
import uuid

from PySide6.QtCore import QByteArray, QCoreApplication, QEvent, QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QMouseEvent
from PySide6.QtNetwork import QLocalSocket
from PySide6.QtWidgets import QApplication
import pytest

from core.models import OverlayState, TextSource
from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
from platform_win.ipc import SingleInstanceIPC
from services.stt.mock_provider import MockSTTProvider
from services.tts.mock_provider import MockTTSProvider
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


def test_core_package_has_zero_pyside6_ast_imports() -> None:
    core_dir = Path(__file__).resolve().parent.parent / "core"
    py_files = sorted(core_dir.glob("*.py"))
    assert py_files
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6"), py_file.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PySide6"), py_file.name


def test_settings_store_roundtrip_and_corrupt_fallback(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "settings.json"
    store = SettingsStore(path=path)

    # Missing file returns defaults
    defaults = store.load()
    assert defaults.replace_on_paste is True
    assert defaults.speed == 1.0
    assert defaults.language_mode == "auto"
    assert defaults.en_voice == "en-CA-ClaraNeural"
    assert defaults.fr_voice == "fr-CA-SylvieNeural"
    assert defaults.whisper_model == "base.en"
    assert defaults.stt_audio_source == "system_loopback"

    custom = OverlaySettings(
        replace_on_paste=False,
        speed=1.5,
        language_mode="fr-CA",
        tts_engine="offline",
        en_voice="en-CA-LiamNeural",
        fr_voice="fr-CA-JeanNeural",
        whisper_model="medium",
        stt_audio_source="microphone",
        stt_device_name="USB Mic",
        font_size_compact=22,
        hotkey_auto_paste=True,
        window_x=120,
        window_y=80,
        window_width=740,
        window_height=260,
    )
    store.save(custom)
    loaded = store.load()
    assert loaded == custom

    # Corrupt JSON falls back cleanly to defaults
    path.write_text("{not valid json", encoding="utf-8")
    fallback = store.load()
    assert fallback == OverlaySettings()


def test_qtimer_driver_cross_thread_schedule_runs_on_main_thread(qapp: QApplication) -> None:
    driver = QTimerDriver()
    main_thread = qapp.thread()
    fired_threads: list[object] = []
    done = threading.Event()

    def worker() -> None:
        handle = driver.schedule(
            15,
            lambda: (fired_threads.append(QCoreApplication.instance().thread()), done.set()),
        )
        # Schedule and immediately cancel a second handle from the worker thread
        cancelled_handle = driver.schedule(15, lambda: fired_threads.append("cancelled"))
        driver.cancel(cancelled_handle)
        assert isinstance(handle, int)

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=2.0)

    deadline = time.monotonic() + 1.5
    while not done.is_set() and time.monotonic() < deadline:
        _pump_events(1)
        time.sleep(0.01)

    _pump_events(4)
    driver.cleanup()
    assert fired_threads == [main_thread]


def _make_window(
    tmp_path: Path,
    *,
    settings: OverlaySettings | None = None,
    idle_timeout_ms: int = 5000,
) -> tuple[OverlayWindow, OverlayController, MockTTSProvider, MockSTTProvider, OverlayQtBridge, QTimerDriver]:
    store = SettingsStore(path=tmp_path / "settings.json")
    cfg = settings or OverlaySettings()
    timer_driver = QTimerDriver()
    tts = MockTTSProvider()
    stt = MockSTTProvider()
    ctrl = OverlayController(
        tts=tts,
        stt=stt,
        idle_timeout_ms=idle_timeout_ms,
        replace_on_paste=cfg.replace_on_paste,
        initial_speed=cfg.speed,
        initial_language_mode=cfg.language_mode,
        timer_driver=timer_driver,
    )
    bridge = OverlayQtBridge(ctrl)
    win = OverlayWindow(controller=ctrl, bridge=bridge, settings_store=store, settings=cfg)
    return win, ctrl, tts, stt, bridge, timer_driver


def test_reading_editor_paste_highlight_and_stt_click_retains_focus(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    win, ctrl, tts, stt, bridge, timer_driver = _make_window(tmp_path)
    try:
        win.summon(open_controller=True)
        _pump_events()

        # Blank paste is ignored
        blank_mime = QMimeData()
        blank_mime.setText("   \n\t ")
        win.editor.insertFromMimeData(blank_mime)
        _pump_events()
        assert ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE

        # HTML mime pastes strictly plain text and triggers TTS
        html_mime = QMimeData()
        html_mime.setHtml("<b>Bonjour</b> <i>Montréal</i>")
        html_mime.setText("Bonjour Montréal")
        win.editor.insertFromMimeData(html_mime)
        _pump_events()

        snap = ctrl.snapshot()
        assert snap.state == OverlayState.TTS_SPEAKING
        assert snap.detected_language == "fr-CA"
        assert win.editor.toPlainText() == "Bonjour Montréal"

        # Live word highlight uses #4D38BDF8 ExtraSelection
        tts.emit_word_boundary(8, 8)
        _pump_events()
        selections = win.editor.extraSelections()
        assert len(selections) == 1
        assert selections[0].format.background().color() == QColor("#4D38BDF8")

        tts.complete()
        _pump_events()
        assert win.editor.extraSelections() == []

        # Transition via clear + 50ms timeout into STT_LISTENING, then click-to-clear
        ctrl._idle_timeout_ms = 50
        ctrl.clear_text()
        _pump_events()
        assert win.countdown_bar.isVisible() is True

        deadline = time.monotonic() + 1.5
        while ctrl.snapshot().state != OverlayState.STT_LISTENING and time.monotonic() < deadline:
            _pump_events(1)
            time.sleep(0.01)
        assert ctrl.snapshot().state == OverlayState.STT_LISTENING

        stt.emit_transcript("Dictated note for replacement", is_final=True, detected_language="en")
        _pump_events()
        assert win.editor.toPlainText() == "Dictated note for replacement"

        win.editor.setFocus()
        _pump_events()
        click_event = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(10.0, 10.0),
            QPointF(10.0, 10.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.editor.mousePressEvent(click_event)
        _pump_events()

        assert ctrl.snapshot().state == OverlayState.STT_CLEARED_WAIT_PASTE
        assert ctrl.snapshot().text_source == TextSource.NONE
        assert win.editor.toPlainText() == ""
        assert win.countdown_bar.isVisible() is True
        assert win.focusWidget() is win.editor
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_overlay_window_controls_copy_and_offscreen_geometry_fallback(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    off_screen_cfg = OverlaySettings(
        window_x=99999,
        window_y=99999,
        window_width=640,
        window_height=200,
    )
    win, ctrl, _tts, stt, bridge, timer_driver = _make_window(tmp_path, settings=off_screen_cfg)
    try:
        # Saved coordinates far off-screen must fall back onto an available screen
        primary = QGuiApplication.primaryScreen()
        assert primary is not None
        assert win.geometry().intersects(primary.availableGeometry())
        assert not hasattr(win, "fullscreen_btn")
        assert not hasattr(win, "toggle_fullscreen")

        # Top-bar controls must never steal focus from ReadingEditor
        for btn in (
            win.language_pill,
            win.translate_btn,
            win.copy_btn,
            win.clear_btn,
            win.speed_btn,
            win.play_pause_btn,
            win.engine_btn,
            win.settings_btn,
            win.close_btn,
        ):
            assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus

        win.summon(open_controller=True)
        _pump_events()
        assert win.isVisible() is True
        assert win.countdown_bar.isVisible() is True

        # Cycle language pill
        win.language_pill.click()
        _pump_events()
        assert win.language_pill.text() == "👄 EN"

        # Cycle speed pill
        win.speed_btn.click()
        _pump_events()
        assert win.speed_btn.text() == "1.25x"
        assert win.editor.font_size_px == 20

        # Copy during STT_LISTENING copies text without triggering click-to-clear
        ctrl._idle_timeout_ms = 40
        ctrl.clear_text()
        deadline = time.monotonic() + 1.5
        while ctrl.snapshot().state != OverlayState.STT_LISTENING and time.monotonic() < deadline:
            _pump_events(1)
            time.sleep(0.01)
        stt.emit_transcript("Keep listening text", is_final=True)
        _pump_events()

        win.copy_btn.click()
        _pump_events()
        assert QGuiApplication.clipboard().text() == "Keep listening text"
        assert ctrl.snapshot().state == OverlayState.STT_LISTENING

        # Hide to tray (same action as Esc / Close)
        win.hide_to_tray()
        _pump_events()
        assert win.isVisible() is False
        assert stt.is_listening() is False
    finally:
        bridge.detach()
        timer_driver.cleanup()


def test_single_instance_ipc_speaks_external_and_handles_partial_chunks(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    server_name = f"TTS_STT_Test_{uuid.uuid4().hex[:8]}"
    win, ctrl, tts, _stt, bridge, timer_driver = _make_window(tmp_path)
    ipc = SingleInstanceIPC(server_name=server_name)
    received: list[dict] = []

    def on_command(payload: dict) -> None:
        received.append(payload)
        if payload.get("cmd") == "speak":
            text = str(payload.get("text", ""))
            win.summon(open_controller=False)
            ctrl.speak_external(text)

    try:
        assert ipc.start_server(on_command) is True

        # 1) Standard client send_command
        client = SingleInstanceIPC(server_name=server_name)
        assert client.send_command({"cmd": "speak", "text": "Bonjour le monde"}) is True
        _pump_events(6)

        snap = ctrl.snapshot()
        assert snap.state == OverlayState.TTS_SPEAKING
        assert snap.detected_language == "fr-CA"
        assert snap.text == "Bonjour le monde"
        assert tts.speak_calls[-1].language == "fr-CA"

        # 2) Partial readyRead chunk framing across two writes
        raw_sock = QLocalSocket()
        raw_sock.connectToServer(server_name)
        assert raw_sock.waitForConnected(500)
        msg = (json.dumps({"cmd": "speak", "text": "Good morning everyone"}) + "\n").encode("utf-8")
        split = len(msg) // 2
        raw_sock.write(QByteArray(msg[:split]))
        raw_sock.flush()
        raw_sock.waitForBytesWritten(300)
        _pump_events(3)
        # Second half completes the newline-framed JSON message
        raw_sock.write(QByteArray(msg[split:]))
        raw_sock.flush()
        raw_sock.waitForBytesWritten(300)
        raw_sock.disconnectFromServer()
        _pump_events(8)

        assert len(received) == 2
        assert ctrl.snapshot().text == "Good morning everyone"
        assert ctrl.snapshot().detected_language == "en-CA"
    finally:
        ipc.stop()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
