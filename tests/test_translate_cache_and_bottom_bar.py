"""Headless tests for SQLite translation caching, bottom toolbar layout, and word-jump cues."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import time
import uuid

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QTimer, Qt
from PySide6.QtGui import QEnterEvent, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication
import pytest

from core.models import OverlayState
from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
import main as app_main
from services.credentials import CredentialStore, InMemoryKeyringBackend
from services.history_store import HistoryStore
from services.stt.mock_provider import MockSTTProvider
from services.translate.base import MockTranslatorProvider
from services.translate.provider import TranslationManager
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


def _pump_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    QCoreApplication.processEvents()
    assert predicate()


def _make_window(
    tmp_path: Path,
    *,
    translator=None,
    history_enabled: bool = True,
    idle_timeout_ms: int = 5000,
    auto_speak_translation: bool = False,
):
    db_path = tmp_path / "history.db"
    history = HistoryStore(db_path=db_path, enabled=history_enabled)
    settings_store = SettingsStore(path=tmp_path / "settings.json")
    settings = OverlaySettings(
        auto_speak_translation=auto_speak_translation,
        history_logging_enabled=history_enabled,
    )
    timer_driver = QTimerDriver()
    tts = MockTTSProvider()
    stt = MockSTTProvider()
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
        translator=translator,
        history_store=history,
    )
    return win, ctrl, tts, stt, bridge, timer_driver, history


def _fetch_rows(db_path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM utterances ORDER BY id ASC").fetchall()
    finally:
        conn.close()


def test_translation_save_and_fts5_sync(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    en_text = "Network gateway unreachable on VLAN 20."
    fr_text = "Passerelle réseau inaccessible sur le VLAN 20."
    translator = MockTranslatorProvider(
        translations={(en_text, "fr-CA"): fr_text}
    )
    win, ctrl, _tts, _stt, bridge, timer_driver, history = _make_window(
        tmp_path,
        translator=translator,
    )
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()

        ctrl.on_paste(en_text)
        _pump_until(lambda: win.editor.toPlainText() == en_text)

        win.translate_btn.click()
        _pump_until(lambda: win.editor.toPlainText() == fr_text)
        history.flush(timeout=2.0)

        rows = _fetch_rows(history.db_path)
        assert len(rows) == 1
        assert rows[0]["raw_text"] == en_text
        assert rows[0]["translated_text"] == fr_text
        assert rows[0]["translate_provider"] == "mock"

        conn = sqlite3.connect(str(history.db_path))
        try:
            hits = conn.execute(
                "SELECT rowid FROM utterances_fts WHERE utterances_fts MATCH ?",
                ("reseau AND passerelle",),
            ).fetchall()
            assert [r[0] for r in hits] == [1]
        finally:
            conn.close()
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        history.close()


def test_translation_cache_hit_and_zero_provider_calls(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    en_text = "Restart the Windows Print Spooler service."
    fr_text = "Redémarrer le service Spouleur d'impression Windows."
    translator = MockTranslatorProvider(
        translations={(en_text, "fr-CA"): fr_text}
    )
    win, ctrl, _tts, _stt, bridge, timer_driver, history = _make_window(
        tmp_path,
        translator=translator,
    )
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()

        # First translation calls the provider once and persists
        ctrl.on_paste(en_text)
        _pump_until(lambda: win.editor.toPlainText() == en_text)
        win.translate_btn.click()
        _pump_until(lambda: win.editor.toPlainText() == fr_text)
        assert len(translator.calls) == 1
        history.flush(timeout=2.0)

        # Re-paste identical English text and translate again -> cache hit, 0 new provider calls
        ctrl.on_paste("  Restart the Windows Print Spooler service. ")
        _pump_until(lambda: "Print Spooler" in win.editor.toPlainText())
        win.translate_btn.click()
        _pump_until(lambda: win.editor.toPlainText() == fr_text)

        assert len(translator.calls) == 1
        assert ctrl.snapshot().status_notice == "Cached translation"
        history.flush(timeout=2.0)
        assert len(_fetch_rows(history.db_path)) == 1

        # TranslationManager also checks history_store cache directly
        vault = CredentialStore(backend=InMemoryKeyringBackend())
        manager = TranslationManager(
            credential_store=vault,
            provider_id="google_free",
            google_free_provider=translator,
            history_store=history,
        )
        cached_out = manager.translate(en_text, "en-CA", "fr-CA")
        assert cached_out == fr_text
        assert manager.last_provider_name == "cache"
        assert len(translator.calls) == 1
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        history.close()


def test_reverse_en_fr_cache_lookup(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    en_text = "DNS lookup timed out on primary domain controller."
    fr_text = "La résolution DNS a expiré sur le contrôleur de domaine principal."
    translator = MockTranslatorProvider(
        translations={(en_text, "fr-CA"): fr_text}
    )
    win, ctrl, _tts, _stt, bridge, timer_driver, history = _make_window(
        tmp_path,
        translator=translator,
    )
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()

        ctrl.on_paste(en_text)
        _pump_until(lambda: win.editor.toPlainText() == en_text)
        win.translate_btn.click()
        _pump_until(lambda: win.editor.toPlainText() == fr_text)
        assert len(translator.calls) == 1
        history.flush(timeout=2.0)

        # Toggle FR-CA back to EN -> resolves from reverse cache without calling provider
        win.translate_btn.click()
        _pump_until(lambda: win.editor.toPlainText() == en_text)
        assert len(translator.calls) == 1
        assert ctrl.snapshot().status_notice == "Cached translation"
        history.flush(timeout=2.0)
        assert len(_fetch_rows(history.db_path)) == 1

        # Also verify TranslationManager reverse lookup directly
        vault = CredentialStore(backend=InMemoryKeyringBackend())
        manager = TranslationManager(
            credential_store=vault,
            provider_id="google_free",
            google_free_provider=translator,
            history_store=history,
        )
        assert manager.translate(fr_text, "fr-CA", "en-CA") == en_text
        assert len(translator.calls) == 1
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        history.close()


def test_privacy_redacted_cache_bypass_and_demo_gates(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    # 1) Redacted secrets must never be served from or matched in cache
    secret_a = "Connect with password=TopSecretValueA123 on server"
    secret_b = "Connect with password=DifferentSecretB456 on server"
    db_path = tmp_path / "redacted_cache.db"
    store = HistoryStore(db_path=db_path)
    try:
        row_id = store.log_utterance(
            session_id=str(uuid.uuid4()),
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text=secret_a,
            translated_text="Connecter avec password=TopSecretValueA123 sur le serveur",
            translate_provider="mock",
        ).result(timeout=2.0)
        assert row_id == 1
        store.flush(timeout=2.0)

        assert store.lookup_cached_translation(secret_a, "en-CA", "fr-CA") is None
        assert store.lookup_cached_translation(secret_b, "en-CA", "fr-CA") is None
    finally:
        store.close()

    # 2) history_logging_enabled=False performs zero DB writes during translation
    paused_dir = tmp_path / "paused"
    paused_dir.mkdir()
    translator = MockTranslatorProvider(
        translations={("Check logs", "fr-CA"): "Vérifier les journaux"}
    )
    win, ctrl, _tts, _stt, bridge, timer_driver, history = _make_window(
        paused_dir,
        translator=translator,
        history_enabled=False,
    )
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()
        ctrl.on_paste("Check logs")
        _pump_until(lambda: win.editor.toPlainText() == "Check logs")
        win.translate_btn.click()
        _pump_until(lambda: win.editor.toPlainText() == "Vérifier les journaux")
        history.flush(timeout=2.0)
        assert _fetch_rows(history.db_path) == []
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        history.close()

    # 3) --demo mode creates no history.db file
    demo_dir = tmp_path / "demo_isolation"
    demo_dir.mkdir()
    QTimer.singleShot(80, qapp.quit)
    rc = app_main.main(
        [
            "--demo",
            "--speak",
            "Offline demo mode check",
            "--data-dir",
            str(demo_dir),
            "--server-name",
            f"TTS_STT_Demo_{uuid.uuid4().hex[:8]}",
        ]
    )
    assert rc == 0
    assert not (demo_dir / "history.db").exists()


def test_bottom_toolbar_layout_and_history_picker(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    win, ctrl, _tts, _stt, bridge, timer_driver, history = _make_window(tmp_path)
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()

        ctrl.on_paste("Checking bottom bar geometry and history picker.")
        _pump_until(lambda: "bottom bar" in win.editor.toPlainText())
        history.flush(timeout=2.0)

        editor_top = win.editor.mapTo(win, QPoint(0, 0)).y()
        toolbar_top = win.bottom_bar.mapTo(win, QPoint(0, 0)).y()
        assert editor_top < toolbar_top

        buttons = (
            win.language_pill,
            win.history_btn,
            win.translate_btn,
            win.copy_btn,
            win.clear_btn,
            win.speed_btn,
            win.play_pause_btn,
            win.engine_btn,
            win.settings_btn,
            win.close_btn,
        )
        for btn in buttons:
            assert btn.width() > 0
            assert btn.height() > 0
            assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus
            assert btn.x() >= 0
            assert btn.x() + btn.width() <= win.bottom_bar.width()

        menu = win.open_history_picker()
        QCoreApplication.processEvents()
        assert len(menu.actions()) == 1
        assert "Checking bottom bar" in menu.actions()[0].text()
        menu.close()
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        history.close()


def test_word_jump_tooltip_ctrl_hover_cursor_and_stt_click_to_clear(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    win, ctrl, _tts, stt, bridge, timer_driver, history = _make_window(
        tmp_path,
        idle_timeout_ms=50,
    )
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()

        assert "Double-click or Ctrl+Click" in win.editor.toolTip()
        assert win.editor.viewport().cursor().shape() == Qt.CursorShape.IBeamCursor

        # Empty box + Ctrl hover stays IBeamCursor
        win.editor.enterEvent(QEnterEvent(QPointF(10.0, 10.0), QPointF(10.0, 10.0), QPointF(10.0, 10.0)))
        win.editor.mouseMoveEvent(
            QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(12.0, 12.0),
                QPointF(12.0, 12.0),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.ControlModifier,
            )
        )
        assert win.editor.viewport().cursor().shape() == Qt.CursorShape.IBeamCursor

        # Non-empty pasted text shows hint and toggles PointingHandCursor only while Ctrl is held
        ctrl.on_paste("Select any word here to jump playback.")
        _pump_until(lambda: "Select any word" in win.editor.toPlainText())
        assert win.word_jump_hint.isHidden() is False

        win.editor.mouseMoveEvent(
            QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(15.0, 12.0),
                QPointF(15.0, 12.0),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert win.editor.viewport().cursor().shape() == Qt.CursorShape.IBeamCursor

        win.editor.keyPressEvent(
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Control, Qt.KeyboardModifier.ControlModifier)
        )
        assert win.editor.viewport().cursor().shape() == Qt.CursorShape.PointingHandCursor

        win.editor.keyReleaseEvent(
            QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_Control, Qt.KeyboardModifier.NoModifier)
        )
        assert win.editor.viewport().cursor().shape() == Qt.CursorShape.IBeamCursor

        # Leaving viewport resets cursor cleanly
        win.editor.keyPressEvent(
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Control, Qt.KeyboardModifier.ControlModifier)
        )
        assert win.editor.viewport().cursor().shape() == Qt.CursorShape.PointingHandCursor
        win.editor.leaveEvent(QEvent(QEvent.Type.Leave))
        assert win.editor.viewport().cursor().shape() == Qt.CursorShape.IBeamCursor

        # Active STT ignores Ctrl hover cursor and preserves 5s click-to-clear
        ctrl.clear_text()
        _pump_until(lambda: ctrl.snapshot().state == OverlayState.STT_LISTENING)
        stt.emit_transcript("Dictated diagnostic note", is_final=True, detected_language="en")
        _pump_until(lambda: win.editor.toPlainText() == "Dictated diagnostic note")
        assert win.word_jump_hint.isHidden() is True

        win.editor.enterEvent(QEnterEvent(QPointF(10.0, 10.0), QPointF(10.0, 10.0), QPointF(10.0, 10.0)))
        win.editor.mouseMoveEvent(
            QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(12.0, 12.0),
                QPointF(12.0, 12.0),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.ControlModifier,
            )
        )
        assert win.editor.viewport().cursor().shape() == Qt.CursorShape.IBeamCursor

        # Plain left-click triggers 5s click-to-clear stash untouched
        win.editor.mousePressEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(12.0, 12.0),
                QPointF(12.0, 12.0),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        QCoreApplication.processEvents()
        assert ctrl.snapshot().state == OverlayState.STT_CLEARED_WAIT_PASTE
        assert ctrl.stashed_stt_text == "Dictated diagnostic note"
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
        history.close()
