"""Headless tests for SQLite WAL + FTS5 utterance logging, redaction, and privacy."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import time
import uuid

from PySide6.QtCore import QCoreApplication, QTimer
from PySide6.QtWidgets import QApplication
import pytest

from core.models import OverlayState
from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
import main as app_main
from services.history_store import (
    SCHEMA_VERSION,
    HistoryStore,
    compute_content_hash,
    resolve_data_dir,
)
from services.redaction import REDACTED_PLACEHOLDER, redact_secrets
from services.stt.mock_provider import MockSTTProvider
from services.translate.base import MockTranslatorProvider
from services.tts.mock_provider import MockTTSProvider
from tests.fakes import FakeTimerDriver
from ui.overlay_window import OverlayWindow
from ui.qt_bridge import OverlayQtBridge, QTimerDriver
from ui.tray_manager import TrayManager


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


def _fetch_rows(db_path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM utterances ORDER BY id ASC").fetchall()
    finally:
        conn.close()


def test_schema_pragmas_version_idempotent_reinit_and_data_dir_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "nested" / "history.db"
    sid = str(uuid.uuid4())

    store = HistoryStore(db_path=db_path)
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            # Verify persisted schema objects, user_version, and WAL mode
            journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            user_ver = conn.execute("PRAGMA user_version;").fetchone()[0]
            assert str(journal).lower() == "wal"
            assert int(user_ver) == SCHEMA_VERSION

            cols = [row[1] for row in conn.execute("PRAGMA table_info(utterances);").fetchall()]
            assert cols == [
                "id",
                "created_at",
                "session_id",
                "source",
                "locale",
                "engine",
                "raw_text",
                "translated_text",
                "translate_provider",
                "content_hash",
                "char_count",
                "duration_ms",
                "was_redacted",
            ]

            indexes = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='utterances'"
                ).fetchall()
            }
            assert {"idx_utterances_created_at", "idx_utterances_hash"}.issubset(indexes)

            triggers = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='utterances'"
                ).fetchall()
            }
            assert {"utterances_ai", "utterances_ad", "utterances_au"}.issubset(triggers)
        finally:
            conn.close()

        # Verify each HistoryStore connection sets WAL, foreign_keys=ON, busy_timeout=5000
        def _probe_pragmas(writer_conn: sqlite3.Connection) -> tuple[str, int, int]:
            jm = str(writer_conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            fk = int(writer_conn.execute("PRAGMA foreign_keys;").fetchone()[0])
            bt = int(writer_conn.execute("PRAGMA busy_timeout;").fetchone()[0])
            return jm, fk, bt

        opened = store._open_connection()  # noqa: SLF001
        try:
            assert _probe_pragmas(opened) == ("wal", 1, 5000)
        finally:
            opened.close()

        row_id = store.log_utterance(
            session_id=sid,
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text="DNS resolver cache flushed on DC01.",
        ).result(timeout=2.0)
        assert row_id == 1
        store.flush(timeout=2.0)
    finally:
        store.close()

    # Re-opening on existing DB must be idempotent and preserve existing rows
    reopened = HistoryStore(db_path=db_path)
    try:
        rows = _fetch_rows(db_path)
        assert len(rows) == 1
        assert rows[0]["raw_text"] == "DNS resolver cache flushed on DC01."
        conn = sqlite3.connect(str(db_path))
        try:
            assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == SCHEMA_VERSION
        finally:
            conn.close()
    finally:
        reopened.close()

    # Data dir precedence: CLI --data-dir > TTS_STT_DATA_DIR > LOCALAPPDATA
    cli_dir = tmp_path / "cli_dir"
    env_dir = tmp_path / "env_dir"
    local_dir = tmp_path / "local_app"
    monkeypatch.setenv("LOCALAPPDATA", str(local_dir))
    monkeypatch.setenv("TTS_STT_DATA_DIR", str(env_dir))
    assert resolve_data_dir(cli_dir) == cli_dir
    assert resolve_data_dir(None) == env_dir
    monkeypatch.delenv("TTS_STT_DATA_DIR")
    assert resolve_data_dir(None) == local_dir / "TTS-STT"


def test_bilingual_fts5_diacritics_and_delete_cleanup(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    sid = str(uuid.uuid4())
    store = HistoryStore(db_path=db_path)
    try:
        id_en = store.log_utterance(
            session_id=sid,
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text="Exchange Online autodiscover certificate expired.",
        ).result(timeout=2.0)
        id_fr = store.log_utterance(
            session_id=sid,
            source="stt_dictation",
            locale="fr-CA",
            engine="faster-whisper",
            raw_text="Échec de connexion réseau à Montréal — serveur DNS saturé.",
            duration_ms=2150,
        ).result(timeout=2.0)
        assert id_en is not None and id_fr is not None and id_fr > id_en

        store.update_translation(
            id_fr,
            translated_text="Network connection failure in Montreal — DNS server saturated.",
            translate_provider="google_free",
        ).result(timeout=2.0)
        store.flush(timeout=2.0)

        conn = sqlite3.connect(str(db_path))
        try:
            # French unaccented query matches accented French via remove_diacritics 2
            fr_hits = conn.execute(
                """
                SELECT u.id FROM utterances u
                JOIN utterances_fts f ON f.rowid = u.id
                WHERE utterances_fts MATCH ?
                """,
                ("reseau AND Montreal AND echec",),
            ).fetchall()
            assert [r[0] for r in fr_hits] == [id_fr]

            # Translated text is also indexed in FTS5
            tr_hits = conn.execute(
                """
                SELECT u.id FROM utterances u
                JOIN utterances_fts f ON f.rowid = u.id
                WHERE utterances_fts MATCH ?
                """,
                ("saturated",),
            ).fetchall()
            assert [r[0] for r in tr_hits] == [id_fr]

            # Delete latest row and confirm FTS5 cleanup + integrity
            deleted = store.forget_last().result(timeout=2.0)
            assert deleted == id_fr
            store.flush(timeout=2.0)

            after_del_hits = conn.execute(
                "SELECT rowid FROM utterances_fts WHERE utterances_fts MATCH ?",
                ("Montreal",),
            ).fetchall()
            assert after_del_hits == []

            en_hits = conn.execute(
                "SELECT rowid FROM utterances_fts WHERE utterances_fts MATCH ?",
                ("autodiscover",),
            ).fetchall()
            assert [r[0] for r in en_hits] == [id_en]

            conn.execute(
                "INSERT INTO utterances_fts(utterances_fts) VALUES('integrity-check');"
            )
        finally:
            conn.close()
    finally:
        store.close()


def test_redaction_masks_secrets_and_preserves_benign_it_text(tmp_path: Path) -> None:
    fake_jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkFkbWluIn0."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    fake_aws = "AKIAIOSFODNN7EXAMPLE"
    fake_gcp = "AIzaSyD-9xYz1234567890abcdefghijklmnopqrs"
    fake_high_entropy = "K9mP4xQ7vL2nR8wZ5tB3yF6hJ1cN0dG4"

    secret_samples = [
        f"Authorization: Bearer {fake_jwt}",
        f"JWT token: {fake_jwt}",
        "sql_password=Sup3rS3cret!Pass; pwd=AnotherSecret99",
        "client_secret: my-client-secret-value-42",
        "apikey=my_test_api_key_value_9988 token=tok_abc123xyz789",
        f"AWS key {fake_aws} and Google key {fake_gcp}",
        "DefaultEndpointsProtocol=https;AccountName=contoso;AccountKey=abcDEF1234567890+/==;",
        f"Rotated credential {fake_high_entropy} on firewall",
    ]

    db_path = tmp_path / "history.db"
    sid = str(uuid.uuid4())
    store = HistoryStore(db_path=db_path)
    try:
        for idx, sample in enumerate(secret_samples):
            row_id = store.log_utterance(
                session_id=sid,
                source="tts_paste",
                locale="en-CA",
                engine="edge-tts",
                raw_text=sample,
            ).result(timeout=2.0)
            assert row_id == idx + 1

        # Redaction also applies to translated_text on update_translation
        store.update_translation(
            1,
            translated_text=f"Autorisation: Bearer {fake_jwt}",
            translate_provider="azure",
        ).result(timeout=2.0)

        # Benign technical text must NOT be redacted
        benign = (
            "Check https://learn.microsoft.com/en-us/troubleshoot "
            "C:\\Windows\\System32\\drivers\\etc\\hosts "
            "UUID 550e8400-e29b-41d4-a716-446655440000 "
            "AuthenticationException in ExchangeOnlineManagement."
        )
        benign_id = store.log_utterance(
            session_id=sid,
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text=benign,
        ).result(timeout=2.0)
        assert benign_id == len(secret_samples) + 1
        store.flush(timeout=2.0)

        rows = _fetch_rows(db_path)
        assert len(rows) == len(secret_samples) + 1
        for row in rows[:-1]:
            assert row["was_redacted"] == 1
            assert REDACTED_PLACEHOLDER in row["raw_text"]
            for secret in (
                fake_jwt,
                fake_aws,
                fake_gcp,
                fake_high_entropy,
                "Sup3rS3cret!Pass",
                "AnotherSecret99",
                "my-client-secret-value-42",
                "my_test_api_key_value_9988",
                "tok_abc123xyz789",
                "abcDEF1234567890+/==",
            ):
                assert secret not in row["raw_text"]
        assert fake_jwt not in (rows[0]["translated_text"] or "")
        assert REDACTED_PLACEHOLDER in (rows[0]["translated_text"] or "")

        benign_row = rows[-1]
        assert benign_row["was_redacted"] == 0
        assert benign_row["raw_text"] == benign

        # Re-running redact_secrets on already redacted text is idempotent
        again, changed = redact_secrets(rows[0]["raw_text"])
        assert again == rows[0]["raw_text"]
        assert changed is False
    finally:
        store.close()


def test_short_window_deduplication_and_translation_attachment(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    clock_now = [datetime(2026, 12, 6, 14, 30, 0, tzinfo=timezone.utc)]
    sid = str(uuid.uuid4())

    store = HistoryStore(db_path=db_path, now_fn=lambda: clock_now[0])
    try:
        first_id = store.log_utterance(
            session_id=sid,
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text="Restart the Print Spooler service.",
        ).result(timeout=2.0)
        assert first_id == 1

        # Same content_hash + source within 30s -> deduplicated, returns existing row_id
        clock_now[0] += timedelta(seconds=30)
        dup_fut = store.log_utterance(
            session_id=sid,
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text="  Restart   the Print Spooler\nservice.  ",
        )
        assert dup_fut.result(timeout=2.0) == 1

        # Translation attachment using the deduplicated ref updates row #1
        updated_id = store.update_translation(
            dup_fut,
            translated_text="Redémarrez le service Spouleur d'impression.",
            translate_provider="mymemory",
        ).result(timeout=2.0)
        assert updated_id == 1

        # Same text after >60s -> inserts a new row with strictly greater id
        clock_now[0] += timedelta(seconds=35)
        second_id = store.log_utterance(
            session_id=sid,
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text="Restart the Print Spooler service.",
        ).result(timeout=2.0)
        assert second_id == 2
        store.flush(timeout=2.0)

        rows = _fetch_rows(db_path)
        assert len(rows) == 2
        assert rows[0]["id"] == 1
        assert rows[0]["translated_text"] == "Redémarrez le service Spouleur d'impression."
        assert rows[0]["translate_provider"] == "mymemory"
        assert rows[0]["content_hash"] == compute_content_hash("Restart the Print Spooler service.")
        assert rows[0]["created_at"] == "2026-12-06T14:30:00.000Z"
        assert rows[1]["id"] == 2
    finally:
        store.close()


def test_commit_boundary_controller_and_session_lifecycle(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "history.db"
    mono = [100.0]
    store = HistoryStore(db_path=db_path)
    tts = MockTTSProvider()
    stt = MockSTTProvider()
    timer = FakeTimerDriver()
    ctrl = OverlayController(
        tts=tts,
        stt=stt,
        idle_timeout_ms=5000,
        timer_driver=timer,
        history_logger=store,
        monotonic_clock=lambda: mono[0],
        session_idle_timeout_s=600.0,
    )

    try:
        ctrl.open_overlay()
        session_1 = ctrl.session_id
        uuid.UUID(session_1, version=4)

        # 1) Incremental STT chunks & 5s click-to-clear stash/restore emit ZERO rows until commit
        assert timer.fire() is True
        assert ctrl.snapshot().state == OverlayState.STT_LISTENING
        stt.emit_transcript("Checking", is_final=False, detected_language="en")
        stt.emit_transcript("Checking Event Viewer logs", is_final=True, detected_language="en")
        mono[0] += 1.2
        store.flush(timeout=2.0)
        assert _fetch_rows(db_path) == []

        assert ctrl.on_text_area_clicked() is True
        assert ctrl.snapshot().state == OverlayState.STT_CLEARED_WAIT_PASTE
        store.flush(timeout=2.0)
        assert _fetch_rows(db_path) == []

        # Expiry restores stashed STT text and resumes STT without emitting a row
        assert timer.fire() is True
        assert ctrl.snapshot().state == OverlayState.STT_LISTENING
        mono[0] += 1.5
        stt.emit_transcript("for error 10016.", is_final=True, detected_language="en")
        store.flush(timeout=2.0)
        assert _fetch_rows(db_path) == []

        # Esc (close_overlay) finalizes STT once with duration_ms and combined text
        ctrl.close_overlay()
        store.flush(timeout=2.0)
        rows = _fetch_rows(db_path)
        assert len(rows) == 1
        assert rows[0]["source"] == "stt_dictation"
        assert rows[0]["engine"] == "faster-whisper"
        assert rows[0]["locale"] == "en-CA"
        assert rows[0]["session_id"] == session_1
        assert rows[0]["raw_text"] == "Checking Event Viewer logs for error 10016."
        assert rows[0]["duration_ms"] == 2700

        # 2) Re-opening after close generates a fresh UUID4 session_id
        ctrl.clear_text()
        ctrl.close_overlay()
        ctrl.open_overlay()
        session_2 = ctrl.session_id
        assert session_2 != session_1

        # Click-to-clear followed by paste within 5s discards stash without logging it
        assert timer.fire() is True
        stt.emit_transcript("Temporary discarded speech", is_final=True)
        assert ctrl.on_text_area_clicked() is True
        assert ctrl.on_paste("Bonjour le support technique.") is True
        store.flush(timeout=2.0)

        rows = _fetch_rows(db_path)
        assert len(rows) == 2
        assert rows[1]["source"] == "tts_paste"
        assert rows[1]["locale"] == "fr-CA"
        assert rows[1]["engine"] == "edge-tts"
        assert rows[1]["session_id"] == session_2
        assert rows[1]["raw_text"] == "Bonjour le support technique."

        # 3) Ctrl+Space pause/resume & replay of identical active text emit ZERO new rows
        ctrl.toggle_play_pause()  # pause
        ctrl.toggle_play_pause()  # resume
        tts.complete()
        ctrl.toggle_play_pause()  # replay identical active text
        tts.complete()
        store.flush(timeout=2.0)
        assert len(_fetch_rows(db_path)) == 2

        # 4) Idle > 10 minutes rotates session_id
        mono[0] += 601.0
        assert ctrl.on_paste("New issue after 10 minutes idle.") is True
        session_3 = ctrl.session_id
        assert session_3 != session_2
        store.flush(timeout=2.0)
        rows = _fetch_rows(db_path)
        assert len(rows) == 3
        assert rows[2]["session_id"] == session_3
        ctrl.close_overlay()

        # 5) Translation via OverlayWindow attaches translated_text + translate_provider
        win_store = SettingsStore(path=tmp_path / "settings.json")
        win_cfg = OverlaySettings(auto_speak_translation=False)
        qt_timer = QTimerDriver()
        bridge = OverlayQtBridge(ctrl)
        translator = MockTranslatorProvider(
            translations={
                ("New issue after 10 minutes idle.", "fr-CA"): "Nouveau problème après 10 minutes d'inactivité.",
                ("Manual typed note", "fr-CA"): "Note saisie manuellement",
            }
        )
        win = OverlayWindow(
            controller=ctrl,
            bridge=bridge,
            settings_store=win_store,
            settings=win_cfg,
            translator=translator,
        )
        try:
            win.summon(open_controller=False)
            win.translate_btn.click()
            _pump_until(
                lambda: win.editor.toPlainText()
                == "Nouveau problème après 10 minutes d'inactivité."
            )
            store.flush(timeout=2.0)
            rows = _fetch_rows(db_path)
            assert len(rows) == 3
            assert rows[2]["translated_text"] == "Nouveau problème après 10 minutes d'inactivité."
            assert rows[2]["translate_provider"] == "mock"

            # Manually typed text (not previously logged) translated -> inserts new row with both texts
            ctrl.on_user_typing("Manual typed note")
            _pump_until(lambda: win.editor.toPlainText() == "Manual typed note")
            win.translate_btn.click()
            _pump_until(lambda: win.editor.toPlainText() == "Note saisie manuellement")
            store.flush(timeout=2.0)
            rows = _fetch_rows(db_path)
            assert len(rows) == 4
            assert rows[3]["raw_text"] == "Manual typed note"
            assert rows[3]["translated_text"] == "Note saisie manuellement"
            assert rows[3]["translate_provider"] == "mock"
        finally:
            win.cancel_background_work()
            win.hide_to_tray()
            bridge.detach()
            qt_timer.cleanup()
    finally:
        store.close()


def test_privacy_gates_demo_mode_tray_toggle_and_forget_last(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    # 1) --demo mode performs zero DB writes and creates NO history.db file
    demo_dir = tmp_path / "demo_data"
    demo_dir.mkdir()
    QTimer.singleShot(80, qapp.quit)
    rc = app_main.main(
        [
            "--demo",
            "--speak",
            "Demo mode should never write SQLite.",
            "--data-dir",
            str(demo_dir),
            "--server-name",
            f"TTS_STT_Demo_{uuid.uuid4().hex[:8]}",
        ]
    )
    assert rc == 0
    assert not (demo_dir / "history.db").exists()

    # 2) history_logging_enabled=False and TrayManager toggle + forget_last()
    db_path = tmp_path / "live_sandbox" / "history.db"
    settings_path = tmp_path / "live_sandbox" / "settings.json"
    s_store = SettingsStore(path=settings_path)
    cfg = OverlaySettings(history_logging_enabled=False)
    store = HistoryStore(db_path=db_path, enabled=cfg.history_logging_enabled)
    tray = TrayManager(history_logging_enabled=cfg.history_logging_enabled)

    def _on_pause_toggled(paused: bool) -> None:
        cfg.history_logging_enabled = not paused
        store.set_enabled(not paused)
        s_store.save(cfg)

    tray.pause_history_toggled.connect(_on_pause_toggled)
    tray.forget_last_requested.connect(store.forget_last)

    try:
        assert tray.pause_history_action.isChecked() is True
        sid = str(uuid.uuid4())
        fut_disabled = store.log_utterance(
            session_id=sid,
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text="Should not be logged while paused.",
        )
        assert fut_disabled.result(timeout=2.0) is None
        store.flush(timeout=2.0)
        assert _fetch_rows(db_path) == []

        # Uncheck "Pause History Logging" -> logging resumes and persists settings
        tray.pause_history_action.trigger()
        QCoreApplication.processEvents()
        assert cfg.history_logging_enabled is True
        assert s_store.load().history_logging_enabled is True

        id1 = store.log_utterance(
            session_id=sid,
            source="tts_cli",
            locale="en-CA",
            engine="edge-tts",
            raw_text="First entry kept.",
        ).result(timeout=2.0)
        id2 = store.log_utterance(
            session_id=sid,
            source="tts_clipboard",
            locale="en-CA",
            engine="qt-tts",
            raw_text="Second entry forgotten.",
        ).result(timeout=2.0)
        assert id1 == 1 and id2 == 2
        store.flush(timeout=2.0)
        assert len(_fetch_rows(db_path)) == 2

        # Trigger "Forget Last Entry" -> deletes only id2
        tray.forget_last_action.trigger()
        QCoreApplication.processEvents()
        store.flush(timeout=2.0)
        remaining = _fetch_rows(db_path)
        assert [r["id"] for r in remaining] == [1]
        assert remaining[0]["raw_text"] == "First entry kept."

        # Next insert gets strictly monotonic id=3 (never reuses deleted id=2)
        id3 = store.log_utterance(
            session_id=sid,
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text="Third entry strictly monotonic.",
        ).result(timeout=2.0)
        assert id3 == 3

        # Re-pause via tray -> persists history_logging_enabled=False
        tray.pause_history_action.trigger()
        QCoreApplication.processEvents()
        assert s_store.load().history_logging_enabled is False
        assert store.enabled is False
    finally:
        store.close()


def test_temple_readonly_uri_compatibility_under_active_wal(tmp_path: Path) -> None:
    db_path = tmp_path / "temple_harvest.db"
    sid = str(uuid.uuid4())
    store = HistoryStore(db_path=db_path)
    try:
        id1 = store.log_utterance(
            session_id=sid,
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text="Active Directory replication error 8453.",
        ).result(timeout=2.0)
        store.flush(timeout=2.0)
        assert id1 == 1

        # Open concurrently via SQLite read-only URI while HistoryStore keeps WAL connection open
        ro_uri = f"file:{db_path.as_posix()}?mode=ro"
        ro_conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
        ro_conn.row_factory = sqlite3.Row
        try:
            rows = ro_conn.execute(
                "SELECT id, source, locale, engine, raw_text FROM utterances WHERE id > ? ORDER BY id ASC",
                (0,),
            ).fetchall()
            assert len(rows) == 1
            assert rows[0]["raw_text"] == "Active Directory replication error 8453."

            # Write new entry through HistoryStore while read-only URI connection is open
            id2 = store.log_utterance(
                session_id=sid,
                source="stt_dictation",
                locale="fr-CA",
                engine="faster-whisper",
                raw_text="Certificat TLS expiré sur le portail VPN.",
                duration_ms=1400,
            ).result(timeout=2.0)
            store.flush(timeout=2.0)
            assert id2 == 2

            delta = ro_conn.execute(
                """
                SELECT u.id, u.raw_text FROM utterances u
                JOIN utterances_fts f ON f.rowid = u.id
                WHERE u.id > ? AND utterances_fts MATCH ?
                """,
                (1, "expire"),
            ).fetchall()
            assert [(r["id"], r["raw_text"]) for r in delta] == [
                (2, "Certificat TLS expiré sur le portail VPN.")
            ]

            with pytest.raises(sqlite3.OperationalError):
                ro_conn.execute("DELETE FROM utterances WHERE id = 1")
        finally:
            ro_conn.close()
    finally:
        store.close()
