"""Background single-writer SQLite WAL + FTS5 utterance history store."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import os
from pathlib import Path
import queue
import sqlite3
import threading
from typing import Any

from services.redaction import redact_secrets

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEDUP_WINDOW_SECONDS = 60.0

VALID_SOURCES: frozenset[str] = frozenset(
    {"tts_paste", "tts_clipboard", "tts_cli", "stt_dictation"}
)
VALID_ENGINES: frozenset[str] = frozenset(
    {"edge-tts", "qt-tts", "faster-whisper"}
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS utterances (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at         TEXT    NOT NULL,
    session_id         TEXT    NOT NULL,
    source             TEXT    NOT NULL,
    locale             TEXT    NOT NULL,
    engine             TEXT    NOT NULL,
    raw_text           TEXT    NOT NULL,
    translated_text    TEXT,
    translate_provider TEXT,
    content_hash       TEXT    NOT NULL,
    char_count         INTEGER NOT NULL,
    duration_ms        INTEGER,
    was_redacted       INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_utterances_created_at
    ON utterances(created_at);

CREATE INDEX IF NOT EXISTS idx_utterances_hash
    ON utterances(content_hash, created_at);

CREATE VIRTUAL TABLE IF NOT EXISTS utterances_fts USING fts5(
    raw_text,
    translated_text,
    content='utterances',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS utterances_ai AFTER INSERT ON utterances BEGIN
    INSERT INTO utterances_fts(rowid, raw_text, translated_text)
    VALUES (new.id, new.raw_text, new.translated_text);
END;

CREATE TRIGGER IF NOT EXISTS utterances_ad AFTER DELETE ON utterances BEGIN
    INSERT INTO utterances_fts(utterances_fts, rowid, raw_text, translated_text)
    VALUES ('delete', old.id, old.raw_text, old.translated_text);
END;

CREATE TRIGGER IF NOT EXISTS utterances_au AFTER UPDATE ON utterances BEGIN
    INSERT INTO utterances_fts(utterances_fts, rowid, raw_text, translated_text)
    VALUES ('delete', old.id, old.raw_text, old.translated_text);
    INSERT INTO utterances_fts(rowid, raw_text, translated_text)
    VALUES (new.id, new.raw_text, new.translated_text);
END;
"""


def resolve_data_dir(cli_data_dir: str | Path | None = None) -> Path:
    """Resolve app data directory: CLI --data-dir > TTS_STT_DATA_DIR > %LOCALAPPDATA%\\TTS-STT."""
    if cli_data_dir is not None and str(cli_data_dir).strip():
        return Path(cli_data_dir).expanduser()
    env_dir = os.environ.get("TTS_STT_DATA_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir.strip()).expanduser()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "TTS-STT"
    return Path.home() / ".tts-stt"


def default_history_db_path(data_dir: str | Path | None = None) -> Path:
    """Return the resolved history.db path."""
    return resolve_data_dir(data_dir) / "history.db"


def normalize_text_for_hash(text: str) -> str:
    """Strip outer whitespace and collapse internal whitespace runs for stable hashing."""
    return " ".join(text.strip().split())


def compute_content_hash(text: str) -> str:
    """Return SHA-256 hex digest of normalized utterance text."""
    normalized = normalize_text_for_hash(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def format_utc_timestamp(dt: datetime) -> str:
    """Format a datetime as ISO-8601 UTC millisecond timestamp (ending in Z)."""
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _normalize_locale(locale: str) -> str:
    return "fr-CA" if locale.strip().lower().startswith("fr") else "en-CA"


def _resolved_future(value: int | None) -> Future[int | None]:
    fut: Future[int | None] = Future()
    fut.set_result(value)
    return fut


@dataclass(slots=True)
class _InsertOp:
    session_id: str
    source: str
    locale: str
    engine: str
    raw_text: str
    translated_text: str | None
    translate_provider: str | None
    duration_ms: int | None
    future: Future[int | None]


@dataclass(slots=True)
class _UpdateTranslationOp:
    utterance_ref: int | Future[int | None] | None
    translated_text: str
    translate_provider: str
    fallback_session_id: str | None
    fallback_source: str
    fallback_locale: str
    fallback_engine: str
    fallback_raw_text: str | None
    future: Future[int | None]


@dataclass(slots=True)
class _ForgetLastOp:
    future: Future[int | None]


@dataclass(slots=True)
class _FlushOp:
    done: threading.Event


class _CloseOp:
    pass


class HistoryStore:
    """Non-blocking single-writer SQLite WAL + FTS5 history persistence service."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        enabled: bool = True,
        dedup_window_seconds: float = DEDUP_WINDOW_SECONDS,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_history_db_path()
        self._dedup_window_seconds = max(0.0, float(dedup_window_seconds))
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

        self._state_lock = threading.Lock()
        self._enabled = bool(enabled)
        self._closed = False

        self._queue: queue.Queue[Any] = queue.Queue()
        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None

        self._worker = threading.Thread(
            target=self._writer_loop,
            name="history-store-writer",
            daemon=True,
        )
        self._worker.start()
        self._ready_event.wait()
        if self._init_error is not None:
            self._worker.join(timeout=2.0)
            raise RuntimeError(
                f"Failed to initialize SQLite history store at {self.db_path}: {self._init_error}"
            ) from self._init_error

    def __enter__(self) -> HistoryStore:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def enabled(self) -> bool:
        with self._state_lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        """Enable or pause history logging (incognito toggle)."""
        with self._state_lock:
            self._enabled = bool(enabled)

    def log_utterance(
        self,
        *,
        session_id: str,
        source: str,
        locale: str,
        engine: str,
        raw_text: str,
        translated_text: str | None = None,
        translate_provider: str | None = None,
        duration_ms: int | None = None,
    ) -> Future[int | None]:
        """Enqueue an utterance insert on the single-writer thread."""
        if source not in VALID_SOURCES:
            raise ValueError(f"Unsupported utterance source: {source!r}")
        if engine not in VALID_ENGINES:
            raise ValueError(f"Unsupported engine: {engine!r}")
        if not raw_text or not raw_text.strip():
            return _resolved_future(None)

        with self._state_lock:
            if not self._enabled or self._closed:
                return _resolved_future(None)
            fut: Future[int | None] = Future()
            self._queue.put(
                _InsertOp(
                    session_id=session_id,
                    source=source,
                    locale=_normalize_locale(locale),
                    engine=engine,
                    raw_text=raw_text,
                    translated_text=translated_text,
                    translate_provider=translate_provider,
                    duration_ms=duration_ms,
                    future=fut,
                )
            )
            return fut

    def update_translation(
        self,
        utterance_ref: int | Future[int | None] | None,
        *,
        translated_text: str,
        translate_provider: str,
        fallback_session_id: str | None = None,
        fallback_source: str = "tts_paste",
        fallback_locale: str = "en-CA",
        fallback_engine: str = "edge-tts",
        fallback_raw_text: str | None = None,
    ) -> Future[int | None]:
        """Attach a completed translation to an active row, or insert if none exists."""
        if not translated_text or not translated_text.strip():
            return _resolved_future(None)
        if fallback_source not in VALID_SOURCES:
            raise ValueError(f"Unsupported fallback_source: {fallback_source!r}")
        if fallback_engine not in VALID_ENGINES:
            raise ValueError(f"Unsupported fallback_engine: {fallback_engine!r}")

        with self._state_lock:
            if not self._enabled or self._closed:
                return _resolved_future(None)
            fut: Future[int | None] = Future()
            self._queue.put(
                _UpdateTranslationOp(
                    utterance_ref=utterance_ref,
                    translated_text=translated_text,
                    translate_provider=translate_provider,
                    fallback_session_id=fallback_session_id,
                    fallback_source=fallback_source,
                    fallback_locale=_normalize_locale(fallback_locale),
                    fallback_engine=fallback_engine,
                    fallback_raw_text=fallback_raw_text,
                    future=fut,
                )
            )
            return fut

    def forget_last(self) -> Future[int | None]:
        """Delete the most recent utterance row and keep utterances_fts in sync."""
        with self._state_lock:
            if self._closed:
                return _resolved_future(None)
            fut: Future[int | None] = Future()
            self._queue.put(_ForgetLastOp(future=fut))
            return fut

    def _open_readonly_connection(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        conn.execute("PRAGMA busy_timeout=1000;")
        return conn

    def lookup_cached_translation(
        self,
        text: str,
        source_locale: str,
        target_locale: str,
    ) -> tuple[str, str] | None:
        """Look up a previously persisted forward or reverse EN/FR translation."""
        if not text or not text.strip():
            return None
        with self._state_lock:
            if self._closed:
                return None

        _sanitized, was_redacted = redact_secrets(text.strip())
        if was_redacted:
            return None

        if not self._queue.empty():
            self.flush(timeout=0.1)
        if not self.db_path.exists():
            return None

        norm_input = normalize_text_for_hash(text)
        content_hash = compute_content_hash(text)
        src_loc = _normalize_locale(source_locale)
        dst_loc = _normalize_locale(target_locale)

        conn: sqlite3.Connection | None = None
        try:
            conn = self._open_readonly_connection()
            forward = conn.execute(
                """
                SELECT translated_text, translate_provider
                FROM utterances
                WHERE content_hash = ?
                  AND locale = ?
                  AND translated_text IS NOT NULL
                  AND translated_text != ''
                  AND was_redacted = 0
                ORDER BY id DESC
                LIMIT 1
                """,
                (content_hash, src_loc),
            ).fetchone()
            if forward is not None:
                return (str(forward[0]), "cache")

            reverse_rows = conn.execute(
                """
                SELECT raw_text, translated_text
                FROM utterances
                WHERE locale = ?
                  AND translated_text IS NOT NULL
                  AND translated_text != ''
                  AND was_redacted = 0
                ORDER BY id DESC
                LIMIT 200
                """,
                (dst_loc,),
            ).fetchall()
            for raw_val, tr_val in reverse_rows:
                if normalize_text_for_hash(str(tr_val)) == norm_input:
                    return (str(raw_val), "cache")
            return None
        except sqlite3.Error as exc:
            logger.debug("HistoryStore cache lookup skipped: %s", exc)
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    def list_recent(self, limit: int = 12) -> list[dict[str, Any]]:
        """Return recent utterance rows via read-only URI for the History picker."""
        safe_limit = max(1, min(100, int(limit)))
        with self._state_lock:
            if self._closed:
                return []
        if not self._queue.empty():
            self.flush(timeout=0.1)
        if not self.db_path.exists():
            return []

        conn: sqlite3.Connection | None = None
        try:
            conn = self._open_readonly_connection()
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, created_at, source, locale, raw_text,
                       translated_text, translate_provider
                FROM utterances
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            logger.debug("HistoryStore list_recent skipped: %s", exc)
            return []
        finally:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    def flush(self, timeout: float = 5.0) -> bool:
        """Block until all currently queued operations have been committed."""
        with self._state_lock:
            if self._closed:
                return not self._worker.is_alive()
            done = threading.Event()
            self._queue.put(_FlushOp(done=done))
        return done.wait(timeout=timeout)

    def close(self, timeout: float = 5.0) -> None:
        """Drain queued writes and cleanly close the SQLite writer thread."""
        with self._state_lock:
            if self._closed:
                should_join = self._worker.is_alive()
            else:
                self._closed = True
                self._queue.put(_CloseOp())
                should_join = True
        if should_join:
            self._worker.join(timeout=timeout)

    def _open_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            check_same_thread=True,
        )
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _migrate(self, conn: sqlite3.Connection) -> None:
        version_row = conn.execute("PRAGMA user_version;").fetchone()
        version = int(version_row[0]) if version_row else 0
        if version < SCHEMA_VERSION:
            with conn:
                conn.executescript(_SCHEMA_SQL)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")

    def _writer_loop(self) -> None:
        conn: sqlite3.Connection | None = None
        try:
            conn = self._open_connection()
            self._migrate(conn)
        except BaseException as exc:  # noqa: BLE001
            self._init_error = exc
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._ready_event.set()
            return

        self._ready_event.set()
        try:
            while True:
                item = self._queue.get()
                if isinstance(item, _CloseOp):
                    break
                if isinstance(item, _FlushOp):
                    item.done.set()
                    continue
                if isinstance(item, _InsertOp):
                    self._handle_insert(conn, item)
                elif isinstance(item, _UpdateTranslationOp):
                    self._handle_update_translation(conn, item)
                elif isinstance(item, _ForgetLastOp):
                    self._handle_forget_last(conn, item)
        finally:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def _insert_or_dedup(
        self,
        conn: sqlite3.Connection,
        *,
        session_id: str,
        source: str,
        locale: str,
        engine: str,
        raw_text: str,
        translated_text: str | None,
        translate_provider: str | None,
        duration_ms: int | None,
    ) -> int | None:
        cleaned_raw = raw_text.strip()
        if not cleaned_raw:
            return None

        sanitized_raw, raw_redacted = redact_secrets(cleaned_raw)
        sanitized_tr: str | None = None
        tr_redacted = False
        if translated_text is not None and translated_text.strip():
            sanitized_tr, tr_redacted = redact_secrets(translated_text.strip())

        was_redacted = int(raw_redacted or tr_redacted)
        content_hash = compute_content_hash(sanitized_raw)
        char_count = len(sanitized_raw)

        now = self._now_fn()
        created_at = format_utc_timestamp(now)
        cutoff = format_utc_timestamp(
            now - timedelta(seconds=self._dedup_window_seconds)
        )

        with conn:
            if self._dedup_window_seconds > 0:
                existing = conn.execute(
                    """
                    SELECT id FROM utterances
                    WHERE content_hash = ? AND source = ? AND created_at >= ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (content_hash, source, cutoff),
                ).fetchone()
                if existing is not None:
                    existing_id = int(existing[0])
                    if sanitized_tr is not None:
                        conn.execute(
                            """
                            UPDATE utterances
                            SET translated_text = ?,
                                translate_provider = ?,
                                was_redacted = MAX(was_redacted, ?)
                            WHERE id = ?
                            """,
                            (
                                sanitized_tr,
                                translate_provider,
                                int(tr_redacted),
                                existing_id,
                            ),
                        )
                    return existing_id

            cursor = conn.execute(
                """
                INSERT INTO utterances (
                    created_at,
                    session_id,
                    source,
                    locale,
                    engine,
                    raw_text,
                    translated_text,
                    translate_provider,
                    content_hash,
                    char_count,
                    duration_ms,
                    was_redacted
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    session_id,
                    source,
                    locale,
                    engine,
                    sanitized_raw,
                    sanitized_tr,
                    translate_provider,
                    content_hash,
                    char_count,
                    duration_ms,
                    was_redacted,
                ),
            )
            return int(cursor.lastrowid) if cursor.lastrowid is not None else None

    def _handle_insert(self, conn: sqlite3.Connection, op: _InsertOp) -> None:
        try:
            row_id = self._insert_or_dedup(
                conn,
                session_id=op.session_id,
                source=op.source,
                locale=op.locale,
                engine=op.engine,
                raw_text=op.raw_text,
                translated_text=op.translated_text,
                translate_provider=op.translate_provider,
                duration_ms=op.duration_ms,
            )
            op.future.set_result(row_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("HistoryStore insert failed: %s", exc)
            op.future.set_exception(exc)

    def _handle_update_translation(
        self,
        conn: sqlite3.Connection,
        op: _UpdateTranslationOp,
    ) -> None:
        try:
            row_id: int | None = None
            if isinstance(op.utterance_ref, Future):
                if op.utterance_ref.done():
                    try:
                        row_id = op.utterance_ref.result()
                    except Exception:  # noqa: BLE001
                        row_id = None
            elif isinstance(op.utterance_ref, int):
                row_id = op.utterance_ref

            sanitized_tr, tr_redacted = redact_secrets(op.translated_text.strip())

            if row_id is not None:
                with conn:
                    cursor = conn.execute(
                        """
                        UPDATE utterances
                        SET translated_text = ?,
                            translate_provider = ?,
                            was_redacted = MAX(was_redacted, ?)
                        WHERE id = ?
                        """,
                        (
                            sanitized_tr,
                            op.translate_provider,
                            int(tr_redacted),
                            row_id,
                        ),
                    )
                if cursor.rowcount > 0:
                    op.future.set_result(row_id)
                    return

            if (
                op.fallback_raw_text
                and op.fallback_raw_text.strip()
                and op.fallback_session_id
            ):
                new_id = self._insert_or_dedup(
                    conn,
                    session_id=op.fallback_session_id,
                    source=op.fallback_source,
                    locale=op.fallback_locale,
                    engine=op.fallback_engine,
                    raw_text=op.fallback_raw_text,
                    translated_text=sanitized_tr,
                    translate_provider=op.translate_provider,
                    duration_ms=None,
                )
                op.future.set_result(new_id)
                return

            op.future.set_result(None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("HistoryStore translation update failed: %s", exc)
            op.future.set_exception(exc)

    def _handle_forget_last(
        self,
        conn: sqlite3.Connection,
        op: _ForgetLastOp,
    ) -> None:
        try:
            with conn:
                row = conn.execute(
                    "SELECT id FROM utterances ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if row is None:
                    op.future.set_result(None)
                    return
                deleted_id = int(row[0])
                conn.execute("DELETE FROM utterances WHERE id = ?", (deleted_id,))
            op.future.set_result(deleted_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("HistoryStore forget_last failed: %s", exc)
            op.future.set_exception(exc)
