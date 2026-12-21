## SQLite History Contract & Sandbox Guardrails (Temple-Compatible)

### 1. Filesystem & Write Boundaries
- Writable root: `C:\Dev\TTSpeech\` only.
- Strictly read-only: Never edit files, touch `.venv`, mutate SQLite databases, or run destructive shell commands inside any sibling repo under `C:\Dev\` (including `Temple`, `T-Notes`, `F7Hub`, `GuideIT`, `TimeSpace`, `F9Sidebar`, `FileFlow`).
- Keep module ownership clean: state transitions in `core/`, persistence and redaction in `services/`, and tray/CLI/IPC hooks in `platform_win/`.

### 2. Locked `utterances` Schema Contract (Temple Read-Only Harvest)
`C:\Dev\Temple` harvests `%LOCALAPPDATA%\TTS-STT\history.db` via SQLite read-only URI (`?mode=ro`) using `sync_cursors`. Treat the table contract below as a public interface:
- Never drop, rename, or alter the semantics of existing columns in `utterances` or `utterances_fts` without explicit user approval.
- Required columns in `utterances`:
  `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`, strictly monotonic), `created_at` (ISO-8601 UTC), `session_id` (UUID4), `source` (`tts_paste` | `tts_clipboard` | `tts_cli` | `stt_dictation`), `locale` (`en-CA` | `fr-CA`), `engine` (`edge-tts` | `qt-tts` | `faster-whisper`), `raw_text`, `translated_text`, `translate_provider`, `content_hash` (sha256 hex), `char_count`, `duration_ms`, `was_redacted` (`0` or `1`).
- Keep `utterances_fts` (`unicode61 remove_diacritics 2`) synced atomically via `AFTER INSERT`, `AFTER UPDATE`, and `AFTER DELETE` triggers.
- Every SQLite connection must apply:
    PRAGMA journal_mode=WAL;
    PRAGMA foreign_keys=ON;
    PRAGMA busy_timeout=5000;
- Migrations must be additive, idempotent, and tracked via `PRAGMA user_version`. Never drop user tables on upgrade.
- Keep all DB writes off the PySide6 UI thread (single-writer background queue) and log strictly on commit boundaries (never on incremental STT VAD chunks, `Ctrl+Space` pause/resume, or the 5s click-to-clear paste stash).

### 3. Privacy & Live-Data Protection
- Always pass text through `services/redaction.py` before inserting into `utterances`.
- Never write API keys, tokens, passwords, or `keyring` credentials to SQLite, `settings.json`, or log files.
- Respect `history_logging_enabled` (tray pause toggle) and `--demo` mode: `--demo` must perform zero DB writes and must not create `history.db`.
- Never point tests, migrations, or smoke checks at the live `%LOCALAPPDATA%\TTS-STT\history.db` or live `settings.json`.

### 4. Sandbox-Only Testing & Verification Gate
- Every `pytest` case and CLI smoke test must isolate persistence using `tmp_path`, `--data-dir <sandbox_path>`, or `TTS_STT_DATA_DIR`.
- Include a read-only URI check (`file:<sandbox_db>?mode=ro`) in tests whenever `services/history_store.py` changes to prove Temple compatibility under active WAL mode.
- Before reporting any task done, run the headless suite in Windows PowerShell (separate lines, no `&&`) and report actual output:

    $env:QT_QPA_PLATFORM="offscreen"
    .venv\Scripts\pytest -v