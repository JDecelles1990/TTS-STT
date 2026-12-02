# TTS/STT

Lightweight bilingual (**English** + **Français canadien**) desktop voice overlay in Python 3.11+ and PySide6 featuring neural & offline Text-to-Speech, automated Speech-to-Text dictation, multi-provider EN ⇄ FR translation, and a shimmering neon iridescent dark-glass UI.

## Features

- **Shimmering Neon Glass Overlay:** Frameless always-on-top (`Qt.WindowStaysOnTopHint`) translucent window (`12px` compact / `0px` fullscreen) with animated aurora backdrop, outer shimmering neon halo, magnetic hover spotlight, click ripples, and smooth summon/hide/fullscreen transitions.
- **Strict 4-State Controller (`core/overlay_state.py`):**
  - Enforces mutual exclusion so microphone capture (`STTProvider`) and speech playback (`TTSProvider`) never run simultaneously.
  - **Configurable Auto-STT:** Opening empty starts a customizable countdown (default `5s`, configurable `1–60s` in Settings) before opening live dictation.
  - **Click-to-Clear Paste Window:** Clicking dictated text stashes it, clears the box for 5 seconds, and automatically restores dictation if nothing is pasted.
- **Bilingual EN / FR-CA Detection (`core/lang_detect.py`):** Classifies text strictly between `en-CA` and `fr-CA` using `lingua-language-detector` with a fast heuristic fallback for short phrases (`< 4` words).
- **Dual TTS Engine (`services/tts/`):**
  - **Neural Primary:** `edge-tts` (`en-CA-ClaraNeural` / `en-CA-LiamNeural`, `fr-CA-SylvieNeural` / `fr-CA-JeanNeural` / `fr-CA-AntoineNeural`) played from in-memory `QBuffer` with synchronized word highlighting (`#4D38BDF8`).
  - **Offline Fallback:** `PySide6.QtTextToSpeech` (`winrt` / `sapi`) with automatic fallback on network error.
- **Streaming Bilingual STT (`services/stt/whisper_provider.py`):** Lazy-loaded `faster-whisper` (`small` default, CUDA `int8_float16` with automatic CPU `int8` fallback) and `sounddevice` energy/pause VAD chunking.
- **Multi-Provider EN ⇄ FR Translation (`services/translate/`, `services/credentials.py`):**
  - `Google Translate (Free)` with automatic `MyMemory` fallback.
  - `Azure AI Translator (Official F0)` (`to=fr-ca` / `to=en`).
  - `Google Cloud Translation (Official)` (`X-goog-api-key` header).
  - `Disabled (Offline Only)` mode.
  - API keys stored securely in Windows Credential Manager via `keyring` (never written to `settings.json`).
- **System Tray, Global Hotkey & Single-Instance IPC (`platform_win/`):**
  - Global hotkey: `Ctrl+Shift+Space`.
  - CLI / IPC commands: `--show`, `--speak "..."`, `--speak-stdin`, `--speak-clipboard`, `--demo`.

## Setup

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
```

## Usage

Run the live desktop overlay:

```powershell
.venv\Scripts\python main.py
```

Run in offline demo mode (no network or microphone required):

```powershell
.venv\Scripts\python main.py --demo
```

## Shortcuts

- `Ctrl+Shift+Space`: Summon/toggle overlay (or auto-speak clipboard when enabled in Settings)
- `Ctrl+V`: Paste plain text and read aloud
- `Ctrl+Space`: Play / Pause speech
- `F11`: Toggle fullscreen
- `Esc`: Stop audio/mic and hide to system tray
- `Ctrl+=` / `Ctrl+-`: Adjust reading font size

## Tests

```powershell
$env:QT_QPA_PLATFORM="offscreen"
.venv\Scripts\pytest -v
```
