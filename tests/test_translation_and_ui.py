"""Offline tests for Phase 4 multi-provider translation, CredentialStore, Phase 3 guardrails, and UI."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import sys
import time
import types
import urllib.request

from PySide6.QtCore import QBuffer, QCoreApplication, QPointF, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QDialog, QLineEdit
from deep_translator.exceptions import TooManyRequests
import numpy as np
import pytest

from core.models import LanguageMode, OverlayState
from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
from services.credentials import (
    AZURE_TRANSLATOR_KEY,
    GOOGLE_CLOUD_TRANSLATE_KEY,
    CredentialStore,
    InMemoryKeyringBackend,
)
from services.stt.base import STTCallbacks
from services.stt.mock_provider import MockSTTProvider
from services.stt.whisper_provider import (
    AudioDeviceInfo,
    FasterWhisperSTTProvider,
    resample_to_16k_mono,
)
from services.translate.base import MockTranslatorProvider
from services.translate.provider import (
    DeepTranslatorProvider,
    TranslationManager,
    _split_chunks,
    is_untranslated_echo,
)
from services.tts.edge_provider import EdgeTTSProvider
from services.tts.manager import DualTTSManager
from services.tts.mock_provider import MockTTSProvider
from services.tts.qt_provider import QtOfflineTTSProvider
from ui.overlay_window import OverlayWindow
from ui.qt_bridge import OverlayQtBridge, QTimerDriver
from ui.settings_page import SettingsPage
from ui.tray_manager import TrayManager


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


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def test_core_package_strictly_isolated_from_qt_audio_keyring_network() -> None:
    forbidden_prefixes = (
        "PySide6",
        "pyaudiowpatch",
        "sounddevice",
        "faster_whisper",
        "edge_tts",
        "keyring",
        "requests",
        "urllib",
        "aiohttp",
        "deep_translator",
    )
    core_dir = Path(__file__).resolve().parent.parent / "core"
    for py_file in sorted(core_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"{py_file.name} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"{py_file.name} imports {node.module}"
                )


def test_credential_store_and_settings_never_leak_secrets(tmp_path: Path) -> None:
    backend = InMemoryKeyringBackend()
    vault = CredentialStore(backend=backend)

    # Idempotent delete on missing key must be a clean no-op
    vault.delete_key(AZURE_TRANSLATOR_KEY)
    assert vault.has_key(AZURE_TRANSLATOR_KEY) is False
    assert vault.get_key(AZURE_TRANSLATOR_KEY) is None

    vault.set_key(AZURE_TRANSLATOR_KEY, "  az-secret-123  ")
    assert vault.has_key(AZURE_TRANSLATOR_KEY) is True
    assert vault.get_key(AZURE_TRANSLATOR_KEY) == "az-secret-123"

    vault.delete_key(AZURE_TRANSLATOR_KEY)
    assert vault.has_key(AZURE_TRANSLATOR_KEY) is False
    vault.delete_key(AZURE_TRANSLATOR_KEY)  # second delete still safe

    # Existing settings.json without Phase 4 keys loads safely with defaults
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"speed": 1.25, "whisper_model": "base"}), encoding="utf-8")
    store = SettingsStore(path=settings_path)
    loaded = store.load()
    assert loaded.speed == 1.25
    assert loaded.whisper_model == "base"
    assert loaded.translation_provider == "google_free"
    assert loaded.azure_translator_region == "canadacentral"
    assert loaded.auto_speak_translation is True

    # Saving settings never writes secrets
    vault.set_key(GOOGLE_CLOUD_TRANSLATE_KEY, "gc-super-secret")
    loaded.translation_provider = "google_cloud"
    loaded.auto_speak_translation = False
    store.save(loaded)
    raw_disk = settings_path.read_text(encoding="utf-8")
    assert "gc-super-secret" not in raw_disk
    assert "az-secret-123" not in raw_disk


def test_split_chunks_sentence_boundary_and_hard_split() -> None:
    # Sentence boundary split
    s1 = ("First sentence. " * 250).strip()
    s2 = ("Second sentence! " * 250).strip()
    combined = f"{s1} {s2}"
    chunks = _split_chunks(combined, max_chars=4500)
    assert len(chunks) >= 2
    assert all(len(c) <= 4500 for c in chunks)

    # Unbroken 5,000-char token with no spaces or punctuation triggers hard-split
    unbroken = "A" * 5000
    hard_chunks = _split_chunks(unbroken, max_chars=4500)
    assert [len(c) for c in hard_chunks] == [4500, 500]


def test_translation_manager_providers_chunking_headers_and_errors() -> None:
    vault = CredentialStore(backend=InMemoryKeyringBackend())

    # 1) google_free: caches GoogleTranslator per (src, dst), chunks > 4500, falls back on 429
    factory_calls: list[tuple[str, str]] = []
    translate_calls: list[str] = []

    class CachingGoogle:
        def __init__(self, src: str, dst: str) -> None:
            factory_calls.append((src, dst))

        def translate(self, chunk: str) -> str:
            translate_calls.append(chunk)
            return f"FR:{chunk[:12]}"

    free_provider = DeepTranslatorProvider(google_factory=CachingGoogle)
    manager = TranslationManager(credential_store=vault, google_free_provider=free_provider)

    long_en = ("Sentence one. " * 360).strip()  # > 4500 chars
    out1 = manager.translate(long_en, "en-CA", "fr-CA")
    out2 = manager.translate("Another English line", "en-CA", "fr-CA")
    assert len(factory_calls) == 1  # cached across both calls for ("en", "fr")
    assert len(translate_calls) >= 3  # >4500 split into multiple chunks + 1
    assert "FR:" in out1 and "FR:" in out2

    # Rate-limit triggers MyMemory fallback
    class RateLimitedGoogle:
        def __init__(self, _s: str, _d: str) -> None:
            pass

        def translate(self, _c: str) -> str:
            raise TooManyRequests()

    class StubMyMemory:
        def __init__(self, src: str, dst: str) -> None:
            assert (src, dst) == ("en-CA", "fr-CA")

        def translate(self, chunk: str) -> str:
            return f"MM:{chunk}"

    fallback_free = DeepTranslatorProvider(
        google_factory=RateLimitedGoogle,
        mymemory_factory=StubMyMemory,
    )
    assert fallback_free.translate("Hello", "en-CA", "fr-CA") == "MM:Hello"

    # 2) azure: native to=fr-ca, headers, and timeout=5.0
    azure_requests: list[tuple[urllib.request.Request, float | None]] = []

    def fake_azure_urlopen(req: urllib.request.Request, timeout: float | None = None):
        azure_requests.append((req, timeout))
        return _FakeHTTPResponse(
            json.dumps([{"translations": [{"text": "Bonjour du Canada"}]}]).encode("utf-8")
        )

    azure_mgr = TranslationManager(
        credential_store=vault,
        provider_id="azure",
        azure_region="canadacentral",
        azure_urlopen=fake_azure_urlopen,
    )
    with pytest.raises(RuntimeError, match="Missing Azure API key"):
        azure_mgr.translate("Hello", "en-CA", "fr-CA")

    vault.set_key(AZURE_TRANSLATOR_KEY, "az-key-xyz")
    az_result = azure_mgr.translate("Hello from Canada", "en-CA", "fr-CA")
    assert az_result == "Bonjour du Canada"
    req, timeout = azure_requests[0]
    assert timeout == 5.0
    assert "api-version=3.0" in req.full_url
    assert "from=en" in req.full_url
    assert "to=fr-ca" in req.full_url
    assert req.get_header("Ocp-apim-subscription-key") == "az-key-xyz"
    assert req.get_header("Ocp-apim-subscription-region") == "canadacentral"

    # 3) google_cloud: X-goog-api-key header (NOT in URL) and timeout=5.0
    gc_requests: list[tuple[urllib.request.Request, float | None]] = []

    def fake_gc_urlopen(req: urllib.request.Request, timeout: float | None = None):
        gc_requests.append((req, timeout))
        return _FakeHTTPResponse(
            json.dumps(
                {"data": {"translations": [{"translatedText": "C&#39;est officiel"}]}}
            ).encode("utf-8")
        )

    gc_mgr = TranslationManager(
        credential_store=vault,
        provider_id="google_cloud",
        google_cloud_urlopen=fake_gc_urlopen,
    )
    with pytest.raises(RuntimeError, match="Missing Google Cloud API key"):
        gc_mgr.translate("Hello", "en-CA", "fr-CA")

    vault.set_key(GOOGLE_CLOUD_TRANSLATE_KEY, "gc-key-789")
    gc_result = gc_mgr.translate("It is official", "en-CA", "fr-CA")
    assert gc_result == "C'est officiel"
    gc_req, gc_timeout = gc_requests[0]
    assert gc_timeout == 5.0
    assert "key=" not in gc_req.full_url
    assert gc_req.get_header("X-goog-api-key") == "gc-key-789"

    # 4) disabled
    gc_mgr.configure("disabled")
    with pytest.raises(RuntimeError, match="Translation disabled"):
        gc_mgr.translate("Hello", "en-CA", "fr-CA")


def test_edge_tts_uses_in_memory_qbuffer_and_detaches_cleanly(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = EdgeTTSProvider()
    calls: list[tuple[str, object]] = []

    def fake_stop() -> None:
        calls.append(("stop", None))

    def fake_play() -> None:
        calls.append(("play", None))

    def fake_set_source_device(device, source_url=None) -> None:
        calls.append(("setSourceDevice", device))

    monkeypatch.setattr(provider._bridge.player, "stop", fake_stop)
    monkeypatch.setattr(provider._bridge.player, "play", fake_play)
    monkeypatch.setattr(provider._bridge.player, "setSourceDevice", fake_set_source_device)

    with provider._lock:
        provider._speaking = True
        gen = provider._generation

    # Simulate synthesis ready with dummy bytes (no disk temp file)
    before_files = set(tmp_path.iterdir())
    provider._handle_synthesis_ready(gen, b"ID3-FAKE-MP3-BYTES", [])
    first_buf = provider._active_buffer
    assert isinstance(first_buf, QBuffer)
    assert first_buf.isOpen() is True
    assert calls == [
        ("stop", None),
        ("setSourceDevice", None),
        ("setSourceDevice", first_buf),
        ("play", None),
    ]

    # Stopping detaches source device (None), closes buffer, and clears strong references
    provider.stop()
    assert calls[-2:] == [("stop", None), ("setSourceDevice", None)]
    assert first_buf.isOpen() is False
    assert provider._active_buffer is None
    assert provider._active_bytes is None
    assert set(tmp_path.iterdir()) == before_files


def test_whisper_runtime_cuda_dll_fallback_retries_once_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stt = FasterWhisperSTTProvider(model_size="small")
    stt._listening = True
    stt._active_device = "cuda"
    gen = stt._generation

    transcripts: list[tuple[str, bool, str | None]] = []
    from services.stt.base import STTCallbacks

    stt.set_callbacks(
        STTCallbacks(on_transcript=lambda t, f, l: transcripts.append((t, f, l)))
    )

    class BrokenCudaModel:
        def transcribe(self, *_args, **_kwargs):
            raise OSError("Could not locate cudnn_ops64_9.dll")

    class WorkingCpuModel:
        def transcribe(self, *_args, **_kwargs):
            seg = types.SimpleNamespace(text="Bonjour Québec")
            info = types.SimpleNamespace(language="fr")
            return iter([seg]), info

    reload_calls: list[tuple[str, str, str]] = []

    class FakeWhisperModule:
        @staticmethod
        def WhisperModel(size: str, device: str, compute_type: str):
            reload_calls.append((size, device, compute_type))
            return WorkingCpuModel()

    monkeypatch.setitem(sys.modules, "faster_whisper", FakeWhisperModule)

    stt._transcribe_segment(BrokenCudaModel(), np.zeros(1600, dtype=np.float32), gen)
    assert reload_calls == [("small", "cpu", "int8")]
    assert stt._active_device == "cpu"
    assert transcripts == [("Bonjour Québec", True, "fr")]

    # If CPU also fails, it must NOT retry infinitely
    class FailingCpuModel:
        def transcribe(self, *_args, **_kwargs):
            raise RuntimeError("CPU decode error")

    with pytest.raises(RuntimeError, match="CPU decode error"):
        stt._transcribe_segment(FailingCpuModel(), np.zeros(1600, dtype=np.float32), gen)
    assert len(reload_calls) == 1


def _make_window(
    tmp_path: Path,
    translator,
    *,
    settings: OverlaySettings | None = None,
    credential_store: CredentialStore | None = None,
    device_lister=None,
):
    store = SettingsStore(path=tmp_path / "settings.json")
    cfg = settings or OverlaySettings()
    timer_driver = QTimerDriver()
    tts = MockTTSProvider()
    stt = MockSTTProvider()
    ctrl = OverlayController(
        tts=tts,
        stt=stt,
        idle_timeout_ms=5000,
        replace_on_paste=cfg.replace_on_paste,
        initial_language_mode=cfg.language_mode,
        initial_speed=cfg.speed,
        timer_driver=timer_driver,
    )
    bridge = OverlayQtBridge(ctrl)
    win = OverlayWindow(
        controller=ctrl,
        bridge=bridge,
        settings_store=store,
        settings=cfg,
        translator=translator,
        credential_store=credential_store,
        device_lister=device_lister or (lambda _src: []),
    )
    return win, ctrl, tts, stt, bridge, timer_driver


def test_settings_page_translation_controls_and_credential_vault(
    qapp: QApplication,
) -> None:
    vault = CredentialStore(backend=InMemoryKeyringBackend())
    cfg = OverlaySettings()
    page = SettingsPage(cfg, credential_store=vault, device_lister=lambda _s: [])
    try:
        # Default google_free hides credentials container
        assert page.credentials_container.isHidden() is True
        assert page.api_key_edit.echoMode() == QLineEdit.EchoMode.Password

        # Switching to azure reveals region + API key row
        az_idx = page.translation_provider_combo.findData("azure")
        page.translation_provider_combo.setCurrentIndex(az_idx)
        assert page.credentials_container.isHidden() is False
        assert page.azure_region_edit.isHidden() is False
        assert page.key_status_badge.text() == "Not set"

        # Toggle Show/Hide
        page.toggle_key_btn.click()
        assert page.api_key_edit.echoMode() == QLineEdit.EchoMode.Normal
        page.toggle_key_btn.click()
        assert page.api_key_edit.echoMode() == QLineEdit.EchoMode.Password

        # Save stores key in fake CredentialStore, clears line edit, updates badge
        page.api_key_edit.setText("secret-azure-key")
        page.save_key_btn.click()
        assert vault.get_key(AZURE_TRANSLATOR_KEY) == "secret-azure-key"
        assert page.api_key_edit.text() == ""
        assert page.key_status_badge.text() == "Saved in Credential Manager"

        # Clear deletes key and resets badge
        page.clear_key_btn.click()
        assert vault.has_key(AZURE_TRANSLATOR_KEY) is False
        assert page.key_status_badge.text() == "Not set"

        # Switching to google_cloud hides Azure region while keeping key row
        gc_idx = page.translation_provider_combo.findData("google_cloud")
        page.translation_provider_combo.setCurrentIndex(gc_idx)
        assert page.credentials_container.isHidden() is False
        assert page.azure_region_edit.isHidden() is True
    finally:
        page.close()


def test_translate_auto_speak_toggle_disabled_state_gear_and_play_replay(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    translator = MockTranslatorProvider(
        translations={
            ("Hello world today", "fr-CA"): "Bonjour le monde aujourd'hui",
            ("Bonjour le monde aujourd'hui", "en-CA"): "Hello world today",
        }
    )
    cfg = OverlaySettings(auto_speak_translation=False)
    win, ctrl, tts, _stt, bridge, timer_driver = _make_window(
        tmp_path,
        translator,
        settings=cfg,
    )
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()

        # auto_speak_translation=False updates text + badge without speaking
        ctrl.on_paste("Hello world today")
        _pump_until(lambda: win.editor.toPlainText() == "Hello world today")
        tts.complete()
        _pump_until(lambda: ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE)
        speaks_before = len(tts.speak_calls)

        win.translate_btn.click()
        _pump_until(lambda: win.editor.toPlainText() == "Bonjour le monde aujourd'hui")
        assert ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE
        assert ctrl.snapshot().detected_language == "fr-CA"
        assert len(tts.speak_calls) == speaks_before

        # Clicking ▶ replays translated idle text cleanly
        win.play_pause_btn.click()
        _pump_until(
            lambda: ctrl.snapshot().state == OverlayState.TTS_SPEAKING
            and win.play_pause_btn.text() == "⏸"
        )
        assert tts.speak_calls[-1].language == "fr-CA"

        # Clicking ⚙ opens inline Page 1; setting provider=disabled dims/disables 🔤 live
        win.settings_btn.click()
        QCoreApplication.processEvents()
        assert win.is_settings_open() is True
        disabled_idx = win.settings_page.translation_provider_combo.findData("disabled")
        win.settings_page.translation_provider_combo.setCurrentIndex(disabled_idx)
        QCoreApplication.processEvents()
        assert win.translate_btn.isEnabled() is False
        assert [w for w in QApplication.topLevelWidgets() if isinstance(w, QDialog)] == []
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_iridescent_neon_backdrop_hover_ripples_and_paint_smoke(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    translator = MockTranslatorProvider()
    win, _ctrl, _tts, _stt, bridge, timer_driver = _make_window(tmp_path, translator)
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()

        # Verify state palette morphing, magnetic hover spotlight, and click ripple lifecycle
        backdrop = win.backdrop
        backdrop.set_visual_state(OverlayState.TTS_SPEAKING)
        assert backdrop.target_key == OverlayState.TTS_SPEAKING.value
        backdrop.set_hover(QPointF(180.0, 90.0))
        backdrop.trigger_ripple(QPointF(180.0, 90.0))
        assert len(backdrop.active_ripples) == 1

        for _ in range(10):
            backdrop.step(0.03)
        assert backdrop.hover_alpha > 0.5

        # Paint window cleanly (with outer shimmering neon glow halo)
        pixmap_compact = win.grab()
        assert not pixmap_compact.isNull()

        win.translate_btn.trigger_click_ripple()
        assert win.translate_btn.ripple_progress < 1.0
        assert win.translate_btn.focusPolicy() == Qt.FocusPolicy.NoFocus

        backdrop.set_visual_state(OverlayState.STT_LISTENING)
        backdrop.step(0.04)
        backdrop.set_visual_state(OverlayState.IDLE_WAIT_PASTE, translating=True)
        assert backdrop.target_key == "TRANSLATING"
        backdrop.step(0.04)

        # Ripples decay cleanly to zero after duration_s
        backdrop.clear_hover()
        for _ in range(30):
            backdrop.step(0.05)
        assert backdrop.active_ripples == []
        assert backdrop.hover_alpha < 0.05
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()

def test_inline_settings_qstackedwidget_esc_and_tray_zero_popups(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    translator = MockTranslatorProvider()
    fake_devices = [
        AudioDeviceInfo(
            index=7,
            name="Speakers (Realtek Audio) [Loopback]",
            sample_rate=48000,
            channels=2,
            is_loopback=True,
            is_default=True,
        )
    ]
    win, ctrl, _tts, _stt, bridge, timer_driver = _make_window(
        tmp_path,
        translator,
        device_lister=lambda src: fake_devices if src == "system_loopback" else [],
    )
    tray = TrayManager()
    tray.settings_requested.connect(win.open_settings_page)
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 0
        assert win.is_settings_open() is False

        # Clicking ⚙ toggles inline Page 0 -> Page 1 and back
        win.settings_btn.click()
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 1
        assert win.is_settings_open() is True
        assert win.settings_page.device_combo.count() >= 2

        # Pressing Esc while on Page 1 returns to Page 0 without hiding window
        win._on_escape_pressed()
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 0
        assert win.isVisible() is True

        # Tray settings action summons hidden window straight to Page 1
        win.hide_to_tray()
        QCoreApplication.processEvents()
        assert win.isVisible() is False

        tray.settings_action.trigger()
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        assert win.stack.currentIndex() == 1

        # Esc back to Page 0, second Esc hides window
        win._on_escape_pressed()
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 0
        assert win.isVisible() is True

        win._on_escape_pressed()
        QCoreApplication.processEvents()
        assert win.isVisible() is False
        assert [w for w in QApplication.topLevelWidgets() if isinstance(w, QDialog)] == []
    finally:
        win.cancel_background_work()
        bridge.detach()
        timer_driver.cleanup()


def test_engine_button_hot_swaps_tts_manager_and_no_windows_voice_error(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SettingsStore(path=tmp_path / "settings.json")
    cfg = OverlaySettings(tts_engine="neural")
    timer_driver = QTimerDriver()
    primary = MockTTSProvider()
    fallback = MockTTSProvider()
    manager = DualTTSManager(primary=primary, fallback=fallback, preferred_engine="neural")
    stt = MockSTTProvider()
    ctrl = OverlayController(tts=manager, stt=stt, timer_driver=timer_driver)
    bridge = OverlayQtBridge(ctrl)
    win = OverlayWindow(
        controller=ctrl,
        bridge=bridge,
        settings_store=store,
        settings=cfg,
        translator=MockTranslatorProvider(),
    )
    win.engine_changed.connect(manager.set_engine)
    try:
        win.summon(open_controller=True)
        assert win.engine_btn.text() == "⚡ Neural"

        # Active neural speech -> clicking engine_btn hot-swaps to offline and re-speaks!
        ctrl.on_paste("Testing live engine switch")
        _pump_until(lambda: primary.is_speaking() is True)
        assert len(primary.speak_calls) == 1
        assert len(fallback.speak_calls) == 0

        win.engine_btn.click()
        _pump_until(lambda: len(fallback.speak_calls) == 1)
        assert win.engine_btn.text() == "💻 Offline"
        assert manager.preferred_engine == "offline"
        assert primary.is_speaking() is False
        assert fallback.is_speaking() is True
        assert fallback.speak_calls[-1].text == "Testing live engine switch"
        assert store.load().tts_engine == "offline"

        # Paused offline speech -> clicking engine_btn hot-swaps back to neural and resumes speech
        ctrl.toggle_play_pause()
        assert fallback.is_paused() is True
        win.engine_btn.click()
        _pump_until(lambda: len(primary.speak_calls) == 2)
        assert win.engine_btn.text() == "⚡ Neural"
        assert manager.preferred_engine == "neural"
        assert fallback.is_speaking() is False
        assert primary.is_speaking() is True
        assert primary.is_paused() is False
        assert store.load().tts_engine == "neural"
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()

    # QtOfflineTTSProvider with 0 installed voices emits visible status error
    qt_offline = QtOfflineTTSProvider()
    monkeypatch.setattr(qt_offline._engine, "availableVoices", lambda: [])
    qt_offline.refresh_voice_cache()
    err_ctrl = OverlayController(
        tts=qt_offline,
        stt=MockSTTProvider(),
        timer_driver=QTimerDriver(),
    )
    err_ctrl.on_paste("Hello offline voice check")
    snap = err_ctrl.snapshot()
    assert snap.state == OverlayState.IDLE_WAIT_PASTE
    assert snap.status_notice == "No Windows offline voice installed"


def test_hotkey_toggle_ignores_active_window_and_restores_minimized(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    translator = MockTranslatorProvider()
    win, _ctrl, _tts, _stt, bridge, timer_driver = _make_window(tmp_path, translator)
    try:
        # Summon visible window while pretending Edge/another app has focus (isActiveWindow=False)
        win.summon(open_controller=True)
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        monkeypatch.setattr(win, "isActiveWindow", lambda: False)

        # Ctrl+Shift+Space toggle hides immediately even when unfocused
        win.toggle_visibility()
        QCoreApplication.processEvents()
        assert win.isVisible() is False

        # Toggling again when hidden shows & focuses ReadingEditor
        win.toggle_visibility()
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        assert win.focusWidget() is win.editor

        # Toggling when minimized restores instead of hiding
        win.showMinimized()
        QCoreApplication.processEvents()
        assert win.isMinimized() is True
        win.toggle_visibility()
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        assert win.isMinimized() is False
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_stt_resampling_loopback_microphone_silence_notice_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Resampling 48 kHz stereo float32 -> 16 kHz mono float32 (exact 3:1 length)
    stereo_48k = np.full((4800, 2), 0.25, dtype=np.float32)
    mono_16k = resample_to_16k_mono(stereo_48k, src_rate=48000, channels=2, target_rate=16000)
    assert mono_16k.dtype == np.float32
    assert mono_16k.shape == (1600,)
    assert np.allclose(mono_16k, 0.25, atol=1e-4)

    # 44.1 kHz interleaved int16 stereo -> 16 kHz mono float32
    interleaved_i16 = np.tile(np.array([16384, 16384], dtype=np.int16), 4410)
    mono_from_44k = resample_to_16k_mono(interleaved_i16, src_rate=44100, channels=2, target_rate=16000)
    assert mono_from_44k.dtype == np.float32
    assert mono_from_44k.shape == (1600,)
    assert np.allclose(mono_from_44k, 0.5, atol=1e-3)

    # 2) Mocked faster_whisper + pyaudiowpatch loopback stream -> status, levels, transcript, silence notice
    transcribe_langs: list[str | None] = []

    class FakeModel:
        def transcribe(self, _audio, language=None, **_kwargs):
            transcribe_langs.append(language)
            return iter([types.SimpleNamespace(text="Edge video transcript")]), types.SimpleNamespace(language="en")

    class FakeWhisper:
        @staticmethod
        def WhisperModel(_size: str, device: str, compute_type: str):
            return FakeModel()

    class FakeStream:
        def __init__(self, callback):
            self._callback = callback

        def start_stream(self):
            # Push voiced 48 kHz stereo speech + trailing silence to trigger VAD + RMS level
            voiced = np.full((4800, 2), 0.15, dtype=np.float32).tobytes()
            silent = np.zeros((4800, 2), dtype=np.float32).tobytes()
            for _ in range(4):
                self._callback(voiced, 4800, None, 0)
            for _ in range(7):
                self._callback(silent, 4800, None, 0)

        def stop_stream(self):
            pass

        def close(self):
            pass

    class FakePyAudioInstance:
        def get_default_wasapi_loopback(self):
            return {
                "index": 3,
                "name": "Speakers (Loopback)",
                "defaultSampleRate": 48000,
                "maxInputChannels": 2,
            }

        def get_loopback_device_info_generator(self):
            yield self.get_default_wasapi_loopback()

        def open(self, *, stream_callback, **_kwargs):
            return FakeStream(stream_callback)

        def terminate(self):
            pass

    fake_pyaudio_mod = types.SimpleNamespace(
        PyAudio=FakePyAudioInstance,
        paFloat32=1,
        paInt16=8,
        paContinue=0,
        paComplete=1,
    )
    monkeypatch.setitem(sys.modules, "faster_whisper", FakeWhisper)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_pyaudio_mod)

    stt = FasterWhisperSTTProvider(
        model_size="base.en",
        audio_source="system_loopback",
        silence_notice_s=0.5,
    )
    statuses: list[str] = []
    levels: list[float] = []
    transcripts: list[tuple[str, bool, str | None]] = []
    errors: list[str] = []
    stt.set_callbacks(
        STTCallbacks(
            on_status=statuses.append,
            on_level=levels.append,
            on_transcript=lambda t, f, l: transcripts.append((t, f, l)),
            on_error=errors.append,
        )
    )
    stt.start(language="fr")  # base.en must still pass language="en" cleanly
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline and not transcripts:
        time.sleep(0.02)
    stt.stop()

    assert errors == []
    assert "Listening (System Audio)…" in statuses
    assert any(lvl > 0.1 for lvl in levels)
    assert transcripts == [("Edge video transcript", True, "en")]
    assert transcribe_langs == ["en"]

    # 3) Microphone selection via mocked sounddevice + missing device surfaces error
    class FakeSoundDevice:
        class default:  # noqa: N801
            device = (1, 0)

        @staticmethod
        def query_devices():
            return [
                {
                    "index": 1,
                    "name": "Desk Mic",
                    "max_input_channels": 1,
                    "default_samplerate": 16000,
                }
            ]

        class InputStream:
            def __init__(self, *, callback, **_kwargs):
                self._cb = callback

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

    monkeypatch.setitem(sys.modules, "sounddevice", FakeSoundDevice)
    mic_stt = FasterWhisperSTTProvider(
        model_size="base.en",
        audio_source="microphone",
        silence_notice_s=0.5,
    )
    mic_statuses: list[str] = []
    mic_stt.set_callbacks(STTCallbacks(on_status=mic_statuses.append))
    mic_stt.start(language="en")
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and "No audio signal" not in mic_statuses:
        time.sleep(0.02)
    mic_stt.stop()
    assert "Listening (Microphone)…" in mic_statuses
    assert "No audio signal" in mic_statuses


def test_translation_direction_from_text_voice_sync_and_echo_rejection(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    # 1) Echo helper checks
    assert is_untranslated_echo("ok", "ok") is False  # <= 3 chars allowed
    assert is_untranslated_echo("12345", "12345") is False  # non-lexical
    assert is_untranslated_echo("Good morning", "  good morning  ") is True

    # 2) Clicking 🔤 on English text while 👄 is locked to FR_CA translates EN -> FR and speaks FR
    translator = MockTranslatorProvider(
        translations={
            ("Good morning everyone", "fr-CA"): "Bonjour tout le monde",
            ("Bonjour tout le monde", "en-CA"): "Good morning everyone",
        }
    )
    cfg = OverlaySettings(language_mode="fr-CA", auto_speak_translation=True)
    win, ctrl, tts, _stt, bridge, timer_driver = _make_window(
        tmp_path,
        translator,
        settings=cfg,
    )
    try:
        win.summon(open_controller=True)
        ctrl.on_paste("Good morning everyone")
        _pump_until(lambda: win.editor.toPlainText() == "Good morning everyone")
        assert ctrl.snapshot().language_mode == LanguageMode.FR_CA

        win.translate_btn.click()
        _pump_until(
            lambda: win.editor.toPlainText() == "Bonjour tout le monde"
            and ctrl.snapshot().state == OverlayState.TTS_SPEAKING
        )
        assert ctrl.snapshot().detected_language == "fr-CA"
        assert tts.speak_calls[-1].language == "fr-CA"

        # 3) Translating FR -> EN while locked to FR_CA updates language_mode to EN_CA so EN voice speaks!
        win.translate_btn.click()
        _pump_until(
            lambda: win.editor.toPlainText() == "Good morning everyone"
            and ctrl.snapshot().language_mode == LanguageMode.EN_CA
        )
        assert win.language_pill.text() == "👄 EN"
        assert tts.speak_calls[-1].language == "en-CA"
        assert SettingsStore(path=tmp_path / "settings.json").load().language_mode == "en-CA"
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()

    # 4) Untranslated echo triggers Google -> MyMemory fallback, validates supported locales,
    #    and raises 'Translation failed (unchanged)' when both echo
    mm_locales_seen: list[tuple[str, str]] = []

    class EchoGoogle:
        def __init__(self, _s: str, _d: str) -> None:
            pass

        def translate(self, chunk: str) -> str:
            return f"  {chunk.upper()} "  # untranslated echo ignoring case/whitespace

    class ValidatingMyMemory:
        def __init__(self, src: str, dst: str) -> None:
            mm_locales_seen.append((src, dst))

        def get_supported_languages(self, as_dict: bool = False):
            assert as_dict is True
            return {"english us": "en-US", "french": "fr-FR"}

        def translate(self, chunk: str) -> str:
            return f"FR:{chunk}"

    echo_to_mm = DeepTranslatorProvider(
        google_factory=EchoGoogle,
        mymemory_factory=ValidatingMyMemory,
    )
    assert echo_to_mm.translate("Hello friend", "en-CA", "fr-CA") == "FR:Hello friend"
    assert ("en-US", "fr-FR") in mm_locales_seen

    class EchoMyMemory:
        def __init__(self, _s: str, _d: str) -> None:
            pass

        def translate(self, chunk: str) -> str:
            return chunk  # persistent echo

    persistent_echo = DeepTranslatorProvider(
        google_factory=EchoGoogle,
        mymemory_factory=EchoMyMemory,
    )
    with pytest.raises(RuntimeError, match=r"Translation failed \(unchanged\)"):
        persistent_echo.translate("Untranslated English", "en-CA", "fr-CA")

    # End-to-end UI check: persistent echo leaves original FR lock + English text untouched
    echo_win, echo_ctrl, echo_tts, _echo_stt, echo_bridge, echo_timer = _make_window(
        tmp_path,
        persistent_echo,
        settings=OverlaySettings(language_mode="fr-CA"),
    )
    try:
        echo_win.summon(open_controller=True)
        echo_ctrl.on_paste("Untranslated English")
        _pump_until(lambda: echo_win.editor.toPlainText() == "Untranslated English")
        echo_tts.complete()
        speaks_before = len(echo_tts.speak_calls)

        echo_win.translate_btn.click()
        _pump_until(lambda: echo_win.language_pill.text() == "Translation failed (unchanged)")
        assert echo_win.editor.toPlainText() == "Untranslated English"
        assert echo_ctrl.snapshot().language_mode == LanguageMode.FR_CA
        assert len(echo_tts.speak_calls) == speaks_before
    finally:
        echo_win.cancel_background_work()
        echo_win.hide_to_tray()
        echo_bridge.detach()
        echo_timer.cleanup()


def test_auto_stt_delay_settings_clamping_live_update_and_placeholders(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    # 1) SettingsStore clamping and round-trip
    settings_path = tmp_path / "delay_settings.json"
    store = SettingsStore(path=settings_path)
    assert store.load().auto_stt_delay_seconds == 5

    settings_path.write_text(json.dumps({"auto_stt_delay_seconds": 0}), encoding="utf-8")
    assert store.load().auto_stt_delay_seconds == 1

    settings_path.write_text(json.dumps({"auto_stt_delay_seconds": 999}), encoding="utf-8")
    assert store.load().auto_stt_delay_seconds == 60

    # 2) Inline SettingsPage spinbox updates controller & placeholder live
    translator = MockTranslatorProvider()
    cfg = OverlaySettings(auto_stt_delay_seconds=5)
    win, ctrl, _tts, stt, bridge, timer_driver = _make_window(
        tmp_path,
        translator,
        settings=cfg,
    )
    try:
        win.summon(open_controller=True)
        _pump_until(lambda: "listening in 5s" in win.editor.placeholderText())
        assert ctrl.snapshot().countdown_duration_ms == 5000

        win.open_settings_page()
        assert win.settings_page.auto_stt_delay_spin.value() == 5
        win.settings_page.auto_stt_delay_spin.setValue(12)
        QCoreApplication.processEvents()
        win.close_settings_page()

        _pump_until(lambda: ctrl.snapshot().countdown_duration_ms == 12000)
        assert win.editor.placeholderText() == "Paste text to read aloud… or listening in 12s"
        assert SettingsStore(path=tmp_path / "settings.json").load().auto_stt_delay_seconds == 12

        # Cleared-wait placeholder also reflects custom delay
        ctrl.set_idle_timeout_ms(8000)
        ctrl._start_stt_locked()
        stt.emit_transcript("Temporary note", is_final=True)
        ctrl.on_text_area_clicked()
        snap = ctrl.snapshot()
        assert snap.state == OverlayState.STT_CLEARED_WAIT_PASTE
        assert snap.placeholder == "Paste internet text now (8s)…"
        assert snap.countdown_duration_ms == 8000
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()

def test_inline_settings_qstackedwidget_esc_and_tray_zero_popups(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    translator = MockTranslatorProvider()
    fake_devices = [
        AudioDeviceInfo(
            index=7,
            name="Speakers (Realtek Audio) [Loopback]",
            sample_rate=48000,
            channels=2,
            is_loopback=True,
            is_default=True,
        )
    ]
    win, ctrl, _tts, _stt, bridge, timer_driver = _make_window(
        tmp_path,
        translator,
        device_lister=lambda src: fake_devices if src == "system_loopback" else [],
    )
    tray = TrayManager()
    tray.settings_requested.connect(win.open_settings_page)
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 0
        assert win.is_settings_open() is False

        # Clicking ⚙ toggles inline Page 0 -> Page 1 and back
        win.settings_btn.click()
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 1
        assert win.is_settings_open() is True
        assert win.settings_page.device_combo.count() >= 2

        # Pressing Esc while on Page 1 returns to Page 0 without hiding window
        win._on_escape_pressed()
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 0
        assert win.isVisible() is True

        # Tray settings action summons hidden window straight to Page 1
        win.hide_to_tray()
        QCoreApplication.processEvents()
        assert win.isVisible() is False

        tray.settings_action.trigger()
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        assert win.stack.currentIndex() == 1

        # Esc back to Page 0, second Esc hides window
        win._on_escape_pressed()
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 0
        assert win.isVisible() is True

        win._on_escape_pressed()
        QCoreApplication.processEvents()
        assert win.isVisible() is False
        assert [w for w in QApplication.topLevelWidgets() if isinstance(w, QDialog)] == []
    finally:
        win.cancel_background_work()
        bridge.detach()
        timer_driver.cleanup()


def test_engine_button_hot_swaps_tts_manager_and_no_windows_voice_error(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SettingsStore(path=tmp_path / "settings.json")
    cfg = OverlaySettings(tts_engine="neural")
    timer_driver = QTimerDriver()
    primary = MockTTSProvider()
    fallback = MockTTSProvider()
    manager = DualTTSManager(primary=primary, fallback=fallback, preferred_engine="neural")
    stt = MockSTTProvider()
    ctrl = OverlayController(tts=manager, stt=stt, timer_driver=timer_driver)
    bridge = OverlayQtBridge(ctrl)
    win = OverlayWindow(
        controller=ctrl,
        bridge=bridge,
        settings_store=store,
        settings=cfg,
        translator=MockTranslatorProvider(),
    )
    win.engine_changed.connect(manager.set_engine)
    try:
        win.summon(open_controller=True)
        assert win.engine_btn.text() == "⚡ Neural"

        # Active neural speech -> clicking engine_btn hot-swaps to offline and re-speaks!
        ctrl.on_paste("Testing live engine switch")
        _pump_until(lambda: primary.is_speaking() is True)
        assert len(primary.speak_calls) == 1
        assert len(fallback.speak_calls) == 0

        win.engine_btn.click()
        _pump_until(lambda: len(fallback.speak_calls) == 1)
        assert win.engine_btn.text() == "💻 Offline"
        assert manager.preferred_engine == "offline"
        assert primary.is_speaking() is False
        assert fallback.is_speaking() is True
        assert fallback.speak_calls[-1].text == "Testing live engine switch"
        assert store.load().tts_engine == "offline"

        # Paused offline speech -> clicking engine_btn hot-swaps back to neural and resumes speech
        ctrl.toggle_play_pause()
        assert fallback.is_paused() is True
        win.engine_btn.click()
        _pump_until(lambda: len(primary.speak_calls) == 2)
        assert win.engine_btn.text() == "⚡ Neural"
        assert manager.preferred_engine == "neural"
        assert fallback.is_speaking() is False
        assert primary.is_speaking() is True
        assert primary.is_paused() is False
        assert store.load().tts_engine == "neural"
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()

    # QtOfflineTTSProvider with 0 installed voices emits visible status error
    qt_offline = QtOfflineTTSProvider()
    monkeypatch.setattr(qt_offline._engine, "availableVoices", lambda: [])
    qt_offline.refresh_voice_cache()
    err_ctrl = OverlayController(
        tts=qt_offline,
        stt=MockSTTProvider(),
        timer_driver=QTimerDriver(),
    )
    err_ctrl.on_paste("Hello offline voice check")
    snap = err_ctrl.snapshot()
    assert snap.state == OverlayState.IDLE_WAIT_PASTE
    assert snap.status_notice == "No Windows offline voice installed"


def test_hotkey_toggle_ignores_active_window_and_restores_minimized(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    translator = MockTranslatorProvider()
    win, _ctrl, _tts, _stt, bridge, timer_driver = _make_window(tmp_path, translator)
    try:
        # Summon visible window while pretending Edge/another app has focus (isActiveWindow=False)
        win.summon(open_controller=True)
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        monkeypatch.setattr(win, "isActiveWindow", lambda: False)

        # Ctrl+Shift+Space toggle hides immediately even when unfocused
        win.toggle_visibility()
        QCoreApplication.processEvents()
        assert win.isVisible() is False

        # Toggling again when hidden shows & focuses ReadingEditor
        win.toggle_visibility()
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        assert win.focusWidget() is win.editor

        # Toggling when minimized restores instead of hiding
        win.showMinimized()
        QCoreApplication.processEvents()
        assert win.isMinimized() is True
        win.toggle_visibility()
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        assert win.isMinimized() is False
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_stt_resampling_loopback_microphone_silence_notice_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Resampling 48 kHz stereo float32 -> 16 kHz mono float32 (exact 3:1 length)
    stereo_48k = np.full((4800, 2), 0.25, dtype=np.float32)
    mono_16k = resample_to_16k_mono(stereo_48k, src_rate=48000, channels=2, target_rate=16000)
    assert mono_16k.dtype == np.float32
    assert mono_16k.shape == (1600,)
    assert np.allclose(mono_16k, 0.25, atol=1e-4)

    # 44.1 kHz interleaved int16 stereo -> 16 kHz mono float32
    interleaved_i16 = np.tile(np.array([16384, 16384], dtype=np.int16), 4410)
    mono_from_44k = resample_to_16k_mono(interleaved_i16, src_rate=44100, channels=2, target_rate=16000)
    assert mono_from_44k.dtype == np.float32
    assert mono_from_44k.shape == (1600,)
    assert np.allclose(mono_from_44k, 0.5, atol=1e-3)

    # 2) Mocked faster_whisper + pyaudiowpatch loopback stream -> status, levels, transcript, silence notice
    transcribe_langs: list[str | None] = []

    class FakeModel:
        def transcribe(self, _audio, language=None, **_kwargs):
            transcribe_langs.append(language)
            return iter([types.SimpleNamespace(text="Edge video transcript")]), types.SimpleNamespace(language="en")

    class FakeWhisper:
        @staticmethod
        def WhisperModel(_size: str, device: str, compute_type: str):
            return FakeModel()

    class FakeStream:
        def __init__(self, callback):
            self._callback = callback

        def start_stream(self):
            # Push voiced 48 kHz stereo speech + trailing silence to trigger VAD + RMS level
            voiced = np.full((4800, 2), 0.15, dtype=np.float32).tobytes()
            silent = np.zeros((4800, 2), dtype=np.float32).tobytes()
            for _ in range(4):
                self._callback(voiced, 4800, None, 0)
            for _ in range(7):
                self._callback(silent, 4800, None, 0)

        def stop_stream(self):
            pass

        def close(self):
            pass

    class FakePyAudioInstance:
        def get_default_wasapi_loopback(self):
            return {
                "index": 3,
                "name": "Speakers (Loopback)",
                "defaultSampleRate": 48000,
                "maxInputChannels": 2,
            }

        def get_loopback_device_info_generator(self):
            yield self.get_default_wasapi_loopback()

        def open(self, *, stream_callback, **_kwargs):
            return FakeStream(stream_callback)

        def terminate(self):
            pass

    fake_pyaudio_mod = types.SimpleNamespace(
        PyAudio=FakePyAudioInstance,
        paFloat32=1,
        paInt16=8,
        paContinue=0,
        paComplete=1,
    )
    monkeypatch.setitem(sys.modules, "faster_whisper", FakeWhisper)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_pyaudio_mod)

    stt = FasterWhisperSTTProvider(
        model_size="base.en",
        audio_source="system_loopback",
        silence_notice_s=0.5,
    )
    statuses: list[str] = []
    levels: list[float] = []
    transcripts: list[tuple[str, bool, str | None]] = []
    errors: list[str] = []
    stt.set_callbacks(
        STTCallbacks(
            on_status=statuses.append,
            on_level=levels.append,
            on_transcript=lambda t, f, l: transcripts.append((t, f, l)),
            on_error=errors.append,
        )
    )
    stt.start(language="fr")  # base.en must still pass language="en" cleanly
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline and not transcripts:
        time.sleep(0.02)
    stt.stop()

    assert errors == []
    assert "Listening (System Audio)…" in statuses
    assert any(lvl > 0.1 for lvl in levels)
    assert transcripts == [("Edge video transcript", True, "en")]
    assert transcribe_langs == ["en"]

    # 3) Microphone selection via mocked sounddevice + missing device surfaces error
    class FakeSoundDevice:
        class default:  # noqa: N801
            device = (1, 0)

        @staticmethod
        def query_devices():
            return [
                {
                    "index": 1,
                    "name": "Desk Mic",
                    "max_input_channels": 1,
                    "default_samplerate": 16000,
                }
            ]

        class InputStream:
            def __init__(self, *, callback, **_kwargs):
                self._cb = callback

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

    monkeypatch.setitem(sys.modules, "sounddevice", FakeSoundDevice)
    mic_stt = FasterWhisperSTTProvider(
        model_size="base.en",
        audio_source="microphone",
        silence_notice_s=0.5,
    )
    mic_statuses: list[str] = []
    mic_stt.set_callbacks(STTCallbacks(on_status=mic_statuses.append))
    mic_stt.start(language="en")
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and "No audio signal" not in mic_statuses:
        time.sleep(0.02)
    mic_stt.stop()
    assert "Listening (Microphone)…" in mic_statuses
    assert "No audio signal" in mic_statuses


def test_translation_direction_from_text_voice_sync_and_echo_rejection(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    # 1) Echo helper checks
    assert is_untranslated_echo("ok", "ok") is False  # <= 3 chars allowed
    assert is_untranslated_echo("12345", "12345") is False  # non-lexical
    assert is_untranslated_echo("Good morning", "  good morning  ") is True

    # 2) Clicking 🔤 on English text while 👄 is locked to FR_CA translates EN -> FR and speaks FR
    translator = MockTranslatorProvider(
        translations={
            ("Good morning everyone", "fr-CA"): "Bonjour tout le monde",
            ("Bonjour tout le monde", "en-CA"): "Good morning everyone",
        }
    )
    cfg = OverlaySettings(language_mode="fr-CA", auto_speak_translation=True)
    win, ctrl, tts, _stt, bridge, timer_driver = _make_window(
        tmp_path,
        translator,
        settings=cfg,
    )
    try:
        win.summon(open_controller=True)
        ctrl.on_paste("Good morning everyone")
        _pump_until(lambda: win.editor.toPlainText() == "Good morning everyone")
        assert ctrl.snapshot().language_mode == LanguageMode.FR_CA

        win.translate_btn.click()
        _pump_until(
            lambda: win.editor.toPlainText() == "Bonjour tout le monde"
            and ctrl.snapshot().state == OverlayState.TTS_SPEAKING
        )
        assert ctrl.snapshot().detected_language == "fr-CA"
        assert tts.speak_calls[-1].language == "fr-CA"

        # 3) Translating FR -> EN while locked to FR_CA updates language_mode to EN_CA so EN voice speaks!
        win.translate_btn.click()
        _pump_until(
            lambda: win.editor.toPlainText() == "Good morning everyone"
            and ctrl.snapshot().language_mode == LanguageMode.EN_CA
        )
        assert win.language_pill.text() == "👄 EN"
        assert tts.speak_calls[-1].language == "en-CA"
        assert SettingsStore(path=tmp_path / "settings.json").load().language_mode == "en-CA"
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()

    # 4) Untranslated echo triggers Google -> MyMemory fallback, validates supported locales,
    #    and raises 'Translation failed (unchanged)' when both echo
    mm_locales_seen: list[tuple[str, str]] = []

    class EchoGoogle:
        def __init__(self, _s: str, _d: str) -> None:
            pass

        def translate(self, chunk: str) -> str:
            return f"  {chunk.upper()} "  # untranslated echo ignoring case/whitespace

    class ValidatingMyMemory:
        def __init__(self, src: str, dst: str) -> None:
            mm_locales_seen.append((src, dst))

        def get_supported_languages(self, as_dict: bool = False):
            assert as_dict is True
            return {"english us": "en-US", "french": "fr-FR"}

        def translate(self, chunk: str) -> str:
            return f"FR:{chunk}"

    echo_to_mm = DeepTranslatorProvider(
        google_factory=EchoGoogle,
        mymemory_factory=ValidatingMyMemory,
    )
    assert echo_to_mm.translate("Hello friend", "en-CA", "fr-CA") == "FR:Hello friend"
    assert ("en-US", "fr-FR") in mm_locales_seen

    class EchoMyMemory:
        def __init__(self, _s: str, _d: str) -> None:
            pass

        def translate(self, chunk: str) -> str:
            return chunk  # persistent echo

    persistent_echo = DeepTranslatorProvider(
        google_factory=EchoGoogle,
        mymemory_factory=EchoMyMemory,
    )
    with pytest.raises(RuntimeError, match=r"Translation failed \(unchanged\)"):
        persistent_echo.translate("Untranslated English", "en-CA", "fr-CA")

    # End-to-end UI check: persistent echo leaves original FR lock + English text untouched
    echo_win, echo_ctrl, echo_tts, _echo_stt, echo_bridge, echo_timer = _make_window(
        tmp_path,
        persistent_echo,
        settings=OverlaySettings(language_mode="fr-CA"),
    )
    try:
        echo_win.summon(open_controller=True)
        echo_ctrl.on_paste("Untranslated English")
        _pump_until(lambda: echo_win.editor.toPlainText() == "Untranslated English")
        echo_tts.complete()
        speaks_before = len(echo_tts.speak_calls)

        echo_win.translate_btn.click()
        _pump_until(lambda: echo_win.language_pill.text() == "Translation failed (unchanged)")
        assert echo_win.editor.toPlainText() == "Untranslated English"
        assert echo_ctrl.snapshot().language_mode == LanguageMode.FR_CA
        assert len(echo_tts.speak_calls) == speaks_before
    finally:
        echo_win.cancel_background_work()
        echo_win.hide_to_tray()
        echo_bridge.detach()
        echo_timer.cleanup()


def test_animated_gradient_text_and_word_highlight_glide_transitions(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    translator = MockTranslatorProvider()
    win, ctrl, tts, _stt, bridge, timer_driver = _make_window(tmp_path, translator)
    try:
        win.summon(open_controller=True)
        ctrl.on_paste("Bonjour Montréal colorful iridescent speech reading")
        _pump_until(lambda: "Bonjour Montréal" in win.editor.toPlainText())

        # Step gradient phase and capture rendered editor pixels
        win.editor.advance_visuals(0.03, 1.4)
        img = win.editor.grab().toImage()
        assert not img.isNull()
        bright_colors = {
            (
                img.pixelColor(x, y).red(),
                img.pixelColor(x, y).green(),
                img.pixelColor(x, y).blue(),
            )
            for x in range(0, img.width(), 3)
            for y in range(0, min(80, img.height()), 2)
            if img.pixelColor(x, y).alpha() > 210
            and max(
                img.pixelColor(x, y).red(),
                img.pixelColor(x, y).green(),
                img.pixelColor(x, y).blue(),
            )
            >= 180
        }
        assert len(bright_colors) >= 15

        # First spoken word triggers emphasis pop and rounded capsule
        tts.emit_word_boundary(0, 7)  # "Bonjour"
        _pump_until(lambda: win.editor.animated_word_rect is not None)
        first_rect = win.editor.animated_word_rect
        assert first_rect is not None
        assert win.editor.emphasis_pop == 1.0

        # Second spoken word on the same line spawns afterglow trail and glides smoothly
        tts.emit_word_boundary(8, 8)  # "Montréal"
        QCoreApplication.processEvents()
        assert win.editor.trail_count >= 1
        mid_rect_before = win.editor.animated_word_rect
        assert mid_rect_before is not None

        for step_idx in range(6):
            win.editor.advance_visuals(0.02, 2.0 + step_idx * 0.2)
        glided_rect = win.editor.animated_word_rect
        assert glided_rect is not None
        assert glided_rect.x() > first_rect.x()
        assert 0.0 < win.editor.emphasis_pop < 1.0

        # Render full frame with active capsule + emphasis overlay + trails cleanly
        frame_with_highlight = win.grab()
        assert not frame_with_highlight.isNull()

        # Clearing highlight fades out final trail smoothly
        tts.complete()
        _pump_until(lambda: win.editor.animated_word_rect is None)
        for _ in range(25):
            win.editor.advance_visuals(0.04, 4.0)
        assert win.editor.trail_count == 0
    finally:
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_inline_settings_qstackedwidget_esc_and_tray_zero_popups(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    translator = MockTranslatorProvider()
    fake_devices = [
        AudioDeviceInfo(
            index=7,
            name="Speakers (Realtek Audio) [Loopback]",
            sample_rate=48000,
            channels=2,
            is_loopback=True,
            is_default=True,
        )
    ]
    win, ctrl, _tts, _stt, bridge, timer_driver = _make_window(
        tmp_path,
        translator,
        device_lister=lambda src: fake_devices if src == "system_loopback" else [],
    )
    tray = TrayManager()
    tray.settings_requested.connect(win.open_settings_page)
    try:
        win.summon(open_controller=True)
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 0
        assert win.is_settings_open() is False

        # Clicking ⚙ toggles inline Page 0 -> Page 1 and back
        win.settings_btn.click()
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 1
        assert win.is_settings_open() is True
        assert win.settings_page.device_combo.count() >= 2

        # Pressing Esc while on Page 1 returns to Page 0 without hiding window
        win._on_escape_pressed()
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 0
        assert win.isVisible() is True

        # Tray settings action summons hidden window straight to Page 1
        win.hide_to_tray()
        QCoreApplication.processEvents()
        assert win.isVisible() is False

        tray.settings_action.trigger()
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        assert win.stack.currentIndex() == 1

        # Esc back to Page 0, second Esc hides window
        win._on_escape_pressed()
        QCoreApplication.processEvents()
        assert win.stack.currentIndex() == 0
        assert win.isVisible() is True

        win._on_escape_pressed()
        QCoreApplication.processEvents()
        assert win.isVisible() is False
        assert [w for w in QApplication.topLevelWidgets() if isinstance(w, QDialog)] == []
    finally:
        win.cancel_background_work()
        bridge.detach()
        timer_driver.cleanup()


def test_engine_button_hot_swaps_tts_manager_and_no_windows_voice_error(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SettingsStore(path=tmp_path / "settings.json")
    cfg = OverlaySettings(tts_engine="neural")
    timer_driver = QTimerDriver()
    primary = MockTTSProvider()
    fallback = MockTTSProvider()
    manager = DualTTSManager(primary=primary, fallback=fallback, preferred_engine="neural")
    stt = MockSTTProvider()
    ctrl = OverlayController(tts=manager, stt=stt, timer_driver=timer_driver)
    bridge = OverlayQtBridge(ctrl)
    win = OverlayWindow(
        controller=ctrl,
        bridge=bridge,
        settings_store=store,
        settings=cfg,
        translator=MockTranslatorProvider(),
    )
    win.engine_changed.connect(manager.set_engine)
    try:
        win.summon(open_controller=True)
        assert win.engine_btn.text() == "⚡ Neural"

        # Active neural speech -> clicking engine_btn hot-swaps to offline and re-speaks!
        ctrl.on_paste("Testing live engine switch")
        _pump_until(lambda: primary.is_speaking() is True)
        assert len(primary.speak_calls) == 1
        assert len(fallback.speak_calls) == 0

        win.engine_btn.click()
        _pump_until(lambda: len(fallback.speak_calls) == 1)
        assert win.engine_btn.text() == "💻 Offline"
        assert manager.preferred_engine == "offline"
        assert primary.is_speaking() is False
        assert fallback.is_speaking() is True
        assert fallback.speak_calls[-1].text == "Testing live engine switch"
        assert store.load().tts_engine == "offline"

        # Paused offline speech -> clicking engine_btn hot-swaps back to neural and resumes speech
        ctrl.toggle_play_pause()
        assert fallback.is_paused() is True
        win.engine_btn.click()
        _pump_until(lambda: len(primary.speak_calls) == 2)
        assert win.engine_btn.text() == "⚡ Neural"
        assert manager.preferred_engine == "neural"
        assert fallback.is_speaking() is False
        assert primary.is_speaking() is True
        assert primary.is_paused() is False
        assert store.load().tts_engine == "neural"
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()

    # QtOfflineTTSProvider with 0 installed voices emits visible status error
    qt_offline = QtOfflineTTSProvider()
    monkeypatch.setattr(qt_offline._engine, "availableVoices", lambda: [])
    qt_offline.refresh_voice_cache()
    err_ctrl = OverlayController(
        tts=qt_offline,
        stt=MockSTTProvider(),
        timer_driver=QTimerDriver(),
    )
    err_ctrl.on_paste("Hello offline voice check")
    snap = err_ctrl.snapshot()
    assert snap.state == OverlayState.IDLE_WAIT_PASTE
    assert snap.status_notice == "No Windows offline voice installed"


def test_hotkey_toggle_ignores_active_window_and_restores_minimized(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    translator = MockTranslatorProvider()
    win, _ctrl, _tts, _stt, bridge, timer_driver = _make_window(tmp_path, translator)
    try:
        # Summon visible window while pretending Edge/another app has focus (isActiveWindow=False)
        win.summon(open_controller=True)
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        monkeypatch.setattr(win, "isActiveWindow", lambda: False)

        # Ctrl+Shift+Space toggle hides immediately even when unfocused
        win.toggle_visibility()
        QCoreApplication.processEvents()
        assert win.isVisible() is False

        # Toggling again when hidden shows & focuses ReadingEditor
        win.toggle_visibility()
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        assert win.focusWidget() is win.editor

        # Toggling when minimized restores instead of hiding
        win.showMinimized()
        QCoreApplication.processEvents()
        assert win.isMinimized() is True
        win.toggle_visibility()
        QCoreApplication.processEvents()
        assert win.isVisible() is True
        assert win.isMinimized() is False
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()


def test_stt_resampling_loopback_microphone_silence_notice_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Resampling 48 kHz stereo float32 -> 16 kHz mono float32 (exact 3:1 length)
    stereo_48k = np.full((4800, 2), 0.25, dtype=np.float32)
    mono_16k = resample_to_16k_mono(stereo_48k, src_rate=48000, channels=2, target_rate=16000)
    assert mono_16k.dtype == np.float32
    assert mono_16k.shape == (1600,)
    assert np.allclose(mono_16k, 0.25, atol=1e-4)

    # 44.1 kHz interleaved int16 stereo -> 16 kHz mono float32
    interleaved_i16 = np.tile(np.array([16384, 16384], dtype=np.int16), 4410)
    mono_from_44k = resample_to_16k_mono(interleaved_i16, src_rate=44100, channels=2, target_rate=16000)
    assert mono_from_44k.dtype == np.float32
    assert mono_from_44k.shape == (1600,)
    assert np.allclose(mono_from_44k, 0.5, atol=1e-3)

    # 2) Mocked faster_whisper + pyaudiowpatch loopback stream -> status, levels, transcript, silence notice
    transcribe_langs: list[str | None] = []

    class FakeModel:
        def transcribe(self, _audio, language=None, **_kwargs):
            transcribe_langs.append(language)
            return iter([types.SimpleNamespace(text="Edge video transcript")]), types.SimpleNamespace(language="en")

    class FakeWhisper:
        @staticmethod
        def WhisperModel(_size: str, device: str, compute_type: str):
            return FakeModel()

    class FakeStream:
        def __init__(self, callback):
            self._callback = callback

        def start_stream(self):
            # Push voiced 48 kHz stereo speech + trailing silence to trigger VAD + RMS level
            voiced = np.full((4800, 2), 0.15, dtype=np.float32).tobytes()
            silent = np.zeros((4800, 2), dtype=np.float32).tobytes()
            for _ in range(4):
                self._callback(voiced, 4800, None, 0)
            for _ in range(7):
                self._callback(silent, 4800, None, 0)

        def stop_stream(self):
            pass

        def close(self):
            pass

    class FakePyAudioInstance:
        def get_default_wasapi_loopback(self):
            return {
                "index": 3,
                "name": "Speakers (Loopback)",
                "defaultSampleRate": 48000,
                "maxInputChannels": 2,
            }

        def get_loopback_device_info_generator(self):
            yield self.get_default_wasapi_loopback()

        def open(self, *, stream_callback, **_kwargs):
            return FakeStream(stream_callback)

        def terminate(self):
            pass

    fake_pyaudio_mod = types.SimpleNamespace(
        PyAudio=FakePyAudioInstance,
        paFloat32=1,
        paInt16=8,
        paContinue=0,
        paComplete=1,
    )
    monkeypatch.setitem(sys.modules, "faster_whisper", FakeWhisper)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_pyaudio_mod)

    stt = FasterWhisperSTTProvider(
        model_size="base.en",
        audio_source="system_loopback",
        silence_notice_s=0.5,
    )
    statuses: list[str] = []
    levels: list[float] = []
    transcripts: list[tuple[str, bool, str | None]] = []
    errors: list[str] = []
    stt.set_callbacks(
        STTCallbacks(
            on_status=statuses.append,
            on_level=levels.append,
            on_transcript=lambda t, f, l: transcripts.append((t, f, l)),
            on_error=errors.append,
        )
    )
    stt.start(language="fr")  # base.en must still pass language="en" cleanly
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline and not transcripts:
        time.sleep(0.02)
    stt.stop()

    assert errors == []
    assert "Listening (System Audio)…" in statuses
    assert any(lvl > 0.1 for lvl in levels)
    assert transcripts == [("Edge video transcript", True, "en")]
    assert transcribe_langs == ["en"]

    # 3) Microphone selection via mocked sounddevice + missing device surfaces error
    class FakeSoundDevice:
        class default:  # noqa: N801
            device = (1, 0)

        @staticmethod
        def query_devices():
            return [
                {
                    "index": 1,
                    "name": "Desk Mic",
                    "max_input_channels": 1,
                    "default_samplerate": 16000,
                }
            ]

        class InputStream:
            def __init__(self, *, callback, **_kwargs):
                self._cb = callback

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

    monkeypatch.setitem(sys.modules, "sounddevice", FakeSoundDevice)
    mic_stt = FasterWhisperSTTProvider(
        model_size="base.en",
        audio_source="microphone",
        silence_notice_s=0.5,
    )
    mic_statuses: list[str] = []
    mic_stt.set_callbacks(STTCallbacks(on_status=mic_statuses.append))
    mic_stt.start(language="en")
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and "No audio signal" not in mic_statuses:
        time.sleep(0.02)
    mic_stt.stop()
    assert "Listening (Microphone)…" in mic_statuses
    assert "No audio signal" in mic_statuses


def test_translation_direction_from_text_voice_sync_and_echo_rejection(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    # 1) Echo helper checks
    assert is_untranslated_echo("ok", "ok") is False  # <= 3 chars allowed
    assert is_untranslated_echo("12345", "12345") is False  # non-lexical
    assert is_untranslated_echo("Good morning", "  good morning  ") is True

    # 2) Clicking 🔤 on English text while 👄 is locked to FR_CA translates EN -> FR and speaks FR
    translator = MockTranslatorProvider(
        translations={
            ("Good morning everyone", "fr-CA"): "Bonjour tout le monde",
            ("Bonjour tout le monde", "en-CA"): "Good morning everyone",
        }
    )
    cfg = OverlaySettings(language_mode="fr-CA", auto_speak_translation=True)
    win, ctrl, tts, _stt, bridge, timer_driver = _make_window(
        tmp_path,
        translator,
        settings=cfg,
    )
    try:
        win.summon(open_controller=True)
        ctrl.on_paste("Good morning everyone")
        _pump_until(lambda: win.editor.toPlainText() == "Good morning everyone")
        assert ctrl.snapshot().language_mode == LanguageMode.FR_CA

        win.translate_btn.click()
        _pump_until(
            lambda: win.editor.toPlainText() == "Bonjour tout le monde"
            and ctrl.snapshot().state == OverlayState.TTS_SPEAKING
        )
        assert ctrl.snapshot().detected_language == "fr-CA"
        assert tts.speak_calls[-1].language == "fr-CA"

        # 3) Translating FR -> EN while locked to FR_CA updates language_mode to EN_CA so EN voice speaks!
        win.translate_btn.click()
        _pump_until(
            lambda: win.editor.toPlainText() == "Good morning everyone"
            and ctrl.snapshot().language_mode == LanguageMode.EN_CA
        )
        assert win.language_pill.text() == "👄 EN"
        assert tts.speak_calls[-1].language == "en-CA"
        assert SettingsStore(path=tmp_path / "settings.json").load().language_mode == "en-CA"
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()

    # 4) Untranslated echo triggers Google -> MyMemory fallback, validates supported locales,
    #    and raises 'Translation failed (unchanged)' when both echo
    mm_locales_seen: list[tuple[str, str]] = []

    class EchoGoogle:
        def __init__(self, _s: str, _d: str) -> None:
            pass

        def translate(self, chunk: str) -> str:
            return f"  {chunk.upper()} "  # untranslated echo ignoring case/whitespace

    class ValidatingMyMemory:
        def __init__(self, src: str, dst: str) -> None:
            mm_locales_seen.append((src, dst))

        def get_supported_languages(self, as_dict: bool = False):
            assert as_dict is True
            return {"english us": "en-US", "french": "fr-FR"}

        def translate(self, chunk: str) -> str:
            return f"FR:{chunk}"

    echo_to_mm = DeepTranslatorProvider(
        google_factory=EchoGoogle,
        mymemory_factory=ValidatingMyMemory,
    )
    assert echo_to_mm.translate("Hello friend", "en-CA", "fr-CA") == "FR:Hello friend"
    assert ("en-US", "fr-FR") in mm_locales_seen

    class EchoMyMemory:
        def __init__(self, _s: str, _d: str) -> None:
            pass

        def translate(self, chunk: str) -> str:
            return chunk  # persistent echo

    persistent_echo = DeepTranslatorProvider(
        google_factory=EchoGoogle,
        mymemory_factory=EchoMyMemory,
    )
    with pytest.raises(RuntimeError, match=r"Translation failed \(unchanged\)"):
        persistent_echo.translate("Untranslated English", "en-CA", "fr-CA")

    # End-to-end UI check: persistent echo leaves original FR lock + English text untouched
    echo_win, echo_ctrl, echo_tts, _echo_stt, echo_bridge, echo_timer = _make_window(
        tmp_path,
        persistent_echo,
        settings=OverlaySettings(language_mode="fr-CA"),
    )
    try:
        echo_win.summon(open_controller=True)
        echo_ctrl.on_paste("Untranslated English")
        _pump_until(lambda: echo_win.editor.toPlainText() == "Untranslated English")
        echo_tts.complete()
        speaks_before = len(echo_tts.speak_calls)

        echo_win.translate_btn.click()
        _pump_until(lambda: echo_win.language_pill.text() == "Translation failed (unchanged)")
        assert echo_win.editor.toPlainText() == "Untranslated English"
        assert echo_ctrl.snapshot().language_mode == LanguageMode.FR_CA
        assert len(echo_tts.speak_calls) == speaks_before
    finally:
        echo_win.cancel_background_work()
        echo_win.hide_to_tray()
        echo_bridge.detach()
        echo_timer.cleanup()
