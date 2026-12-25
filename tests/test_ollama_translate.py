"""Offline mocked pytest coverage for the local Ollama EN/FR-CA translation provider."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time
from typing import Any
import uuid

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication
import pytest
import requests

from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
from services.credentials import CredentialStore, InMemoryKeyringBackend
from services.history_store import HistoryStore
from services.stt.mock_provider import MockSTTProvider
from services.translate.base import MockTranslatorProvider
from services.translate.ollama_provider import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    OllamaConnectionError,
    OllamaDriftError,
    OllamaHealthStatus,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
    OllamaTranslatorProvider,
    check_ollama_health,
)
from services.translate.provider import TranslationManager
from services.tts.mock_provider import MockTTSProvider
from ui.overlay_window import OverlayWindow
from ui.qt_bridge import OverlayQtBridge, QTimerDriver
from ui.settings_page import SettingsPage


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


class _FakeResponse:
    def __init__(self, payload: Any, *, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _FakeSession:
    def __init__(
        self,
        *,
        post_handler=None,
        get_handler=None,
    ) -> None:
        self._post_handler = post_handler
        self._get_handler = get_handler
        self.post_calls: list[tuple[str, dict[str, Any] | None, Any]] = []
        self.get_calls: list[tuple[str, Any]] = []
        self.closed = False

    def post(self, url: str, json: dict[str, Any] | None = None, timeout: Any = None):  # noqa: A002
        self.post_calls.append((url, json, timeout))
        if self._post_handler is None:
            raise AssertionError("Unexpected POST call")
        return self._post_handler(url, json, timeout)

    def get(self, url: str, timeout: Any = None):
        self.get_calls.append((url, timeout))
        if self._get_handler is None:
            raise AssertionError("Unexpected GET call")
        return self._get_handler(url, timeout)

    def close(self) -> None:
        self.closed = True


def test_ollama_payload_contract_and_timeouts() -> None:
    session = _FakeSession(
        post_handler=lambda _url, _json, _timeout: _FakeResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": "Veuillez vérifier votre courriel et votre jeton dans Entra ID.",
                }
            }
        )
    )
    provider = OllamaTranslatorProvider(
        base_url="http://127.0.0.1:11434/",
        model="qwen3.5:4b",
        session=session,
    )

    result = provider.translate(
        "Please check your email and token in Entra ID.",
        "en-CA",
        "fr-CA",
    )
    assert result == "Veuillez vérifier votre courriel et votre jeton dans Entra ID."
    assert provider.provider_name == "ollama:qwen3.5:4b"
    assert len(session.post_calls) == 1

    url, payload, timeout = session.post_calls[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert timeout == (2.0, 20.0)
    assert payload is not None
    assert payload["model"] == "qwen3.5:4b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"] == {"temperature": 0, "num_ctx": 4096}
    assert "think" not in payload["options"]
    assert "stream" not in payload["options"]
    assert payload["messages"][0]["role"] == "system"
    assert "courriel" in payload["messages"][0]["content"]
    assert "Entra ID" in payload["messages"][0]["content"]
    assert payload["messages"][1] == {
        "role": "user",
        "content": "<text>\nPlease check your email and token in Entra ID.\n</text>",
    }


def test_ollama_bidirectional_it_translation_and_artifact_cleanup() -> None:
    source_en = (
        "Run Get-MgUser -Filter \"accountEnabled eq true\" on the workstation to verify "
        "Entra ID, Intune, Exchange Online, HaloPSA, and NinjaRMM sync error 0x80070005 "
        "at https://entra.microsoft.com and C:\\Logs\\sync.log."
    )
    expected_fr = (
        "Exécutez Get-MgUser -Filter \"accountEnabled eq true\" sur le poste de travail "
        "pour vérifier la synchronisation de Entra ID, Intune, Exchange Online, HaloPSA et "
        "NinjaRMM (erreur 0x80070005) à https://entra.microsoft.com et C:\\Logs\\sync.log."
    )
    noisy_fr = f"Voici la traduction :\n```\n<text>\n{expected_fr}\n</text>\n```\n/no_think"

    session_fr = _FakeSession(
        post_handler=lambda _u, _j, _t: _FakeResponse(
            {"message": {"role": "assistant", "content": noisy_fr}}
        )
    )
    provider_fr = OllamaTranslatorProvider(session=session_fr)
    out_fr = provider_fr.translate(source_en, "en-CA", "fr-CA")
    assert out_fr == expected_fr
    for token in (
        "Get-MgUser -Filter \"accountEnabled eq true\"",
        "Entra ID",
        "Intune",
        "Exchange Online",
        "HaloPSA",
        "NinjaRMM",
        "0x80070005",
        "https://entra.microsoft.com",
        "C:\\Logs\\sync.log",
    ):
        assert token in out_fr
    assert "/no_think" not in out_fr
    assert "<text>" not in out_fr
    assert "```" not in out_fr

    # Reverse FR-CA -> EN-CA with leading English preamble and stray trailing /no_think
    source_fr = (
        "Veuillez réinitialiser l'authentification multifacteur et vérifier le courriel "
        "du poste de travail dans HKLM\\SOFTWARE\\Policies."
    )
    expected_en = (
        "Please reset multi-factor authentication and check the workstation email "
        "in HKLM\\SOFTWARE\\Policies."
    )
    noisy_en = f"Here is the translation: <text>{expected_en}</text> /no_think"
    session_en = _FakeSession(
        post_handler=lambda _u, _j, _t: _FakeResponse(
            {"message": {"role": "assistant", "content": noisy_en}}
        )
    )
    provider_en = OllamaTranslatorProvider(session=session_en)
    out_en = provider_en.translate(source_fr, "fr-CA", "en-CA")
    assert out_en == expected_en
    assert "HKLM\\SOFTWARE\\Policies" in out_en

    # Additional preamble variants
    for prefix in ("Translation:", "Traduction :"):
        sess = _FakeSession(
            post_handler=lambda _u, _j, _t, p=prefix: _FakeResponse(
                {"message": {"role": "assistant", "content": f"{p} Bonjour le poste de travail."}}
            )
        )
        assert (
            OllamaTranslatorProvider(session=sess).translate(
                "Hello workstation.", "en-CA", "fr-CA"
            )
            == "Bonjour le poste de travail."
        )

    # Preserve markdown code fences when the source text actually contained fences
    fenced_src = "Run this script:\n```powershell\nGet-Service Spooler\n```"
    fenced_dst = "Exécutez ce script :\n```powershell\nGet-Service Spooler\n```"
    sess_fenced = _FakeSession(
        post_handler=lambda _u, _j, _t: _FakeResponse(
            {"message": {"role": "assistant", "content": fenced_dst}}
        )
    )
    assert (
        OllamaTranslatorProvider(session=sess_fenced).translate(
            fenced_src, "en-CA", "fr-CA"
        )
        == fenced_dst
    )


@pytest.mark.parametrize(
    "bad_output",
    [
        "",
        "   \n  ",
        "Sure, here is the translated email for your client.",
        "Of course, I can translate that message for you.",
        "Certainly, voici la réponse demandée.",
        "Bien sûr, voici la traduction complète du message.",
        "Bien sur, voici la traduction complète du message.",
    ],
)
def test_ollama_rejects_empty_and_conversational_drift(bad_output: str) -> None:
    session = _FakeSession(
        post_handler=lambda _u, _j, _t: _FakeResponse(
            {"message": {"role": "assistant", "content": bad_output}}
        )
    )
    provider = OllamaTranslatorProvider(session=session)
    with pytest.raises(OllamaDriftError):
        provider.translate("Please check the server logs right now.", "en-CA", "fr-CA")


def test_ollama_rejects_length_ratio_drift_and_untranslated_echo() -> None:
    # 1) Excessive length ratio (> max(len * 3, len + 200))
    source = "Please restart the workstation after installing the Windows update."
    long_hallucination = "Voici une longue explication détaillée. " * 15
    sess_long = _FakeSession(
        post_handler=lambda _u, _j, _t: _FakeResponse(
            {"message": {"role": "assistant", "content": long_hallucination}}
        )
    )
    with pytest.raises(OllamaDriftError, match="too long"):
        OllamaTranslatorProvider(session=sess_long).translate(source, "en-CA", "fr-CA")

    # 2) Exact echo for >= 4 words
    sess_echo = _FakeSession(
        post_handler=lambda _u, _j, _t: _FakeResponse(
            {"message": {"role": "assistant", "content": source}}
        )
    )
    with pytest.raises(OllamaDriftError, match="echo"):
        OllamaTranslatorProvider(session=sess_echo).translate(source, "en-CA", "fr-CA")

    # 3) Wrong-language output (paraphrased English returned when fr-CA was requested)
    sess_wrong_lang = _FakeSession(
        post_handler=lambda _u, _j, _t: _FakeResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": "Reboot the computer once the system update has finished installing.",
                }
            }
        )
    )
    with pytest.raises(OllamaDriftError, match="echo"):
        OllamaTranslatorProvider(session=sess_wrong_lang).translate(source, "en-CA", "fr-CA")

    # 4) Wrong-language output (French returned when en-CA was requested)
    sess_wrong_en = _FakeSession(
        post_handler=lambda _u, _j, _t: _FakeResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": "Veuillez redémarrer le poste de travail après la mise à jour.",
                }
            }
        )
    )
    with pytest.raises(OllamaDriftError, match="echo"):
        OllamaTranslatorProvider(session=sess_wrong_en).translate(
            "Merci de redémarrer le poste après la mise à jour de Windows.",
            "fr-CA",
            "en-CA",
        )


def test_ollama_error_mapping_and_demo_mode_no_http() -> None:
    sess_conn = _FakeSession(
        post_handler=lambda _u, _j, _t: (_ for _ in ()).throw(
            requests.exceptions.ConnectionError("refused")
        )
    )
    with pytest.raises(OllamaConnectionError, match="Ollama offline"):
        OllamaTranslatorProvider(session=sess_conn).translate(
            "Check network status now.", "en-CA", "fr-CA"
        )

    sess_timeout = _FakeSession(
        post_handler=lambda _u, _j, _t: (_ for _ in ()).throw(
            requests.exceptions.ReadTimeout("timed out")
        )
    )
    with pytest.raises(OllamaTimeoutError, match="timeout"):
        OllamaTranslatorProvider(session=sess_timeout).translate(
            "Check network status now.", "en-CA", "fr-CA"
        )

    sess_404 = _FakeSession(
        post_handler=lambda _u, _j, _t: _FakeResponse(
            {"error": "model 'qwen3.5:4b' not found"}, status_code=404
        )
    )
    with pytest.raises(OllamaModelNotFoundError, match="qwen3.5:4b"):
        OllamaTranslatorProvider(session=sess_404).translate(
            "Check network status now.", "en-CA", "fr-CA"
        )

    # demo_mode=True must perform ZERO HTTP calls
    sess_demo = _FakeSession()
    demo_provider = OllamaTranslatorProvider(session=sess_demo, demo_mode=True)
    assert demo_provider.translate("Hello world", "en-CA", "fr-CA") == "[FR] Hello world"
    assert demo_provider.check_health().reachable is True
    assert sess_demo.post_calls == []
    assert sess_demo.get_calls == []


def test_privacy_fallback_gate_and_history_provider_label(tmp_path: Path) -> None:
    vault = CredentialStore(backend=InMemoryKeyringBackend())
    cloud_spy = MockTranslatorProvider(
        translations={("Confidential incident details", "fr-CA"): "Détails confidentiels"}
    )
    failing_ollama = MockTranslatorProvider(error=ConnectionError("refused"))

    # 1) Default ollama_allow_cloud_fallback=False -> ZERO cloud calls
    mgr_private = TranslationManager(
        credential_store=vault,
        provider_id="ollama",
        ollama_allow_cloud_fallback=False,
        ollama_provider=failing_ollama,
        google_free_provider=cloud_spy,
    )
    with pytest.raises(OllamaConnectionError, match="Ollama offline — local translation skipped"):
        mgr_private.translate("Confidential incident details", "en-CA", "fr-CA")
    assert cloud_spy.calls == []

    # 2) ollama_allow_cloud_fallback=True -> fallback triggers with clear status notice
    mgr_private.configure(
        "ollama",
        ollama_allow_cloud_fallback=True,
    )
    fallback_out = mgr_private.translate("Confidential incident details", "en-CA", "fr-CA")
    assert fallback_out == "Détails confidentiels"
    assert len(cloud_spy.calls) == 1
    assert mgr_private.last_provider_name == "mock"
    assert "Fallback:" in mgr_private.last_status_notice

    # 3) Successful Ollama translation records ollama:<model> in HistoryStore & passes ?mode=ro
    db_path = tmp_path / "history.db"
    history = HistoryStore(db_path=db_path)
    try:
        sess_ok = _FakeSession(
            post_handler=lambda _u, _j, _t: _FakeResponse(
                {
                    "message": {
                        "role": "assistant",
                        "content": "Veuillez vérifier votre jeton dans Entra ID.",
                    }
                }
            )
        )
        ollama_ok = OllamaTranslatorProvider(model="qwen3.5:4b", session=sess_ok)
        mgr_hist = TranslationManager(
            credential_store=vault,
            provider_id="ollama",
            ollama_model="qwen3.5:4b",
            ollama_provider=ollama_ok,
            google_free_provider=cloud_spy,
            history_store=history,
        )
        translated = mgr_hist.translate(
            "Please check your token in Entra ID.", "en-CA", "fr-CA"
        )
        assert mgr_hist.last_provider_name == "ollama:qwen3.5:4b"
        row_id = history.log_utterance(
            session_id=str(uuid.uuid4()),
            source="tts_paste",
            locale="en-CA",
            engine="edge-tts",
            raw_text="Please check your token in Entra ID.",
            translated_text=translated,
            translate_provider=mgr_hist.last_provider_name,
        ).result(timeout=2.0)
        assert row_id == 1
        history.flush(timeout=2.0)

        # Temple-compatible read-only URI check under active WAL mode
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        ro_conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        try:
            row = ro_conn.execute(
                "SELECT translate_provider, translated_text FROM utterances WHERE id = ?",
                (row_id,),
            ).fetchone()
            assert row == (
                "ollama:qwen3.5:4b",
                "Veuillez vérifier votre jeton dans Entra ID.",
            )
        finally:
            ro_conn.close()
    finally:
        history.close()


def test_ollama_health_check_helper() -> None:
    sess_ready = _FakeSession(
        get_handler=lambda _u, _t: _FakeResponse(
            {"models": [{"name": "qwen3.5:4b"}, {"name": "llama3:8b"}]}
        )
    )
    status_ready = check_ollama_health("http://127.0.0.1:11434", "qwen3.5:4b", session=sess_ready)
    assert status_ready.reachable is True
    assert status_ready.model_installed is True
    assert "ready" in status_ready.message
    assert sess_ready.get_calls[0][0] == "http://127.0.0.1:11434/api/tags"
    assert sess_ready.get_calls[0][1] == (1.5, 1.5)

    sess_missing = _FakeSession(
        get_handler=lambda _u, _t: _FakeResponse({"models": [{"name": "llama3:8b"}]})
    )
    status_missing = check_ollama_health("http://127.0.0.1:11434", "qwen3.5:4b", session=sess_missing)
    assert status_missing.reachable is True
    assert status_missing.model_installed is False
    assert "not installed" in status_missing.message

    sess_offline = _FakeSession(
        get_handler=lambda _u, _t: (_ for _ in ()).throw(
            requests.exceptions.ConnectionError("refused")
        )
    )
    status_offline = check_ollama_health("http://127.0.0.1:11434", "qwen3.5:4b", session=sess_offline)
    assert status_offline.reachable is False
    assert status_offline.model_installed is False
    assert "unreachable" in status_offline.message


def test_settings_ollama_roundtrip_and_legacy_defaults(tmp_path: Path) -> None:
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"speed": 1.25}), encoding="utf-8")
    store = SettingsStore(path=settings_path)

    legacy = store.load()
    assert legacy.ollama_base_url == DEFAULT_OLLAMA_BASE_URL
    assert legacy.ollama_model == DEFAULT_OLLAMA_MODEL
    assert legacy.ollama_allow_cloud_fallback is False
    assert legacy.translation_provider == "google_free"

    legacy.translation_provider = "ollama"
    legacy.ollama_base_url = "http://127.0.0.1:11435"
    legacy.ollama_model = "qwen3.5:9b"
    legacy.ollama_allow_cloud_fallback = True
    store.save(legacy)

    reloaded = store.load()
    assert reloaded.translation_provider == "ollama"
    assert reloaded.ollama_base_url == "http://127.0.0.1:11435"
    assert reloaded.ollama_model == "qwen3.5:9b"
    assert reloaded.ollama_allow_cloud_fallback is True


def test_settings_page_and_overlay_ollama_controls_offscreen(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    checker_results: list[OllamaHealthStatus] = [
        OllamaHealthStatus(
            reachable=True,
            model_installed=True,
            installed_models=("qwen3.5:4b",),
            message="Connected — qwen3.5:4b ready",
        ),
        OllamaHealthStatus(
            reachable=True,
            model_installed=False,
            installed_models=(),
            message="Reachable — qwen3.5:4b not installed",
        ),
        OllamaHealthStatus(
            reachable=False,
            model_installed=False,
            message="Offline — Ollama unreachable",
        ),
    ]
    checker_calls: list[tuple[str, str]] = []

    def fake_checker(base_url: str, model: str) -> OllamaHealthStatus:
        checker_calls.append((base_url, model))
        return checker_results.pop(0)

    cfg = OverlaySettings()
    page = SettingsPage(
        cfg,
        credential_store=CredentialStore(backend=InMemoryKeyringBackend()),
        device_lister=lambda _s: [],
        ollama_health_checker=fake_checker,
    )
    try:
        assert page.ollama_container.isHidden() is True
        ollama_idx = page.translation_provider_combo.findData("ollama")
        assert ollama_idx >= 0
        page.translation_provider_combo.setCurrentIndex(ollama_idx)
        assert page.ollama_container.isHidden() is False
        assert page.credentials_container.isHidden() is True

        # Update inputs and confirm apply_to_settings reflects them
        page.ollama_base_url_edit.setText("http://127.0.0.1:11435/")
        page.ollama_model_edit.setText("qwen3.5:4b")
        page.ollama_cloud_fallback_checkbox.setChecked(True)
        updated = page.apply_to_settings()
        assert updated.translation_provider == "ollama"
        assert updated.ollama_base_url == "http://127.0.0.1:11435"
        assert updated.ollama_model == "qwen3.5:4b"
        assert updated.ollama_allow_cloud_fallback is True

        # Test button runs non-blocking check and updates status label cleanly
        for expected_substr in ("ready", "not installed", "unreachable"):
            page.ollama_test_btn.click()
            _pump_until(lambda s=expected_substr: s in page.ollama_status_label.text())
        assert len(checker_calls) == 3

        # Switching away hides ollama_container
        for other_id in ("google_free", "azure", "disabled"):
            idx = page.translation_provider_combo.findData(other_id)
            page.translation_provider_combo.setCurrentIndex(idx)
            assert page.ollama_container.isHidden() is True
    finally:
        page.cancel_background_checks()
        page.close()

    # Demo mode OverlayWindow skips live health check HTTP calls
    demo_store = SettingsStore(path=tmp_path / "settings.json")
    demo_cfg = OverlaySettings(translation_provider="ollama")
    timer_driver = QTimerDriver()
    ctrl = OverlayController(
        tts=MockTTSProvider(),
        stt=MockSTTProvider(),
        timer_driver=timer_driver,
    )
    bridge = OverlayQtBridge(ctrl)
    win = OverlayWindow(
        controller=ctrl,
        bridge=bridge,
        settings_store=demo_store,
        settings=demo_cfg,
        translator=MockTranslatorProvider(),
        device_lister=lambda _s: [],
        demo_mode=True,
    )
    try:
        win.summon(open_controller=True)
        win.open_settings_page()
        QCoreApplication.processEvents()
        assert win.settings_page.ollama_container.isHidden() is False
        win.settings_page.ollama_test_btn.click()
        QCoreApplication.processEvents()
        assert "Demo mode" in win.settings_page.ollama_status_label.text()
    finally:
        win.cancel_background_work()
        win.hide_to_tray()
        bridge.detach()
        timer_driver.cleanup()
