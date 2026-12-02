"""Application entry point for TTS/STT."""

from __future__ import annotations

import argparse
import re
import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
from platform_win.hotkey import GlobalHotkeyManager
from platform_win.ipc import DEFAULT_SERVER_NAME, SingleInstanceIPC
from services.credentials import CredentialStore, InMemoryKeyringBackend
from services.stt.mock_provider import MockSTTProvider
from services.stt.whisper_provider import FasterWhisperSTTProvider
from services.translate.base import MockTranslatorProvider
from services.translate.provider import TranslationManager
from services.tts.edge_provider import EdgeTTSProvider
from services.tts.manager import DualTTSManager
from services.tts.mock_provider import MockTTSProvider
from services.tts.qt_provider import QtOfflineTTSProvider
from ui.overlay_window import OverlayWindow
from ui.qt_bridge import OverlayQtBridge, QTimerDriver
from ui.tray_manager import SettingsDialog, TrayManager, create_overlay_icon


class DemoMockTTSProvider(MockTTSProvider):
    """MockTTSProvider with a QTimer word-boundary ticker for visual --demo testing."""

    def __init__(self) -> None:
        super().__init__()
        self._spans: list[tuple[int, int]] = []
        self._cursor = 0
        self._timer = QTimer()
        self._timer.timeout.connect(self._tick)

    def speak(
        self,
        text: str,
        language: str,
        rate: float = 1.0,
        voice: str | None = None,
    ) -> None:
        self._timer.stop()
        super().speak(text, language=language, rate=rate, voice=voice)
        self._spans = [(m.start(), m.end() - m.start()) for m in re.finditer(r"\S+", text)]
        self._cursor = 0
        if not self._spans:
            QTimer.singleShot(50, self.complete)
            return
        interval_ms = max(90, int(round(320 / max(0.5, rate))))
        self._timer.setInterval(interval_ms)
        self._tick()
        if self.is_speaking():
            self._timer.start()

    def pause(self) -> None:
        super().pause()
        self._timer.stop()

    def resume(self) -> None:
        super().resume()
        if self.is_speaking() and not self.is_paused():
            self._timer.start()

    def stop(self) -> None:
        self._timer.stop()
        self._spans = []
        self._cursor = 0
        super().stop()

    def _tick(self) -> None:
        if not self.is_speaking() or self.is_paused():
            return
        if self._cursor >= len(self._spans):
            self._timer.stop()
            self.complete()
            return
        offset, length = self._spans[self._cursor]
        self._cursor += 1
        self.emit_word_boundary(offset, length)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TTS/STT desktop voice overlay")
    parser.add_argument("--show", action="store_true", help="Summon the overlay window")
    parser.add_argument("--speak", type=str, default=None, help="Speak provided text aloud")
    parser.add_argument(
        "--speak-stdin",
        action="store_true",
        help="Read UTF-8 text from stdin and speak aloud",
    )
    parser.add_argument(
        "--speak-clipboard",
        action="store_true",
        help="Read clipboard text and speak aloud",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use mock audio/STT/translation providers for offline visual testing",
    )
    parser.add_argument(
        "--server-name",
        type=str,
        default=DEFAULT_SERVER_NAME,
        help="Override local IPC server name",
    )
    return parser.parse_args(argv)


def _resolve_initial_command(args: argparse.Namespace) -> dict[str, str]:
    if args.speak is not None:
        return {"cmd": "speak", "text": args.speak}
    if args.speak_stdin:
        return {"cmd": "speak", "text": sys.stdin.read()}
    if args.speak_clipboard:
        return {"cmd": "speak_clipboard"}
    return {"cmd": "show"}


def _handle_ipc_command(
    payload: dict[str, object],
    overlay: OverlayWindow,
    controller: OverlayController,
) -> None:
    cmd = payload.get("cmd")
    if cmd == "speak":
        raw = payload.get("text")
        if isinstance(raw, str) and raw.strip():
            overlay.summon(open_controller=False)
            controller.speak_external(raw)
        else:
            overlay.summon(open_controller=True)
    elif cmd == "speak_clipboard":
        clipboard = QGuiApplication.clipboard()
        clip_text = clipboard.text() if clipboard is not None else ""
        if clip_text and clip_text.strip():
            overlay.summon(open_controller=False)
            controller.speak_external(clip_text)
        else:
            overlay.summon(open_controller=True)
    else:
        overlay.summon(open_controller=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    app = QApplication(sys.argv if argv is None else ["TTS/STT", *argv])
    app.setApplicationName("TTS/STT")
    app.setWindowIcon(create_overlay_icon())
    app.setQuitOnLastWindowClosed(False)

    initial_command = _resolve_initial_command(args)
    ipc = SingleInstanceIPC(server_name=args.server_name, parent=app)
    if ipc.send_command(initial_command):
        return 0

    settings_store = SettingsStore()
    settings: OverlaySettings = settings_store.load()

    timer_driver = QTimerDriver(parent=app)
    tts_manager: DualTTSManager | None = None
    whisper_stt: FasterWhisperSTTProvider | None = None
    translation_manager: TranslationManager | None = None

    if args.demo:
        credential_store = CredentialStore(backend=InMemoryKeyringBackend())
        tts = DemoMockTTSProvider()
        stt = MockSTTProvider()
        translator = MockTranslatorProvider()
    else:
        credential_store = CredentialStore()
        edge_tts_provider = EdgeTTSProvider(
            en_voice=settings.en_voice,
            fr_voice=settings.fr_voice,
        )
        qt_tts_provider = QtOfflineTTSProvider(parent=app)
        tts_manager = DualTTSManager(
            primary=edge_tts_provider,
            fallback=qt_tts_provider,
            preferred_engine=settings.tts_engine,
        )
        tts = tts_manager
        whisper_stt = FasterWhisperSTTProvider(model_size=settings.whisper_model)
        stt = whisper_stt
        translation_manager = TranslationManager(
            credential_store=credential_store,
            provider_id=settings.translation_provider,
            azure_region=settings.azure_translator_region,
        )
        translator = translation_manager

    controller = OverlayController(
        tts=tts,
        stt=stt,
        idle_timeout_ms=settings.auto_stt_delay_seconds * 1000,
        replace_on_paste=settings.replace_on_paste,
        initial_speed=settings.speed,
        initial_language_mode=settings.language_mode,
        timer_driver=timer_driver,
    )
    bridge = OverlayQtBridge(controller, parent=app)
    overlay = OverlayWindow(
        controller=controller,
        bridge=bridge,
        settings_store=settings_store,
        settings=settings,
        translator=translator,
    )

    if tts_manager is not None:
        tts_manager.set_fallback_callback(overlay.set_offline_fallback_badge)
        overlay.engine_changed.connect(tts_manager.set_engine)
        overlay.voice_changed.connect(tts_manager.set_voices)

    def handle_command(payload: dict[str, object]) -> None:
        _handle_ipc_command(payload, overlay, controller)

    ipc.start_server(handle_command)

    def on_hotkey_triggered() -> None:
        if settings.hotkey_auto_paste:
            clipboard = QGuiApplication.clipboard()
            clip_text = clipboard.text() if clipboard is not None else ""
            if clip_text and clip_text.strip():
                overlay.summon(open_controller=False)
                controller.speak_external(clip_text)
                return
            overlay.summon(open_controller=True)
        else:
            overlay.toggle_visibility()

    hotkey = GlobalHotkeyManager(on_hotkey_triggered)
    hotkey.register()

    tray = TrayManager(parent=app)
    tray.show_hide_requested.connect(overlay.toggle_visibility)
    tray.paste_read_requested.connect(
        lambda: handle_command({"cmd": "speak_clipboard"})
    )

    def open_settings_dialog() -> None:
        dialog = SettingsDialog(
            settings,
            credential_store=credential_store,
            parent=overlay if overlay.isVisible() else None,
        )
        if dialog.exec():
            updated = dialog.apply_to_settings()
            overlay.apply_settings(updated)
            if tts_manager is not None:
                tts_manager.set_voices(updated.en_voice, updated.fr_voice)
            if whisper_stt is not None:
                whisper_stt.set_model_size(updated.whisper_model)
            if translation_manager is not None:
                translation_manager.configure(
                    updated.translation_provider,
                    updated.azure_translator_region,
                )

    tray.settings_requested.connect(open_settings_dialog)
    overlay.settings_requested.connect(open_settings_dialog)
    tray.quit_requested.connect(app.quit)
    tray.show()

    def cleanup() -> None:
        hotkey.unregister()
        ipc.stop()
        overlay.cancel_background_work()
        controller.close_overlay()
        bridge.detach()
        timer_driver.cleanup()
        overlay.save_settings()
        tray.hide()

    app.aboutToQuit.connect(cleanup)

    handle_command(initial_command)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
