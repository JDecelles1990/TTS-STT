"""Offline tests for Windows startup registration helper and tray-only launch mode."""

from __future__ import annotations

from pathlib import Path
import uuid

from PySide6.QtCore import QCoreApplication, QTimer
from PySide6.QtWidgets import QApplication
import pytest

from core.models import OverlayState
from core.overlay_state import OverlayController
from core.settings import OverlaySettings, SettingsStore
import main as app_main
from platform_win.startup import (
    RUN_KEY_PATH,
    STARTUP_VALUE_NAME,
    build_startup_command,
    get_startup_command,
    is_startup_enabled,
    resolve_pythonw,
    set_startup_enabled,
)
from services.stt.mock_provider import MockSTTProvider
from services.tts.mock_provider import MockTTSProvider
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


class _FakeKey:
    def __init__(self, store: dict[tuple[str, str], str], path: str) -> None:
        self._store = store
        self._path = path

    def __enter__(self) -> _FakeKey:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeWinreg:
    HKEY_CURRENT_USER = 0x80000001
    KEY_READ = 0x20019
    KEY_SET_VALUE = 0x0002
    REG_SZ = 1

    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}

    def OpenKey(self, _root: int, path: str, _res: int = 0, _access: int = 0) -> _FakeKey:  # noqa: N802
        return _FakeKey(self.values, path)

    def CreateKeyEx(self, _root: int, path: str, _res: int = 0, _access: int = 0) -> _FakeKey:  # noqa: N802
        return _FakeKey(self.values, path)

    def QueryValueEx(self, key: _FakeKey, name: str) -> tuple[str, int]:  # noqa: N802
        lookup = (key._path, name)  # noqa: SLF001
        if lookup not in self.values:
            raise FileNotFoundError(name)
        return self.values[lookup], self.REG_SZ

    def SetValueEx(self, key: _FakeKey, name: str, _res: int, _kind: int, value: str) -> None:  # noqa: N802
        self.values[(key._path, name)] = value  # noqa: SLF001

    def DeleteValue(self, key: _FakeKey, name: str) -> None:  # noqa: N802
        lookup = (key._path, name)  # noqa: SLF001
        if lookup not in self.values:
            raise FileNotFoundError(name)
        del self.values[lookup]


def test_build_startup_command_prefers_pythonw_and_tray_flag(tmp_path: Path) -> None:
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    py = scripts / "python.exe"
    pyw = scripts / "pythonw.exe"
    py.write_bytes(b"")
    pyw.write_bytes(b"")
    main_script = tmp_path / "main.py"
    main_script.write_text("", encoding="utf-8")

    assert resolve_pythonw(py) == pyw
    cmd = build_startup_command(python_exe=py, main_script=main_script)
    assert cmd == f'"{pyw}" "{main_script}" --tray'

    # Falls back cleanly when sibling pythonw.exe does not exist
    pyw.unlink()
    assert resolve_pythonw(py) == py


def test_startup_registry_roundtrip_with_fake_winreg() -> None:
    fake_reg = _FakeWinreg()
    assert is_startup_enabled(reg_module=fake_reg) is False
    assert get_startup_command(reg_module=fake_reg) is None

    # Disabling when already absent is a clean no-op
    assert set_startup_enabled(False, reg_module=fake_reg) is False

    test_cmd = r'"C:\Dev\TTSpeech\.venv\Scripts\pythonw.exe" "C:\Dev\TTSpeech\main.py" --tray'
    assert set_startup_enabled(True, command=test_cmd, reg_module=fake_reg) is True
    assert is_startup_enabled(reg_module=fake_reg) is True
    assert get_startup_command(reg_module=fake_reg) == test_cmd
    assert fake_reg.values[(RUN_KEY_PATH, STARTUP_VALUE_NAME)] == test_cmd

    assert set_startup_enabled(False, reg_module=fake_reg) is False
    assert is_startup_enabled(reg_module=fake_reg) is False
    assert get_startup_command(reg_module=fake_reg) is None


def test_cli_tray_flag_and_ipc_keeps_overlay_hidden_in_tray(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    for flag in ("--tray", "--minimized", "--startup"):
        args = app_main.parse_args([flag])
        assert args.tray is True
        assert app_main._resolve_initial_command(args) == {"cmd": "tray"}  # noqa: SLF001

    # Explicit --show overrides --tray
    both = app_main.parse_args(["--tray", "--show"])
    assert app_main._resolve_initial_command(both) == {"cmd": "show"}  # noqa: SLF001

    # Explicit --speak takes priority over --tray
    speak = app_main.parse_args(["--tray", "--speak", "Hello"])
    assert app_main._resolve_initial_command(speak) == {  # noqa: SLF001
        "cmd": "speak",
        "text": "Hello",
        "source": "tts_cli",
    }

    # IPC cmd='tray' keeps overlay hidden and does not start STT or countdown
    store = SettingsStore(path=tmp_path / "settings.json")
    cfg = OverlaySettings()
    timer_driver = QTimerDriver()
    tts = MockTTSProvider()
    stt = MockSTTProvider()
    ctrl = OverlayController(tts=tts, stt=stt, timer_driver=timer_driver)
    bridge = OverlayQtBridge(ctrl)
    win = OverlayWindow(
        controller=ctrl,
        bridge=bridge,
        settings_store=store,
        settings=cfg,
    )
    try:
        app_main._handle_ipc_command({"cmd": "tray"}, win, ctrl)  # noqa: SLF001
        QCoreApplication.processEvents()
        assert win.isVisible() is False
        assert ctrl.snapshot().state == OverlayState.IDLE_WAIT_PASTE
        assert ctrl.snapshot().countdown_active is False
        assert stt.is_listening() is False
        assert tts.is_speaking() is False
    finally:
        win.cancel_background_work()
        bridge.detach()
        timer_driver.cleanup()

    # Demo mode with --tray exits cleanly and creates no history.db
    demo_dir = tmp_path / "demo_tray"
    demo_dir.mkdir()
    QTimer.singleShot(80, qapp.quit)
    rc = app_main.main(
        [
            "--demo",
            "--tray",
            "--data-dir",
            str(demo_dir),
            "--server-name",
            f"TTS_STT_TrayDemo_{uuid.uuid4().hex[:8]}",
        ]
    )
    assert rc == 0
    assert not (demo_dir / "history.db").exists()


def test_tray_manager_start_at_login_toggle_and_sync(qapp: QApplication) -> None:
    tray = TrayManager(start_at_login=True)
    events: list[bool] = []
    tray.start_at_login_toggled.connect(events.append)

    try:
        assert tray.start_at_login_action.isCheckable() is True
        assert tray.start_at_login_action.isChecked() is True
        assert tray.start_at_login_action.text() == "Start at Windows Startup"

        tray.start_at_login_action.trigger()
        assert events == [False]

        tray.set_start_at_login_enabled(True)
        assert tray.start_at_login_action.isChecked() is True
        # Programmatic sync must not re-emit toggled
        assert events == [False]

        tray.start_at_login_action.trigger()
        assert events == [False, False]
    finally:
        tray.hide()
