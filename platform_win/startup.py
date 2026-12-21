"""Windows HKCU Run registry helper for launching TTS/STT in the system tray."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Any

logger = logging.getLogger(__name__)

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
STARTUP_VALUE_NAME = "TTS-STT"


def _load_winreg(reg_module: Any | None) -> Any | None:
    if reg_module is not None:
        return reg_module
    if sys.platform != "win32":
        return None
    import winreg  # noqa: PLC0415

    return winreg


def resolve_pythonw(python_exe: Path | None = None) -> Path:
    """Prefer sibling pythonw.exe so Windows logon launches cleanly without a console."""
    exe = Path(python_exe) if python_exe is not None else Path(sys.executable)
    if exe.name.lower() == "python.exe":
        candidate = exe.parent / "pythonw.exe"
        if candidate.exists():
            return candidate
    return exe


def build_startup_command(
    python_exe: Path | None = None,
    main_script: Path | None = None,
) -> str:
    """Build the quoted startup command launching main.py directly into the tray."""
    py = resolve_pythonw(python_exe)
    script = (
        Path(main_script)
        if main_script is not None
        else (Path(__file__).resolve().parent.parent / "main.py")
    )
    return f'"{py}" "{script}" --tray'


def get_startup_command(
    *,
    key_path: str = RUN_KEY_PATH,
    value_name: str = STARTUP_VALUE_NAME,
    reg_module: Any | None = None,
) -> str | None:
    """Read the registered HKCU Run command string, or None if not registered."""
    reg = _load_winreg(reg_module)
    if reg is None:
        return None
    try:
        with reg.OpenKey(reg.HKEY_CURRENT_USER, key_path, 0, reg.KEY_READ) as key:
            value, _reg_type = reg.QueryValueEx(key, value_name)
    except (FileNotFoundError, OSError):
        return None
    if isinstance(value, str) and value.strip():
        return value
    return None


def is_startup_enabled(
    *,
    key_path: str = RUN_KEY_PATH,
    value_name: str = STARTUP_VALUE_NAME,
    reg_module: Any | None = None,
) -> bool:
    """Return True if TTS/STT is currently registered under HKCU Run."""
    return bool(
        get_startup_command(
            key_path=key_path,
            value_name=value_name,
            reg_module=reg_module,
        )
    )


def set_startup_enabled(
    enabled: bool,
    *,
    command: str | None = None,
    key_path: str = RUN_KEY_PATH,
    value_name: str = STARTUP_VALUE_NAME,
    reg_module: Any | None = None,
) -> bool:
    """Enable or disable the HKCU Run entry and return the resulting enabled state."""
    reg = _load_winreg(reg_module)
    if reg is None:
        return False

    if enabled:
        resolved_cmd = command or build_startup_command()
        try:
            with reg.CreateKeyEx(
                reg.HKEY_CURRENT_USER,
                key_path,
                0,
                reg.KEY_SET_VALUE,
            ) as key:
                reg.SetValueEx(key, value_name, 0, reg.REG_SZ, resolved_cmd)
            return True
        except OSError as exc:
            logger.warning("Failed to enable Windows startup entry: %s", exc)
            return is_startup_enabled(
                key_path=key_path,
                value_name=value_name,
                reg_module=reg,
            )

    try:
        with reg.OpenKey(reg.HKEY_CURRENT_USER, key_path, 0, reg.KEY_SET_VALUE) as key:
            reg.DeleteValue(key, value_name)
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.warning("Failed to remove Windows startup entry: %s", exc)
        return is_startup_enabled(
            key_path=key_path,
            value_name=value_name,
            reg_module=reg,
        )
    return False
