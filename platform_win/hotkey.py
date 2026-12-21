"""Win32 RegisterHotKey global shortcut listener (Ctrl+Shift+Space)."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from ctypes import wintypes
import logging
import sys

from PySide6.QtCore import QAbstractNativeEventFilter, QByteArray
from PySide6.QtGui import QGuiApplication

logger = logging.getLogger(__name__)

WM_HOTKEY = 0x0312
MOD_SHIFT = 0x0004
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
VK_SPACE = 0x20
SW_RESTORE = 9


def force_foreground_window(hwnd: int) -> bool:
    """Bring a top-level Win32 window to the foreground reliably on hotkey summon."""
    if sys.platform != "win32" or not hwnd:
        return False
    if QGuiApplication.platformName().lower() == "offscreen":
        return False

    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd_int = int(hwnd)
        if user32.IsIconic(hwnd_int):
            user32.ShowWindow(hwnd_int, SW_RESTORE)

        fg_hwnd = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        cur_tid = kernel32.GetCurrentThreadId()

        attached = False
        if fg_tid and cur_tid and fg_tid != cur_tid:
            attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        try:
            user32.BringWindowToTop(hwnd_int)
            ok = bool(user32.SetForegroundWindow(hwnd_int))
        finally:
            if attached:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        return ok
    except Exception:  # noqa: BLE001
        return False


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


class GlobalHotkeyManager(QAbstractNativeEventFilter):
    """Registers Win32 Ctrl+Shift+Space hotkey and dispatches WM_HOTKEY events."""

    def __init__(
        self,
        on_triggered: Callable[[], None],
        *,
        hotkey_id: int = 1,
    ) -> None:
        super().__init__()
        self._on_triggered = on_triggered
        self._hotkey_id = hotkey_id
        self._registered = False

    @property
    def is_registered(self) -> bool:
        return self._registered

    def register(self) -> bool:
        """Register Ctrl+Shift+Space on Windows desktop platforms."""
        if self._registered:
            return True
        if sys.platform != "win32":
            return False
        app = QGuiApplication.instance()
        if app is None or QGuiApplication.platformName().lower() == "offscreen":
            return False

        user32 = ctypes.windll.user32
        mods = MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT
        if not user32.RegisterHotKey(None, self._hotkey_id, mods, VK_SPACE):
            err = ctypes.get_last_error()
            logger.warning(
                "Could not register global hotkey Ctrl+Shift+Space (win32 error %s)",
                err,
            )
            return False

        app.installNativeEventFilter(self)
        self._registered = True
        return True

    def unregister(self) -> None:
        """Unregister the global hotkey and remove the native event filter."""
        if not self._registered:
            return
        app = QGuiApplication.instance()
        if app is not None:
            app.removeNativeEventFilter(self)
        if sys.platform == "win32":
            ctypes.windll.user32.UnregisterHotKey(None, self._hotkey_id)
        self._registered = False

    def nativeEventFilter(
        self,
        event_type: QByteArray | bytes,
        message: object,
    ) -> tuple[bool, int]:
        """Intercept WM_HOTKEY messages for our registered hotkey ID."""
        if not self._registered or sys.platform != "win32":
            return False, 0

        event_name = bytes(event_type).decode("ascii", errors="ignore")
        if event_name != "windows_generic_MSG":
            return False, 0

        try:
            addr = int(message)  # type: ignore[arg-type]
            msg = _MSG.from_address(addr)
        except (TypeError, ValueError):
            return False, 0

        if msg.message == WM_HOTKEY and int(msg.wParam) == self._hotkey_id:
            self._on_triggered()
            return True, 0
        return False, 0
