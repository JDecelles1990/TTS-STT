"""Windows platform integrations (global hotkey and single-instance IPC)."""

from platform_win.hotkey import GlobalHotkeyManager
from platform_win.ipc import DEFAULT_SERVER_NAME, MAX_IPC_PAYLOAD_BYTES, SingleInstanceIPC

__all__ = [
    "DEFAULT_SERVER_NAME",
    "GlobalHotkeyManager",
    "MAX_IPC_PAYLOAD_BYTES",
    "SingleInstanceIPC",
]
