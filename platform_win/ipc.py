"""Single-instance QLocalServer/QLocalSocket IPC for F9Sidebar and AHK."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
from typing import Any

from PySide6.QtCore import QByteArray, QObject
from PySide6.QtNetwork import QLocalServer, QLocalSocket

logger = logging.getLogger(__name__)

DEFAULT_SERVER_NAME = "QuickVoiceOverlay_IPC_v1"
MAX_IPC_PAYLOAD_BYTES = 512 * 1024  # 512 KB cap for buffered socket reads


class SingleInstanceIPC(QObject):
    """Single-instance local IPC server and client with newline-delimited JSON framing."""

    def __init__(
        self,
        server_name: str = DEFAULT_SERVER_NAME,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.server_name = server_name
        self._server: QLocalServer | None = None
        self._on_command: Callable[[dict[str, Any]], None] | None = None
        self._buffers: dict[QLocalSocket, QByteArray] = {}

    @property
    def is_listening(self) -> bool:
        return self._server is not None and self._server.isListening()

    def send_command(self, payload: dict[str, Any], timeout_ms: int = 300) -> bool:
        """Probe running instance; if active, transmit JSON command + newline and return True."""
        encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        if len(encoded) > MAX_IPC_PAYLOAD_BYTES:
            raise ValueError(
                f"IPC payload exceeds {MAX_IPC_PAYLOAD_BYTES} bytes ({len(encoded)})"
            )

        socket = QLocalSocket(self)
        socket.connectToServer(self.server_name)
        if not socket.waitForConnected(timeout_ms):
            socket.abort()
            return False

        socket.write(QByteArray(encoded))
        socket.flush()
        socket.waitForBytesWritten(timeout_ms)
        socket.disconnectFromServer()
        if socket.state() == QLocalSocket.LocalSocketState.ConnectedState:
            socket.waitForDisconnected(timeout_ms)
        return True

    def start_server(self, on_command: Callable[[dict[str, Any]], None]) -> bool:
        """Remove stale socket if needed and start listening for IPC commands."""
        self.stop()
        self._on_command = on_command
        QLocalServer.removeServer(self.server_name)

        server = QLocalServer(self)
        server.newConnection.connect(self._on_new_connection)
        if not server.listen(self.server_name):
            logger.warning(
                "Failed to listen on IPC server %r: %s",
                self.server_name,
                server.errorString(),
            )
            server.deleteLater()
            return False

        self._server = server
        return True

    def stop(self) -> None:
        """Close all active client buffers and stop the local server."""
        for sock in list(self._buffers.keys()):
            sock.abort()
            sock.deleteLater()
        self._buffers.clear()

        if self._server is not None:
            self._server.close()
            self._server.deleteLater()
            self._server = None
            QLocalServer.removeServer(self.server_name)

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            client = self._server.nextPendingConnection()
            if client is None:
                continue
            self._buffers[client] = QByteArray()
            client.readyRead.connect(lambda c=client: self._on_ready_read(c))
            client.disconnected.connect(lambda c=client: self._on_disconnected(c))
            if client.bytesAvailable() > 0:
                self._on_ready_read(client)

    def _on_ready_read(self, client: QLocalSocket) -> None:
        buf = self._buffers.get(client)
        if buf is None:
            return

        chunk = client.readAll()
        if buf.size() + chunk.size() > MAX_IPC_PAYLOAD_BYTES:
            logger.warning("Dropping oversized IPC message (> %d bytes)", MAX_IPC_PAYLOAD_BYTES)
            self._drop_client(client)
            return

        buf.append(chunk)
        while True:
            newline_idx = buf.indexOf(b"\n")
            if newline_idx < 0:
                break
            line = bytes(buf.left(newline_idx)).decode("utf-8", errors="replace").strip()
            buf.remove(0, newline_idx + 1)
            if line:
                self._dispatch_line(line)

    def _on_disconnected(self, client: QLocalSocket) -> None:
        buf = self._buffers.get(client)
        if buf is not None:
            if client.bytesAvailable() > 0:
                self._on_ready_read(client)
            buf = self._buffers.get(client)
            if buf is not None and buf.size() > 0:
                trailing = bytes(buf).decode("utf-8", errors="replace").strip()
                if trailing:
                    self._dispatch_line(trailing)
        self._drop_client(client)

    def _drop_client(self, client: QLocalSocket) -> None:
        self._buffers.pop(client, None)
        client.close()
        client.deleteLater()

    def _dispatch_line(self, line: str) -> None:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("Ignoring malformed IPC JSON packet")
            return
        if isinstance(payload, dict) and self._on_command is not None:
            self._on_command(payload)
