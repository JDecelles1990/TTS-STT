"""Thread-safe PySide6 bridge and main-thread QTimerDriver for OverlayController."""

from __future__ import annotations

from collections.abc import Callable
import threading

from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot

from core.models import OverlaySnapshot
from core.overlay_state import OverlayController


class QTimerDriver(QObject):
    """Thread-safe TimerDriver marshaling QTimer start/stop onto the Qt main thread."""

    _schedule_requested = Signal(int, int, object)
    _cancel_requested = Signal(int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._next_id = 0
        self._cancelled: set[int] = set()
        self._timers: dict[int, QTimer] = {}

        self._schedule_requested.connect(
            self._schedule_on_main,
            Qt.ConnectionType.QueuedConnection,
        )
        self._cancel_requested.connect(
            self._cancel_on_main,
            Qt.ConnectionType.QueuedConnection,
        )

    def schedule(self, delay_ms: int, callback: Callable[[], None]) -> int:
        """Schedule callback after delay_ms on the Qt main thread."""
        with self._lock:
            self._next_id += 1
            handle_id = self._next_id

        if QThread.currentThread() is self.thread():
            self._schedule_on_main(handle_id, delay_ms, callback)
        else:
            self._schedule_requested.emit(handle_id, delay_ms, callback)
        return handle_id

    def cancel(self, handle: object) -> None:
        """Cancel a scheduled timer handle safely from any thread."""
        if not isinstance(handle, int):
            return
        with self._lock:
            self._cancelled.add(handle)

        if QThread.currentThread() is self.thread():
            self._cancel_on_main(handle)
        else:
            self._cancel_requested.emit(handle)

    @Slot(int, int, object)
    def _schedule_on_main(
        self,
        handle_id: int,
        delay_ms: int,
        callback: Callable[[], None],
    ) -> None:
        with self._lock:
            if handle_id in self._cancelled:
                self._cancelled.discard(handle_id)
                return

        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda hid=handle_id, cb=callback: self._fire(hid, cb))
        self._timers[handle_id] = timer
        timer.start(max(0, int(delay_ms)))

    @Slot(int)
    def _cancel_on_main(self, handle_id: int) -> None:
        timer = self._timers.pop(handle_id, None)
        if timer is not None:
            timer.stop()
            timer.deleteLater()

    def _fire(self, handle_id: int, callback: Callable[[], None]) -> None:
        timer = self._timers.pop(handle_id, None)
        if timer is not None:
            timer.deleteLater()

        with self._lock:
            if handle_id in self._cancelled:
                self._cancelled.discard(handle_id)
                return

        callback()

    def cleanup(self) -> None:
        """Stop all pending timers during application shutdown."""
        with self._lock:
            for handle_id in list(self._timers.keys()):
                self._cancelled.add(handle_id)
        for timer in list(self._timers.values()):
            timer.stop()
            timer.deleteLater()
        self._timers.clear()


class OverlayQtBridge(QObject):
    """Subscribes to pure-Python OverlayController and emits Qt signals safely."""

    snapshot_updated = Signal(object)
    word_boundary_received = Signal(int, int)

    def __init__(
        self,
        controller: OverlayController,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._controller.subscribe(self._on_snapshot)
        self._controller.subscribe_word_boundary(self._on_word_boundary)

    def _on_snapshot(self, snapshot: OverlaySnapshot) -> None:
        self.snapshot_updated.emit(snapshot)

    def _on_word_boundary(self, char_offset: int, char_length: int) -> None:
        self.word_boundary_received.emit(char_offset, char_length)

    def detach(self) -> None:
        """Unsubscribe from controller callbacks."""
        self._controller.unsubscribe(self._on_snapshot)
        self._controller.unsubscribe_word_boundary(self._on_word_boundary)
