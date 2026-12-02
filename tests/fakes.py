"""Deterministic test helpers for Phase 1 headless tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class _ScheduledTimer:
    delay_ms: int
    callback: Callable[[], None]
    cancelled: bool = False
    fired: bool = False


class FakeTimerDriver:
    """Manual-trigger TimerDriver for deterministic, zero-flake tests."""

    def __init__(self) -> None:
        self.scheduled: list[_ScheduledTimer] = []
        self.last_delay_ms: int | None = None

    @property
    def pending_count(self) -> int:
        return sum(1 for item in self.scheduled if not item.cancelled and not item.fired)

    def schedule(self, delay_ms: int, callback: Callable[[], None]) -> _ScheduledTimer:
        item = _ScheduledTimer(delay_ms=delay_ms, callback=callback)
        self.scheduled.append(item)
        self.last_delay_ms = delay_ms
        return item

    def cancel(self, handle: object) -> None:
        if isinstance(handle, _ScheduledTimer):
            handle.cancelled = True

    def fire(self) -> bool:
        """Fire the latest active (non-cancelled, non-fired) timer."""
        for item in reversed(self.scheduled):
            if not item.cancelled and not item.fired:
                item.fired = True
                item.callback()
                return True
        return False

    def fire_stale(self, handle: _ScheduledTimer) -> None:
        """Invoke an already-cancelled handle directly to test stale-token rejection."""
        handle.callback()
