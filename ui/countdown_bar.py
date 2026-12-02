"""Thin 3px animated bottom-edge countdown bar."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QVariantAnimation
from PySide6.QtGui import QColor, QGuiApplication, QPainter
from PySide6.QtWidgets import QWidget

from ui.styles import ACCENT_CYAN


class CountdownBar(QWidget):
    """Animated 3px progress bar active during 5-second idle/paste windows."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(3)
        self._progress: float = 0.0
        self._animation = QVariantAnimation(self)
        self._animation.setStartValue(1.0)
        self._animation.setEndValue(0.0)
        self._animation.setEasingCurve(QEasingCurve.Type.Linear)
        self._animation.valueChanged.connect(self._on_value_changed)
        self.hide()

    @property
    def progress(self) -> float:
        """Current fill ratio in [0.0, 1.0]."""
        return self._progress

    def start_countdown(self, duration_ms: int) -> None:
        """Show bar and animate from 1.0 to 0.0 over duration_ms."""
        self._animation.stop()
        self._progress = 1.0
        self.show()
        self.update()

        platform = QGuiApplication.platformName().lower()
        if platform == "offscreen" or duration_ms <= 0:
            return

        self._animation.setDuration(max(50, int(duration_ms)))
        self._animation.start()

    def stop_countdown(self) -> None:
        """Stop animation and hide the countdown bar."""
        self._animation.stop()
        self._progress = 0.0
        self.hide()
        self.update()

    def _on_value_changed(self, value: object) -> None:
        if isinstance(value, (int, float)):
            self._progress = max(0.0, min(1.0, float(value)))
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(self.rect(), QColor(255, 255, 255, 22))
        fill_width = int(round(self.width() * self._progress))
        if fill_width > 0:
            painter.fillRect(0, 0, fill_width, self.height(), QColor(ACCENT_CYAN))
