"""Thin 3px animated iridescent bottom-edge countdown bar."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QRectF, QVariantAnimation, Qt
from PySide6.QtGui import QColor, QGuiApplication, QLinearGradient, QPainter, QRadialGradient
from PySide6.QtWidgets import QWidget


class CountdownBar(QWidget):
    """Animated 3px iridescent gradient progress bar for 5-second idle/paste windows."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(3)
        self._progress: float = 0.0
        self._warm_mode: bool = False
        self._shimmer_phase: float = 0.0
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

    def set_warm_mode(self, warm: bool) -> None:
        """Switch between cool cyan-violet-magenta (idle) and warm amber-rose (paste wait)."""
        if self._warm_mode != warm:
            self._warm_mode = warm
            self.update()

    def advance_shimmer(self, phase: float) -> None:
        self._shimmer_phase = phase
        if self.isVisible():
            self.update()

    def start_countdown(self, duration_ms: int, *, warm: bool = False) -> None:
        """Show bar and animate from 1.0 to 0.0 over duration_ms."""
        self._warm_mode = warm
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
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(255, 255, 255, 20))

        fill_w = float(self.width()) * self._progress
        if fill_w <= 0.5:
            return

        grad = QLinearGradient(0.0, 0.0, max(1.0, float(self.width())), 0.0)
        if self._warm_mode:
            grad.setColorAt(0.0, QColor("#FBBF24"))
            grad.setColorAt(0.5, QColor("#FB7185"))
            grad.setColorAt(1.0, QColor("#E879F9"))
        else:
            grad.setColorAt(0.0, QColor("#38BDF8"))
            grad.setColorAt(0.5, QColor("#8B5CF6"))
            grad.setColorAt(1.0, QColor("#E879F9"))

        painter.fillRect(QRectF(0.0, 0.0, fill_w, float(self.height())), grad)

        # Bright glowing specular leading tip
        tip = QRadialGradient(fill_w, self.height() / 2.0, 14.0)
        tip.setColorAt(0.0, QColor(255, 255, 255, 220))
        tip.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.fillRect(QRectF(max(0.0, fill_w - 14.0), 0.0, 14.0, float(self.height())), tip)
