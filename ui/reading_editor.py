"""Custom transparent QTextEdit with animated colorful gradient text and gliding word emphasis."""

from __future__ import annotations

import math

from PySide6.QtCore import QMimeData, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QKeyEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QRadialGradient,
    QTextBlockFormat,
    QTextCursor,
    QWheelEvent,
)
from PySide6.QtWidgets import QFrame, QTextEdit, QWidget

from core.models import OverlaySnapshot, OverlayState, TextSource
from ui.effects import lerp, lerp_color
from ui.styles import HIGHLIGHT_COLOR, build_editor_qss

# High-luminance colorful pastel-neon stops for effortless dark-glass readability
_READABLE_GRADIENT_PALETTE: tuple[QColor, ...] = (
    QColor("#67E8F9"),  # Luminous Ice Cyan
    QColor("#93C5FD"),  # Radiant Sky Blue
    QColor("#DDD6FE"),  # Soft Iridescent Lavender
    QColor("#F9A8D4"),  # Luminous Rose Quartz
    QColor("#FDE68A"),  # Champagne Solar Gold
    QColor("#6EE7B7"),  # Neon Mint Aqua
)

_STT_GRADIENT_PALETTE: tuple[QColor, ...] = (
    QColor("#6EE7B7"),  # Aurora Mint
    QColor("#67E8F9"),  # Ice Cyan
    QColor("#A5B4FC"),  # Soft Periwinkle
    QColor("#F0ABFC"),  # Pastel Fuchsia
    QColor("#99F6E4"),  # Seafoam Glow
)


def snap_to_word_start(text: str, char_index: int) -> int | None:
    """Snap a plain-text character index to the start of the clicked/nearest word."""
    if not text or not text.strip():
        return None

    idx = max(0, min(len(text), int(char_index)))

    if idx < len(text) and not text[idx].isspace():
        start = idx
        while start > 0 and not text[start - 1].isspace():
            start -= 1
        return start

    if idx > 0 and not text[idx - 1].isspace():
        start = idx - 1
        while start > 0 and not text[start - 1].isspace():
            start -= 1
        return start

    next_pos = idx
    while next_pos < len(text) and text[next_pos].isspace():
        next_pos += 1
    next_start: int | None = next_pos if next_pos < len(text) else None

    prev_end = idx - 1
    while prev_end >= 0 and text[prev_end].isspace():
        prev_end -= 1
    prev_start: int | None = None
    if prev_end >= 0:
        prev_start = prev_end
        while prev_start > 0 and not text[prev_start - 1].isspace():
            prev_start -= 1

    if next_start is None:
        return prev_start
    if prev_start is None:
        return next_start
    return next_start if (next_start - idx) <= (idx - prev_end) else prev_start


class ReadingEditor(QTextEdit):
    """High-contrast transparent reading/dictation surface with animated gradient typography."""

    text_pasted = Signal(str)
    user_typed = Signal(str)
    stt_click_to_clear = Signal()
    word_jump_requested = Signal(int)

    def __init__(self, font_size_px: int = 20, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._font_size_px = font_size_px
        self._text_source = TextSource.NONE
        self._visual_state = OverlayState.IDLE_WAIT_PASTE
        self._syncing = False
        self._user_scrolling = False
        self._pointer_in_viewport = False

        # Animated typography & word-emphasis transition state
        self._gradient_phase: float = 0.0
        self._active_span: tuple[int, int] | None = None
        self._target_word_rect: QRectF | None = None
        self._animated_word_rect: QRectF | None = None
        self._emphasis_pop: float = 0.0
        self._trail_pills: list[tuple[QRectF, float]] = []

        self.setObjectName("ReadingEditor")
        self.setFrameStyle(QFrame.Shape.NoFrame)
        self.setAcceptRichText(False)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.viewport().setAutoFillBackground(False)
        self.setToolTip("Double-click or Ctrl+Click any word to start reading there")
        self.viewport().setCursor(Qt.CursorShape.IBeamCursor)

        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Text, QColor("#F8FAFC"))
        palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(226, 232, 240, 145))
        self.setPalette(palette)

        self.set_font_size(font_size_px)
        self.textChanged.connect(self._on_text_changed)
        self.verticalScrollBar().valueChanged.connect(self._refresh_active_word_geometry)
        self.verticalScrollBar().sliderPressed.connect(self._on_scrollbar_pressed)

    @property
    def font_size_px(self) -> int:
        return self._font_size_px

    @property
    def emphasis_pop(self) -> float:
        return self._emphasis_pop

    @property
    def animated_word_rect(self) -> QRectF | None:
        return QRectF(self._animated_word_rect) if self._animated_word_rect is not None else None

    @property
    def trail_count(self) -> int:
        return len(self._trail_pills)

    @property
    def user_scrolling(self) -> bool:
        return self._user_scrolling

    def reset_user_scrolling(self) -> None:
        """Resume automatic highlight scroll tracking."""
        self._user_scrolling = False

    def word_start_offset_at(self, pos: QPoint) -> int | None:
        """Resolve a viewport pixel coordinate to the snapped word-start offset."""
        cursor = self.cursorForPosition(pos)
        return snap_to_word_start(self.toPlainText(), cursor.position())

    def _on_scrollbar_pressed(self) -> None:
        if self._visual_state == OverlayState.TTS_SPEAKING:
            self._user_scrolling = True

    def set_font_size(self, font_size_px: int) -> None:
        """Update pixel font size on both stylesheet and QTextDocument."""
        self._font_size_px = max(12, min(64, int(font_size_px)))
        font = QFont("Segoe UI")
        font.setPixelSize(self._font_size_px)
        self.setFont(font)
        self.document().setDefaultFont(font)
        self.setStyleSheet(build_editor_qss(self._font_size_px))
        self._apply_line_height()
        self._refresh_active_word_geometry()
        self.viewport().update()

    def advance_visuals(self, dt_s: float, phase: float) -> None:
        """Step dynamic text color gradient, gliding word pill, emphasis pop, and trails."""
        dt = max(0.001, min(0.08, dt_s))
        self._gradient_phase = phase

        # Smooth spring-glide of synchronized word capsule
        if self._target_word_rect is not None:
            if self._animated_word_rect is None:
                self._animated_word_rect = QRectF(self._target_word_rect)
            else:
                blend = min(1.0, dt * 22.0)
                cur = self._animated_word_rect
                tgt = self._target_word_rect
                self._animated_word_rect = QRectF(
                    lerp(cur.x(), tgt.x(), blend),
                    lerp(cur.y(), tgt.y(), blend),
                    lerp(cur.width(), tgt.width(), blend),
                    lerp(cur.height(), tgt.height(), blend),
                )

        if self._emphasis_pop > 0.0:
            self._emphasis_pop = max(0.0, self._emphasis_pop - dt * 4.2)

        if self._trail_pills:
            updated_trails: list[tuple[QRectF, float]] = []
            for rect, alpha in self._trail_pills:
                next_alpha = alpha - dt * 3.6
                if next_alpha > 0.02:
                    updated_trails.append((rect, next_alpha))
            self._trail_pills = updated_trails

        if self.toPlainText() or self._trail_pills:
            self.viewport().update()

    def apply_snapshot(self, snapshot: OverlaySnapshot) -> None:
        """Synchronize editor content, placeholder, and highlight state with snapshot."""
        self._text_source = snapshot.text_source
        self._visual_state = snapshot.state
        self.setPlaceholderText(snapshot.placeholder)

        if self.toPlainText() != snapshot.text:
            self._user_scrolling = False
            self._syncing = True
            try:
                self.setPlainText(snapshot.text)
                self._apply_line_height()
                if snapshot.state == OverlayState.STT_LISTENING:
                    cursor = self.textCursor()
                    cursor.movePosition(QTextCursor.MoveOperation.End)
                    self.setTextCursor(cursor)
                    self.ensureCursorVisible()
            finally:
                self._syncing = False

        if snapshot.state != OverlayState.TTS_SPEAKING:
            self.clear_highlight()
        self._update_hover_cursor()
        self.viewport().update()

    def insertFromMimeData(self, source: QMimeData) -> None:  # noqa: N802
        """Intercept paste to force plain text and emit text_pasted without HTML."""
        if source is None or not source.hasText():
            return
        raw_text = source.text()
        if not raw_text or not raw_text.strip():
            return
        self.text_pasted.emit(raw_text)

    def _can_word_jump(self) -> bool:
        return (
            self._visual_state
            not in (OverlayState.STT_LISTENING, OverlayState.STT_CLEARED_WAIT_PASTE)
            and bool(self.toPlainText().strip())
        )

    def _update_hover_cursor(
        self,
        modifiers: Qt.KeyboardModifier | None = None,
    ) -> None:
        mods = modifiers if modifiers is not None else QGuiApplication.keyboardModifiers()
        if (
            self._pointer_in_viewport
            and bool(mods & Qt.KeyboardModifier.ControlModifier)
            and self._can_word_jump()
        ):
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.viewport().setCursor(Qt.CursorShape.IBeamCursor)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._pointer_in_viewport = True
        self._update_hover_cursor()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._pointer_in_viewport = False
        self.viewport().setCursor(Qt.CursorShape.IBeamCursor)
        super().leaveEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._pointer_in_viewport = True
        self._update_hover_cursor(event.modifiers())
        super().mouseMoveEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        super().keyPressEvent(event)
        if event.key() == Qt.Key.Key_Control:
            self._update_hover_cursor(event.modifiers() | Qt.KeyboardModifier.ControlModifier)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        super().keyReleaseEvent(event)
        if event.key() == Qt.Key.Key_Control:
            self._update_hover_cursor(event.modifiers() & ~Qt.KeyboardModifier.ControlModifier)

    def _emit_word_jump_at(self, pos: QPoint) -> bool:
        offset = self.word_start_offset_at(pos)
        if offset is None:
            return False
        cursor = self.textCursor()
        cursor.setPosition(offset)
        self.setTextCursor(cursor)
        self.reset_user_scrolling()
        self.word_jump_requested.emit(offset)
        return True

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Handle Ctrl+Click word jump first, preserving 5s STT click-to-clear."""
        if event.button() == Qt.MouseButton.LeftButton:
            has_ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            if has_ctrl:
                if self._can_word_jump() and self._emit_word_jump_at(
                    event.position().toPoint()
                ):
                    event.accept()
                    self.setFocus(Qt.FocusReason.MouseFocusReason)
                    return
            elif self._text_source == TextSource.STT and bool(self.toPlainText().strip()):
                self.stt_click_to_clear.emit()
                event.accept()
                self.setFocus(Qt.FocusReason.MouseFocusReason)
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Jump TTS playback to double-clicked word without keeping text selection."""
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._can_word_jump()
            and self._emit_word_jump_at(event.position().toPoint())
        ):
            event.accept()
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """Pause auto-scroll when the user scrolls manually during TTS playback."""
        if self._visual_state == OverlayState.TTS_SPEAKING:
            self._user_scrolling = True
        super().wheelEvent(event)

    def highlight_word(self, char_offset: int, char_length: int) -> None:
        """Highlight the active spoken word with gliding iridescent emphasis & afterglow."""
        doc_len = max(0, self.document().characterCount() - 1)
        if doc_len <= 0 or char_length <= 0 or char_offset < 0 or char_offset >= doc_len:
            self.clear_highlight()
            return

        end_offset = min(doc_len, char_offset + char_length)
        cursor = self.textCursor()
        cursor.setPosition(char_offset)
        cursor.setPosition(end_offset, QTextCursor.MoveMode.KeepAnchor)

        selection = QTextEdit.ExtraSelection()
        selection.cursor = cursor
        selection.format.setBackground(QColor(HIGHLIGHT_COLOR))
        self.setExtraSelections([selection])

        if not self._user_scrolling:
            scroll_cursor = self.textCursor()
            scroll_cursor.setPosition(end_offset)
            self.setTextCursor(scroll_cursor)
            self.ensureCursorVisible()

        new_rect = self._compute_word_rect(char_offset, end_offset)
        prev_rect = self._animated_word_rect or self._target_word_rect
        if prev_rect is not None and new_rect is not None and prev_rect != new_rect:
            self._trail_pills.append((QRectF(prev_rect), 1.0))
            if len(self._trail_pills) > 4:
                self._trail_pills = self._trail_pills[-4:]

        self._active_span = (char_offset, end_offset)
        self._target_word_rect = new_rect
        if new_rect is not None:
            if (
                self._animated_word_rect is None
                or abs(new_rect.center().y() - self._animated_word_rect.center().y())
                > max(12.0, new_rect.height() * 0.65)
            ):
                # New utterance or wrapped line: snap Y cleanly and pop with emphasis
                self._animated_word_rect = QRectF(new_rect)
        self._emphasis_pop = 1.0
        self.viewport().update()

    def clear_highlight(self) -> None:
        """Clear active spoken-word highlight and let final capsule fade smoothly."""
        if self.extraSelections():
            self.setExtraSelections([])
        if self._animated_word_rect is not None:
            self._trail_pills.append((QRectF(self._animated_word_rect), 0.85))
            if len(self._trail_pills) > 4:
                self._trail_pills = self._trail_pills[-4:]
        self._active_span = None
        self._target_word_rect = None
        self._animated_word_rect = None
        self._emphasis_pop = 0.0
        self.viewport().update()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._refresh_active_word_geometry()

    def _refresh_active_word_geometry(self) -> None:
        if self._active_span is None:
            return
        start, end = self._active_span
        updated = self._compute_word_rect(start, end)
        self._target_word_rect = updated
        if updated is not None and self._animated_word_rect is None:
            self._animated_word_rect = QRectF(updated)

    def _compute_word_rect(self, start: int, end: int) -> QRectF | None:
        if end <= start:
            return None
        c_start = QTextCursor(self.document())
        c_start.setPosition(start)
        r_start = self.cursorRect(c_start)

        c_end = QTextCursor(self.document())
        c_end.setPosition(end)
        r_end = self.cursorRect(c_end)

        if abs(r_end.top() - r_start.top()) <= max(6, r_start.height() // 2) and r_end.left() >= r_start.left():
            width = max(8.0, float(r_end.left() - r_start.left()))
            return QRectF(
                float(r_start.left()) - 3.0,
                float(r_start.top()) - 1.0,
                width + 6.0,
                float(max(r_start.height(), r_end.height())) + 2.0,
            )

        # Fallback if word end wrapped onto next line: measure with fontMetrics
        word_text = self.toPlainText()[start:end]
        fm_width = float(self.fontMetrics().horizontalAdvance(word_text))
        return QRectF(
            float(r_start.left()) - 3.0,
            float(r_start.top()) - 1.0,
            max(10.0, fm_width + 6.0),
            float(r_start.height()) + 2.0,
        )

    def _build_flowing_text_gradient(self, width: float, height: float) -> QLinearGradient:
        palette = (
            _STT_GRADIENT_PALETTE
            if self._visual_state == OverlayState.STT_LISTENING
            else _READABLE_GRADIENT_PALETTE
        )
        cx = width * 0.5
        cy = height * 0.5
        span = max(width, height, 240.0) * 0.72
        angle = self._gradient_phase * 0.55
        dx = math.cos(angle) * span
        dy = math.sin(angle * 0.7) * (span * 0.45)

        grad = QLinearGradient(cx - dx, cy - dy, cx + dx, cy + dy)
        n = len(palette)
        shift = (self._gradient_phase * 0.22) % float(n)

        steps = 6
        for i in range(steps + 1):
            t = i / steps
            pos_f = (shift + t * (n - 1)) % n
            idx_a = int(math.floor(pos_f)) % n
            idx_b = (idx_a + 1) % n
            frac = pos_f - math.floor(pos_f)
            grad.setColorAt(t, lerp_color(palette[idx_a], palette[idx_b], frac))
        return grad

    def _paint_trail_pills(self, painter: QPainter) -> None:
        for rect, alpha in self._trail_pills:
            fade = max(0.0, min(1.0, alpha))
            pill_path = QPainterPath()
            pill_path.addRoundedRect(rect, 7.0, 7.0)
            grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
            grad.setColorAt(0.0, QColor(56, 189, 248, int(38 * fade)))
            grad.setColorAt(1.0, QColor(232, 121, 249, int(36 * fade)))
            painter.fillPath(pill_path, grad)

    def _paint_active_word_capsule(self, painter: QPainter, rect: QRectF) -> None:
        pop = self._emphasis_pop
        expand_x = 2.4 * pop
        expand_y = 1.6 * pop
        capsule = rect.adjusted(-expand_x, -expand_y, expand_x, expand_y)
        radius = min(8.0, capsule.height() * 0.30)

        # 1) Soft outer neon radial bloom behind spoken word
        halo_radius = max(capsule.width() * 0.78, capsule.height() * 1.35, 32.0)
        halo = QRadialGradient(capsule.center(), halo_radius)
        halo.setColorAt(0.0, QColor(56, 189, 248, int(76 + 44 * pop)))
        halo.setColorAt(0.55, QColor(168, 85, 247, int(42 + 28 * pop)))
        halo.setColorAt(1.0, QColor(232, 121, 249, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(capsule.center(), halo_radius, capsule.height() * 0.95)

        # 2) Colorful translucent iridescent capsule fill
        path = QPainterPath()
        path.addRoundedRect(capsule, radius, radius)
        fill = QLinearGradient(capsule.left(), capsule.top(), capsule.right(), capsule.bottom())
        fill.setColorAt(0.0, QColor(0, 210, 255, int(92 + 34 * pop)))
        fill.setColorAt(0.52, QColor(139, 92, 246, int(88 + 30 * pop)))
        fill.setColorAt(1.0, QColor(244, 114, 182, int(84 + 28 * pop)))
        painter.fillPath(path, fill)

        # 3) Crisp iridescent rim
        rim = QLinearGradient(capsule.left(), capsule.top(), capsule.right(), capsule.top())
        rim.setColorAt(0.0, QColor(125, 211, 252, int(205 + 45 * pop)))
        rim.setColorAt(0.5, QColor(240, 171, 252, int(195 + 45 * pop)))
        rim.setColorAt(1.0, QColor(253, 224, 71, int(190 + 45 * pop)))
        painter.setPen(QPen(rim, 1.3))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

        # 4) Luminous animated gradient emphasis underline bar
        bar_h = 2.5
        bar_rect = QRectF(
            capsule.left() + 3.0,
            capsule.bottom() - bar_h - 0.5,
            max(4.0, capsule.width() - 6.0),
            bar_h,
        )
        bar_path = QPainterPath()
        bar_path.addRoundedRect(bar_rect, 1.25, 1.25)
        bar_grad = QLinearGradient(bar_rect.left(), bar_rect.top(), bar_rect.right(), bar_rect.top())
        bar_grad.setColorAt(0.0, QColor("#00F5FF"))
        bar_grad.setColorAt(0.5, QColor("#F0ABFC"))
        bar_grad.setColorAt(1.0, QColor("#FDE047"))
        painter.fillPath(bar_path, bar_grad)

    def _paint_user_selection(self, painter: QPainter) -> None:
        sel_cursor = self.textCursor()
        if not sel_cursor.hasSelection():
            return
        sel_rect = self._compute_word_rect(
            sel_cursor.selectionStart(),
            sel_cursor.selectionEnd(),
        )
        if sel_rect is not None:
            path = QPainterPath()
            path.addRoundedRect(sel_rect, 5.0, 5.0)
            painter.fillPath(path, QColor(56, 189, 248, 86))

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self.toPlainText():
            super().paintEvent(event)
            return

        vp_size = self.viewport().size()
        if vp_size.width() <= 0 or vp_size.height() <= 0:
            return

        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # 1) User mouse selection + fading spoken-word trails + active gliding emphasis capsule
        self._paint_user_selection(painter)
        if self._trail_pills:
            self._paint_trail_pills(painter)
        if self._animated_word_rect is not None:
            self._paint_active_word_capsule(painter, self._animated_word_rect)

        # 2) Dynamic animated colorful readable gradient text layer
        dpr = self.devicePixelRatioF()
        text_layer = QPixmap(
            max(1, int(round(vp_size.width() * dpr))),
            max(1, int(round(vp_size.height() * dpr))),
        )
        text_layer.setDevicePixelRatio(dpr)
        text_layer.fill(Qt.GlobalColor.transparent)

        scroll_x = float(self.horizontalScrollBar().value())
        scroll_y = float(self.verticalScrollBar().value())

        tp = QPainter(text_layer)
        tp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        tp.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        tp.translate(-scroll_x, -scroll_y)
        self.document().drawContents(
            tp,
            QRectF(scroll_x, scroll_y, float(vp_size.width()), float(vp_size.height())),
        )
        tp.resetTransform()
        tp.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        tp.fillRect(
            QRectF(0.0, 0.0, float(vp_size.width()), float(vp_size.height())),
            self._build_flowing_text_gradient(float(vp_size.width()), float(vp_size.height())),
        )
        tp.end()

        painter.drawPixmap(0, 0, text_layer)

        # 3) Spoken-word bright Solar-Gold -> Pearl-White -> Cyan foreground emphasis pass
        if self._target_word_rect is not None:
            focus_clip = self._target_word_rect.adjusted(-4.0, -3.0, 4.0, 3.0)
            emph_layer = QPixmap(
                max(1, int(round(vp_size.width() * dpr))),
                max(1, int(round(vp_size.height() * dpr))),
            )
            emph_layer.setDevicePixelRatio(dpr)
            emph_layer.fill(Qt.GlobalColor.transparent)

            ep = QPainter(emph_layer)
            ep.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            ep.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            ep.setClipRect(focus_clip)
            ep.translate(-scroll_x, -scroll_y)
            self.document().drawContents(
                ep,
                QRectF(scroll_x, scroll_y, float(vp_size.width()), float(vp_size.height())),
            )
            ep.resetTransform()
            ep.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            word_grad = QLinearGradient(
                focus_clip.left(),
                focus_clip.top(),
                focus_clip.right(),
                focus_clip.bottom(),
            )
            word_grad.setColorAt(0.0, QColor("#FEF08A"))  # Luminous Solar Gold
            word_grad.setColorAt(0.48, QColor("#FFFFFF"))  # Pure Pearl White
            word_grad.setColorAt(1.0, QColor("#67E8F9"))  # Electric Ice Cyan
            ep.fillRect(focus_clip, word_grad)
            ep.end()

            # Subtle neon glow halo behind emphasized glyphs + crisp foreground
            painter.save()
            painter.setOpacity(0.42 + 0.25 * self._emphasis_pop)
            painter.drawPixmap(QPointF(0.0, 0.8), emph_layer)
            painter.restore()
            painter.drawPixmap(0, 0, emph_layer)

        # 4) Crisp neon caret when focused & not actively speaking
        if self.hasFocus() and self._visual_state != OverlayState.TTS_SPEAKING:
            caret = self.cursorRect()
            caret_col = QColor("#67E8F9")
            caret_col.setAlpha(int(165 + 85 * (0.5 + 0.5 * math.sin(self._gradient_phase * 4.2))))
            painter.fillRect(
                QRectF(float(caret.left()), float(caret.top()), 2.0, float(caret.height())),
                caret_col,
            )

        painter.end()

    def _on_text_changed(self) -> None:
        if self._syncing:
            return
        self._apply_line_height()
        self.viewport().update()
        self.user_typed.emit(self.toPlainText())

    def _apply_line_height(self) -> None:
        was_syncing = self._syncing
        self._syncing = True
        try:
            cursor = QTextCursor(self.document())
            join_undo = not was_syncing and self.document().isUndoAvailable()
            if join_undo:
                cursor.joinPreviousEditBlock()
            cursor.select(QTextCursor.SelectionType.Document)
            fmt = QTextBlockFormat()
            fmt.setLineHeight(145.0, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
            cursor.mergeBlockFormat(fmt)
            if join_undo:
                cursor.endEditBlock()
        finally:
            self._syncing = was_syncing
