"""Custom transparent QTextEdit with plain-text paste, click-to-clear, and word highlight."""

from __future__ import annotations

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QMouseEvent,
    QPalette,
    QTextBlockFormat,
    QTextCursor,
)
from PySide6.QtWidgets import QFrame, QTextEdit, QWidget

from core.models import OverlaySnapshot, OverlayState, TextSource
from ui.styles import HIGHLIGHT_COLOR, build_editor_qss


class ReadingEditor(QTextEdit):
    """High-contrast transparent reading/dictation surface for QuickVoiceOverlay."""

    text_pasted = Signal(str)
    user_typed = Signal(str)
    stt_click_to_clear = Signal()

    def __init__(self, font_size_px: int = 20, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._font_size_px = font_size_px
        self._text_source = TextSource.NONE
        self._syncing = False

        self.setObjectName("ReadingEditor")
        self.setFrameStyle(QFrame.Shape.NoFrame)
        self.setAcceptRichText(False)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.viewport().setAutoFillBackground(False)

        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Text, QColor("#F8FAFC"))
        palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(226, 232, 240, 145))
        self.setPalette(palette)

        self.set_font_size(font_size_px)
        self.textChanged.connect(self._on_text_changed)

    @property
    def font_size_px(self) -> int:
        return self._font_size_px

    def set_font_size(self, font_size_px: int) -> None:
        """Update pixel font size while keeping the dark-glass transparent stylesheet."""
        self._font_size_px = max(12, min(64, int(font_size_px)))
        self.setStyleSheet(build_editor_qss(self._font_size_px))
        self._apply_line_height()

    def apply_snapshot(self, snapshot: OverlaySnapshot) -> None:
        """Synchronize editor content, placeholder, and highlight state with snapshot."""
        self._text_source = snapshot.text_source
        self.setPlaceholderText(snapshot.placeholder)

        if self.toPlainText() != snapshot.text:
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

    def insertFromMimeData(self, source: QMimeData) -> None:  # noqa: N802
        """Intercept paste to force plain text and emit text_pasted without HTML."""
        if source is None or not source.hasText():
            return
        raw_text = source.text()
        if not raw_text or not raw_text.strip():
            return
        self.text_pasted.emit(raw_text)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Trigger 5s click-to-clear when clicking displayed STT text, keeping focus."""
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._text_source == TextSource.STT
            and bool(self.toPlainText().strip())
        ):
            self.stt_click_to_clear.emit()
            event.accept()
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            return
        super().mousePressEvent(event)

    def highlight_word(self, char_offset: int, char_length: int) -> None:
        """Highlight the active spoken word using translucent cyan ExtraSelection."""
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

        scroll_cursor = self.textCursor()
        scroll_cursor.setPosition(end_offset)
        self.setTextCursor(scroll_cursor)
        self.ensureCursorVisible()

    def clear_highlight(self) -> None:
        """Clear any active spoken-word highlight."""
        if self.extraSelections():
            self.setExtraSelections([])

    def _on_text_changed(self) -> None:
        if self._syncing:
            return
        self._apply_line_height()
        self.user_typed.emit(self.toPlainText())

    def _apply_line_height(self) -> None:
        was_syncing = self._syncing
        self._syncing = True
        try:
            cursor = QTextCursor(self.document())
            cursor.select(QTextCursor.SelectionType.Document)
            fmt = QTextBlockFormat()
            fmt.setLineHeight(145.0, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
            cursor.mergeBlockFormat(fmt)
        finally:
            self._syncing = was_syncing
