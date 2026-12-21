"""Always-on-top neon dark-glass preview dialog for Ollama text/screenshot results."""

from __future__ import annotations

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

OLLAMA_PREVIEW_DIALOG_QSS = """
QDialog#OllamaPreviewDialog {
    background-color: #0D101B;
    color: #F8FAFC;
    border: 1px solid rgba(56, 189, 248, 0.55);
    border-radius: 12px;
    font-family: "Segoe UI";
    font-size: 13px;
}
QLabel#PreviewHeaderLabel {
    color: #67E8F9;
    font-size: 14px;
    font-weight: 700;
}
QLabel#PreviewNoticeLabel {
    background-color: rgba(245, 158, 11, 0.16);
    color: #FDE68A;
    border: 1px solid rgba(251, 191, 36, 0.45);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12px;
}
QPlainTextEdit#PreviewOutputEdit {
    background-color: rgba(15, 19, 32, 235);
    color: #F8FAFC;
    border: 1px solid rgba(139, 92, 246, 0.45);
    border-radius: 8px;
    padding: 8px 10px;
    selection-background-color: rgba(56, 189, 248, 0.36);
    selection-color: #FFFFFF;
    font-family: "Segoe UI";
    font-size: 14px;
}
QPlainTextEdit#PreviewOutputEdit:focus {
    border-color: #38BDF8;
}
QPushButton {
    background-color: rgba(30, 34, 54, 225);
    color: #F8FAFC;
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: rgba(45, 52, 82, 240);
    border-color: rgba(56, 189, 248, 0.7);
}
QPushButton:disabled {
    color: rgba(148, 163, 184, 0.5);
    border-color: rgba(148, 163, 184, 0.14);
}
QPushButton#ReplaceButton {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #0284C7,
        stop:0.55 #6366F1,
        stop:1 #A855F7
    );
    border: 1px solid rgba(125, 211, 252, 0.78);
    font-weight: 600;
}
QPushButton#ReplaceButton:hover {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #0EA5E9,
        stop:0.55 #818CF8,
        stop:1 #C084FC
    );
}
QPushButton#SpeakResultButton {
    background-color: rgba(14, 165, 233, 0.22);
    border: 1px solid rgba(56, 189, 248, 0.65);
    color: #E0F2FE;
    font-weight: 600;
}
QPushButton#SpeakResultButton:hover {
    background-color: rgba(14, 165, 233, 0.36);
}
"""


class OllamaPreviewDialog(QDialog):
    """Non-blocking always-on-top neon dark-glass preview dialog for Ollama output."""

    replace_requested = Signal(str)
    insert_requested = Signal(str)
    speak_requested = Signal(str)
    copy_requested = Signal(str)

    def __init__(
        self,
        *,
        action_title: str,
        output_text: str,
        can_replace: bool = True,
        notice: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("OllamaPreviewDialog")
        self.setWindowTitle(f"Ollama — {action_title}")
        self.setWindowFlags(
            Qt.WindowType.Dialog | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setModal(False)
        self.resize(560, 340)
        self.setStyleSheet(OLLAMA_PREVIEW_DIALOG_QSS)

        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.timeout.connect(self._reset_copy_label)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self.header_label = QLabel(action_title, self)
        self.header_label.setObjectName("PreviewHeaderLabel")
        layout.addWidget(self.header_label)

        self.notice_label = QLabel(notice, self)
        self.notice_label.setObjectName("PreviewNoticeLabel")
        self.notice_label.setWordWrap(True)
        self.notice_label.setVisible(bool(notice.strip()))
        layout.addWidget(self.notice_label)

        self.output_edit = QPlainTextEdit(self)
        self.output_edit.setObjectName("PreviewOutputEdit")
        self.output_edit.setPlainText(output_text)
        layout.addWidget(self.output_edit, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self.replace_btn = QPushButton("Replace", self)
        self.replace_btn.setObjectName("ReplaceButton")
        self.replace_btn.setVisible(bool(can_replace))
        self.replace_btn.setEnabled(bool(can_replace))

        self.insert_btn = QPushButton("Insert", self)
        self.speak_btn = QPushButton("Speak Result", self)
        self.speak_btn.setObjectName("SpeakResultButton")
        self.copy_btn = QPushButton("Copy", self)
        self.cancel_btn = QPushButton("Cancel", self)

        btn_row.addWidget(self.replace_btn)
        btn_row.addWidget(self.insert_btn)
        btn_row.addWidget(self.speak_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.copy_btn)
        btn_row.addWidget(self.cancel_btn)
        layout.addLayout(btn_row)

        self.replace_btn.clicked.connect(self._on_replace_clicked)
        self.insert_btn.clicked.connect(self._on_insert_clicked)
        self.speak_btn.clicked.connect(self._on_speak_clicked)
        self.copy_btn.clicked.connect(self._on_copy_clicked)
        self.cancel_btn.clicked.connect(self.reject)

    def output_text(self) -> str:
        """Return current editable preview text."""
        return self.output_edit.toPlainText()

    def _on_replace_clicked(self) -> None:
        self.replace_requested.emit(self.output_text())
        self.accept()

    def _on_insert_clicked(self) -> None:
        self.insert_requested.emit(self.output_text())
        self.accept()

    def _on_speak_clicked(self) -> None:
        text = self.output_text()
        if text.strip():
            self.speak_requested.emit(text)

    def _on_copy_clicked(self) -> None:
        text = self.output_text()
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.copy_requested.emit(text)
        self.copy_btn.setText("Copied")
        self._copy_reset_timer.start(1200)

    def _reset_copy_label(self) -> None:
        self.copy_btn.setText("Copy")
