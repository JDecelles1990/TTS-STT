"""Dark-glass stylesheets and visual constants for QuickVoiceOverlay."""

from __future__ import annotations

HIGHLIGHT_COLOR = "#4D38BDF8"
ACCENT_CYAN = "#38BDF8"
GLASS_BG_RGBA = (14, 14, 18, 228)
COMPACT_RADIUS = 12
FULLSCREEN_RADIUS = 0

LANGUAGE_PILL_QSS = """
QPushButton#LanguagePill {
    border: 1px solid rgba(255, 255, 255, 0.85);
    border-radius: 14px;
    background-color: rgba(255, 255, 255, 0.07);
    color: #FFFFFF;
    font-family: "Segoe UI";
    font-size: 12px;
    font-weight: 600;
    padding: 4px 12px;
    min-height: 20px;
}
QPushButton#LanguagePill:hover {
    background-color: rgba(255, 255, 255, 0.16);
}
QPushButton#LanguagePill:pressed {
    background-color: rgba(56, 189, 248, 0.25);
}
"""

TOP_CONTROLS_QSS = """
QPushButton.TopControl, QPushButton.TopPill {
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 11px;
    background-color: rgba(255, 255, 255, 0.06);
    color: rgba(255, 255, 255, 0.90);
    font-family: "Segoe UI";
    font-size: 12px;
    font-weight: 500;
    padding: 3px 8px;
    min-height: 20px;
}
QPushButton.TopControl:hover, QPushButton.TopPill:hover {
    background-color: rgba(255, 255, 255, 0.16);
    border-color: rgba(255, 255, 255, 0.35);
    color: #FFFFFF;
}
QPushButton.TopControl:pressed, QPushButton.TopPill:pressed {
    background-color: rgba(56, 189, 248, 0.25);
}
QPushButton#CloseButton:hover {
    background-color: rgba(239, 68, 68, 0.72);
    border-color: rgba(248, 113, 113, 0.9);
    color: #FFFFFF;
}
"""


def build_editor_qss(font_size_px: int) -> str:
    """Build transparent dark-glass QTextEdit stylesheet for a given pixel font size."""
    return f"""
    QTextEdit#ReadingEditor {{
        background-color: transparent;
        border: none;
        color: #F8FAFC;
        selection-background-color: rgba(56, 189, 248, 0.35);
        selection-color: #FFFFFF;
        font-family: "Segoe UI";
        font-size: {font_size_px}px;
        font-weight: 400;
        padding: 4px 2px;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 6px;
        margin: 2px 0;
    }}
    QScrollBar::handle:vertical {{
        background: rgba(255, 255, 255, 0.22);
        border-radius: 3px;
        min-height: 24px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: rgba(255, 255, 255, 0.42);
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        height: 0px;
        background: transparent;
    }}
    """


SETTINGS_DIALOG_QSS = """
QDialog {
    background-color: #111217;
    color: #F8FAFC;
    font-family: "Segoe UI";
    font-size: 13px;
}
QLabel {
    color: #E2E8F0;
}
QComboBox, QLineEdit {
    background-color: #1B1D26;
    color: #F8FAFC;
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 6px;
    padding: 5px 8px;
}
QComboBox QAbstractItemView {
    background-color: #1B1D26;
    color: #F8FAFC;
    selection-background-color: rgba(56, 189, 248, 0.35);
}
QCheckBox {
    color: #E2E8F0;
    spacing: 8px;
}
QPushButton {
    background-color: #232634;
    color: #F8FAFC;
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 6px;
    padding: 6px 14px;
}
QPushButton:hover {
    background-color: #2E3244;
}
QPushButton#SaveButton {
    background-color: #0284C7;
    border-color: #38BDF8;
    font-weight: 600;
}
QPushButton#SaveButton:hover {
    background-color: #0369A1;
}
"""
