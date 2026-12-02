"""Dark-glass stylesheets and visual constants for TTS/STT."""

from __future__ import annotations

HIGHLIGHT_COLOR = "#4D38BDF8"
ACCENT_CYAN = "#38BDF8"
ACCENT_VIOLET = "#8B5CF6"
ACCENT_MAGENTA = "#E879F9"
GLASS_BG_RGBA = (12, 13, 20, 228)
COMPACT_RADIUS = 12
FULLSCREEN_RADIUS = 0

LANGUAGE_PILL_QSS = """
QPushButton#LanguagePill {
    background: transparent;
    border: none;
    color: #FFFFFF;
    font-family: "Segoe UI";
    font-size: 12px;
    font-weight: 600;
    padding: 4px 12px;
    min-height: 20px;
}
"""

TOP_CONTROLS_QSS = """
QToolTip {
    background-color: rgba(15, 16, 26, 242);
    color: #F8FAFC;
    border: 1px solid rgba(125, 211, 252, 0.45);
    border-radius: 6px;
    padding: 4px 8px;
    font-family: "Segoe UI";
    font-size: 11px;
}
QMenu {
    background-color: rgba(15, 16, 26, 245);
    color: #F8FAFC;
    border: 1px solid rgba(139, 92, 246, 0.45);
    border-radius: 8px;
    padding: 4px;
    font-family: "Segoe UI";
    font-size: 12px;
}
QMenu::item {
    padding: 6px 20px 6px 12px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: rgba(56, 189, 248, 0.28);
    color: #FFFFFF;
}
QMenu::separator {
    height: 1px;
    background: rgba(255, 255, 255, 0.12);
    margin: 4px 8px;
}
"""


def build_editor_qss(font_size_px: int) -> str:
    """Build transparent dark-glass QTextEdit stylesheet for a given pixel font size."""
    return f"""
    QTextEdit#ReadingEditor {{
        background-color: transparent;
        border: none;
        color: #F8FAFC;
        selection-background-color: rgba(56, 189, 248, 0.38);
        selection-color: #FFFFFF;
        font-family: "Segoe UI";
        font-size: {font_size_px}px;
        font-weight: 400;
        padding: 0px;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 6px;
        margin: 2px 0;
    }}
    QScrollBar::handle:vertical {{
        background: qlineargradient(
            x1:0, y1:0, x2:0, y2:1,
            stop:0 rgba(56, 189, 248, 0.42),
            stop:1 rgba(167, 139, 250, 0.42)
        );
        border-radius: 3px;
        min-height: 24px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: qlineargradient(
            x1:0, y1:0, x2:0, y2:1,
            stop:0 rgba(56, 189, 248, 0.78),
            stop:1 rgba(232, 121, 249, 0.78)
        );
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        height: 0px;
        background: transparent;
    }}
    """


SETTINGS_DIALOG_QSS = """
QDialog {
    background-color: #0E1019;
    color: #F8FAFC;
    font-family: "Segoe UI";
    font-size: 13px;
}
QLabel {
    color: #E2E8F0;
}
QComboBox, QLineEdit, QSpinBox {
    background-color: #161926;
    color: #F8FAFC;
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 7px;
    padding: 5px 9px;
}
QComboBox:hover, QLineEdit:hover, QSpinBox:hover {
    border-color: rgba(56, 189, 248, 0.55);
}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus {
    border-color: #38BDF8;
    background-color: #1A1E2E;
}
QComboBox QAbstractItemView {
    background-color: #161926;
    color: #F8FAFC;
    border: 1px solid rgba(139, 92, 246, 0.45);
    selection-background-color: rgba(56, 189, 248, 0.32);
}
QCheckBox {
    color: #E2E8F0;
    spacing: 8px;
}
QPushButton {
    background-color: #1E2233;
    color: #F8FAFC;
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 7px;
    padding: 6px 14px;
}
QPushButton:hover {
    background-color: #2A3048;
    border-color: rgba(56, 189, 248, 0.65);
}
QPushButton#SaveButton {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #0284C7,
        stop:0.55 #6366F1,
        stop:1 #A855F7
    );
    border: 1px solid rgba(125, 211, 252, 0.75);
    font-weight: 600;
}
QPushButton#SaveButton:hover {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #0EA5E9,
        stop:0.55 #818CF8,
        stop:1 #C084FC
    );
}
"""
