"""Colour palette, typography and the application style sheet."""

from __future__ import annotations

import sys

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

BG = "#0e0f12"
SURFACE = "#131418"
CARD = "#191b20"
CARD_HI = "#1f2228"
FIELD = "#22252c"
BORDER = "#25282f"
BORDER_HI = "#323641"
TEXT = "#e9eaef"
TEXT_MUTED = "#9aa0ad"
TEXT_FAINT = "#646a76"
ACCENT = "#6d7cff"
ACCENT_BLUE = "#4d8dff"
ACCENT_PURPLE = "#9a68ff"
SUCCESS = "#3fd39a"
WARNING = "#f4b552"
DANGER = "#ff5d6e"


def qc(hex_: str, alpha: int = 255) -> QColor:
    c = QColor(hex_)
    c.setAlpha(alpha)
    return c


FONT_FAMILIES = ["Segoe UI Variable Text", "Segoe UI", "Inter", "SF Pro Text",
                 "Helvetica Neue", "Noto Sans", "DejaVu Sans", "Arial"]


def base_font(point_size: float = 9.5, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont()
    available = set(QFontDatabase.families())
    fams = [x for x in FONT_FAMILIES if x in available] or ["Sans Serif"]
    f.setFamilies(fams)
    f.setPointSizeF(point_size)
    f.setWeight(weight)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


STYLE = f"""
* {{
    outline: 0;
}}
QWidget {{
    color: {TEXT};
    background: transparent;
    selection-background-color: {ACCENT};
}}
QMainWindow, QDialog#appDialog {{
    background: {BG};
}}
QToolTip {{
    background: {CARD_HI};
    color: {TEXT};
    border: 1px solid {BORDER_HI};
    border-radius: 6px;
    padding: 6px 8px;
}}
#sidebar {{
    background: {SURFACE};
    border-right: 1px solid {BORDER};
}}
#sidebarScroll, #sidebarScroll > QWidget > QWidget {{
    background: {SURFACE};
}}
QLabel[role="appTitle"] {{
    font-size: 15px;
    font-weight: 650;
    letter-spacing: 0.2px;
}}
QLabel[role="subtitle"] {{
    color: {TEXT_FAINT};
    font-size: 11px;
}}
QLabel[role="sectionTitle"] {{
    font-weight: 600;
    font-size: 12.5px;
}}
QLabel[role="label"] {{
    color: {TEXT_MUTED};
}}
QLabel[role="hint"] {{
    color: {TEXT_FAINT};
    font-size: 11px;
}}
QLabel[role="value"] {{
    color: {TEXT};
    font-weight: 600;
    font-size: 11.5px;
}}
QLabel[role="pageTitle"] {{
    font-size: 17px;
    font-weight: 650;
}}
QLabel[role="metrics"] {{
    color: {TEXT_FAINT};
    font-size: 11px;
}}
QFrame#card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
QFrame#controlBar {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
}}
QFrame#divider {{
    background: {BORDER};
    max-height: 1px;
    min-height: 1px;
}}

/* ---------- inputs ---------- */
QComboBox {{
    background: {FIELD};
    border: 1px solid {BORDER_HI};
    border-radius: 8px;
    padding: 6px 30px 6px 10px;
    min-height: 20px;
}}
QComboBox:hover {{
    border-color: #444a58;
}}
QComboBox:focus, QComboBox:on {{
    border-color: {ACCENT};
}}
QComboBox:disabled {{
    color: {TEXT_FAINT};
}}
QComboBox::drop-down {{
    border: none;
    width: 26px;
}}
QComboBox::down-arrow {{
    image: url(visage:chevron-down.svg);
    width: 12px;
    height: 12px;
}}
QComboBox QAbstractItemView {{
    background: {CARD_HI};
    border: 1px solid {BORDER_HI};
    border-radius: 8px;
    padding: 4px;
    selection-background-color: #2c3140;
    selection-color: {TEXT};
}}
QComboBox QAbstractItemView::item {{
    min-height: 26px;
    padding: 2px 8px;
    border-radius: 5px;
}}

QSlider {{
    min-height: 22px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {FIELD};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    height: 4px;
    border-radius: 2px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT_BLUE}, stop:1 {ACCENT_PURPLE});
}}
QSlider::sub-page:horizontal:disabled {{
    background: #3a3f4b;
}}
QSlider::handle:horizontal {{
    background: #f4f5f9;
    border: 3px solid #2a2e38;
    width: 10px;
    height: 10px;
    margin: -7px 0;
    border-radius: 8px;
}}
QSlider::handle:horizontal:hover {{
    border-color: {ACCENT};
}}
QSlider::handle:horizontal:disabled {{
    background: #6b707c;
}}

/* ---------- buttons ---------- */
QPushButton {{
    background: {FIELD};
    border: 1px solid {BORDER_HI};
    border-radius: 9px;
    padding: 7px 14px;
    font-weight: 600;
}}
QPushButton:hover {{
    background: #292d36;
    border-color: #454b59;
}}
QPushButton:pressed {{
    background: #1d2027;
}}
QPushButton:disabled {{
    color: {TEXT_FAINT};
    background: #1c1e23;
    border-color: {BORDER};
}}
QPushButton#primary {{
    color: white;
    border: none;
    padding: 10px 22px;
    font-size: 13px;
    border-radius: 11px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {ACCENT_BLUE}, stop:1 {ACCENT_PURPLE});
}}
QPushButton#primary:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #6a9dff, stop:1 #ab82ff);
}}
QPushButton#primary:pressed {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #3f78e6, stop:1 #8656e6);
}}
QPushButton#primary[running="true"] {{
    background: #2a2d36;
    border: 1px solid #3a3f4c;
}}
QPushButton#primary[running="true"]:hover {{
    background: #33363f;
}}
QPushButton#primary:disabled {{
    background: #2a2d35;
    color: {TEXT_FAINT};
}}
QPushButton#ghost {{
    background: transparent;
    border: 1px solid transparent;
    color: {TEXT_MUTED};
    padding: 6px 10px;
}}
QPushButton#ghost:hover {{
    background: {FIELD};
    color: {TEXT};
}}
QPushButton#danger {{
    background: rgba(255, 93, 110, 0.12);
    border: 1px solid rgba(255, 93, 110, 0.35);
    color: #ff8f9b;
}}
QPushButton#danger:hover {{
    background: rgba(255, 93, 110, 0.2);
}}
QPushButton#tool {{
    padding: 9px 14px;
    border-radius: 10px;
}}
QPushButton#tool:checked {{
    background: rgba(255, 93, 110, 0.16);
    border-color: rgba(255, 93, 110, 0.55);
    color: #ff9aa5;
}}
QPushButton#toolAccent {{
    padding: 9px 14px;
    border-radius: 10px;
}}
QPushButton#toolAccent:checked {{
    background: rgba(109, 124, 255, 0.18);
    border-color: rgba(109, 124, 255, 0.7);
    color: #c9ceff;
}}
QToolButton#faceChip {{
    background: {FIELD};
    border: 2px solid transparent;
    border-radius: 10px;
    padding: 2px;
}}
QToolButton#faceChip:hover {{
    border-color: #4a5060;
}}
QToolButton#faceChip:checked {{
    border-color: {ACCENT};
    background: #252a3a;
}}
QToolButton#iconButton {{
    background: {FIELD};
    border: 1px solid {BORDER_HI};
    border-radius: 8px;
    padding: 5px;
}}
QToolButton#iconButton:hover {{
    background: #2a2e37;
}}

/* ---------- scroll ---------- */
QScrollArea {{
    border: none;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 4px 2px 4px 0;
}}
QScrollBar::handle:vertical {{
    background: #2c3039;
    border-radius: 4px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: #3b404c;
}}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
    height: 0;
    width: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
}}
QScrollBar::handle:horizontal {{
    background: #2c3039;
    border-radius: 4px;
    min-width: 30px;
}}

/* ---------- misc ---------- */
QProgressBar {{
    background: {FIELD};
    border: none;
    border-radius: 4px;
    height: 8px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    border-radius: 4px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT_BLUE}, stop:1 {ACCENT_PURPLE});
}}
QCheckBox {{
    spacing: 8px;
    color: {TEXT};
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 5px;
    border: 1px solid #4a505e;
    background: {FIELD};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    image: url(visage:check-white.svg);
}}
QTextBrowser {{
    background: {FIELD};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 8px;
    color: {TEXT_MUTED};
}}
QMessageBox {{
    background: {CARD};
}}
QMenu {{
    background: {CARD_HI};
    border: 1px solid {BORDER_HI};
    border-radius: 8px;
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 18px;
    border-radius: 5px;
}}
QMenu::item:selected {{
    background: #2c3140;
}}
"""


def apply(app: QApplication) -> None:
    from . import icons

    icons.register_resources()
    app.setStyle("Fusion")
    app.setFont(base_font())
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(BG))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Base, QColor(FIELD))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(CARD))
    pal.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Button, QColor(FIELD))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(CARD_HI))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(TEXT_FAINT))
    pal.setColor(QPalette.ColorRole.Link, QColor(ACCENT_BLUE))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)


def dark_title_bar(widget) -> None:
    """Ask Windows 10/11 to draw a dark title bar for ``widget``."""
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes

        hwnd = int(widget.winId())
        value = ctypes.c_int(1)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (new, old builds)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, attr, ctypes.byref(value), ctypes.sizeof(value)) == 0:
                break
        caption = ctypes.c_int(0x00120F0E)  # COLORREF 0x00BBGGRR of BG
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption),
                                                   ctypes.sizeof(caption))
    except Exception:
        pass
