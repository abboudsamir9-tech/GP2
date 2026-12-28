"""Shared Qt styling and scalable line icons for the live dashboard."""

from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import QLabel, QPushButton

MUTED = "#aebfca"
ACTIVE = "#8bd0b3"
WARNING = "#d8b47e"
DANGER = "#e39b9f"

THEME = """
QMainWindow, QDialog, QMessageBox { background: #10171d; }
QWidget { color: #edf3f4; font-family: "Segoe UI"; font-size: 11pt; }
QFrame#panel { background: #19232a; border: 1px solid #2a3942; border-radius: 6px; }
QFrame#metricsPanel { background: #19232a; border: none; border-radius: 5px; }
QLabel#statusValue { font-size: 10pt; font-weight: 700; }
QLabel#brand { font-size: 15pt; font-weight: bold; }
QLabel#heading { font-size: 11pt; font-weight: bold; }
QLabel#caption, QLabel#detail { color: #aebfca; font-size: 10pt; }
QLabel#metric { font-weight: 600; }
QFrame#divider { background: #33434d; }
QPushButton, QSpinBox, QComboBox {
    background: #24323a; border: 2px solid #60747d; border-radius: 6px;
    padding: 3px 12px; font-weight: 600;
}
QPushButton:hover { background: #344952; }
QPushButton:pressed { background: #111a20; }
QPushButton#primary:enabled { color: #102a2d; background: #86c8c5; border-color: #86c8c5; }
QPushButton#primary:enabled:hover { background: #a5d9d6; }
QPushButton#primary:enabled:pressed { background: #70b4b0; }
QPushButton#stop:enabled { color: #edb4b8; background: #402c33; border-color: #a86f77; }
QPushButton#stop:enabled:hover { background: #543943; }
QPushButton#stop:enabled:pressed { background: #34252e; }
QPushButton:disabled, QSpinBox:disabled, QComboBox:disabled { background: #1a252c; color: #8b9da7; border-color: #33434d; }
QPushButton#primary:focus { border-color: #20505a; }
QPushButton:focus, QPushButton#stop:focus,
QSpinBox:focus, QComboBox:focus, QCheckBox:focus, QSlider:focus { border: 2px solid #ffffff; }
QCheckBox, QSlider { border: 2px solid transparent; border-radius: 5px; padding: 4px; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 18px; height: 18px; }
QSlider::groove:horizontal { height: 6px; background: #536b75; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #8bd0b3; border-radius: 3px; }
QSlider::handle:horizontal { background: #edf3f4; width: 18px; margin: -6px 0; border-radius: 9px; }
QProgressBar { background: #384a53; border: none; border-radius: 3px; max-height: 6px; }
QProgressBar::chunk { background: #8bd0b3; border-radius: 3px; }
"""

TICKER_THEME = """
QTextEdit#translationText {
    background: #111a20; color: #FFFFFF; font: bold 32pt "Segoe UI";
    border: 2px solid transparent; border-radius: 5px; padding: 3px 8px;
    selection-background-color: #305b69;
}
QTextEdit#translationText:focus { border-color: #9acdd1; }
"""

_PATHS = {
    "start": "M6 4 L19 12 L6 20 Z",
    "stop": "M5 5 H19 V19 H5 Z",
    "settings": "M3 7 H8 M14 7 H21 M3 17 H13 M19 17 H21 M8 7 a3 3 0 1 0 6 0 a3 3 0 1 0 -6 0 M13 17 a3 3 0 1 0 6 0 a3 3 0 1 0 -6 0",
    "clear": "M3 6 H21 M9 6 V3 H15 V6 M6 6 L7 21 H17 L18 6 M10 10 V17 M14 10 V17",
    "camera": "M3 6 H15 V18 H3 Z M15 10 L21 7 V17 L15 14",
    "translation": "M3 4 H21 V17 H10 L5 21 V17 H3 Z M7 9 H17 M7 13 H13",
    "present": "M3 9 V4 H9 M15 4 H21 V9 M21 15 V20 H15 M9 20 H3 V15",
    "mark": "M3 9 V4 H8 M16 4 H21 V9 M21 15 V20 H16 M8 20 H3 V15 M8 11 V14 M12 8 V16 M16 10 V13",
}


def icon(name: str, color: str = "#86c8c5") -> QIcon:
    fill = color if name in ("start", "stop") else "none"
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="0 0 24 24">'
        f'<path d="{_PATHS[name]}" stroke="{color}" stroke-width="2" fill="{fill}" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    pixmap = QPixmap()
    pixmap.loadFromData(svg.encode(), "SVG")
    return QIcon(pixmap)


def label(text: str, role: str = "caption") -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(role)
    return widget


def button(text: str, action: str, role: str = "") -> QPushButton:
    color = {"primary": "#102a2d", "stop": DANGER}.get(role, "#e0e9f6")
    widget = QPushButton(icon(action, color), text)
    widget.setObjectName(role)
    widget.setMinimumHeight(44)
    return widget
