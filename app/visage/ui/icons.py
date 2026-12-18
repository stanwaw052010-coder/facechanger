"""Line icons drawn as inline SVG and rendered to crisp pixmaps at any DPI."""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QDir, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_PATHS = {
    "camera": '<path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="3.5"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2.5"/><circle cx="9" cy="10" r="2"/><path d="M21 16l-5-5-9 9"/>',
    "face": '<path d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="10" r="2.6"/><path d="M7.8 17c.9-1.9 2.4-2.9 4.2-2.9s3.3 1 4.2 2.9"/>',
    "sliders": '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/><path d="M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3"/>',
    "gauge": '<path d="M4.6 17.5a8.5 8.5 0 1 1 14.8 0"/><path d="M12 13.2l4.2-4.2"/><circle cx="12" cy="13.2" r="1.3"/>',
    "play": '<path d="M8 5.5v13l10.5-6.5z" fill="{c}" stroke-linejoin="round"/>',
    "stop": '<rect x="6.5" y="6.5" width="11" height="11" rx="2.2" fill="{c}"/>',
    "shot": '<path d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="12" r="3.2"/>',
    "record": '<circle cx="12" cy="12" r="5.5" fill="{c}" stroke="none"/><circle cx="12" cy="12" r="9"/>',
    "split": '<rect x="3" y="5" width="18" height="14" rx="2.5"/><path d="M12 3v18"/>',
    "folder": '<path d="M3 7.5A2.5 2.5 0 0 1 5.5 5H9l2 2h7.5A2.5 2.5 0 0 1 21 9.5v7a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 16.5z"/>',
    "download": '<path d="M12 4v11M7 10l5 5 5-5M5 20h14"/>',
    "upload": '<path d="M12 16V5M7 10l5-5 5 5M5 20h14"/>',
    "refresh": '<path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3"/><path d="M19.5 4.5v4.5H15"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "close": '<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.8v.1"/>',
    "alert": '<path d="M12 3.5l9 16H3z" stroke-linejoin="round"/><path d="M12 10v4M12 16.8v.1"/>',
    "sparkles": '<path d="M11 3.5l1.7 4.8 4.8 1.7-4.8 1.7L11 16.5l-1.7-4.8L4.5 10l4.8-1.7z" stroke-linejoin="round"/><path d="M18 14.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z" stroke-linejoin="round"/>',
    "cube": '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z" stroke-linejoin="round"/><path d="M4 7.5l8 4.5 8-4.5M12 12v9"/>',
    "eye": '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="3"/>',
    "trash": '<path d="M4 7h16M9.5 7V4.5h5V7M6.5 7l1 12.5h9l1-12.5"/>',
    "shield": '<path d="M12 3l7.5 3v6c0 4.5-3.2 7.6-7.5 9-4.3-1.4-7.5-4.5-7.5-9V6z" stroke-linejoin="round"/><path d="M8.8 12.2l2.2 2.2 4.3-4.4"/>',
    "chevron-down": '<path d="M6 9.5l6 6 6-6"/>',
    "chevron-right": '<path d="M9.5 6l6 6-6 6"/>',
    "broadcast": '<circle cx="12" cy="12" r="2.2" fill="{c}"/><path d="M8.3 8.3a5.2 5.2 0 0 0 0 7.4M15.7 8.3a5.2 5.2 0 0 1 0 7.4M5.4 5.4a9.3 9.3 0 0 0 0 13.2M18.6 5.4a9.3 9.3 0 0 1 0 13.2"/>',
    "external": '<path d="M14 4h6v6M20 4l-8.5 8.5M18 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4"/>',
    "monitor": '<rect x="3" y="4" width="18" height="12.5" rx="2"/><path d="M8.5 20h7M12 16.5V20"/>',
}

_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="{c}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')

LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#4d8dff"/><stop offset="1" stop-color="#9a68ff"/></linearGradient></defs>
<rect x="2" y="2" width="60" height="60" rx="16" fill="url(#g)"/>
<path d="M32 13c-9.4 0-16 7.4-16 17.6 0 11.8 7.6 20.4 16 20.4s16-8.6 16-20.4C48 20.4 41.4 13 32 13z"
 fill="none" stroke="#fff" stroke-width="3.4" stroke-linejoin="round"/>
<path d="M32 13v38" stroke="#fff" stroke-width="3.4" stroke-dasharray="4 4" stroke-linecap="round"/>
<circle cx="25" cy="30" r="2.6" fill="#fff"/><path d="M36 30h6" stroke="#fff" stroke-width="3.2" stroke-linecap="round"/>
<path d="M26 40.5c3.6 2.6 8.4 2.6 12 0" fill="none" stroke="#fff" stroke-width="3.2" stroke-linecap="round"/>
</svg>"""


def svg(name: str, color: str = "#e9eaef", stroke: float = 1.8) -> bytes:
    body = _PATHS[name].replace("{c}", color)
    return _SVG.format(c=color, w=stroke, body=body).encode()


def _render(data: bytes, size: int, dpr: float) -> QPixmap:
    px = max(1, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    r = QSvgRenderer(QByteArray(data))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    r.render(p, QRectF(0, 0, px, px))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


@lru_cache(maxsize=512)
def pixmap(name: str, size: int = 18, color: str = "#e9eaef", dpr: float = 2.0,
           stroke: float = 1.8) -> QPixmap:
    return _render(svg(name, color, stroke), size, dpr)


@lru_cache(maxsize=128)
def icon(name: str, color: str = "#e9eaef", size: int = 18, disabled: str = "#5d636e") -> QIcon:
    ic = QIcon()
    for dpr in (1.0, 1.5, 2.0):
        ic.addPixmap(pixmap(name, size, color, dpr), QIcon.Mode.Normal)
        ic.addPixmap(pixmap(name, size, disabled, dpr), QIcon.Mode.Disabled)
    return ic


@lru_cache(maxsize=8)
def logo(size: int = 32, dpr: float = 2.0) -> QPixmap:
    return _render(LOGO_SVG.encode(), size, dpr)


def app_icon() -> QIcon:
    ic = QIcon()
    for s in (16, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(_render(LOGO_SVG.encode(), s, 1.0))
    return ic


def register_resources() -> None:
    """Write the few icons referenced from the style sheet to a cache folder
    and expose it as the ``visage:`` search path."""
    folder = Path(tempfile.gettempdir()) / "visage-live-icons"
    folder.mkdir(parents=True, exist_ok=True)
    files = {
        "chevron-down.svg": svg("chevron-down", "#9aa0ad", 2.2),
        "check-white.svg": svg("check", "#ffffff", 3.0),
    }
    for fname, data in files.items():
        path = folder / fname
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
    QDir.addSearchPath("visage", str(folder))


def qsize(n: int) -> QSize:
    return QSize(n, n)
