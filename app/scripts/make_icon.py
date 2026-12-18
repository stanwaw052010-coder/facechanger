"""Developer tool: renders the logo to assets/visage.ico (PNG-compressed ICO)."""

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QBuffer, QByteArray, QIODevice  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402

app = QGuiApplication(sys.argv)
from visage.ui import icons  # noqa: E402

sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
blobs = []
for s in sizes:
    pm = icons._render(icons.LOGO_SVG.encode(), s, 1.0)
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    pm.save(buf, "PNG")
    blobs.append(bytes(ba))
header = struct.pack("<HHH", 0, 1, len(sizes))
offset = 6 + 16 * len(sizes)
entries = b""
for s, data in zip(sizes, blobs):
    entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset)
    offset += len(data)
out = ROOT / "assets" / "visage.ico"
out.write_bytes(header + entries + b"".join(blobs))
for s, data in zip(sizes[-1:], blobs[-1:]):
    (ROOT / "assets" / "visage.png").write_bytes(data)
print("wrote", out, out.stat().st_size, "bytes")
