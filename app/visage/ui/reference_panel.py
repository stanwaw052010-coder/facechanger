"""Reference face panel: drop zone, multi-face picker and session history."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFrame, QGridLayout, QToolButton,
                               QVBoxLayout, QWidget)

from . import icons, theme
from .widgets import Spinner, label

IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.webp *.bmp);;All files (*)"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def bgr_to_pixmap(img: np.ndarray, size: Optional[int] = None) -> QPixmap:
    if size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    q = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(q)


def rounded(pm: QPixmap, radius: float) -> QPixmap:
    out = QPixmap(pm.size())
    out.setDevicePixelRatio(pm.devicePixelRatio())
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    dpr = pm.devicePixelRatio()
    path.addRoundedRect(QRectF(0, 0, pm.width() / dpr, pm.height() / dpr), radius, radius)
    p.setClipPath(path)
    p.drawPixmap(0, 0, pm)
    p.end()
    return out


class DropZone(QFrame):
    """Shows the reference photo with detected faces, accepts drag & drop."""

    fileDropped = Signal(str)
    browseRequested = Signal()

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(170)
        self._image: Optional[np.ndarray] = None
        self._pixmap: Optional[QPixmap] = None
        self._boxes: list[np.ndarray] = []
        self._selected = -1
        self._hover = False
        self._drag = False
        self._busy = False
        self._spinner = Spinner(22, self)
        self._spinner.hide()
        self.setToolTip("Click to choose a photo, or drop a JPG / PNG / WEBP file here")

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._spinner.start()
        else:
            self._spinner.stop()
        self._place_spinner()
        self.update()

    def set_image(self, img: Optional[np.ndarray], boxes: list[np.ndarray], selected: int) -> None:
        self._image = img
        self._boxes = boxes
        self._selected = selected
        self._pixmap = bgr_to_pixmap(img) if img is not None else None
        self.update()

    def set_selected(self, i: int) -> None:
        self._selected = i
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place_spinner()

    def _place_spinner(self):
        self._spinner.move(self.width() // 2 - 11, self.height() // 2 - 11)

    # drag & drop
    @staticmethod
    def _first_image(mime) -> Optional[str]:
        for url in mime.urls():
            p = url.toLocalFile()
            if p and Path(p).suffix.lower() in IMAGE_EXTS:
                return p
        return None

    def dragEnterEvent(self, e):
        if self._first_image(e.mimeData()):
            self._drag = True
            e.acceptProposedAction()
            self.update()

    def dragLeaveEvent(self, e):
        self._drag = False
        self.update()

    def dropEvent(self, e):
        self._drag = False
        path = self._first_image(e.mimeData())
        if path:
            self.fileDropped.emit(path)
        self.update()

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and not self._busy:
            self.browseRequested.emit()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(r, 12, 12)
        active = self._drag or self._hover
        p.fillPath(path, QColor("#1c1f26") if active else QColor(theme.FIELD))
        if self._pixmap is not None:
            pm = self._pixmap
            iw, ih = pm.width(), pm.height()
            s = min(r.width() / iw, r.height() / ih)
            w, h = iw * s, ih * s
            target = QRectF(r.center().x() - w / 2, r.center().y() - h / 2, w, h)
            p.save()
            p.setClipPath(path)
            p.drawPixmap(target, pm, QRectF(0, 0, iw, ih))
            if self._busy:
                p.fillRect(r, QColor(0, 0, 0, 120))
            for i, b in enumerate(self._boxes):
                x1, y1, x2, y2 = (float(v) for v in b)
                br = QRectF(target.left() + x1 * s, target.top() + y1 * s, (x2 - x1) * s,
                            (y2 - y1) * s)
                sel = i == self._selected
                pen = QPen(QColor(theme.ACCENT_PURPLE if sel else "#ffffff"), 2.2 if sel else 1.2)
                if not sel:
                    pen.setColor(QColor(255, 255, 255, 150))
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(br, 4, 4)
            p.restore()
            if self._hover and not self._busy:
                p.fillPath(path, QColor(0, 0, 0, 90))
                p.setPen(QColor(theme.TEXT))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, "Click or drop to replace")
        else:
            c = r.center()
            p.drawPixmap(int(c.x() - 15), int(c.y() - 36),
                         icons.pixmap("upload", 30, "#aab3ff" if active else theme.TEXT_MUTED,
                                      self.devicePixelRatioF()))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(r.left(), c.y() + 2, r.width(), 22), Qt.AlignmentFlag.AlignCenter,
                       "Drop a face photo here")
            p.setPen(QColor(theme.TEXT_FAINT))
            p.drawText(QRectF(r.left(), c.y() + 22, r.width(), 22), Qt.AlignmentFlag.AlignCenter,
                       "or click to browse  ·  JPG, PNG, WEBP")
        pen = QPen(QColor(theme.ACCENT) if self._drag else QColor("#3a3f4b"), 1.4)
        if self._pixmap is None or self._drag:
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setDashPattern([4, 4])
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r, 12, 12)


class FaceStrip(QWidget):
    """Grid of selectable face thumbnails."""

    selected = Signal(int)

    def __init__(self, thumb: int = 56, columns: int = 5):
        super().__init__()
        self._thumb = thumb
        self._columns = columns
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(6)
        self._grid.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.idClicked.connect(self.selected)
        self._buttons: list[QToolButton] = []

    def set_faces(self, thumbs: list[np.ndarray], selected: int = -1,
                  tooltips: Optional[list[str]] = None) -> None:
        for b in self._buttons:
            self._group.removeButton(b)
            b.deleteLater()
        self._buttons = []
        dpr = self.devicePixelRatioF() or 1.0
        for i, t in enumerate(thumbs):
            b = QToolButton()
            b.setObjectName("faceChip")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            pm = bgr_to_pixmap(t, int(self._thumb * dpr))
            pm.setDevicePixelRatio(dpr)
            b.setIcon(QIcon(rounded(pm, 7)))
            b.setIconSize(QSize(self._thumb, self._thumb))
            if tooltips:
                b.setToolTip(tooltips[i])
            self._group.addButton(b, i)
            self._grid.addWidget(b, i // self._columns, i % self._columns)
            self._buttons.append(b)
        self.set_selected(selected)

    def set_selected(self, i: int) -> None:
        for j, b in enumerate(self._buttons):
            b.setChecked(j == i)


class ReferencePanel(QWidget):
    """Composite widget; the main window wires the engine to its signals."""

    fileChosen = Signal(str)
    faceSelected = Signal(int)        # index into current image's faces
    historySelected = Signal(int)     # index into session history
    clearRequested = Signal()

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.drop = DropZone()
        self.drop.browseRequested.connect(self.browse)
        self.drop.fileDropped.connect(self.fileChosen)
        lay.addWidget(self.drop)
        self.status = label("No reference face selected", "hint", wrap=True)
        lay.addWidget(self.status)
        self.faces_label = label("Faces in this photo", "label")
        lay.addWidget(self.faces_label)
        self.faces = FaceStrip(44, 5)
        self.faces.selected.connect(self.faceSelected)
        lay.addWidget(self.faces)
        self.history_label = label("Used this session", "label")
        lay.addWidget(self.history_label)
        self.history = FaceStrip(34, 6)
        self.history.selected.connect(self.historySelected)
        lay.addWidget(self.history)
        self.faces_label.hide()
        self.faces.hide()
        self.history_label.hide()
        self.history.hide()
        self._last_dir = ""

    def browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a reference face photo",
                                              self._last_dir, IMAGE_FILTER)
        if path:
            self._last_dir = str(Path(path).parent)
            self.fileChosen.emit(path)

    def show_faces(self, image, faces, selected: int, scale: float = 1.0) -> None:
        self.drop.set_image(image, [f.bbox * scale for f in faces], selected)
        multi = len(faces) > 1
        self.faces_label.setVisible(multi)
        self.faces.setVisible(multi)
        if multi:
            self.faces_label.setText(f"{len(faces)} faces found - pick the one to use")
            self.faces.set_faces([f.thumbnail for f in faces], selected,
                                 [f"Face {i + 1} (confidence {f.score:.2f})" for i, f in
                                  enumerate(faces)])

    def select_face(self, i: int) -> None:
        self.drop.set_selected(i)
        self.faces.set_selected(i)

    def show_history(self, refs, selected_uid) -> None:
        show = len(refs) > 1
        self.history_label.setVisible(show)
        self.history.setVisible(show)
        if show:
            idx = next((i for i, r in enumerate(refs) if r.uid == selected_uid), -1)
            self.history.set_faces([r.thumbnail for r in refs], idx,
                                   [Path(r.source_path).name for r in refs])
