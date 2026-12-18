"""Large live preview with overlays and a draggable before/after divider."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import (QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen,
                           QRadialGradient)
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import icons, theme


def _qimage(arr: np.ndarray) -> QImage:
    h, w = arr.shape[:2]
    if arr.ndim == 3 and arr.shape[2] == 4:  # BGRA == Qt's native RGB32 layout
        return QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_RGB32)
    return QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_BGR888)


class PreviewWidget(QWidget):
    displaySizeChanged = Signal(int, int)   # physical pixels
    doubleClicked = Signal()

    RADIUS = 16

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(480, 300)
        self.setMouseTracking(True)
        self._packet = None
        self._mode = "swapped"
        self._split = 0.5
        self._dragging = False
        self._hover_divider = False
        self.running = False
        self.recording = False
        self._rec_t0 = 0.0
        self.vcam_live = False         # "VIRTUAL CAM" pill: viewers are receiving video
        self.status_text = ""          # e.g. "Reconnecting camera..."
        self.hint_text = ""            # e.g. "Upload a reference face"
        self.show_stats = True
        self.display_latency_ms = 0.0
        self._fade = 0.0
        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setDuration(380)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade_anim.valueChanged.connect(self._set_fade)
        self._phase = 0.0
        self._idle = QTimer(self)
        self._idle.timeout.connect(self._tick_idle)
        self._idle.start(33)
        self._blink = QTimer(self)
        self._blink.timeout.connect(self.update)
        self._flash = 0.0
        self._flash_anim = QVariantAnimation(self)
        self._flash_anim.setDuration(420)
        self._flash_anim.setStartValue(0.85)
        self._flash_anim.setEndValue(0.0)
        self._flash_anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._flash_anim.valueChanged.connect(self._set_flash)

    def _set_flash(self, v):
        self._flash = float(v)
        self.update()

    def flash(self) -> None:
        """Camera-shutter style flash after a screenshot."""
        self._flash_anim.stop()
        self._flash_anim.start()

    # ------------------------------------------------------------------ api
    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self.update()

    def set_packet(self, packet) -> None:
        first = self._packet is None
        self._packet = packet
        self.display_latency_ms = (time.perf_counter() - packet.t_capture) * 1000.0
        if first:
            self._fade_anim.stop()
            self._fade_anim.setStartValue(0.0)
            self._fade_anim.setEndValue(1.0)
            self._fade_anim.start()
        self.update()

    def clear(self) -> None:
        self._packet = None
        self._fade = 0.0
        self.update()

    def set_recording(self, on: bool) -> None:
        self.recording = on
        self._rec_t0 = time.perf_counter()
        if on:
            self._blink.start(500)
        else:
            self._blink.stop()
        self.update()

    def current_qimage(self) -> Optional[QImage]:
        if self._packet is None:
            return None
        return _qimage(self._packet.main).copy()

    # ------------------------------------------------------------- internals
    def _set_fade(self, v):
        self._fade = float(v)
        self.update()

    def _tick_idle(self):
        if self._packet is None or self.status_text:
            self._phase = (self._phase + 0.012) % 1.0
            self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        dpr = self.devicePixelRatioF()
        self.displaySizeChanged.emit(int(self.width() * dpr), int(self.height() * dpr))

    def _image_rect(self, img_w: int, img_h: int) -> QRectF:
        dpr = self.devicePixelRatioF()
        w, h = img_w / dpr, img_h / dpr
        area = QRectF(self.rect())
        scale = min(area.width() / w, area.height() / h, 1.0e6)
        if abs(scale - 1.0) < 0.02:
            scale = 1.0
        w, h = w * scale, h * scale
        return QRectF(area.center().x() - w / 2, area.center().y() - h / 2, w, h)

    def _divider_x(self, rect: QRectF) -> float:
        return rect.left() + rect.width() * self._split

    # --------------------------------------------------------------- mouse
    def mousePressEvent(self, e):
        if self._mode == "split" and self._packet is not None:
            self._dragging = True
            self._move_divider(e.position().x())

    def mouseMoveEvent(self, e):
        if self._dragging:
            self._move_divider(e.position().x())
        elif self._mode == "split" and self._packet is not None:
            rect = self._image_rect(self._packet.main.shape[1], self._packet.main.shape[0])
            near = abs(e.position().x() - self._divider_x(rect)) < 14
            if near != self._hover_divider:
                self._hover_divider = near
                self.setCursor(Qt.CursorShape.SplitHCursor if near else Qt.CursorShape.ArrowCursor)
                self.update()

    def mouseReleaseEvent(self, e):
        self._dragging = False

    def mouseDoubleClickEvent(self, e):
        self.doubleClicked.emit()

    def _move_divider(self, x: float):
        if self._packet is None:
            return
        rect = self._image_rect(self._packet.main.shape[1], self._packet.main.shape[0])
        self._split = min(max((x - rect.left()) / max(rect.width(), 1), 0.0), 1.0)
        self.update()

    # ---------------------------------------------------------------- paint
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        full = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        clip = QPainterPath()
        clip.addRoundedRect(full, self.RADIUS, self.RADIUS)
        p.fillPath(clip, QColor("#0a0b0d"))

        pkt = self._packet
        if pkt is None:
            self._paint_empty(p, full)
        else:
            rect = self._image_rect(pkt.main.shape[1], pkt.main.shape[0])
            img_clip = QPainterPath()
            img_clip.addRoundedRect(rect.intersected(full), self.RADIUS - 2, self.RADIUS - 2)
            p.save()
            p.setClipPath(clip.intersected(img_clip))
            p.setOpacity(self._fade)
            main = _qimage(pkt.main)
            if self._mode == "split" and pkt.original is not None:
                orig = _qimage(pkt.original)
                p.drawImage(rect, orig)
                dx = self._divider_x(rect)
                p.setClipRect(QRectF(dx, rect.top(), rect.right() - dx, rect.height()),
                              Qt.ClipOperation.IntersectClip)
                p.drawImage(rect, main)
                p.restore()
                self._paint_divider(p, rect, dx)
            else:
                p.drawImage(rect, main)
                p.restore()
                if self._mode == "original":
                    self._pill(p, QPointF(rect.left() + 14, rect.bottom() - 40), "ORIGINAL",
                               QColor(0, 0, 0, 150))
            if self.show_stats:
                self._paint_stats(p, rect)
            if self.hint_text and not self.status_text:
                self._paint_hint(p, rect)
        if self._flash > 0.01:
            p.fillPath(clip, QColor(255, 255, 255, int(255 * self._flash)))
        if self.recording or self.vcam_live:
            area = full
            if pkt is not None:
                area = self._image_rect(pkt.main.shape[1], pkt.main.shape[0]).intersected(full)
            top = area.top() + 14
            if self.vcam_live:
                self._paint_vcam(p, area, top)
                top += 38
            if self.recording:
                self._paint_rec(p, area, top)
        if self.status_text:
            self._paint_status(p, full)
        p.setClipping(False)
        p.setPen(QPen(QColor(255, 255, 255, 16), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(full, self.RADIUS, self.RADIUS)

    def _paint_empty(self, p: QPainter, r: QRectF):
        c = r.center()
        # soft breathing gradient glow
        g = QRadialGradient(c, min(r.width(), r.height()) * 0.55)
        import math

        a = 0.5 + 0.5 * math.sin(self._phase * 2 * math.pi)
        g.setColorAt(0, QColor(109, 124, 255, int(34 + 22 * a)))
        g.setColorAt(0.6, QColor(154, 104, 255, int(10 + 8 * a)))
        g.setColorAt(1, QColor(0, 0, 0, 0))
        p.fillRect(r, g)
        ring = QRectF(c.x() - 44, c.y() - 74, 88, 88)
        p.setPen(QPen(QColor(255, 255, 255, 22), 1.5))
        p.setBrush(QColor(255, 255, 255, 8))
        p.drawEllipse(ring)
        pen = QPen(QColor(theme.ACCENT), 2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(ring.adjusted(-6, -6, 6, 6), int(-self._phase * 360 * 16), 70 * 16)
        p.drawPixmap(QPointF(c.x() - 18, c.y() - 48),
                     icons.pixmap("camera", 36, "#c5cbff", self.devicePixelRatioF(), 1.6))
        f = QFont(self.font())
        f.setPointSizeF(f.pointSizeF() * 1.35)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(QColor(theme.TEXT))
        title = "Camera is off" if not self.running else "Starting camera..."
        p.drawText(QRectF(r.left(), c.y() + 30, r.width(), 28), Qt.AlignmentFlag.AlignCenter, title)
        f2 = QFont(self.font())
        p.setFont(f2)
        p.setPen(QColor(theme.TEXT_MUTED))
        sub = self.hint_text or "Choose a camera and press Start Camera (Space)"
        if self.running:
            sub = self.status_text or "Waiting for the first frame"
        p.drawText(QRectF(r.left() + 20, c.y() + 60, r.width() - 40, 44),
                   Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap, sub)

    def _pill(self, p: QPainter, pos: QPointF, text: str, bg: QColor, fg: QColor = None,
              dot: QColor = None) -> float:
        f = QFont(self.font())
        f.setPointSizeF(f.pointSizeF() * 0.92)
        f.setWeight(QFont.Weight.Bold)
        p.setFont(f)
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(text)
        extra = 14 if dot else 0
        r = QRectF(pos.x(), pos.y(), tw + 20 + extra, 26)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(r, 8, 8)
        if dot:
            p.setBrush(dot)
            p.drawEllipse(QPointF(r.left() + 13, r.center().y()), 4, 4)
        p.setPen(fg or QColor(255, 255, 255, 235))
        p.drawText(r.adjusted(10 + extra, 0, -10, 0), Qt.AlignmentFlag.AlignVCenter, text)
        return r.width()

    def _paint_stats(self, p: QPainter, rect: QRectF):
        s = self._packet.stats
        x, y = rect.left() + 14, rect.top() + 14
        bg = QColor(8, 9, 12, 170)
        fps_color = QColor(theme.SUCCESS) if s.fps >= 24 else (
            QColor(theme.WARNING) if s.fps >= 12 else QColor(theme.DANGER))
        w = self._pill(p, QPointF(x, y), f"{s.fps:4.1f} FPS", bg, dot=fps_color)
        x += w + 8
        latency = s.process_ms
        w = self._pill(p, QPointF(x, y), f"{latency:.0f} ms latency", bg)
        x += w + 8
        if s.swapping:
            label = f"{s.faces} face" + ("s" if s.faces != 1 else "") if s.faces else "No face"
            w = self._pill(p, QPointF(x, y), label, bg,
                           dot=QColor(theme.ACCENT) if s.faces else QColor(theme.WARNING))
            x += w + 8
        if 0 < s.camera_fps < 20 and s.fps >= 0.85 * s.camera_fps:
            # Processing keeps up: the webcam itself is the limit.
            cam = f"{s.camera_fps:.1f}".rstrip("0").rstrip(".") if s.camera_fps < 10 \
                else f"{s.camera_fps:.0f}"
            self._pill(p, QPointF(x, y), f"Limited by webcam ({cam} fps)", bg,
                       fg=QColor(theme.WARNING))

    def _paint_hint(self, p: QPainter, rect: QRectF):
        f = QFont(self.font())
        p.setFont(f)
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(self.hint_text)
        r = QRectF(rect.center().x() - tw / 2 - 18, rect.bottom() - 54, tw + 36, 34)
        p.setPen(QPen(QColor(255, 255, 255, 30), 1))
        p.setBrush(QColor(12, 13, 17, 200))
        p.drawRoundedRect(r, 10, 10)
        p.setPen(QColor(theme.TEXT))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, self.hint_text)

    def _paint_divider(self, p: QPainter, rect: QRectF, dx: float):
        p.setPen(QPen(QColor(255, 255, 255, 230), 2))
        p.drawLine(QPointF(dx, rect.top()), QPointF(dx, rect.bottom()))
        c = QPointF(dx, rect.center().y())
        grad = QLinearGradient(c.x() - 16, c.y() - 16, c.x() + 16, c.y() + 16)
        grad.setColorAt(0, QColor(theme.ACCENT_BLUE))
        grad.setColorAt(1, QColor(theme.ACCENT_PURPLE))
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.setBrush(grad)
        rad = 18 if (self._hover_divider or self._dragging) else 16
        p.drawEllipse(c, rad, rad)
        arrow = QPen(QColor(255, 255, 255), 2)
        arrow.setCapStyle(Qt.PenCapStyle.RoundCap)
        arrow.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(arrow)
        for sgn in (-1, 1):
            p.drawLine(QPointF(c.x() + sgn * 4, c.y() - 5), QPointF(c.x() + sgn * 8, c.y()))
            p.drawLine(QPointF(c.x() + sgn * 8, c.y()), QPointF(c.x() + sgn * 4, c.y() + 5))
        bg = QColor(8, 9, 12, 170)
        self._pill(p, QPointF(rect.left() + 14, rect.bottom() - 40), "ORIGINAL", bg)
        f = QFont(self.font())
        f.setWeight(QFont.Weight.Bold)
        fm = p.fontMetrics()
        w = fm.horizontalAdvance("SWAPPED") + 26
        self._pill(p, QPointF(rect.right() - 14 - w, rect.bottom() - 40), "SWAPPED", bg)

    def _paint_vcam(self, p: QPainter, r: QRectF, top: float):
        text = "VIRTUAL CAM"
        f = QFont(self.font())
        f.setWeight(QFont.Weight.Bold)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text) + 34 + 4
        self._pill(p, QPointF(r.right() - 14 - w, top), text, QColor(22, 26, 64, 210),
                   dot=QColor(theme.ACCENT))

    def _paint_rec(self, p: QPainter, r: QRectF, top: float):
        el = time.perf_counter() - self._rec_t0
        text = f"REC  {int(el // 60):02d}:{int(el % 60):02d}"
        on = int(el * 2) % 2 == 0
        dot = QColor(theme.DANGER) if on else QColor(theme.DANGER).darker(250)
        f = QFont(self.font())
        f.setWeight(QFont.Weight.Bold)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text) + 34 + 4
        self._pill(p, QPointF(r.right() - 14 - w, top), text, QColor(40, 8, 14, 200),
                   dot=dot)

    def _paint_status(self, p: QPainter, r: QRectF):
        p.fillRect(r, QColor(6, 7, 9, 150))
        c = r.center()
        ring = QRectF(c.x() - 16, c.y() - 34, 32, 32)
        p.setPen(QPen(QColor(255, 255, 255, 30), 3))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(ring)
        pen = QPen(QColor(theme.ACCENT), 3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(ring, int(-self._phase * 720 * 16), 90 * 16)
        p.setPen(QColor(theme.TEXT))
        f = QFont(self.font())
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.drawText(QRectF(r.left() + 20, c.y() + 10, r.width() - 40, 40),
                   Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap, self.status_text)
