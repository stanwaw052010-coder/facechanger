"""Custom animated widgets: toggle switch, segmented control, collapsible
section, slider rows, status chips and toast notifications."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import (Property, QEasingCurve, QPoint, QPointF, QPropertyAnimation, QRect,
                            QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal)
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (QAbstractButton, QFrame, QGraphicsOpacityEffect, QHBoxLayout,
                               QLabel, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from . import icons, theme


def label(text: str, role: str = "label", wrap: bool = False) -> QLabel:
    lb = QLabel(text)
    lb.setProperty("role", role)
    lb.setWordWrap(wrap)
    return lb


class ElidedLabel(QLabel):
    """Single-line label that shortens its text with '...' to fit."""

    def __init__(self, text: str = "", role: str = "label"):
        super().__init__()
        self.setProperty("role", role)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._full = ""
        self.setFullText(text)

    def setFullText(self, text: str) -> None:  # noqa: N802 - Qt naming
        self._full = text
        self.setToolTip(text)
        self._elide()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._elide()

    def _elide(self) -> None:
        self.setText(self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideRight,
                                                   max(20, self.width())))


def hline() -> QFrame:
    f = QFrame()
    f.setObjectName("divider")
    return f


# --------------------------------------------------------------------------
class ToggleSwitch(QAbstractButton):
    """iOS-style switch with an animated knob."""

    def __init__(self, checked: bool = False, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pos = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"knob", self)
        self._anim.setDuration(170)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate)
        self.setFixedSize(38, 22)

    def sizeHint(self) -> QSize:
        return QSize(38, 22)

    def _animate(self, on: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def _get_knob(self) -> float:
        return self._pos

    def _set_knob(self, v: float) -> None:
        self._pos = v
        self.update()

    knob = Property(float, _get_knob, _set_knob)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        t = self._pos
        off = QColor("#2d313b")
        if self.isEnabled():
            grad = QLinearGradient(r.topLeft(), r.topRight())
            a, b = QColor(theme.ACCENT_BLUE), QColor(theme.ACCENT_PURPLE)
            for c in (a, b):
                c.setAlphaF(t)
            grad.setColorAt(0, a)
            grad.setColorAt(1, b)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(off)
            p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
            p.setBrush(QBrush(grad))
            p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#24272e"))
            p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        d = r.height() - 6
        x = r.left() + 3 + t * (r.width() - d - 6)
        p.setBrush(QColor("#ffffff") if self.isEnabled() else QColor("#5d636e"))
        p.drawEllipse(QRectF(x, r.top() + 3, d, d))


# --------------------------------------------------------------------------
class SegmentedControl(QWidget):
    changed = Signal(int)

    def __init__(self, options: list[tuple[str, str]], parent=None):
        """``options``: list of (icon_name, text)."""
        super().__init__(parent)
        self._options = options
        self._index = 0
        self._hl = 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(220)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(38)
        self._compact = False
        fm = self.fontMetrics()
        self._seg_w = max(fm.horizontalAdvance(t) for _, t in options) + 52
        self.setFixedWidth(self._seg_w * len(options) + 8)

    def setCompact(self, compact: bool) -> None:  # noqa: N802 - Qt naming
        """Icon-only segments for narrow windows."""
        if compact == self._compact:
            return
        self._compact = compact
        fm = self.fontMetrics()
        self._seg_w = 46 if compact else max(fm.horizontalAdvance(t) for _, t in self._options) + 52
        self.setFixedWidth(self._seg_w * len(self._options) + 8)
        self.setToolTip("  ·  ".join(t for _, t in self._options) if compact else "")
        self.update()

    def _on_anim(self, v):
        self._hl = float(v)
        self.update()

    def index(self) -> int:
        return self._index

    def setIndex(self, i: int, animate: bool = True, emit: bool = True) -> None:
        if i == self._index:
            return
        self._index = i
        if animate:
            self._anim.stop()
            self._anim.setStartValue(self._hl)
            self._anim.setEndValue(float(i))
            self._anim.start()
        else:
            self._hl = float(i)
            self.update()
        if emit:
            self.changed.emit(i)

    def mousePressEvent(self, e):
        i = int((e.position().x() - 4) // self._seg_w)
        if 0 <= i < len(self._options):
            self.setIndex(i)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(theme.BORDER_HI), 1))
        p.setBrush(QColor(theme.FIELD))
        p.drawRoundedRect(r, 10, 10)
        hl = QRectF(4 + self._hl * self._seg_w, 4, self._seg_w, r.height() - 7)
        grad = QLinearGradient(hl.topLeft(), hl.bottomRight())
        grad.setColorAt(0, QColor(77, 141, 255, 70))
        grad.setColorAt(1, QColor(154, 104, 255, 70))
        p.setBrush(QBrush(grad))
        p.setPen(QPen(QColor(122, 130, 255, 120), 1))
        p.drawRoundedRect(hl, 7, 7)
        f = QFont(self.font())
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        for i, (ic, text) in enumerate(self._options):
            seg = QRectF(4 + i * self._seg_w, 4, self._seg_w, r.height() - 7)
            active = abs(self._hl - i) < 0.5
            color = theme.TEXT if active else theme.TEXT_MUTED
            pm = icons.pixmap(ic, 16, color, self.devicePixelRatioF())
            if self._compact:
                p.drawPixmap(QPointF(seg.center().x() - 8, seg.center().y() - 8), pm)
                continue
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(text)
            total = 16 + 7 + tw
            x = seg.center().x() - total / 2
            p.drawPixmap(QPointF(x, seg.center().y() - 8), pm)
            p.setPen(QColor(color))
            p.drawText(QRectF(x + 23, seg.top(), tw + 4, seg.height()),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)


# --------------------------------------------------------------------------
class CollapsibleSection(QFrame):
    """Card with a clickable header that smoothly expands / collapses."""

    def __init__(self, title: str, icon_name: str, expanded: bool = True, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self._header = _SectionHeader(title, icon_name, expanded)
        self._header.clicked.connect(self.toggle)
        outer.addWidget(self._header)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(14, 2, 14, 14)
        self.body_layout.setSpacing(10)
        outer.addWidget(self.body)
        self._expanded = expanded
        self._anim = QPropertyAnimation(self.body, b"maximumHeight", self)
        self._anim.setDuration(220)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.finished.connect(self._done)
        if not expanded:
            self.body.setMaximumHeight(0)
            self.body.setVisible(False)

    def addWidget(self, w: QWidget) -> None:
        self.body_layout.addWidget(w)

    def addLayout(self, lay) -> None:
        self.body_layout.addLayout(lay)

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self._header.set_expanded(self._expanded)
        self._anim.stop()
        if self._expanded:
            self.body.setVisible(True)
            self.body.setMaximumHeight(0)
            target = self.body.sizeHint().height()
            self._anim.setStartValue(0)
            self._anim.setEndValue(target)
        else:
            self._anim.setStartValue(self.body.height())
            self._anim.setEndValue(0)
        self._anim.start()

    def _done(self) -> None:
        if self._expanded:
            self.body.setMaximumHeight(16777215)
        else:
            self.body.setVisible(False)


class _SectionHeader(QWidget):
    clicked = Signal()

    def __init__(self, title: str, icon_name: str, expanded: bool):
        super().__init__()
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 12, 12, 10)
        lay.setSpacing(10)
        badge = QLabel()
        badge.setFixedSize(26, 26)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet("background: rgba(109,124,255,0.14); border-radius: 8px;")
        badge.setPixmap(icons.pixmap(icon_name, 15, "#a9b2ff", 2.0))
        lay.addWidget(badge)
        lay.addWidget(label(title, "sectionTitle"))
        lay.addStretch(1)
        self._chev = QLabel()
        lay.addWidget(self._chev)
        self._angle = 0.0 if expanded else -90.0
        self._rot = QVariantAnimation(self)
        self._rot.setDuration(200)
        self._rot.valueChanged.connect(self._set_angle)
        self._set_angle(self._angle)

    def _set_angle(self, a):
        from PySide6.QtGui import QTransform

        self._angle = float(a)
        pm = icons.pixmap("chevron-down", 14, theme.TEXT_FAINT, 2.0)
        self._chev.setPixmap(pm.transformed(QTransform().rotate(self._angle),
                                            Qt.TransformationMode.SmoothTransformation))

    def set_expanded(self, e: bool):
        self._rot.stop()
        self._rot.setStartValue(self._angle)
        self._rot.setEndValue(0.0 if e else -90.0)
        self._rot.start()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


# --------------------------------------------------------------------------
class SliderRow(QWidget):
    valueChanged = Signal(float)

    def __init__(self, title: str, lo: float, hi: float, value: float, step: float = 0.01,
                 fmt: Callable[[float], str] = lambda v: f"{v:.2f}", tooltip: str = ""):
        super().__init__()
        self._lo, self._step, self._fmt = lo, step, fmt
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(6)
        self._title = label(title)
        top.addWidget(self._title)
        top.addStretch(1)
        self._value = label("", "value")
        top.addWidget(self._value)
        lay.addLayout(top)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, int(round((hi - lo) / step)))
        self.slider.setCursor(Qt.CursorShape.PointingHandCursor)
        lay.addWidget(self.slider)
        if tooltip:
            self.setToolTip(tooltip)
        self.slider.valueChanged.connect(self._changed)
        self.setValue(value)

    def value(self) -> float:
        return self._lo + self.slider.value() * self._step

    def setValue(self, v: float) -> None:
        self.slider.setValue(int(round((v - self._lo) / self._step)))
        self._value.setText(self._fmt(self.value()))

    def _changed(self, _):
        v = self.value()
        self._value.setText(self._fmt(v))
        self.valueChanged.emit(v)


class ToggleRow(QWidget):
    toggled = Signal(bool)

    def __init__(self, title: str, hint: str = "", checked: bool = False, tooltip: str = ""):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        text = QVBoxLayout()
        text.setSpacing(1)
        self.title = label(title, "")
        text.addWidget(self.title)
        self.hint = label(hint, "hint", wrap=True) if hint else None
        if self.hint:
            text.addWidget(self.hint)
        lay.addLayout(text, 1)
        self.switch = ToggleSwitch(checked)
        lay.addWidget(self.switch, 0, Qt.AlignmentFlag.AlignVCenter)
        self.switch.toggled.connect(self.toggled)
        if tooltip:
            self.setToolTip(tooltip)

    def isChecked(self) -> bool:
        return self.switch.isChecked()

    def setChecked(self, v: bool) -> None:
        self.switch.setChecked(v)

    def setEnabled(self, e: bool) -> None:  # noqa: N802 - Qt naming
        super().setEnabled(e)
        self.switch.setEnabled(e)


# --------------------------------------------------------------------------
class StatusChip(QFrame):
    """Pill with a coloured status dot (optionally pulsing)."""

    clicked = Signal()

    def __init__(self, text: str = "", color: str = theme.TEXT_FAINT, icon_name: str = ""):
        super().__init__()
        self._color = QColor(color)
        self._pulse = 1.0
        lay = QHBoxLayout(self)
        lay.setContentsMargins(26, 5, 11, 5)
        self._label = QLabel(text)
        self._label.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 11.5px; font-weight: 600;")
        lay.addWidget(self._label)
        self._anim = QVariantAnimation(self)
        self._anim.setStartValue(0.35)
        self._anim.setKeyValueAt(0.5, 1.0)
        self._anim.setEndValue(0.35)
        self._anim.setDuration(1400)
        self._anim.setLoopCount(-1)
        self._anim.valueChanged.connect(self._on_pulse)

    def _on_pulse(self, v):
        self._pulse = float(v)
        self.update()

    def set(self, text: str, color: str, pulse: bool = False, tooltip: str = "") -> None:
        self._label.setText(text)
        self._color = QColor(color)
        self.setToolTip(tooltip)
        if pulse and self._anim.state() != QVariantAnimation.State.Running:
            self._anim.start()
        elif not pulse:
            self._anim.stop()
            self._pulse = 1.0
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(theme.BORDER_HI), 1))
        p.setBrush(QColor(theme.CARD))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        c = QColor(self._color)
        glow = QColor(c)
        glow.setAlphaF(0.25 * self._pulse)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(glow)
        center = QPointF(15, r.center().y())
        p.drawEllipse(center, 6.5, 6.5)
        c.setAlphaF(0.55 + 0.45 * self._pulse)
        p.setBrush(c)
        p.drawEllipse(center, 3.6, 3.6)


# --------------------------------------------------------------------------
class Toast(QFrame):
    """Transient notification that fades in at the bottom of its parent."""

    COLORS = {"info": theme.ACCENT, "success": theme.SUCCESS, "warning": theme.WARNING,
              "error": theme.DANGER}
    ICONS = {"info": "info", "success": "check", "warning": "alert", "error": "alert"}

    def __init__(self, parent: QWidget, anchor: Optional[QWidget] = None):
        super().__init__(parent)
        self._anchor = anchor
        self.setObjectName("toast")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 10, 10)
        lay.setSpacing(10)
        self._icon = QLabel()
        lay.addWidget(self._icon)
        self._text = QLabel()
        self._text.setWordWrap(True)
        self._text.setMaximumWidth(460)
        lay.addWidget(self._text, 1)
        self._action = QPushButton()
        self._action.setObjectName("ghost")
        self._action.setCursor(Qt.CursorShape.PointingHandCursor)
        self._action.hide()
        lay.addWidget(self._action)
        self._effect = QGraphicsOpacityEffect(self)
        self._effect.setOpacity(0.0)
        self.setGraphicsEffect(self._effect)
        self._fade = QPropertyAnimation(self._effect, b"opacity", self)
        self._fade.setDuration(220)
        self._slide = QPropertyAnimation(self, b"pos", self)
        self._slide.setDuration(260)
        self._slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.dismiss)
        self._callback: Optional[Callable] = None
        self._action.clicked.connect(self._on_action)
        self.hide()

    def _on_action(self):
        if self._callback:
            self._callback()
        self.dismiss()

    def show_message(self, text: str, kind: str = "info", action: str = "",
                     callback: Optional[Callable] = None, ms: int = 3800) -> None:
        color = self.COLORS.get(kind, theme.ACCENT)
        self.setStyleSheet(
            f"#toast {{ background: {theme.CARD_HI}; border: 1px solid {theme.BORDER_HI};"
            f" border-left: 3px solid {color}; border-radius: 10px; }}")
        self._icon.setPixmap(icons.pixmap(self.ICONS.get(kind, "info"), 18, color, 2.0))
        self._text.setText(text)
        self._callback = callback
        self._action.setVisible(bool(action))
        self._action.setText(action)
        self.adjustSize()
        pw = self.parentWidget()
        if self._anchor is not None and self._anchor.isVisible():
            a = self._anchor
            top_left = a.mapTo(pw, QPoint(0, 0))
            x = top_left.x() + (a.width() - self.width()) // 2
            y_end = top_left.y() + a.height() - self.height() - 22
        else:
            x = (pw.width() - self.width()) // 2
            y_end = pw.height() - self.height() - 28
        self.raise_()
        self.show()
        self._slide.stop()
        self._slide.setStartValue(QPoint(x, y_end + 18))
        self._slide.setEndValue(QPoint(x, y_end))
        self._slide.start()
        self._fade.stop()
        self._fade.setStartValue(self._effect.opacity())
        self._fade.setEndValue(1.0)
        self._fade.start()
        self._timer.start(ms)

    def dismiss(self) -> None:
        self._fade.stop()
        self._fade.setStartValue(self._effect.opacity())
        self._fade.setEndValue(0.0)
        if not getattr(self, "_hide_hooked", False):
            self._fade.finished.connect(
                lambda: self.hide() if self._effect.opacity() < 0.05 else None)
            self._hide_hooked = True
        self._fade.start()


class Spinner(QWidget):
    """Small rotating arc used for loading states."""

    def __init__(self, size: int = 18, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def start(self):
        self._timer.start(16)
        self.show()

    def stop(self):
        self._timer.stop()
        self.hide()

    def _tick(self):
        self._angle = (self._angle + 8) % 360
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        p.setPen(QPen(QColor(255, 255, 255, 30), 2.2))
        p.drawEllipse(r)
        pen = QPen(QColor(theme.ACCENT), 2.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(r, int(-self._angle * 16), 100 * 16)


def icon_button(icon_name: str, tooltip: str, size: int = 16) -> QPushButton:
    from PySide6.QtWidgets import QToolButton

    b = QToolButton()
    b.setObjectName("iconButton")
    b.setIcon(icons.icon(icon_name, theme.TEXT_MUTED, size))
    b.setIconSize(QSize(size, size))
    b.setToolTip(tooltip)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def expanding(w: QWidget) -> QWidget:
    w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    return w


__all__ = ["ToggleSwitch", "SegmentedControl", "CollapsibleSection", "SliderRow", "ToggleRow",
           "StatusChip", "Toast", "Spinner", "label", "hline", "icon_button", "QRect"]
