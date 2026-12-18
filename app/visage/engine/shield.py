"""Face shield: keeps the user's real face out of the output while swapping.

A face swap can momentarily fail to cover the real face: while the models
load, during the first frames of a new track (before a swapped face exists or
while it fades in), when the head turns too far for the detector, or when a
hand covers the face. For a live stream that would flash the real face to the
audience. With the shield on:

* a detected face that is not (fully) swapped yet is blurred locally, so the
  swapped face fades in over a blur instead of over the real face;
* when no face can be swapped at all, the whole picture is blurred until the
  swap is back. Blurring starts instantly and clears with a short fade.
"""

from __future__ import annotations

import cv2
import numpy as np


def unswapped_weight(face, has_result: bool = True) -> float:
    """1.0 while a face has no swapped image yet or is still fading in.

    The blur must be complete during the fade-in: a partial blur under a
    partially transparent swapped face would still let the real face show.
    """
    return 1.0 if (not has_result or face.presence < 0.999) else 0.0


def conceal_faces(img: np.ndarray, items) -> None:
    """Blur face regions in place. ``items`` = iterable of (Face, weight 0..1)."""
    h, w = img.shape[:2]
    for face, weight in items:
        weight = float(np.clip(weight, 0.0, 1.0))
        if weight <= 0.01:
            continue
        x1, y1, x2, y2 = [float(v) for v in face.bbox]
        bw, bh = max(x2 - x1, 2.0), max(y2 - y1, 2.0)
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5 - bh * 0.08
        rx, ry = bw * 0.82, bh * 0.92            # covers hairline, ears and jaw
        X1, Y1 = int(max(0, cx - rx)), int(max(0, cy - ry))
        X2, Y2 = int(min(w, cx + rx)), int(min(h, cy + ry))
        if X2 - X1 < 4 or Y2 - Y1 < 4:
            continue
        roi = img[Y1:Y2, X1:X2]
        rw, rh = X2 - X1, Y2 - Y1
        cells = max(2, int(round(rw / max(bw / 5.0, 1.0))))
        small = cv2.resize(roi, (cells, max(2, int(round(cells * rh / rw)))),
                           interpolation=cv2.INTER_AREA)
        blurred = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
        blurred = cv2.GaussianBlur(blurred, (0, 0), max(1.0, bw / 18.0))
        mask = np.zeros((rh, rw), np.float32)
        cv2.ellipse(mask, (int(cx - X1), int(cy - Y1)), (int(rx * 0.86), int(ry * 0.86)), 0, 0,
                    360, 1.0, -1, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, bw * 0.07)) * weight
        img[Y1:Y2, X1:X2] = cv2.blendLinear(blurred, roi, mask, 1.0 - mask)


def blur_frame(img: np.ndarray, level: float = 1.0) -> np.ndarray:
    """Strong, cheap whole-frame blur (identities unrecognisable)."""
    h, w = img.shape[:2]
    sw = 40
    sh = max(2, int(round(sw * h / float(w))))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.1)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.convertScaleAbs(out, alpha=0.82, beta=6)
    if level >= 0.999:
        return out
    return cv2.addWeighted(out, float(level), img, 1.0 - float(level), 0)


class FrameShield:
    """Time-based whole-frame shield level: on instantly, off with a fade."""

    FADE_OUT_S = 0.35

    def __init__(self):
        self.level = 0.0
        self._t = None

    def reset(self) -> None:
        self.level, self._t = 0.0, None

    def update(self, want: bool, t: float) -> float:
        dt = 0.033 if self._t is None else float(np.clip(t - self._t, 0.0, 0.25))
        self._t = t
        if want:
            self.level = 1.0
        else:
            self.level = max(0.0, self.level - dt / self.FADE_OUT_S)
        return self.level
