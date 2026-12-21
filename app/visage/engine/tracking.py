"""Temporal stabilisation of detections.

Raw per-frame detections jitter by a pixel or two, which makes a generated
face shimmer. Filtering every point on its own (the obvious approach) has a
worse side effect: during head motion each point lags by a different amount,
so the face shape wobbles and the blending mask (from the 106 landmarks)
slides against the generated face (aligned on the 5 key points). The face
looks like it is *floating* on the head.

So motion is split in two parts that are filtered separately:

* **Head pose**: one similarity transform (position, scale, roll) per frame,
  fitted by weighted least squares to all *rigid* points (eye outlines, nose,
  eye and nose key points: about 40 points instead of 5, so the measurement
  itself is far less noisy). The four pose parameters go through a One-Euro
  filter (Casiez et al., CHI 2012): heavy smoothing while the head is still,
  near-zero lag when it moves.
* **Expression**: every point is expressed in the head's own coordinate frame
  (raw pose removed), where head motion no longer moves it. Only real shape
  changes (mouth, brows, blinks) and noise remain, and they are filtered
  there.

The output points are the filtered expression put back with the filtered
pose. Key points, landmarks and box therefore share one transform and stay
consistent with each other while the head moves.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .detector import Face

# 2d106det indices (see blending.py): eye outlines and nose do not move with
# speech, unlike the jaw contour, mouth and brows.
RIGID_LMK = np.concatenate([np.arange(33, 43), np.arange(87, 97), np.arange(72, 87)])
RIGID_KPS = np.array([0, 1, 2])           # eyes and nose tip (not the mouth corners)


class OneEuro:
    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: Optional[np.ndarray] = None
        self.dx_prev: Optional[np.ndarray] = None
        self.t_prev = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x_prev = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.x_prev is None or self.x_prev.shape != x.shape:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(self.x_prev)
            self.t_prev = t
            return x.copy()
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * cutoff)) / dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat.copy()


# ------------------------------------------------------------ similarity
def fit_similarity(src: np.ndarray, dst: np.ndarray, w: Optional[np.ndarray] = None):
    """Weighted least-squares 2-D similarity ``dst ≈ s·R(θ)·src + t``.

    Closed form with complex numbers: dst = a·src + b, a = s·e^{iθ}.
    Returns (a, b) as complex numbers."""
    zs = src[:, 0] + 1j * src[:, 1]
    zd = dst[:, 0] + 1j * dst[:, 1]
    w = np.ones(len(zs)) if w is None else w
    ws = w.sum()
    ms, md = (w * zs).sum() / ws, (w * zd).sum() / ws
    cs, cd = zs - ms, zd - md
    den = (w * (cs * np.conj(cs)).real).sum()
    a = (w * cd * np.conj(cs)).sum() / den if den > 1e-12 else 1.0 + 0j
    return a, md - a * ms


def apply_similarity(a: complex, b: complex, pts: np.ndarray) -> np.ndarray:
    z = a * (pts[:, 0] + 1j * pts[:, 1]) + b
    return np.stack([z.real, z.imag], axis=1)


def invert_similarity(a: complex, b: complex):
    ia = 1.0 / a
    return ia, -ia * b


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _box_points(b: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in b]
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)


def pick_same_face(last: Optional[np.ndarray], faces: list[Face]) -> Face:
    """The detection that continues ``last`` (box of the face in the previous
    frame): the best overlap, or after a quick move the nearest face of about
    the same size. Without one, the largest face."""
    if last is not None:
        best = max(faces, key=lambda f: _iou(last, f.bbox))
        if _iou(last, best.bbox) > 0.1:
            return best
        size = math.sqrt(max((last[2] - last[0]) * (last[3] - last[1]), 1.0))
        c = np.array([last[0] + last[2], last[1] + last[3]]) * 0.5

        def dist(f):
            b = f.bbox
            return float(np.hypot(*(np.array([b[0] + b[2], b[1] + b[3]]) * 0.5 - c))) / size

        near = [f for f in faces if dist(f) < 2.0 and 0.5 < math.sqrt(max(f.area, 1.0)) / size < 2.0]
        if near:
            return min(near, key=dist)
    return max(faces, key=lambda f: f.area)


@dataclass
class _Track:
    tid: int
    face: Face
    pose_f: OneEuro
    shape_f: OneEuro
    ref: Optional[np.ndarray] = None        # rigid reference shape (head frame)
    ref_has_lmk: bool = False
    unit: float = 1.0                       # face size at track start (constant)
    theta_prev: float = 0.0
    hits: int = 1
    missed: int = 0
    last_output: Optional[Face] = None
    layout: dict = field(default_factory=dict)


class FaceTracker:
    """IoU tracker with pose / expression stabilisation (see module doc)."""

    FADE_IN_FRAMES = 4

    def __init__(self, hold_frames: int = 2):
        self._tracks: list[_Track] = []
        self._next_id = 1
        self.stability = 0.5
        self.hold_frames = hold_frames
        self._lock = threading.Lock()   # reset() comes from the UI thread

    def reset(self):
        with self._lock:
            self._tracks = []

    def _params(self):
        """(pose, expression) One-Euro (min_cutoff, beta).
        stability 0 -> almost raw, 1 -> very steady. Units: face sizes."""
        s = float(np.clip(self.stability, 0.0, 1.0))
        pose = (10 ** (1.0 - 2.3 * s), 6.0 + 30.0 * s)     # 10 Hz .. 0.05 Hz
        # Expression residuals carry no head motion, only noise and real
        # shape changes, so they can be filtered much harder than the pose.
        # Tuned on synthetic speech (4 Hz jaw motion) with ground truth: at
        # 0.5 the mask slides against the face less than half as much as with
        # per-point filtering, and mouth points still follow speech.
        shape = (10 ** (0.8 - 3.2 * s), 1.0 + 4.0 * s, 1.0)
        return pose, shape

    def _new_track(self, face: Face) -> _Track:
        (pmc, pb), (smc, sb, sd) = self._params()
        tr = _Track(self._next_id, face, OneEuro(pmc, pb), OneEuro(smc, sb, sd))
        self._next_id += 1
        return tr

    @staticmethod
    def _rigid_points(face: Face) -> tuple[np.ndarray, np.ndarray, bool]:
        """Points for the pose fit and their weights."""
        kp = face.kps[RIGID_KPS].astype(np.float64)
        if face.landmarks is not None and len(face.landmarks) >= 106:
            lm = face.landmarks[RIGID_LMK].astype(np.float64)
            # The detector's key points are independent measurements of the
            # same region: worth a few landmarks each.
            w = np.concatenate([np.full(len(lm), 1.0), np.full(len(kp), 4.0)])
            return np.vstack([lm, kp]), w, True
        return kp, np.ones(len(kp)), False

    def _stabilise(self, tr: _Track, f: Face, t: float) -> Face:
        pts, w, has_lmk = self._rigid_points(f)
        if tr.ref is None or tr.ref_has_lmk != has_lmk:
            # Head frame: centred on the rigid points, one unit = face size.
            c = (pts * w[:, None]).sum(0) / w.sum()
            size = max(f.size, 1.0)
            tr.ref = (pts - c) / size
            tr.unit = size
            tr.ref_has_lmk = has_lmk
            tr.pose_f.reset()
            tr.shape_f.reset()
            tr.theta_prev = 0.0
        a, b = fit_similarity(tr.ref, pts, w)          # head frame -> image (raw)
        scale = abs(a)
        theta = math.atan2(a.imag, a.real)
        # unwrap so the filter never sees a jump of 2π
        theta = tr.theta_prev + (theta - tr.theta_prev + math.pi) % (2 * math.pi) - math.pi
        tr.theta_prev = theta

        # Pose in face units. A *constant* unit: dividing by the per-frame
        # (noisy) scale would inject that noise into the position.
        u = tr.unit
        p = tr.pose_f(np.array([b.real / u, b.imag / u, math.log(scale), theta]), t)
        a_f = math.exp(p[2]) * complex(math.cos(p[3]), math.sin(p[3]))
        b_f = complex(p[0] * u, p[1] * u)

        # Expression: all points in the head frame (raw pose removed).
        ia, ib = invert_similarity(a, b)
        groups = [("kps", f.kps.astype(np.float64)), ("box", _box_points(f.bbox))]
        if f.landmarks is not None:
            groups.append(("lmk", f.landmarks.astype(np.float64)))
        layout, chunks, n = {}, [], 0
        for name, g in groups:
            layout[name] = (n, n + len(g))
            chunks.append(apply_similarity(ia, ib, g))
            n += len(g)
        resid = np.vstack(chunks)
        if tr.layout != layout:
            tr.shape_f.reset()
            tr.layout = layout
        resid = tr.shape_f(resid.reshape(-1), t).reshape(-1, 2)
        out = apply_similarity(a_f, b_f, resid)

        def part(name):
            i, j = layout[name]
            return out[i:j].astype(np.float32)

        box = part("box")
        bbox = np.array([box[:, 0].min(), box[:, 1].min(), box[:, 0].max(), box[:, 1].max()],
                        np.float32)
        return Face(bbox=bbox, score=f.score, kps=part("kps"),
                    landmarks=part("lmk") if "lmk" in layout else None, track_id=tr.tid)

    def update(self, faces: list[Face], t: float) -> list[Face]:
        """Associate detections with tracks and return stabilised faces."""
        with self._lock:
            return self._update(faces, t)

    def _update(self, faces: list[Face], t: float) -> list[Face]:
        (pmc, pb), (smc, sb, sd) = self._params()
        unmatched = list(range(len(faces)))
        pairs = []
        for ti, tr in enumerate(self._tracks):
            for fi in unmatched:
                iou = _iou(tr.face.bbox, faces[fi].bbox)
                if iou > 0.25:
                    pairs.append((iou, ti, fi))
        pairs.sort(reverse=True)
        used_t, used_f = set(), set()
        for _, ti, fi in pairs:
            if ti in used_t or fi in used_f:
                continue
            used_t.add(ti)
            used_f.add(fi)
            tr = self._tracks[ti]
            tr.face = faces[fi]
            tr.hits += 1
            tr.missed = 0
        survivors = []
        for ti, tr in enumerate(self._tracks):
            if ti not in used_t:
                tr.missed += 1
                if tr.missed > self.hold_frames:
                    continue
            survivors.append(tr)
        for fi in range(len(faces)):
            if fi not in used_f:
                survivors.append(self._new_track(faces[fi]))
        self._tracks = survivors

        out = []
        for tr in self._tracks:
            tr.pose_f.min_cutoff, tr.pose_f.beta = pmc, pb
            tr.shape_f.min_cutoff, tr.shape_f.beta, tr.shape_f.d_cutoff = smc, sb, sd
            if tr.missed == 0:
                sf = self._stabilise(tr, tr.face, t)
                tr.last_output = sf
            else:
                sf = tr.last_output
                if sf is None:
                    continue
            sf.presence = min(1.0, tr.hits / float(self.FADE_IN_FRAMES))
            out.append(sf)
        out.sort(key=lambda x: x.area, reverse=True)
        return out
