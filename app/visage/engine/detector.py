"""SCRFD face detector (InsightFace det_10g.onnx) with 5-point landmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


@dataclass
class Face:
    bbox: np.ndarray                 # (4,) x1, y1, x2, y2 in frame pixels
    score: float
    kps: np.ndarray                  # (5, 2) eyes, nose, mouth corners
    landmarks: Optional[np.ndarray] = None   # (106, 2) when computed
    embedding: Optional[np.ndarray] = None   # (512,) L2-normalised identity
    track_id: int = -1
    presence: float = 1.0            # 0..1 fade-in factor from the tracker
    extra: dict = field(default_factory=dict)

    @property
    def area(self) -> float:
        return float(max(0.0, self.bbox[2] - self.bbox[0]) * max(0.0, self.bbox[3] - self.bbox[1]))

    @property
    def size(self) -> float:
        return float(np.sqrt(max(self.area, 1.0)))


def _nms(dets: np.ndarray, thresh: float) -> list[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class SCRFD:
    """Post-processing follows insightface/model_zoo/scrfd.py."""

    def __init__(self, session):
        self.session = session
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        self.output_names = [o.name for o in session.get_outputs()]
        n = len(self.output_names)
        self.use_kps = n in (9, 15)
        self.fmc = 3 if n in (6, 9) else 5
        self.strides = [8, 16, 32] if self.fmc == 3 else [8, 16, 32, 64, 128]
        self.num_anchors = 2 if self.fmc == 3 else 1
        self.mean, self.std = 127.5, 128.0
        self._centers: dict[tuple, np.ndarray] = {}
        self._canvas: dict[tuple, np.ndarray] = {}

    def _anchor_centers(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        c = self._centers.get(key)
        if c is None:
            c = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            if self.num_anchors > 1:
                c = np.stack([c] * self.num_anchors, axis=1).reshape(-1, 2)
            self._centers[key] = c
        return c

    def detect(self, img: np.ndarray, threshold: float = 0.5, input_size: int = 320,
               max_faces: int = 0, nms_thresh: float = 0.4) -> list[Face]:
        h, w = img.shape[:2]
        size = int(input_size)
        if h > w:
            new_h, new_w = size, max(1, int(round(size * w / h)))
        else:
            new_w, new_h = size, max(1, int(round(size * h / w)))
        det_scale = new_h / h
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = self._canvas.get((size,))
        if canvas is None:
            canvas = np.zeros((size, size, 3), np.uint8)
            self._canvas[(size,)] = canvas
        canvas[:] = 0
        canvas[:new_h, :new_w] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / self.std, (size, size),
                                     (self.mean, self.mean, self.mean), swapRB=True)
        outs = self.session.run(self.output_names, {self.input_name: blob})
        batched = outs[0].ndim == 3

        scores_l, boxes_l, kps_l = [], [], []
        for idx, stride in enumerate(self.strides):
            scores = outs[idx][0] if batched else outs[idx]
            box_pred = (outs[idx + self.fmc][0] if batched else outs[idx + self.fmc])
            pos = np.where(scores[:, 0] >= threshold)[0]
            if pos.size == 0:
                continue
            centers = self._anchor_centers(size // stride, size // stride, stride)[pos]
            d = box_pred[pos] * stride
            boxes = np.stack([centers[:, 0] - d[:, 0], centers[:, 1] - d[:, 1],
                              centers[:, 0] + d[:, 2], centers[:, 1] + d[:, 3]], axis=-1)
            scores_l.append(scores[pos])
            boxes_l.append(boxes)
            if self.use_kps:
                kp = (outs[idx + self.fmc * 2][0] if batched else outs[idx + self.fmc * 2])[pos] * stride
                kp = kp.reshape(-1, 5, 2) + centers[:, None, :]
                kps_l.append(kp)
        if not scores_l:
            return []
        scores = np.vstack(scores_l).ravel()
        boxes = np.vstack(boxes_l) / det_scale
        kpss = np.vstack(kps_l) / det_scale if self.use_kps else None
        order = scores.argsort()[::-1]
        dets = np.hstack([boxes, scores[:, None]]).astype(np.float32)[order]
        keep = _nms(dets, nms_thresh)
        faces = []
        for i in keep:
            kps = kpss[order[i]] if kpss is not None else None
            faces.append(Face(bbox=dets[i, :4].copy(), score=float(dets[i, 4]),
                              kps=kps.astype(np.float32) if kps is not None else None))
        faces.sort(key=lambda f: f.area, reverse=True)
        if max_faces > 0:
            faces = faces[:max_faces]
        return faces
