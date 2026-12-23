"""Optical flow between two of the camera's aligned face crops.

Shared by everything that carries something made for an earlier frame onto the
current one: the enhancer's detail layer (enhance.py), the generated face in
motion-compensated mode (motion.py) and the remembered eyes (eyes.py).
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

FLOW_RES = 128         # optical flow runs on the camera face crop at this size
# Moving a picture by a fraction of a pixel (resampling) softens its fine
# detail, so tiny motion is left alone. Measured on a synthetic talking head.
FLOW_DEADZONE = 0.25   # flow shorter than this (px at FLOW_RES) counts as no motion

_GY, _GX = np.mgrid[0:FLOW_RES, 0:FLOW_RES].astype(np.float32)
_grids: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_local = threading.local()


def flow_grey(crop: np.ndarray) -> np.ndarray:
    """Aligned camera face crop (any size) -> FLOW_RES grey uint8."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if g.shape[0] != FLOW_RES:
        g = cv2.resize(g, (FLOW_RES, FLOW_RES), interpolation=cv2.INTER_AREA)
    return g


def soft(grey: np.ndarray) -> np.ndarray:
    """Blurred float32 copy, for mismatch tests that ignore camera noise."""
    return cv2.GaussianBlur(grey, (5, 5), 0).astype(np.float32)


def follow(grey_now: np.ndarray, soft_now: np.ndarray,
           grey_then: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(flow, mismatch): where each pixel of the current frame was in the old
    one, and the grey-level difference that is left after following it."""
    dis = getattr(_local, "dis", None)
    if dis is None:
        dis = _local.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow = dis.calc(grey_now, grey_then, None)
    if FLOW_DEADZONE > 0:
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        flow *= (np.maximum(mag - FLOW_DEADZONE, 0.0) / np.maximum(mag, 1e-6))[..., None]
    then = soft(cv2.remap(grey_then, _GX + flow[..., 0], _GY + flow[..., 1], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE))
    return flow, cv2.GaussianBlur(np.abs(then - soft_now), (7, 7), 0)


def move(img: np.ndarray, flow: np.ndarray, scale: float, interp: int,
         border: int = cv2.BORDER_REPLICATE) -> np.ndarray:
    """``img`` moved along ``flow`` (any part of the FLOW_RES field that covers
    the same area); ``scale``: pixels of ``img`` per flow pixel."""
    if not flow.any():
        return img             # no motion: no resampling at all
    h, w = img.shape[:2]
    n = max(h, w)
    grid = _grids.get(n)
    if grid is None:
        gy, gx = np.mgrid[0:n, 0:n].astype(np.float32)
        grid = _grids[n] = (gx, gy)
    bx, by = cv2.split(cv2.resize(flow * scale, (w, h), interpolation=cv2.INTER_LINEAR))
    return cv2.remap(img, grid[0][:h, :w] + bx, grid[1][:h, :w] + by, interp, borderMode=border)
