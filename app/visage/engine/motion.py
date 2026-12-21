"""Carrying a generated face to a later frame (motion-compensated mode).

In motion-compensated mode the swap network runs a few times per second and
every video frame reuses its newest result. The result lives in aligned face
space, so moving, tilting and scaling the head is compensated exactly by the
alignment. Turning the head (yaw, pitch) and changing expression are not:
re-projected as is, a face made while looking at the camera would be pasted
frontal onto a head seen in profile, together with whatever background,
neck or hair the old crop held where the new face mask now lies.

So the old result is carried like the enhancer's detail layer (enhance.py):

* optical flow between the camera's aligned face crop of the frame the face
  was made from and of the current frame moves the generated face along
  (speech, blinks, small turns);
* where the flow cannot explain the current frame (the head turned further,
  teeth appeared, a hand came in) the generated face fades out there;
* when the two crops no longer show the same view of the face, the result is
  dropped until the swap network delivers a new one.
"""

from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np

from .enhance import FLOW_DEADZONE, FLOW_RES, flow_grey

ERR_FLOOR = 3.0     # mismatch (grey levels) that is only camera noise: face kept in full
ERR_SCALE = 8.0     # mismatch above the floor at which the face drops to 1/e
SCENE_CUT = 18.0    # mean mismatch over the crop: a different view of the face (~40° turn)
FULL_BELOW = 0.98   # validity above this everywhere counts as "fully valid"

_local = threading.local()
_grids: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _dis():
    dis = getattr(_local, "dis", None)
    if dis is None:
        dis = _local.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    return dis


def _grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    g = _grids.get(n)
    if g is None:
        gy, gx = np.mgrid[0:n, 0:n].astype(np.float32)
        g = _grids[n] = (gx, gy)
    return g


def _soft(g: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)


def aligned_grey(frame: np.ndarray, m_frame_to_crop: np.ndarray, size: int) -> np.ndarray:
    """The camera's aligned face crop for this alignment, as flow_grey gives it."""
    crop = cv2.warpAffine(frame, m_frame_to_crop, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    return flow_grey(crop)


def carry_face(crop: np.ndarray, grey_then: np.ndarray,
               grey_now: np.ndarray) -> Optional[tuple[np.ndarray, Optional[np.ndarray]]]:
    """Move a generated face (aligned, any size) made for the frame whose
    aligned camera crop was ``grey_then`` to the frame showing ``grey_now``.

    Returns ``(face, validity)``: validity is a FLOW_RES float32 map (1 = the
    carried face is right there, 0 = it is not) or None when it is valid
    everywhere. Returns None when the face cannot be carried at all."""
    if grey_then is None or grey_then.shape != grey_now.shape:
        return None
    if np.array_equal(grey_then, grey_now):
        return crop, None
    gx, gy = _grid(FLOW_RES)
    # where each pixel of the current frame was in the old one
    flow = _dis().calc(grey_now, grey_then, None)
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    flow *= (np.maximum(mag - FLOW_DEADZONE, 0.0) / np.maximum(mag, 1e-6))[..., None]
    then = _soft(cv2.remap(grey_then, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE))
    err = cv2.GaussianBlur(np.abs(then - _soft(grey_now)), (7, 7), 0)
    if float(err.mean()) > SCENE_CUT:
        return None
    valid = np.exp(-np.maximum(err - ERR_FLOOR, 0.0) / ERR_SCALE).astype(np.float32)
    if flow.any():
        n = crop.shape[0]
        bx, by = cv2.split(cv2.resize(flow * (n / float(FLOW_RES)), (n, n),
                                      interpolation=cv2.INTER_LINEAR))
        ox, oy = _grid(n)
        crop = cv2.remap(crop, ox + bx, oy + by, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    if float(valid.min()) >= FULL_BELOW:
        return crop, None
    return crop, valid
