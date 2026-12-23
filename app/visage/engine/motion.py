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
* the eyes are the exception: a blink is over before the next result arrives,
  so they are held, with the eyes of an earlier result that look like the
  current frame (eyes.py), and the camera's own eyes never flash up;
* when the two crops no longer show the same view of the face, the result is
  dropped until the swap network delivers a new one.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .eyes import EYES, EyeMemory, eye_mean, eye_region
from .flow import FLOW_RES, flow_grey, follow, move, soft

ERR_FLOOR = 3.0     # mismatch (grey levels) that is only camera noise: face kept in full
ERR_SCALE = 8.0     # mismatch above the floor at which the face drops to 1/e
SCENE_CUT = 18.0    # mean mismatch over the crop: a different view of the face (~40° turn)
FULL_BELOW = 0.98   # validity above this everywhere counts as "fully valid"

HOLD_FROM = 0.45    # the eyes are held when the skin around them is at least this valid...
HOLD_FULL = 0.70    # ...and completely from here (a hand over the eyes makes it drop)


def aligned_grey(frame: np.ndarray, m_frame_to_crop: np.ndarray, size: int) -> np.ndarray:
    """The camera's aligned face crop for this alignment, as flow_grey gives it."""
    crop = cv2.warpAffine(frame, m_frame_to_crop, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    return flow_grey(crop)


def carry_face(crop: np.ndarray, grey_then: np.ndarray, grey_now: np.ndarray,
               eyes: Optional[EyeMemory] = None, tid: int = 0, key: tuple = (),
               made: float = 0.0, now: float = 0.0,
               ) -> Optional[tuple[np.ndarray, Optional[np.ndarray]]]:
    """Move a generated face (aligned, any size) made for the frame whose
    aligned camera crop was ``grey_then`` to the frame showing ``grey_now``.

    ``eyes``: the eyes of earlier results of this face (``tid``, ``key``);
    ``made``: when this one was made. With it the eyes are held through blinks.

    Returns ``(face, validity)``: validity is a FLOW_RES float32 map (1 = the
    carried face is right there, 0 = it is not) or None when it is valid
    everywhere. Returns None when the face cannot be carried at all."""
    if grey_then is None or grey_then.shape != grey_now.shape:
        return None
    then_soft = soft(grey_then)
    if eyes is not None:
        eyes.remember(tid, crop, grey_then, then_soft, key, made)
    if np.array_equal(grey_then, grey_now):
        return crop, None
    now_soft = soft(grey_now)
    flow, err = follow(grey_now, now_soft, grey_then)
    if float(err.mean()) > SCENE_CUT:
        return None
    valid = _validity(err)
    moved = move(crop, flow, crop.shape[0] / float(FLOW_RES), cv2.INTER_LINEAR)
    if eyes is not None and float(valid[EYES.part].min()) < FULL_BELOW:
        eye_err = eye_mean(err[EYES.part])
        fit = eyes.fit(tid, key, now, grey_now, now_soft, then_soft, made, eye_err)
        moved, valid = _hold_eyes(crop, moved, valid, fit)
    if float(valid.min()) >= FULL_BELOW:
        return moved, None
    return moved, valid


def _validity(err: np.ndarray) -> np.ndarray:
    return np.exp(-np.maximum(err - ERR_FLOOR, 0.0) / ERR_SCALE).astype(np.float32)


def _hold_eyes(crop: np.ndarray, moved: np.ndarray, valid: np.ndarray,
               fit) -> tuple[np.ndarray, np.ndarray]:
    """Generated eyes on every frame of a blink, instead of the camera's."""
    region = eye_region(crop.shape[0])
    if region is None:
        return moved, valid
    v = valid[EYES.part]
    ring = 1.0 - EYES.mask
    around = float((v * ring).sum() / ring.sum())
    hold = min(1.0, max(0.0, (around - HOLD_FROM) / (HOLD_FULL - HOLD_FROM)))
    if hold <= 0.0:
        return moved, valid

    size = region.mask.shape[::-1]

    def settle(still, shifted, trust):
        # where the flow is wrong, it must not bend the iris: use the eyes unmoved
        a = cv2.resize(trust, size, interpolation=cv2.INTER_LINEAR)
        return cv2.blendLinear(shifted, still, a, 1.0 - a)

    here = moved[region.part]
    held = settle(crop[region.part], here, v)
    if fit is not None:
        share = np.full(size[::-1], fit.share * fit.fade, np.float32)
        held = cv2.blendLinear(settle(fit.patch, fit.moved, _validity(fit.err)), held,
                               share, 1.0 - share)
    m = region.mask * hold
    moved = moved.copy()               # never the stored result itself
    moved[region.part] = cv2.blendLinear(held, here, m, 1.0 - m)
    valid = valid.copy()
    valid[EYES.part] = v + (1.0 - v) * EYES.mask * hold
    return moved, valid
