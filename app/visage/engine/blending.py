"""Seamless compositing of a generated face back into the camera frame.

Everything expensive happens in *aligned face space* (a fixed-size crop where
the face is upright and normalised), so the cost does not grow with the
on-screen face size:

* masks are rasterised at MASK_RES from the tracked 106 landmarks,
* colour statistics are matched in Lab space inside the face region,
* only the face's bounding region of the frame is warped and blended.
"""

from __future__ import annotations

import cv2
import numpy as np

from .align import arcface_template, transform_points

MASK_RES = 256

# 2d106 landmark groups (see InsightFace alignment/coordinate_reg).
CONTOUR = np.arange(0, 33)
BROW_L = np.arange(43, 52)
BROW_R = np.arange(97, 106)
MOUTH = np.arange(52, 72)
EYES = np.concatenate([np.arange(33, 43), np.arange(87, 97)])

_box_cache: dict[tuple, np.ndarray] = {}
_ellipse_cache: dict[tuple, np.ndarray] = {}


def box_mask(softness: float) -> np.ndarray:
    """Soft square mask that fades out before the crop border."""
    key = (round(softness, 2),)
    m = _box_cache.get(key)
    if m is None:
        r = MASK_RES
        pad = int(r * (0.03 + 0.05 * softness))
        m = np.zeros((r, r), np.float32)
        m[pad:r - pad, pad:r - pad] = 1.0
        sigma = r * (0.015 + 0.035 * softness)
        m = cv2.GaussianBlur(m, (0, 0), sigma)
        _box_cache[key] = m
    return m


def template_face_mask(softness: float) -> np.ndarray:
    """Fallback face-shaped mask in aligned space (no landmarks needed)."""
    key = (round(softness, 2),)
    m = _ellipse_cache.get(key)
    if m is None:
        r = MASK_RES
        t = arcface_template(r)
        cx = float(t[:, 0].mean())
        m = np.zeros((r, r), np.float32)
        cv2.ellipse(m, (int(cx), int(r * 0.52)), (int(r * 0.40), int(r * 0.50)), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), r * (0.02 + 0.03 * softness))
        m *= box_mask(softness)
        _ellipse_cache[key] = m
    return m


def landmark_face_mask(lmk_aligned: np.ndarray, softness: float,
                       mouth: float = 0.0) -> np.ndarray:
    """Face mask from 106 landmarks already transformed into MASK_RES space.

    The eyebrow points are pushed upward to include the forehead. ``mouth`` > 0
    cuts the mouth out of the mask so the user's real mouth (teeth, tongue)
    shows through, which looks more natural while talking.
    """
    r = MASK_RES
    pts = lmk_aligned.astype(np.float32)
    contour = pts[CONTOUR]
    brows = np.concatenate([pts[BROW_L], pts[BROW_R]])
    chin_y = float(contour[:, 1].max())
    brow_y = float(brows[:, 1].mean())
    lift = 0.30 * max(chin_y - brow_y, 1.0)
    forehead = brows.copy()
    forehead[:, 1] -= lift
    hull = cv2.convexHull(np.concatenate([contour, brows, forehead]).astype(np.int32))
    m = np.zeros((r, r), np.float32)
    cv2.fillConvexPoly(m, hull, 1.0, lineType=cv2.LINE_AA)
    erode = int(r * (0.01 + 0.02 * softness))
    if erode > 0:
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode + 1, 2 * erode + 1)))
    m = cv2.GaussianBlur(m, (0, 0), r * (0.012 + 0.03 * softness))
    m *= box_mask(softness)
    if mouth > 0:
        m *= 1.0 - np.clip(mouth_mask(pts) * mouth, 0.0, 1.0)
    return m


def hair_gate(cam_aligned: np.ndarray, lmk_aligned: np.ndarray) -> np.ndarray:
    """Weight (MASK_RES x MASK_RES) that keeps hair lying on the forehead out
    of the face mask: 1 = swap here, toward 0 above the brows where the camera
    shows something that is not skin.

    The swap network redraws everything inside the mask at 128 px, so a fringe
    across the forehead came out as a soft dark smear. The real hair is left
    as it is instead. Skin colour and smoothness are learned per frame from
    the cheeks and nose of the same crop, so lighting and skin tone don't
    matter. A forehead lit brighter than the cheeks is still skin; a wrinkled
    or shadowed one may show the camera's own forehead, which gives nobody
    away.

    ``cam_aligned``: the camera's aligned face crop at MASK_RES (BGR uint8);
    ``lmk_aligned``: the 106 landmarks in the same space."""
    r = MASK_RES
    gate = np.ones((r, r), np.float32)
    # Only above the brows: eyes, brows and everything below stay swapped.
    brow_y = float(np.concatenate([lmk_aligned[BROW_L], lmk_aligned[BROW_R]])[:, 1].min())
    top = brow_y - 0.03 * r            # the gate fades out here
    sigma = r * 0.012
    y_end = int(min(r, top + 3.0 * sigma + 3))
    if top <= 0 or y_end <= 0:
        return gate
    # Skin colour and smoothness of the cheeks and nose between the eyes and
    # the mouth (fixed in aligned space).
    y0, y1, x0, x1 = int(0.55 * r), int(0.74 * r), int(0.33 * r), int(0.67 * r)
    ref_lab = cv2.cvtColor(cam_aligned[y0 - 2:y1 + 2, x0 - 2:x1 + 2],
                           cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = ref_lab[2:-2, 2:-2].reshape(-1, 3)
    med = np.median(ref, axis=0)
    mad = np.median(np.abs(ref - med), axis=0) * 1.4826
    tol = np.maximum(3.0 * mad, (12.0, 6.0, 6.0)).astype(np.float32)
    tex_ref = float(np.median(_texture(ref_lab[..., 0])[2:-2, 2:-2]))

    lab = cv2.cvtColor(cam_aligned[:y_end], cv2.COLOR_BGR2LAB).astype(np.float32)
    d = (lab - med) / tol
    dl = d[..., 0]
    np.multiply(dl, 0.5, out=dl, where=dl > 0)   # brighter than the cheeks: still skin
    colour = np.clip(np.sqrt((d * d).sum(axis=2)) - 1.0, 0.0, 1.0)
    # Hair is a pattern of strands, skin is smooth.
    strands = np.clip((_texture(lab[..., 0]) - 2.5 * tex_ref - 2.0) / 6.0, 0.0, 1.0)
    not_skin = np.maximum(colour, strands)
    not_skin = cv2.morphologyEx(not_skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    not_skin = cv2.GaussianBlur(not_skin, (0, 0), sigma)
    y = np.arange(y_end, dtype=np.float32)[:, None]
    band = np.clip((top - y) / (0.06 * r), 0.0, 1.0)
    gate[:y_end] = 1.0 - band * not_skin
    return gate


def _texture(L: np.ndarray) -> np.ndarray:
    """Local standard deviation of brightness in a 5x5 window."""
    mu = cv2.blur(L, (5, 5))
    return np.sqrt(np.maximum(cv2.blur(L * L, (5, 5)) - mu * mu, 0.0))


def mouth_mask(lmk_aligned: np.ndarray) -> np.ndarray:
    r = MASK_RES
    mm = np.zeros((r, r), np.float32)
    cv2.fillConvexPoly(mm, cv2.convexHull(lmk_aligned[MOUTH].astype(np.int32)), 1.0,
                       lineType=cv2.LINE_AA)
    d = max(1, int(r * 0.015))
    mm = cv2.dilate(mm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
    return cv2.GaussianBlur(mm, (0, 0), r * 0.012)


def build_mask(face_landmarks: np.ndarray | None, m_frame_to_crop: np.ndarray, crop_size: int,
               softness: float, mouth: float, precise: bool = True) -> np.ndarray:
    """Mask (MASK_RES x MASK_RES) for a crop whose alignment is ``m_frame_to_crop``."""
    if face_landmarks is None:
        return template_face_mask(softness)
    m_r = m_frame_to_crop * (MASK_RES / float(crop_size))
    lmk = transform_points(face_landmarks, m_r)
    if precise:
        return landmark_face_mask(lmk, softness, mouth)
    m = template_face_mask(softness)
    if mouth > 0:
        m = m * (1.0 - np.clip(mouth_mask(lmk) * mouth, 0.0, 1.0))
    return m


def color_stats(swapped: np.ndarray, original: np.ndarray, mask: np.ndarray):
    """Lab mean / standard deviation of the generated and the camera face
    inside the face mask: (mu_s, sd_s, mu_o, sd_o), or None if too small."""
    small = 64
    m_small = cv2.resize(mask, (small, small), interpolation=cv2.INTER_AREA) > 0.6
    if m_small.sum() < 50:
        return None
    s_lab = cv2.cvtColor(cv2.resize(swapped, (small, small), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2LAB).astype(np.float32)[m_small]
    o_lab = cv2.cvtColor(cv2.resize(original, (small, small), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2LAB).astype(np.float32)[m_small]
    return s_lab.mean(0), s_lab.std(0) + 1e-3, o_lab.mean(0), o_lab.std(0) + 1e-3


def apply_color(swapped: np.ndarray, stats, strength: float) -> np.ndarray:
    """Match mean / contrast of the generated face to the camera face in Lab."""
    if strength <= 0.0 or stats is None:
        return swapped
    mu_s, sd_s, mu_o, sd_o = stats
    k = np.clip(sd_o / sd_s, 0.75, 1.33)
    k = 1.0 + (k - 1.0) * strength
    shift = (mu_o - mu_s) * strength
    lab = cv2.cvtColor(swapped, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = (lab - mu_s) * k + mu_s + shift
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def color_match(swapped: np.ndarray, original: np.ndarray, mask: np.ndarray,
                strength: float) -> np.ndarray:
    """One-frame colour match (no temporal smoothing)."""
    if strength <= 0.0:
        return swapped
    return apply_color(swapped, color_stats(swapped, original, mask), strength)


def cover(img: np.ndarray, cells: int = 10) -> np.ndarray:
    """Coarse, blurred copy of ``img``: shapes and colours stay, a face in it
    is not recognisable."""
    h, w = img.shape[:2]
    cw = max(2, int(cells))
    ch = max(2, int(round(cw * h / float(max(w, 1)))))
    small = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
    # Blur at 8 px per cell, then stretch: same look as blurring at full
    # size, at a fraction of the cost.
    mid = cv2.resize(small, (cw * 8, ch * 8), interpolation=cv2.INTER_LINEAR)
    mid = cv2.GaussianBlur(mid, (0, 0), 8.0 / 2.5)
    return cv2.resize(mid, (w, h), interpolation=cv2.INTER_LINEAR)


def paste_back(frame: np.ndarray, crop: np.ndarray, mask: np.ndarray,
               m_frame_to_crop: np.ndarray, opacity: float, sharpen: float = 0.0,
               gap: np.ndarray | None = None) -> None:
    """Warp ``crop`` back into ``frame`` (in place), blending with ``mask``.

    ``gap`` (MASK_RES, like ``mask``): face area the crop does not cover right
    now. It is filled with a coarse blur of the frame first, so the real face
    does not show there.

    Only the region of the frame covered by the crop is touched.
    """
    if opacity <= 0.0:
        return
    h, w = frame.shape[:2]
    size = crop.shape[0]
    im = cv2.invertAffineTransform(m_frame_to_crop)
    corners = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    pts = transform_points(corners, im)
    x0 = max(int(np.floor(pts[:, 0].min())) - 1, 0)
    y0 = max(int(np.floor(pts[:, 1].min())) - 1, 0)
    x1 = min(int(np.ceil(pts[:, 0].max())) + 1, w)
    y1 = min(int(np.ceil(pts[:, 1].max())) + 1, h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    rw, rh = x1 - x0, y1 - y0
    im_roi = im.copy()
    im_roi[:, 2] -= (x0, y0)
    fake = cv2.warpAffine(crop, im_roi, (rw, rh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    m_mask = m_frame_to_crop * (MASK_RES / float(size))
    im_mask = cv2.invertAffineTransform(m_mask)
    im_mask[:, 2] -= (x0, y0)
    alpha = cv2.warpAffine(mask, im_mask, (rw, rh), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    if sharpen > 0.0:
        upscale = rw / float(size)
        sigma = max(0.8, 1.2 * upscale)
        blur = cv2.GaussianBlur(fake, (0, 0), sigma)
        fake = cv2.addWeighted(fake, 1.0 + sharpen, blur, -sharpen, 0)
    if opacity < 1.0:
        alpha *= opacity
    roi = frame[y0:y1, x0:x1]
    if gap is not None:
        a_gap = cv2.warpAffine(gap, im_mask, (rw, rh), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        if opacity < 1.0:
            a_gap *= opacity
        if float(a_gap.max()) > 0.02:
            # the region spans the aligned crop: ~9 cells across the face, so
            # it is unrecognisable but keeps the face's colours
            roi = cv2.blendLinear(cover(roi, 11), roi, a_gap, 1.0 - a_gap)
    frame[y0:y1, x0:x1] = cv2.blendLinear(fake, roi, alpha, 1.0 - alpha)
