"""Geometric helpers: similarity transforms and canonical face templates."""

from __future__ import annotations

import numpy as np

# ArcFace 112x112 five-point template (eyes, nose tip, mouth corners).
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

# FFHQ 512x512 template used by GFPGAN / facexlib.
FFHQ_512 = np.array(
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
     [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float32)


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (rotation, uniform scale, translation)
    mapping ``src`` points onto ``dst`` points. Returns a 2x3 matrix."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n, dim = src.shape
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_d = src - src_mean
    dst_d = dst - dst_mean
    a = dst_d.T @ src_d / n
    d = np.ones(dim)
    if np.linalg.det(a) < 0:
        d[dim - 1] = -1
    u, s, vt = np.linalg.svd(a)
    r = u @ np.diag(d) @ vt
    var = src_d.var(axis=0).sum()
    scale = (s @ d) / var if var > 1e-12 else 1.0
    t = dst_mean - scale * (r @ src_mean)
    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = scale * r
    m[:, 2] = t
    return m.astype(np.float32)


def arcface_template(size: int) -> np.ndarray:
    """ArcFace template scaled for an aligned crop of ``size`` pixels
    (matches insightface.utils.face_align.estimate_norm)."""
    if size % 112 == 0:
        ratio, diff_x = size / 112.0, 0.0
    else:
        ratio, diff_x = size / 128.0, 8.0 * size / 128.0
    dst = ARCFACE_DST * ratio
    dst[:, 0] += diff_x
    return dst


def estimate_norm(kps: np.ndarray, size: int) -> np.ndarray:
    return umeyama(kps, arcface_template(size))


def transform_points(pts: np.ndarray, m: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    return pts @ m[:, :2].T + m[:, 2]


def scale_affine(m: np.ndarray, factor: float) -> np.ndarray:
    """Affine that maps to a crop ``factor`` times larger than ``m`` does."""
    return (m * factor).astype(np.float32)
