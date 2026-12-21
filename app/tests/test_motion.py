"""Checks for motion.carry_face (motion-compensated mode), on synthetic images.

Run: python tests/test_motion.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visage.engine.enhance import flow_grey  # noqa: E402
from visage.engine.motion import carry_face  # noqa: E402


def texture(n: int, seed: int) -> np.ndarray:
    """Smooth random colour texture with face-sized blobs and fine detail."""
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n, 3), np.float32)
    for scale, amp in ((8, 90.0), (24, 50.0), (64, 25.0)):
        small = rng.normal(0, 1, (scale, scale, 3)).astype(np.float32)
        img += amp * cv2.resize(small, (n, n), interpolation=cv2.INTER_CUBIC)
    return np.clip(img + 128, 0, 255).astype(np.uint8)


def shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def noisy(img: np.ndarray, rng, sigma: float = 3.0) -> np.ndarray:
    return np.clip(img.astype(np.int16) + rng.normal(0, sigma, img.shape).astype(np.int16),
                   0, 255).astype(np.uint8)


def main() -> int:
    failures = []
    rng = np.random.default_rng(0)
    n = 256
    cam_then = texture(n, 1)              # camera's aligned crop when the face was made
    face = texture(n, 2)                  # the generated face (different content)

    # 1. Same frame: returned untouched, valid everywhere.
    out = carry_face(face, flow_grey(cam_then), flow_grey(cam_then))
    if out is None or out[0] is not face or out[1] is not None:
        failures.append("same frame should be returned as is")

    # 2. Only camera noise: valid (almost) everywhere, face barely changed.
    out = carry_face(face, flow_grey(noisy(cam_then, rng)), flow_grey(noisy(cam_then, rng)))
    if out is None:
        failures.append("noise alone dropped the face")
    else:
        v = 1.0 if out[1] is None else float(out[1].mean())
        d = float(np.abs(out[0].astype(int) - face).mean())
        print(f"noise only: validity {v:.3f}, face change {d:.2f}")
        if v < 0.97 or d > 1.5:
            failures.append(f"noise alone: validity {v:.3f}, change {d:.2f}")

    # 3. Local motion (like speech): the face follows it.
    cam_now = shift(cam_then, 3.0, 2.0)
    out = carry_face(face, flow_grey(cam_then), flow_grey(cam_now))
    if out is None:
        failures.append("small motion dropped the face")
    else:
        want = shift(face, 3.0, 2.0)
        c = slice(32, n - 32)
        err_moved = float(np.abs(out[0][c, c].astype(int) - want[c, c]).mean())
        err_still = float(np.abs(face[c, c].astype(int) - want[c, c]).mean())
        v = 1.0 if out[1] is None else float(out[1][16:-16, 16:-16].mean())
        print(f"shift 3,2 px: error {err_moved:.2f} (unmoved {err_still:.2f}), validity {v:.3f}")
        if not err_moved < 0.5 * err_still or v < 0.9:
            failures.append(f"motion not followed: {err_moved:.2f} vs {err_still:.2f}, v {v:.2f}")

    # 4. New content in one part (teeth, a hand): validity drops there only.
    cam_now = cam_then.copy()
    cam_now[150:220, 80:180] = texture(n, 3)[150:220, 80:180]
    out = carry_face(face, flow_grey(cam_then), flow_grey(cam_now))
    if out is None or out[1] is None:
        failures.append("new content not detected")
    else:
        v = cv2.resize(out[1], (n, n))
        inside, outside = float(v[160:210, 95:165].mean()), float(v[20:100, 20:236].mean())
        print(f"new content: validity inside {inside:.2f}, elsewhere {outside:.2f}")
        if not (inside < 0.35 and outside > 0.9):
            failures.append(f"local change: inside {inside:.2f}, outside {outside:.2f}")

    # 5. A different view altogether (head turned far): dropped.
    out = carry_face(face, flow_grey(cam_then), flow_grey(texture(n, 4)))
    print(f"different view: {'dropped' if out is None else 'kept'}")
    if out is not None:
        failures.append("a different view was not dropped")

    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("ALL MOTION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
