"""A face in 64 bytes: python face64.py encode face.jpg
                       python face64.py decode CODE target.jpg result.jpg

``encode`` prints an 86-character code of the face in the photo.
``decode`` draws the face from a code onto the face in ``target.jpg``.

The swap model never sees the reference photo. It gets 512 numbers (2048 bytes)
made from it. One bit per number, its sign, is enough to keep the face
recognisable - if the numbers are rounded after the model's own matrix
(``emap``), not before it. Before it, the rounding error lands in directions
that real faces hardly use and that the matrix amplifies up to 20 times.

Use it only with faces whose owners agreed: a code is a face, not a random string.
"""

from __future__ import annotations

import base64
import binascii
import sys

import cv2
import numpy as np

from visage.engine.networks import load_emap
from visage.engine.paths import models_dir
from visage.engine.pipeline import FaceSwapPipeline, ReferenceAnalyzer, SwapSettings
from visage.engine.recorder import draw_disclosure


def pack(latent: np.ndarray) -> str:
    """512 numbers -> 512 signs -> 64 bytes -> 86 characters."""
    return base64.urlsafe_b64encode(np.packbits(latent.ravel() > 0).tobytes()).decode().rstrip("=")


def unpack(code: str) -> np.ndarray:
    try:
        raw = base64.b64decode(code.strip() + "==", altchars=b"-_", validate=True)
    except (binascii.Error, ValueError):
        raw = b""
    if len(raw) != 64:
        raise SystemExit("This is not a face code: it must be 86 characters long.")
    signs = np.unpackbits(np.frombuffer(raw, np.uint8)).astype(np.float32) * 2 - 1
    return (signs / np.linalg.norm(signs)).reshape(1, -1)


def load(path: str) -> tuple[np.ndarray, int]:
    """The picture with a margin: the detector misses faces that fill the frame."""
    try:
        img = ReferenceAnalyzer.load_image(path)
    except (OSError, ValueError):
        raise SystemExit(f"Cannot open {path} as a picture.")
    pad = int(max(img.shape[:2]) * 0.4)
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE), pad


def encode(photo: str) -> str:
    img, _ = load(photo)
    faces = ReferenceAnalyzer().analyze(img)
    if not faces:
        raise SystemExit(f"No face found in {photo}.")
    face = max(faces, key=lambda f: float(np.prod(f.bbox[2:4] - f.bbox[:2])))
    emap = load_emap(models_dir() / FaceSwapPipeline.pick_swapper(models_dir(), "cpu"))
    return pack(face.embedding @ emap)


def decode(code: str, target: str, result: str) -> None:
    latent = unpack(code)
    img, pad = load(target)
    pipe = FaceSwapPipeline("cpu")
    settings = SwapSettings(face_shield=False)
    faces = pipe.analyze(img, settings, 0.0)
    if not faces:
        raise SystemExit(f"No face found in {target}.")
    face = max(faces, key=lambda f: float(np.prod(f.bbox[2:4] - f.bbox[:2])))
    face.presence = 1.0    # a still picture: no fade-in
    pipe._source = (latent.astype(pipe.swapper.input_dtype), 1)    # instead of a photo
    out = img.copy()
    pipe.composite(img, face, pipe.generate(img, face, settings, 0.0), settings, out, 0.0)
    out = draw_disclosure(out[pad:-pad, pad:-pad].copy())
    ok, data = cv2.imencode(".png" if result.lower().endswith(".png") else ".jpg", out)
    if not ok:
        raise SystemExit(f"Cannot save {result}.")
    data.tofile(result)


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "encode":
        print(encode(args[1]))
    elif len(args) == 4 and args[0] == "decode":
        decode(*args[1:])
        print(f"Saved {args[3]}")
    else:
        raise SystemExit(__doc__)
