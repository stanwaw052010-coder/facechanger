"""Thin wrappers around the ONNX networks: landmarks, ArcFace, inswapper, GFPGAN."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .align import estimate_norm, transform_points

log = logging.getLogger(__name__)


class Landmark106:
    """InsightFace 2d106det: 106 dense facial landmarks from a face box."""

    SIZE = 192

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_names = [o.name for o in session.get_outputs()]

    def get(self, img: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
        scale = self.SIZE / (max(w, h) * 1.5)
        m = np.array([[scale, 0.0, self.SIZE / 2.0 - cx * scale],
                      [0.0, scale, self.SIZE / 2.0 - cy * scale]], dtype=np.float32)
        crop = cv2.warpAffine(img, m, (self.SIZE, self.SIZE), borderValue=0.0)
        # The network normalises internally (Sub/Mul nodes): raw RGB input.
        blob = cv2.dnn.blobFromImage(crop, 1.0, (self.SIZE, self.SIZE), (0, 0, 0), swapRB=True)
        pred = self.session.run(self.output_names, {self.input_name: blob})[0][0]
        pred = pred.reshape(-1, 2)[-106:]
        pred = (pred + 1.0) * (self.SIZE // 2)
        return transform_points(pred, cv2.invertAffineTransform(m))


class ArcFace:
    """w600k_r50 identity encoder. Produces an L2-normalised 512-d embedding."""

    SIZE = 112

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_names = [o.name for o in session.get_outputs()]

    @classmethod
    def align(cls, img: np.ndarray, kps: np.ndarray) -> np.ndarray:
        m = estimate_norm(kps, cls.SIZE)
        return cv2.warpAffine(img, m, (cls.SIZE, cls.SIZE), borderValue=0.0)

    def embed(self, img: np.ndarray, kps: np.ndarray) -> np.ndarray:
        return self.embed_aligned(self.align(img, kps))

    def embed_aligned(self, crop: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (self.SIZE, self.SIZE),
                                     (127.5, 127.5, 127.5), swapRB=True)
        emb = self.session.run(self.output_names, {self.input_name: blob})[0][0]
        return (emb / (np.linalg.norm(emb) + 1e-12)).astype(np.float32)


def load_emap(model_path: Path) -> np.ndarray:
    """inswapper's identity projection matrix is the graph's last initializer.
    Reading a 500 MB protobuf is slow, so the matrix is cached as .npy."""
    cache = model_path.with_suffix(".emap.npy")
    if cache.is_file():
        try:
            emap = np.load(cache)
            if emap.shape == (512, 512):
                return emap.astype(np.float32)
        except Exception:
            pass
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(model_path), load_external_data=False)
    emap = numpy_helper.to_array(model.graph.initializer[-1]).astype(np.float32)
    del model
    if emap.shape != (512, 512):
        raise RuntimeError(f"Unexpected inswapper embedding map shape {emap.shape}")
    try:
        np.save(cache, emap)
    except OSError:
        log.warning("Could not cache emap next to %s", model_path)
    return emap


class InSwapper:
    """InsightFace inswapper_128: regenerates an aligned 128x128 face crop with
    the identity of a source embedding while keeping the target's pose,
    expression and lighting."""

    SIZE = 128

    def __init__(self, session, model_path: Path):
        self.session = session
        inputs = session.get_inputs()
        self.target_name = inputs[0].name
        self.source_name = inputs[1].name
        self.output_names = [o.name for o in session.get_outputs()]
        self.input_dtype = np.float16 if "float16" in inputs[0].type else np.float32
        self.emap = load_emap(model_path)

    def latent(self, normed_embedding: np.ndarray) -> np.ndarray:
        lat = normed_embedding.reshape(1, -1).astype(np.float32) @ self.emap
        lat /= np.linalg.norm(lat) + 1e-12
        return lat.astype(self.input_dtype)

    def run_batch(self, crops: list[np.ndarray], latent: np.ndarray) -> list[np.ndarray]:
        """``crops``: aligned BGR uint8 128x128 images. Returns BGR uint8 outputs."""
        outs = []
        for crop in crops:
            blob = cv2.dnn.blobFromImage(crop, 1.0 / 255.0, (self.SIZE, self.SIZE),
                                         (0.0, 0.0, 0.0), swapRB=True).astype(self.input_dtype)
            pred = self.session.run(self.output_names,
                                    {self.target_name: blob, self.source_name: latent})[0][0]
            img = np.clip(pred.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
            outs.append(np.ascontiguousarray(img[:, :, ::-1]))
        return outs

    def swap(self, frame: np.ndarray, kps: np.ndarray, latent: np.ndarray,
             boost: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Swap the face described by ``kps``.

        ``boost`` = 1 runs at the native 128 px. ``boost`` = 2 aligns a 256 px
        crop, splits it into four interleaved 128 px sub-images, swaps each and
        re-interleaves them, giving a sharper 256 px result for 4x the compute.

        Returns (swapped_crop, original_crop, M) where M maps frame -> crop.
        """
        size = self.SIZE * boost
        m = estimate_norm(kps, size)
        orig = cv2.warpAffine(frame, m, (size, size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        if boost == 1:
            out = self.run_batch([orig], latent)[0]
        else:
            b = boost
            tiles = orig.reshape(self.SIZE, b, self.SIZE, b, 3).transpose(1, 3, 0, 2, 4)
            tiles = tiles.reshape(b * b, self.SIZE, self.SIZE, 3)
            outs = self.run_batch([np.ascontiguousarray(t) for t in tiles], latent)
            out = np.stack(outs).reshape(b, b, self.SIZE, self.SIZE, 3)
            out = np.ascontiguousarray(out.transpose(2, 0, 3, 1, 4).reshape(size, size, 3))
        return out, orig, m


class GFPGAN:
    """GFPGAN v1.4 face restoration on a 512x512 FFHQ-aligned crop."""

    SIZE = 512

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_names = [o.name for o in session.get_outputs()]

    def enhance_aligned(self, crop: np.ndarray) -> np.ndarray:
        """Restore a BGR uint8 512x512 FFHQ-aligned face."""
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (self.SIZE, self.SIZE),
                                     (127.5, 127.5, 127.5), swapRB=True)
        pred = self.session.run(self.output_names, {self.input_name: blob})[0][0]
        pred = np.clip((pred.transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(pred[:, :, ::-1])
