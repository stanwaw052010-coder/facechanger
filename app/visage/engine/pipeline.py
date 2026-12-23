"""The face-swap pipeline: detect -> track -> swap -> (enhance) -> composite."""

from __future__ import annotations

import itertools
import logging
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import providers
from .align import FFHQ_512, estimate_norm, transform_points, umeyama
from .blending import (MASK_RES, apply_color, box_mask, build_mask, color_stats, hair_gate, mouth_mask,
                       paste_back)
from .detector import SCRFD, Face
from .enhance import SIZE as ENHANCE_SIZE, AsyncEnhancer, EnhanceJob, flow_grey
from .identity import FaceMemory
from .models import models_dir
from .networks import GFPGAN, ArcFace, InSwapper, Landmark106
from .shield import conceal_faces, unswapped_weight
from .temporal import FaceHistory
from .tracking import FaceTracker, pick_same_face

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SwapSettings:
    swap_enabled: bool = True
    opacity: float = 1.0            # face blending strength
    det_threshold: float = 0.5      # detection confidence
    det_size: int = 320             # detector input resolution
    precise_mask: bool = True       # landmark-shaped mask instead of an oval
    keep_mouth: bool = False        # show the real mouth (teeth/tongue)
    color_match: float = 0.6        # 0..1 lighting / skin tone matching
    sharpness: float = 0.25         # 0..1 unsharp mask on the pasted face
    edge_softness: float = 0.5      # 0..1 mask feathering
    stability: float = 0.5          # 0..1 temporal smoothing
    swap_all_faces: bool = False
    detail_boost: bool = False      # 256 px swap (4x compute)
    enhance: bool = False           # GFPGAN restoration
    enhance_strength: float = 0.6
    async_swap: bool = False        # motion-compensated mode for slow hardware
    show_overlay: bool = False      # draw tracking landmarks
    face_shield: bool = True        # never let the real face show while swapping
    remember_face: bool = True      # go back to the user after somebody covered them

    def with_(self, **kw) -> "SwapSettings":
        return replace(self, **kw)


@dataclass
class SwapResult:
    crop: np.ndarray        # generated face in ArcFace-aligned space
    size: int               # crop side length
    track_id: int
    created: float
    gen_ms: float = 0.0
    grey: Optional[np.ndarray] = None   # camera's aligned face crop it was made from (flow_grey)
    grey_size: int = 0                  # ...aligned at this size before flow_grey
    source_uid: Optional[int] = None    # reference face it shows


@dataclass
class ReferenceFace:
    uid: int
    source_path: str
    bbox: np.ndarray
    kps: np.ndarray
    score: float
    embedding: np.ndarray
    thumbnail: np.ndarray   # BGR uint8 square crop


_uid = itertools.count(1)


def temporal_strength(stability: float) -> float:
    """How much of the previous generated face steady pixels keep (0..0.75)."""
    return 0.15 + 0.6 * float(np.clip(stability, 0.0, 1.0))


def _compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Affine a∘b (apply b first)."""
    a3 = np.vstack([a, [0, 0, 1]]).astype(np.float64)
    b3 = np.vstack([b, [0, 0, 1]]).astype(np.float64)
    return (a3 @ b3)[:2].astype(np.float32)


def face_thumbnail(img: np.ndarray, bbox: np.ndarray, size: int = 160) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * 1.5
    s = size / side
    m = np.array([[s, 0, size / 2 - cx * s], [0, s, size / 2 - cy * s]], np.float32)
    return cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(30, 30, 34))


class ReferenceAnalyzer:
    """Finds faces in a reference photo and computes identity embeddings.
    Runs on CPU so it never competes with the live pipeline for GPU memory."""

    def __init__(self, root: Optional[Path] = None):
        root = root or models_dir()
        self.detector = SCRFD(providers.create_session(str(root / "det_10g.onnx"), "cpu", "light"))
        self.recognizer = ArcFace(providers.create_session(str(root / "w600k_r50.onnx"), "cpu"))
        self._lock = threading.Lock()

    @staticmethod
    def load_image(path: str) -> np.ndarray:
        data = np.fromfile(path, dtype=np.uint8)  # unicode-safe on Windows
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("The file could not be decoded as an image (JPG, PNG, WEBP or BMP).")
        return img

    def analyze(self, img: np.ndarray, source_path: str = "") -> list[ReferenceFace]:
        with self._lock:
            h, w = img.shape[:2]
            scale = min(1.0, 1600.0 / max(h, w))
            small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
                if scale < 1.0 else img
            faces = self.detector.detect(small, threshold=0.35, input_size=640)
            if not faces:  # second chance for small faces in big photos
                faces = self.detector.detect(img, threshold=0.3, input_size=960)
                scale = 1.0
            out = []
            for f in faces:
                bbox = f.bbox / scale
                kps = f.kps / scale
                emb = self.recognizer.embed(img, kps)
                out.append(ReferenceFace(uid=next(_uid), source_path=source_path, bbox=bbox,
                                         kps=kps, score=f.score, embedding=emb,
                                         thumbnail=face_thumbnail(img, bbox)))
            return out


class FaceSwapPipeline:
    """Owns the ONNX sessions for one compute device."""

    def __init__(self, device: str, root: Optional[Path] = None, swapper_file: Optional[str] = None):
        self.root = root or models_dir()
        self.device = device

        def sess(name: str, role: str = "heavy"):
            return providers.create_session(str(self.root / name), device, role)

        t0 = time.perf_counter()
        self.detector = SCRFD(sess("det_10g.onnx", "light"))
        self.landmarker = Landmark106(sess("2d106det.onnx", "light"))
        self.swapper_file = swapper_file or self.pick_swapper(self.root, device)
        self.swapper = InSwapper(sess(self.swapper_file), self.root / self.swapper_file)
        self.enhancer: Optional[GFPGAN] = None
        self.async_enhancer: Optional[AsyncEnhancer] = None   # runs GFPGAN beside the video
        self.threaded_enhancer = True     # False: tests run the enhancer inline
        self._enhancer_lock = threading.Lock()
        self._enhancer_loading = False
        self._enhancer_error = ""
        self._enhancer_error_shown = False
        self.tracker = FaceTracker()
        self.others: list[Face] = []      # faces in view that are not being swapped
        self._other_tracker = FaceTracker(hold_frames=10)
        self._primary: Optional[np.ndarray] = None   # box of the face being swapped
        # On the CPU even when the swap uses a GPU: it runs rarely and beside the video.
        self.memory = FaceMemory(lambda: ArcFace(providers.create_session(
            str(self.root / "w600k_r50.onnx"), "cpu", "light")))
        self.history = FaceHistory()
        # (latent, uid) in one tuple: the UI thread replaces it while a face is generated
        self._source: tuple[Optional[np.ndarray], Optional[int]] = (None, None)
        self.load_seconds = time.perf_counter() - t0
        log.info("Pipeline on %s ready in %.1fs (swapper %s)", device, self.load_seconds,
                 self.swapper_file)

    # ------------------------------------------------------------------ setup
    @staticmethod
    def pick_swapper(root: Path, device: str) -> str:
        fp16, fp32 = root / "inswapper_128_fp16.onnx", root / "inswapper_128.onnx"
        order = [fp16, fp32] if device != "cpu" else [fp32, fp16]
        for p in order:
            if p.is_file():
                return p.name
        raise FileNotFoundError("No inswapper model installed. Open the Model Manager to download it.")

    def warmup(self, det_size: int = 320) -> None:
        dummy = np.full((480, 640, 3), 127, np.uint8)
        self.detector.detect(dummy, 0.5, det_size)
        self.landmarker.get(dummy, np.array([200, 120, 440, 400], np.float32))
        lat = self.swapper.latent(np.ones(512, np.float32) / np.sqrt(512))
        kps = np.array([[270, 230], [370, 230], [320, 290], [280, 340], [360, 340]], np.float32)
        self.swapper.swap(dummy, kps, lat, 1)

    def ensure_enhancer(self) -> bool:
        """Load GFPGAN (blocking). Returns False if the model is not installed.

        The first run on a GPU also picks the fastest kernels for every layer,
        which can take seconds: it is done here, on the calling (background)
        thread, so switching the enhancer on never freezes the live video."""
        if self.enhancer is not None:
            return True
        path = self.root / "gfpgan_1.4.onnx"
        if not path.is_file():
            return False
        with self._enhancer_lock:
            if self.enhancer is None:
                try:
                    enh = GFPGAN(providers.create_session(str(path), self.device, "background"))
                    enh.enhance_aligned(np.full((GFPGAN.SIZE, GFPGAN.SIZE, 3), 127, np.uint8))
                except Exception as exc:
                    self._enhancer_error = str(exc) or repr(exc)
                    raise
                self._enhancer_error = ""
                self.async_enhancer = AsyncEnhancer(enh.enhance_aligned, self.device,
                                                    threaded=self.threaded_enhancer)
                self.enhancer = enh
        return True

    def enhancer_ready(self) -> bool:
        """Non-blocking check for the per-frame path: starts loading GFPGAN in
        the background if needed. Frames are swapped without it meanwhile."""
        if self.enhancer is not None:
            err = self.async_enhancer.error if self.async_enhancer is not None else None
            if err:
                if not self._enhancer_error_shown:
                    self._enhancer_error_shown = True
                    raise RuntimeError(f"The face enhancer stopped: {err}")
                return False
            return True
        if self._enhancer_error:
            if not self._enhancer_error_shown:  # report once, then swap without it
                self._enhancer_error_shown = True
                raise RuntimeError(f"The face enhancer could not be loaded: {self._enhancer_error}")
            return False
        if not self._enhancer_loading and (self.root / "gfpgan_1.4.onnx").is_file():
            self._enhancer_loading = True

            def load():
                try:
                    self.ensure_enhancer()
                except Exception:
                    log.exception("GFPGAN failed to load on %s", self.device)
                finally:
                    self._enhancer_loading = False

            threading.Thread(target=load, name="enhancer-loader", daemon=True).start()
        return False

    def reset_tracking(self) -> None:
        self.tracker.reset()
        self._other_tracker.reset()
        self.memory.reset()
        self._primary = None
        self.history.reset()
        if self.async_enhancer is not None:
            self.async_enhancer.reset()

    def close(self, wait: bool = False) -> None:
        """Stop background work (the enhancer thread) before this pipeline is
        dropped. ``wait``: until a run in progress has finished."""
        self.memory.close(wait)
        if self.async_enhancer is not None:
            self.async_enhancer.close(wait)

    def set_source(self, ref: Optional[ReferenceFace]) -> None:
        self.history.reset()
        if self.async_enhancer is not None:
            self.async_enhancer.reset()
        if ref is None:
            self._source = (None, None)
        else:
            self._source = (self.swapper.latent(ref.embedding), ref.uid)

    @property
    def has_source(self) -> bool:
        return self._source[0] is not None

    @property
    def source_uid(self) -> Optional[int]:
        return self._source[1]

    # --------------------------------------------------------------- stages
    def analyze(self, frame: np.ndarray, s: SwapSettings, t: float) -> list[Face]:
        faces = self.detector.detect(frame, s.det_threshold, s.det_size)
        others: list[Face] = []
        if faces and not s.swap_all_faces:
            # Stay with the same person. "The largest face" would jump to
            # somebody who leans closer and leave the user's real face in view.
            main = pick_same_face(self._primary, faces)
            if s.remember_face:
                # The place alone is not enough once somebody covered the user.
                main = self.memory.choose(frame, faces, main, t)
            self._primary = main.bbox.copy()
            others = [f for f in faces if f is not main]
            faces = [main]
        self.others = self._other_tracker.update(others, t) if s.face_shield else []
        need_lmk = s.precise_mask or s.keep_mouth or s.show_overlay
        if need_lmk:
            for f in faces:
                f.landmarks = self.landmarker.get(frame, f.bbox)
        self.tracker.stability = s.stability
        return self.tracker.update(faces, t)

    def generate(self, frame: np.ndarray, face: Face, s: SwapSettings,
                 t: Optional[float] = None) -> SwapResult:
        """``t``: capture time of ``frame`` (perf_counter clock)."""
        latent, uid = self._source
        if latent is None:
            raise RuntimeError("No reference face selected")
        t0 = time.perf_counter()
        boost = 2 if s.detail_boost else 1
        crop, orig, m = self.swapper.swap(frame, face.kps, latent, boost)
        size = crop.shape[0]
        grey = flow_grey(orig)
        enhanced = False
        if s.enhance and self.enhancer_ready():
            crop = self._enhance(frame, face, crop, grey, m, uid, s.enhance_strength,
                                 time.perf_counter() if t is None else t)
            size = crop.shape[0]
            enhanced = True
        # Steady areas keep last frame's texture (no shimmer); moving ones don't.
        crop = self.history.smooth_face(face.track_id, crop, orig,
                                        (size, uid, boost, enhanced),
                                        temporal_strength(s.stability), t)
        return SwapResult(crop=crop, size=size, track_id=face.track_id, created=time.perf_counter(),
                          gen_ms=(time.perf_counter() - t0) * 1000, grey=grey,
                          grey_size=orig.shape[0], source_uid=uid)

    def _enhance(self, frame, face: Face, crop, grey, m_crop, uid, strength: float,
                 t: float) -> np.ndarray:
        """The face with GFPGAN's detail, without waiting for GFPGAN: the
        newest detail layer is carried onto this frame's face, and this frame
        is handed to the enhancer if it is free (see enhance.py)."""
        ae = self.async_enhancer
        key = (uid, crop.shape[0])
        # A pure scale, not cv2.resize: resize uses pixel-area centres and would
        # shift the face by 1.5 px against the aligned 512 px space.
        sc = ENHANCE_SIZE / float(crop.shape[0])
        face_big = cv2.warpAffine(crop, np.float32([[sc, 0, 0], [0, sc, 0]]),
                                  (ENHANCE_SIZE, ENHANCE_SIZE), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
        out = ae.apply(face.track_id, face_big, grey, key, t, strength)
        if ae.wants(face.track_id, t):
            kps = face.kps.copy()
            ae.submit(EnhanceJob(face.track_id,
                                 lambda: self._enhance_input(frame, kps, crop, m_crop),
                                 grey, key, t))
        return out

    @staticmethod
    def _enhance_input(frame, kps, crop, m_crop) -> tuple[np.ndarray, np.ndarray]:
        """GFPGAN input: the swapped face pasted into the FFHQ-aligned 512 px
        camera crop, and the transform from that space back to the
        ArcFace-aligned 512 px space the rest of the pipeline uses."""
        size = crop.shape[0]
        m_ffhq = umeyama(kps, FFHQ_512)
        base = cv2.warpAffine(frame, m_ffhq, (512, 512), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        t_crop = _compose(m_ffhq, cv2.invertAffineTransform(m_crop))
        warped = cv2.warpAffine(crop, t_crop, (512, 512), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE)
        t_mask = _compose(m_ffhq, cv2.invertAffineTransform(m_crop * (MASK_RES / float(size))))
        alpha = cv2.warpAffine(box_mask(0.3), t_mask, (512, 512), flags=cv2.INTER_LINEAR,
                               borderValue=0.0)
        merged = cv2.blendLinear(warped, base, alpha, 1.0 - alpha)
        back = _compose(estimate_norm(kps, ENHANCE_SIZE), cv2.invertAffineTransform(m_ffhq))
        return merged, back

    def composite(self, frame: np.ndarray, face: Face, result: SwapResult, s: SwapSettings,
                  out: np.ndarray, t: Optional[float] = None,
                  valid: Optional[np.ndarray] = None) -> None:
        """Paste ``result`` onto ``out``. ``valid``: where the (carried) result
        is right for this frame (see motion.py), 1 = everywhere. Where it is
        not, the face fades out there; with the face shield on, a blur shows
        through instead of the real face (the mouth excepted: real lips and
        teeth while talking look natural and do not identify anyone)."""
        size = result.size
        m = estimate_norm(face.kps, size)
        mask = build_mask(face.landmarks, m, size, s.edge_softness,
                          1.0 if s.keep_mouth else 0.0, precise=s.precise_mask)
        if s.precise_mask and face.landmarks is not None:
            # hair lying on the forehead stays real instead of a redrawn smear
            m_r = m * (MASK_RES / float(size))
            cam = cv2.warpAffine(frame, m_r, (MASK_RES, MASK_RES), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
            mask = mask * hair_gate(cam, transform_points(face.landmarks, m_r))
        gap = None
        if valid is not None:
            v = cv2.resize(valid, (MASK_RES, MASK_RES), interpolation=cv2.INTER_LINEAR)
            held = mask * v
            if s.face_shield:
                gap = mask - held
                if face.landmarks is not None:
                    m_r = m * (MASK_RES / float(size))
                    gap *= 1.0 - mouth_mask(transform_points(face.landmarks, m_r))
            mask = held
        crop = result.crop
        if s.color_match > 0:
            ref = cv2.warpAffine(frame, m, (size, size), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
            # averaged over a few frames: no brightness / tint flicker
            stats = self.history.smooth_colour(face.track_id, color_stats(crop, ref, mask), 0.35,
                                               t)
            crop = apply_color(crop, stats, s.color_match)
        paste_back(out, crop, mask, m, s.opacity * face.presence, s.sharpness, gap=gap)

    # ------------------------------------------------------------- one call
    def process(self, frame: np.ndarray, s: SwapSettings, t: float) -> tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        faces = self.analyze(frame, s, t)
        t1 = time.perf_counter()
        out = frame.copy()
        if s.face_shield:
            # faces still fading in must not reveal the real face underneath
            conceal_faces(out, [(f, 1.0) for f in self.others]
                          + [(f, unswapped_weight(f)) for f in faces])
        gen_ms = 0.0
        for f in faces:
            res = self.generate(frame, f, s, t)
            gen_ms += res.gen_ms
            self.composite(frame, f, res, s, out, t)
        t2 = time.perf_counter()
        if s.show_overlay:
            draw_overlay(out, faces)
        return out, {"faces": len(faces), "detect_ms": (t1 - t0) * 1000, "swap_ms": gen_ms,
                     "composite_ms": (t2 - t1) * 1000 - gen_ms}


def draw_overlay(img: np.ndarray, faces: list[Face]) -> None:
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 140, 90), 1, cv2.LINE_AA)
        if f.landmarks is not None:
            for p in f.landmarks.astype(int):
                cv2.circle(img, (int(p[0]), int(p[1])), 1, (250, 120, 160), -1, cv2.LINE_AA)
        for p in f.kps.astype(int):
            cv2.circle(img, (int(p[0]), int(p[1])), 3, (80, 220, 255), -1, cv2.LINE_AA)
        cv2.putText(img, f"#{f.track_id}", (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 140, 90), 1, cv2.LINE_AA)
