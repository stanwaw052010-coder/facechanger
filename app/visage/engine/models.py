"""Model registry, licensing information, download and verification.

All models run locally through ONNX Runtime. Nothing is uploaded anywhere.

Licensing summary (also shown in the app before anything is downloaded):

* InsightFace "buffalo_l" pack (SCRFD-10G detector, ArcFace w600k_r50
  recogniser, 2d106 landmark model) - downloaded from the official InsightFace
  GitHub release. InsightFace states that its pretrained models are available
  for NON-COMMERCIAL RESEARCH PURPOSES ONLY.
* InsightFace "inswapper_128" face-swap model - same non-commercial research
  licence. InsightFace no longer hosts it, so it is fetched from the public
  FaceFusion asset mirror on GitHub and verified against a SHA-256 hash.
* GFPGAN v1.4 face restoration (optional) - Tencent ARC Lab, Apache-2.0,
  ONNX export from the FaceFusion asset mirror.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import threading
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .paths import models_dir

log = logging.getLogger(__name__)

INSIGHTFACE_LICENSE = (
    "InsightFace pretrained models are provided for non-commercial research "
    "purposes only (https://github.com/deepinsight/insightface#license). "
    "The InsightFace code is MIT-licensed, the model weights are not."
)
GFPGAN_LICENSE = (
    "GFPGAN by Tencent ARC Lab, Apache License 2.0 "
    "(https://github.com/TencentARC/GFPGAN/blob/master/LICENSE)."
)

FACEFUSION_MIRROR = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0"


@dataclass(frozen=True)
class ModelFile:
    filename: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelPackage:
    key: str
    title: str
    description: str
    url: str
    download_size: int
    files: tuple[ModelFile, ...]
    license: str
    role: str                         # "required" | "swapper" | "optional"
    archive_sha256: Optional[str] = None  # set when ``url`` is a zip archive

    @property
    def is_archive(self) -> bool:
        return self.archive_sha256 is not None


PACKAGES: tuple[ModelPackage, ...] = (
    ModelPackage(
        key="buffalo_l",
        title="InsightFace buffalo_l (detection, landmarks, recognition)",
        description=(
            "SCRFD-10G face detector, 2D-106 landmark tracker and ArcFace "
            "identity encoder. Required."
        ),
        url="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        download_size=288_621_354,
        archive_sha256="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
        files=(
            ModelFile("det_10g.onnx", 16_923_827,
                      "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"),
            ModelFile("2d106det.onnx", 5_030_888,
                      "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf"),
            ModelFile("w600k_r50.onnx", 174_383_860,
                      "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"),
        ),
        license=INSIGHTFACE_LICENSE,
        role="required",
    ),
    ModelPackage(
        key="inswapper_fp16",
        title="InsightFace inswapper_128 (FP16)",
        description=(
            "Face swapping network, half precision. Smaller and fastest on "
            "GPUs; also runs on CPU. Recommended."
        ),
        url=f"{FACEFUSION_MIRROR}/inswapper_128_fp16.onnx",
        download_size=277_680_829,
        files=(ModelFile("inswapper_128_fp16.onnx", 277_680_829,
                         "c4eccca86ad177586c85c28bf1a64a9d9ed237e283a15818d831f7facfd3f420"),),
        license=INSIGHTFACE_LICENSE,
        role="swapper",
    ),
    ModelPackage(
        key="inswapper_fp32",
        title="InsightFace inswapper_128 (FP32)",
        description="Face swapping network, full precision. Usually fastest on CPU.",
        url=f"{FACEFUSION_MIRROR}/inswapper_128.onnx",
        download_size=555_303_150,
        files=(ModelFile("inswapper_128.onnx", 555_303_150,
                         "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7"),),
        license=INSIGHTFACE_LICENSE,
        role="swapper",
    ),
    ModelPackage(
        key="gfpgan",
        title="GFPGAN v1.4 face enhancer (optional)",
        description=(
            "Restores detail on the swapped face. Costs roughly 10-20 ms per "
            "face on a modern GPU; too slow for real time on most CPUs."
        ),
        url=f"{FACEFUSION_MIRROR}/gfpgan_1.4.onnx",
        download_size=340_299_087,
        files=(ModelFile("gfpgan_1.4.onnx", 340_299_087,
                         "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385"),),
        license=GFPGAN_LICENSE,
        role="optional",
    ),
)

PACKAGE_BY_KEY = {p.key: p for p in PACKAGES}


class DownloadCancelled(Exception):
    pass


@dataclass
class ModelStatus:
    package: ModelPackage
    installed: bool
    missing_files: list[str] = field(default_factory=list)


def file_path(filename: str, root: Optional[Path] = None) -> Path:
    return (root or models_dir()) / filename


def package_status(pkg: ModelPackage, root: Optional[Path] = None) -> ModelStatus:
    missing = [f.filename for f in pkg.files if not file_path(f.filename, root).is_file()]
    return ModelStatus(pkg, installed=not missing, missing_files=missing)


def all_status(root: Optional[Path] = None) -> dict[str, ModelStatus]:
    return {p.key: package_status(p, root) for p in PACKAGES}


def required_ready(root: Optional[Path] = None) -> bool:
    st = all_status(root)
    return st["buffalo_l"].installed and (
        st["inswapper_fp16"].installed or st["inswapper_fp32"].installed
    )


def missing_required_keys(root: Optional[Path] = None) -> list[str]:
    st = all_status(root)
    keys = []
    if not st["buffalo_l"].installed:
        keys.append("buffalo_l")
    if not (st["inswapper_fp16"].installed or st["inswapper_fp32"].installed):
        keys.append("inswapper_fp16")
    return keys


def sha256_of(path: Path, cancel: Optional[threading.Event] = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            if cancel is not None and cancel.is_set():
                raise DownloadCancelled()
            h.update(chunk)
    return h.hexdigest()


def verify_package(pkg: ModelPackage, root: Optional[Path] = None) -> dict[str, bool]:
    """SHA-256 check of every installed file in ``pkg``."""
    result = {}
    for f in pkg.files:
        p = file_path(f.filename, root)
        result[f.filename] = p.is_file() and sha256_of(p) == f.sha256
    return result


ProgressFn = Callable[[int, int, str], None]  # done, total, phase text


def _download(url: str, dest: Path, expected_size: int, progress: Optional[ProgressFn],
              cancel: Optional[threading.Event]) -> None:
    """Stream ``url`` to ``dest`` with resume support (``dest`` + '.part')."""
    part = dest.with_name(dest.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    if done > expected_size:
        part.unlink()
        done = 0
    if done == expected_size:   # interrupted after the last byte: nothing left to ask for
        os.replace(part, dest)
        return
    headers = {"User-Agent": "VisageLive-model-installer/1.0"}
    if done:
        headers["Range"] = f"bytes={done}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        if done and resp.status != 206:  # server ignored Range - start over
            done = 0
            mode = "wb"
        else:
            mode = "ab" if done else "wb"
        total = expected_size
        with open(part, mode) as out:
            while True:
                if cancel is not None and cancel.is_set():
                    raise DownloadCancelled()
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total, "Downloading")
    if part.stat().st_size != expected_size:
        raise IOError(
            f"Incomplete download of {dest.name}: {part.stat().st_size} of {expected_size} bytes. "
            "Run the download again to resume."
        )
    os.replace(part, dest)


def install_package(pkg: ModelPackage, progress: Optional[ProgressFn] = None,
                    cancel: Optional[threading.Event] = None, root: Optional[Path] = None) -> None:
    """Download, verify and install every file of ``pkg``."""
    root = root or models_dir()
    root.mkdir(parents=True, exist_ok=True)
    if pkg.is_archive:
        archive = root / Path(pkg.url).name
        if not (archive.is_file() and archive.stat().st_size == pkg.download_size):
            _download(pkg.url, archive, pkg.download_size, progress, cancel)
        if progress:
            progress(0, 1, "Verifying")
        if sha256_of(archive, cancel) != pkg.archive_sha256:
            archive.unlink(missing_ok=True)
            raise IOError(f"Checksum mismatch for {archive.name}; the file was deleted, please retry.")
        with zipfile.ZipFile(archive) as zf:
            names = {Path(n).name: n for n in zf.namelist()}
            for i, f in enumerate(pkg.files):
                if progress:
                    progress(i, len(pkg.files), f"Extracting {f.filename}")
                member = names.get(f.filename)
                if member is None:
                    raise IOError(f"{f.filename} not found inside {archive.name}")
                tmp = root / (f.filename + ".tmp")
                with zf.open(member) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                if sha256_of(tmp, cancel) != f.sha256:
                    tmp.unlink(missing_ok=True)
                    raise IOError(f"Checksum mismatch for {f.filename}")
                os.replace(tmp, root / f.filename)
        archive.unlink(missing_ok=True)
    else:
        f = pkg.files[0]
        dest = root / f.filename
        _download(pkg.url, dest, f.size, progress, cancel)
        if progress:
            progress(0, 1, "Verifying")
        if sha256_of(dest, cancel) != f.sha256:
            dest.unlink(missing_ok=True)
            raise IOError(f"Checksum mismatch for {f.filename}; the file was deleted, please retry.")
    if progress:
        progress(1, 1, "Installed")
    log.info("Installed model package %s", pkg.key)


def remove_package(pkg: ModelPackage, root: Optional[Path] = None) -> None:
    for f in pkg.files:
        file_path(f.filename, root).unlink(missing_ok=True)


def human_size(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit != "MB" else f"{n:.0f} MB"
        n /= 1024
    return f"{n:.2f} GB"
