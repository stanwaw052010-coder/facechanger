"""Filesystem locations used by the engine."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def app_root() -> Path:
    """Directory that contains the ``visage`` package (or the frozen exe)."""
    if getattr(sys, "frozen", False):  # PyInstaller
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def models_dir() -> Path:
    """Where ONNX models live. Override with the VISAGE_MODELS_DIR env var."""
    override = os.environ.get("VISAGE_MODELS_DIR")
    path = Path(override).expanduser() if override else app_root() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _user_media_dir(kind: str) -> Path:
    home = Path.home()
    candidates = {
        "pictures": [home / "Pictures", home / "OneDrive" / "Pictures"],
        "videos": [home / "Videos", home / "OneDrive" / "Videos"],
    }[kind]
    for c in candidates:
        if c.is_dir():
            return c
    return home


def default_output_dir() -> Path:
    return _user_media_dir("pictures") / "Visage Live"
