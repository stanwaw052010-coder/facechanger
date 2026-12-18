"""NVIDIA GPU / driver detection through ``nvidia-smi`` (standard library only,
so the installer can use it before any package is installed).

``nvidia-smi`` changed its header over the years::

    | NVIDIA-SMI 572.16      Driver Version: 572.16      CUDA Version: 12.8     |
    | NVIDIA-SMI 617.42      KMD Version: 617.42         CUDA UMD Version: 13.4 |

so every field is parsed tolerantly, and the CUDA level falls back to what the
driver version implies when the header cannot be read.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_RE_CUDA = re.compile(r"CUDA(?:\s+[A-Za-z]+)?\s+Version\s*:\s*(\d+(?:\.\d+)?)")
_RE_DRIVER = re.compile(r"(?:Driver|KMD)\s+Version\s*:\s*(\d+(?:\.\d+)+)")
_RE_SMI = re.compile(r"NVIDIA-SMI\s+(\d+(?:\.\d+)+)")
_RE_NAME = re.compile(r"^\|\s+\d+\s+((?:NVIDIA|GeForce|Quadro|Tesla|TITAN|RTX)[^|]*?)\s{2,}"
                      r"(?:WDDM|TCC|MCDM|On|Off)\s*\|", re.MULTILINE)
_RE_QUERY = re.compile(r"^\s*([^,]+?)\s*,\s*(\d+\.\d+)\s*$")


def find_smi() -> Optional[str]:
    exe = shutil.which("nvidia-smi")
    if exe:
        return exe
    if os.name == "nt":
        for base in (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32",
                     Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
                     / "NVIDIA Corporation" / "NVSMI"):
            cand = base / "nvidia-smi.exe"
            if cand.exists():
                return str(cand)
    return None


def cuda_from_driver(driver: str) -> float:
    """Highest CUDA major version a driver supports (R580 -> 13, R525 -> 12)."""
    try:
        major = int(driver.split(".")[0])
    except (ValueError, IndexError):
        return 0.0
    if major >= 580:
        return 13.0
    if major >= 525:
        return 12.0
    if major >= 450:
        return 11.0
    return 0.0


def parse_smi(text: str) -> dict:
    """Parse the default ``nvidia-smi`` table. Missing fields stay empty / 0."""
    info = {"name": "", "driver": "", "cuda": 0.0, "cc": 0.0}
    m = _RE_DRIVER.search(text) or _RE_SMI.search(text)
    if m:
        info["driver"] = m.group(1)
    m = _RE_CUDA.search(text)
    if m:
        info["cuda"] = float(m.group(1))
    m = _RE_NAME.search(text)
    if m:
        info["name"] = m.group(1).strip()
    return info


def parse_query(text: str) -> tuple[str, float]:
    """Parse ``--query-gpu=name,compute_cap`` output ('' / 0.0 if unusable)."""
    for line in text.strip().splitlines():
        m = _RE_QUERY.match(line)
        if m:
            return m.group(1).strip(), float(m.group(2))
    return "", 0.0


def query(timeout: float = 20.0) -> Optional[dict]:
    """``{"name", "driver", "cuda", "cc"}`` or ``None`` if there is no NVIDIA GPU."""
    exe = find_smi()
    if not exe:
        return None
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=timeout,
                             creationflags=_NO_WINDOW)
    except Exception:
        return None
    info = parse_smi(out.stdout or "")
    if out.returncode != 0 and not info["driver"]:
        return None          # nvidia-smi present but no working NVIDIA driver/GPU
    try:
        q = subprocess.run([exe, "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=timeout,
                           creationflags=_NO_WINDOW)
        if q.returncode == 0:
            name, cc = parse_query(q.stdout or "")
            info["name"] = info["name"] or name
            info["cc"] = cc
    except Exception:
        pass
    if not info["cuda"]:
        info["cuda"] = cuda_from_driver(info["driver"])
    if not info["cc"] and re.search(r"RTX\s*50\d\d", info["name"]):
        info["cc"] = 12.0     # Blackwell consumer cards
    info["name"] = info["name"] or "NVIDIA GPU"
    return info
