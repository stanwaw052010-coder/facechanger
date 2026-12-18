"""Installer logic, run by install.bat with the virtual-environment Python.

1. Detects an NVIDIA GPU / driver and picks the matching ONNX Runtime build:
     - NVIDIA, driver supports CUDA 13 and GPU is Turing or newer -> onnxruntime-gpu (CUDA 13)
     - NVIDIA, driver supports CUDA 12                           -> onnxruntime-gpu 1.26 (CUDA 12)
     - other GPUs on Windows (AMD / Intel)                         -> onnxruntime-directml
     - otherwise                                                   -> onnxruntime (CPU)
   CUDA and cuDNN come as pip wheels, so no CUDA Toolkit install is needed.
2. Checks the free disk space, then installs the Python dependencies. pip's
   temporary files go to the app folder and nothing is kept in pip's cache, so
   the whole installation stays on the drive that holds the app.
3. Verifies that the chosen accelerator really works (falls back if not).
4. Downloads the AI models (after you accept their licence).
5. Checks for the OBS Virtual Camera (needed only for streaming / calls).
6. Creates Desktop and Start-menu shortcuts.

Options: --cpu | --directml | --cuda   force a backend
         --skip-models                 do not download models now
         --no-shortcut                 do not create shortcuts
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
IS_WINDOWS = sys.platform == "win32"
MB = 1024 * 1024
GB = 1024 * MB

# The ONNX Runtime build for each backend ("plan").
SPECS = {
    "cuda13": "onnxruntime-gpu[cuda,cudnn]>=1.27",
    "cuda12": "onnxruntime-gpu[cuda,cudnn]==1.26.0",
    "directml": "onnxruntime-directml>=1.20",
    "cpu": "onnxruntime>=1.20",
}
DEVICE = {"cuda13": "cuda", "cuda12": "cuda", "directml": "directml", "cpu": "cpu"}
ORT_PACKAGES = ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml")

# (download, installed) size in MiB of the large wheels - Windows x64, Python 3.12,
# measured December 2026. Only used to estimate the disk space an install needs.
COMMON_MB = {
    "pyside6-essentials": (78, 210),
    "opencv-python-headless": (39, 111),
    "numpy": (12, 40),
    "onnx": (8, 20),
}
SMALL_PACKAGES_MB = 25          # shiboken6, protobuf, pyvirtualcam, pygrabber, ...
RUNTIME_MB = {
    "cuda13": {
        "onnxruntime-gpu": (151, 226), "nvidia-cudnn-cu13": (390, 577),
        "nvidia-cublas": (365, 485), "nvidia-cufft": (158, 226),
        "nvidia-cuda-nvrtc": (48, 114), "nvidia-curand": (74, 102),
        "nvidia-nvjitlink": (40, 99), "nvidia-cuda-runtime": (3, 10),
    },
    "cuda12": {
        "onnxruntime-gpu": (216, 362), "nvidia-cudnn-cu12": (666, 1037),
        "nvidia-cublas-cu12": (528, 736), "nvidia-cufft-cu12": (191, 274),
        "nvidia-cuda-nvrtc-cu12": (73, 178), "nvidia-nvjitlink-cu12": (34, 83),
        "nvidia-curand-cu12": (66, 78), "nvidia-cuda-runtime-cu12": (3, 11),
    },
    "directml": {"onnxruntime-directml": (24, 67), "sympy": (6, 26)},
    "cpu": {"onnxruntime": (16, 48)},
}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def gb(n: float) -> str:
    return f"{n / GB:.1f} GB"


def ask(question: str, default: bool) -> bool:
    """Yes/no question; returns ``default`` when nobody can answer."""
    if not sys.stdin or not sys.stdin.isatty():
        return default
    hint = "[Y/n]" if default else "[y/N]"
    try:
        answer = input(f"  {question} {hint} ").strip().lower()
    except EOFError:
        return default
    return default if not answer else answer.startswith(("y", "д"))


def run(cmd: list[str], check: bool = True, env: dict | None = None) -> int:
    say("  > " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
    if check and rc != 0:
        raise SystemExit(f"Command failed with exit code {rc}: {' '.join(cmd)}")
    return rc


# ----------------------------------------------------------------- hardware

def nvidia_info() -> dict | None:
    # Shared, standard-library-only parser: copes with both the old
    # ("Driver Version / CUDA Version") and the new ("KMD Version /
    # CUDA UMD Version") nvidia-smi header.
    sys.path.insert(0, str(ROOT))
    try:
        from visage.engine import nvidia
        return nvidia.query()
    except Exception as exc:
        say(f"  nvidia-smi failed: {exc}")
        return None


def choose_backend(args, nv) -> str:
    if args.cpu:
        return "cpu"
    if args.directml:
        return "directml"
    if nv:
        say(f"  NVIDIA GPU: {nv['name']}  driver {nv['driver']}  (CUDA {nv['cuda']:.1f} capable, "
            f"compute {nv['cc'] or 'unknown'})")
        if nv["cuda"] >= 13.0 and (nv["cc"] == 0.0 or nv["cc"] >= 7.5):
            return "cuda13"
        if nv["cc"] >= 10.0:
            # RTX 50 series (Blackwell): only the CUDA 13 build contains native
            # code for it; the CUDA 12 build runs through driver JIT compilation.
            say("  ! RTX 50-series GPU with an older driver. Native support needs NVIDIA driver")
            say("    580 or newer (CUDA 13). Update it (NVIDIA App or https://www.nvidia.com/drivers),")
            say("    then run install.bat again for full speed.")
            say("    Continuing with the CUDA 12 build: the first start can take a few minutes while")
            say("    the driver compiles GPU code (it is cached afterwards).")
        if nv["cuda"] >= 12.0:
            return "cuda12"
        say("  ! Your NVIDIA driver is too old for CUDA 12 (needs version 525 or newer).")
        say("    Update it from https://www.nvidia.com/Download/index.aspx for the best speed.")
        if args.cuda:
            return "cuda12"
    elif args.cuda:
        say("  ! --cuda requested but no NVIDIA GPU was detected.")
        return "cuda12"
    if IS_WINDOWS:
        return "directml"
    return "cpu"


# --------------------------------------------------------------- disk space

def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _version(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def installed() -> dict[str, tuple[str, int]]:
    """{normalised name: (version, size in bytes)} of the venv's packages."""
    importlib.invalidate_caches()
    out: dict[str, tuple[str, int]] = {}
    for dist in md.distributions():
        name = _norm(dist.metadata["Name"] or "")
        if name:
            size = sum((f.size or 0) for f in (dist.files or ()))
            out[name] = (dist.version, size)
    return out


def _satisfied(plan: str, name: str, inst: dict) -> bool:
    if name not in inst:
        return False
    if name == "onnxruntime-gpu":
        v = _version(inst[name][0])
        return v >= (1, 27) if plan == "cuda13" else v[:2] == (1, 26)
    return True


def stale_packages(plan: str, inst: dict) -> list[str]:
    """ONNX Runtime variants and CUDA libraries that ``plan`` does not use."""
    keep = RUNTIME_MB[plan]
    return sorted(n for n in inst
                  if (n in ORT_PACKAGES or n.startswith("nvidia-")) and n not in keep)


def packages_need(plan: str, inst: dict) -> tuple[int, int]:
    """(download, installed) bytes of the packages of ``plan`` that are missing.
    The downloaded wheels stay in the temp folder until pip has installed them
    all, and are deleted before the models are downloaded."""
    dl_mib, size_mib = 5, SMALL_PACKAGES_MB
    for name, (dl, size) in {**COMMON_MB, **RUNTIME_MB[plan]}.items():
        if not _satisfied(plan, name, inst):
            dl_mib += dl
            size_mib += size
    # + .pyc files, metadata, rounding
    return int(dl_mib * MB * 1.1), int(size_mib * MB * 1.1) + 150 * MB


def models_need() -> tuple[Path, int]:
    sys.path.insert(0, str(ROOT))
    from visage.engine import models as M
    from visage.engine.paths import models_dir

    need = 0
    for key in M.missing_required_keys():
        pkg = M.PACKAGE_BY_KEY[key]
        need += sum(f.size for f in pkg.files) + (pkg.download_size if pkg.is_archive else 0)
    return models_dir(), need


def _device(path: Path) -> int:
    while not path.exists():
        path = path.parent
    return os.stat(path).st_dev


def space_report(plan: str, inst: dict, with_models: bool) -> list[tuple[Path, int, int]]:
    """[(folder, free bytes, needed bytes)], one entry per drive."""
    dl, size = packages_need(plan, inst)
    mdir, mneed = ROOT, 0
    if with_models:
        try:
            mdir, mneed = models_need()
        except Exception as exc:        # never block the install on the estimate itself
            say(f"  (could not estimate the model size: {exc})")
    if _device(mdir) == _device(ROOT):
        # pip's temporary downloads are gone before the models are fetched.
        return [(ROOT, shutil.disk_usage(ROOT).free, size + max(dl, mneed))]
    return [(ROOT, shutil.disk_usage(ROOT).free, size + dl),
            (mdir, shutil.disk_usage(mdir).free, mneed)]


def _drive(folder: Path) -> str:
    return folder.anchor or str(folder)


def _dir_size(path: Path) -> int:
    total = 0
    for base, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(base, f))
            except OSError:
                pass
    return total


def purge_pip_cache(devices: set[int]) -> bool:
    """Delete pip's download cache if it sits on a drive that is short of space.
    It only holds copies of already downloaded files."""
    out = subprocess.run([PY, "-m", "pip", "cache", "dir"], capture_output=True, text=True)
    cache = Path(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip() else None
    if cache is None or not cache.is_dir() or _device(cache) not in devices:
        return False
    size = _dir_size(cache)
    if size < 50 * MB:
        return False
    say(f"  Clearing pip's download cache ({gb(size)} of copies of downloaded files) ...")
    run([PY, "-m", "pip", "cache", "purge"], check=False)
    return True


def remove_packages(names: list[str], why: str) -> None:
    if not names:
        return
    say(f"  Removing {why}: " + ", ".join(names))
    run([PY, "-m", "pip", "uninstall", "-y", "--disable-pip-version-check", *names], check=False)


def space_advice(short: list[tuple[Path, int, int]], plan: str) -> None:
    for folder, free, need in short:
        say(f"  ! Not enough free disk space on {_drive(folder)}  "
            f"(free {gb(free)}, needed about {gb(need)}).")
    say("    What you can do:")
    say("      - Free up space: Windows Settings > System > Storage > Temporary files and")
    say("        Cleanup recommendations, empty the Recycle Bin, remove programs you do not use.")
    say("      - Or move the VisageLive folder to a drive with more free space (for example")
    say("        D:\\VisageLive) and run install.bat there - everything, including temporary")
    say("        download files, then goes to that drive.")
    if DEVICE[plan] == "cuda":
        say("      - Or install the light DirectML version (about 1.4 GB in total; it also uses")
        say("        your graphics card, but is usually slower than CUDA):  install.bat --directml")
    say("    Then run install.bat again - it continues where it stopped.")


def ensure_space(plan: str, args) -> str:
    """Checks the free space before pip starts. May switch a CUDA install to
    the much smaller DirectML build (after asking). Raises SystemExit when the
    installation cannot fit."""
    with_models = not args.skip_models
    inst = installed()
    remove_packages(stale_packages(plan, inst), "libraries the selected backend does not use")
    inst = installed()

    cache_cleared = False
    while True:
        report = space_report(plan, inst, with_models)
        for folder, free, need in report:
            say(f"  Disk {_drive(folder)}: {gb(free)} free, about {gb(need)} needed")
        short = [r for r in report if r[1] < r[2]]
        if not short:
            return plan
        if cache_cleared or not purge_pip_cache({_device(r[0]) for r in short}):
            break
        cache_cleared = True

    if DEVICE[plan] == "cuda" and IS_WINDOWS and not args.cuda:
        cuda_libs = stale_packages("directml", inst)
        light = {k: v for k, v in inst.items() if k not in cuda_libs}
        reclaim = sum(inst[k][1] for k in cuda_libs)
        dml = space_report("directml", light, with_models)
        if all(free + (reclaim if _device(f) == _device(ROOT) else 0) >= need
               for f, free, need in dml):
            for folder, free, need in short:
                say(f"  ! Not enough free space on {_drive(folder)} for the CUDA libraries "
                    f"(free {gb(free)}, needed about {gb(need)}).")
            say("    The DirectML version needs much less space (about "
                f"{gb(sum(n for _f, _fr, n in dml))}). It also runs on your")
            say("    NVIDIA card, but is usually slower than CUDA. You can switch to CUDA later:")
            say("    free up space and run install.bat again.")
            if ask("Install the DirectML version now?", default=True):
                remove_packages(cuda_libs, "the CUDA libraries")
                say("  Selected backend: directml  (" + SPECS["directml"] + ")")
                return "directml"
    space_advice(short, plan)
    raise SystemExit(1)


def check_location() -> None:
    """Warn about folders that cause trouble: OneDrive-synced locations."""
    synced = None
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        base = os.environ.get(var)
        if base:
            try:
                if ROOT.is_relative_to(Path(base).resolve()):
                    synced = base
                    break
            except (OSError, ValueError):
                pass
    if synced is None and any(p.lower().startswith("onedrive") for p in ROOT.parts[:-1]):
        synced = "OneDrive"
    if synced is None:
        return
    say("")
    say("  ! This folder is inside OneDrive:")
    say(f"        {ROOT}")
    say("    Visage Live puts about 3 GB of libraries and models here (many thousands of files).")
    say("    OneDrive would upload all of that to the cloud (the free plan has 5 GB) and can")
    say("    lock files while they are being installed.")
    say("    Recommended: close this window, move the VisageLive folder out of OneDrive - for")
    say("    example to C:\\VisageLive or D:\\VisageLive - and run install.bat there.")
    if sys.stdin and sys.stdin.isatty():
        try:
            input("  Press Enter to continue here anyway, or close this window. ")
        except EOFError:
            pass
    say("")


# ------------------------------------------------------------------ install

def install_runtime(plan: str) -> bool:
    remove_packages(stale_packages(plan, installed()), "other ONNX Runtime builds / CUDA libraries")
    # Temporary files on the app's drive, no copies in pip's cache.
    tmp = Path(sys.prefix) / "pip-tmp"          # inside .venv, i.e. on the app's drive
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp))
    try:
        rc = run([PY, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
                  "-r", str(ROOT / "requirements-base.txt"), SPECS[plan]], check=False, env=env)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if rc == 0:
        return True
    free = shutil.disk_usage(ROOT).free
    say("")
    if free < 600 * MB:
        say(f"  ! The disk {_drive(ROOT)} is full ({gb(free)} free).")
        space_advice([(ROOT, free, sum(packages_need(plan, installed())))], plan)
    else:
        say("  ! pip could not install the packages (see the messages above). Check the internet")
        say("    connection and run install.bat again - it continues where it stopped.")
    return False


def probe(kind: str) -> tuple[bool, str]:
    code = ("import sys; sys.path.insert(0, r'%s'); from visage.engine import providers; "
            "d = providers.probe_device('%s'); print('OK' if d.working else 'FAIL', d.detail)"
            % (ROOT, kind))
    out = subprocess.run([PY, "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    text = (out.stdout.strip().splitlines() or [""])[-1]
    if out.returncode != 0:
        return False, (out.stderr.strip().splitlines() or ["unknown error"])[-1]
    return text.startswith("OK"), text[3:].strip() if text.startswith("OK") else text[5:].strip()


def check_virtual_camera() -> None:
    code = ("from visage.engine.virtualcam import library_available, obs_virtualcam_installed; "
            "ok, why = library_available(); print('LIB', ok, why); "
            "print('OBS', obs_virtualcam_installed())")
    try:
        out = subprocess.run([PY, "-c", code], cwd=str(ROOT), capture_output=True, text=True,
                             timeout=60).stdout
    except Exception as exc:
        say(f"  Could not check: {exc}")
        return
    if "LIB True" not in out:
        say("  ! pyvirtualcam is missing - the Virtual Cam button will not work.")
        return
    if not IS_WINDOWS:
        say("  pyvirtualcam installed (Linux: needs a v4l2loopback device, macOS: OBS 30+).")
    elif "OBS True" in out:
        say("  OBS Virtual Camera found - the Virtual Cam button is ready to use.")
    else:
        say("  OBS Studio is not installed. It is only needed to send the swapped video to")
        say("  OBS, Discord, Zoom, Telegram etc. Install it (free) from")
        say("      https://obsproject.com/download")
        say("  or run:  winget install OBSProject.OBSStudio")
        say("  OBS adds the \"OBS Virtual Camera\" device; it does not need to be running.")


def make_shortcuts() -> None:
    if not IS_WINDOWS:
        return
    pyw = ROOT / ".venv" / "Scripts" / "pythonw.exe"
    icon = ROOT / "assets" / "visage.ico"
    ps = (
        "$ErrorActionPreference='Stop';"
        "$w=New-Object -ComObject WScript.Shell;"
        "foreach($d in @([Environment]::GetFolderPath('Desktop'),"
        "[Environment]::GetFolderPath('Programs'))){"
        "$s=$w.CreateShortcut((Join-Path $d 'Visage Live.lnk'));"
        f"$s.TargetPath='{pyw}';"
        f"$s.Arguments='\"{ROOT / 'run.py'}\"';"
        f"$s.WorkingDirectory='{ROOT}';"
        f"$s.IconLocation='{icon},0';"
        "$s.Description='Visage Live - real-time face swap';"
        "$s.Save()}"
    )
    rc = subprocess.call(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps])
    say("  Shortcuts created on the Desktop and in the Start menu." if rc == 0
        else "  (Could not create shortcuts - use run.bat instead.)")


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--cpu", action="store_true")
    g.add_argument("--directml", action="store_true")
    g.add_argument("--cuda", action="store_true")
    ap.add_argument("--skip-models", action="store_true")
    ap.add_argument("--no-shortcut", action="store_true")
    args = ap.parse_args()

    if not ((3, 11) <= sys.version_info[:2] <= (3, 14)):
        say(f"Python {sys.version.split()[0]} is not supported - use Python 3.11, 3.12 or 3.13.")
        return 1

    check_location()
    say("\n[1/6] Detecting hardware")
    nv = None if (args.cpu or args.directml) else nvidia_info()
    if not nv and not (args.cpu or args.directml):
        say("  No NVIDIA GPU detected.")
    plan = choose_backend(args, nv)
    say(f"  Selected backend: {DEVICE[plan]}  ({SPECS[plan]})")

    say("\n[2/6] Installing Python packages (this can take several minutes)")
    plan = ensure_space(plan, args)
    if not install_runtime(plan):
        return 1

    say("\n[3/6] Verifying the accelerator")
    kind = DEVICE[plan]
    ok, detail = probe(kind)
    if ok:
        say(f"  {kind.upper()} works: {detail}")
    else:
        say(f"  ! {kind.upper()} test failed: {detail}")
        if kind == "cuda" and IS_WINDOWS:
            say("  Falling back to DirectML (works on any DirectX 12 GPU).")
            if install_runtime("directml"):
                ok, detail = probe("directml")
            say(f"  DirectML {'works' if ok else 'failed: ' + detail}")
        if not ok:
            say("  The app will run on the CPU (slow). Run check_system.py for details.")

    say("\n[4/6] AI models")
    if args.skip_models:
        say("  Skipped - download them later from the app (Models button) or with download_models.py")
    else:
        rc = subprocess.call([PY, str(ROOT / "download_models.py")], cwd=str(ROOT))
        if rc not in (0, 2):
            say("  Model download did not finish - you can resume it from the app (Models button).")

    say("\n[5/6] Virtual camera (for streaming and video calls)")
    check_virtual_camera()

    say("\n[6/6] Shortcuts")
    if args.no_shortcut:
        say("  Skipped")
    else:
        make_shortcuts()
    return 0


if __name__ == "__main__":
    sys.exit(main())
