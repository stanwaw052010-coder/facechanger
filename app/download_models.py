"""Command-line model installer.

    python download_models.py                 # required models (asks for licence acceptance)
    python download_models.py --enhancer      # also the optional GFPGAN enhancer
    python download_models.py --fp32          # also the full-precision swapper
    python download_models.py --verify        # SHA-256 check of installed files
    python download_models.py --accept-license --enhancer   # non-interactive

Models are stored in ./models (override with the VISAGE_MODELS_DIR variable).
"""

from __future__ import annotations

import argparse
import sys
import time

from visage.engine import models as M
from visage.engine.paths import models_dir

LICENCE = f"""
=====================================================================
 MODEL LICENCES - please read
=====================================================================
 * InsightFace buffalo_l + inswapper_128
   {M.INSIGHTFACE_LICENSE}
   buffalo_l comes from the official InsightFace GitHub release.
   inswapper_128 is fetched from the public FaceFusion asset mirror
   on GitHub (InsightFace no longer hosts it). Files are verified
   against SHA-256 hashes.
 * GFPGAN v1.4 (optional enhancer)
   {M.GFPGAN_LICENSE}

 Only process faces of people who have given their consent.
=====================================================================
"""


_last_len = [0]


def bar(done: int, total: int, phase: str, t0: float) -> None:
    frac = done / max(total, 1)
    width = 30
    fill = int(frac * width)
    speed = done / max(time.perf_counter() - t0, 1e-3) / 1e6 if phase == "Downloading" else 0
    extra = f" {done / 1e6:7.1f}/{total / 1e6:.0f} MB {speed:5.1f} MB/s" if phase == "Downloading" else ""
    line = f"   [{'#' * fill}{'.' * (width - fill)}] {frac * 100:5.1f}% {phase[:26]:<26}{extra}"
    # Blank out what is left of a longer previous line (\r only moves the cursor).
    sys.stdout.write("\r" + line + " " * max(0, _last_len[0] - len(line)))
    _last_len[0] = len(line)
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accept-license", action="store_true", help="accept the licence terms")
    ap.add_argument("--enhancer", action="store_true", help="also install GFPGAN v1.4")
    ap.add_argument("--fp32", action="store_true", help="also install the FP32 swapper")
    ap.add_argument("--verify", action="store_true", help="verify installed files and exit")
    args = ap.parse_args()

    root = models_dir()
    print(f"Models folder: {root}")
    if args.verify:
        ok = True
        for pkg in M.PACKAGES:
            st = M.package_status(pkg)
            if not st.installed:
                print(f"  -  {pkg.title}: not installed")
                continue
            res = M.verify_package(pkg)
            good = all(res.values())
            ok &= good
            print(f"  {'OK' if good else 'BAD'}  {pkg.title}" + ("" if good else f"  {res}"))
        return 0 if ok else 1

    wanted = list(M.missing_required_keys())
    if args.fp32 and not M.package_status(M.PACKAGE_BY_KEY["inswapper_fp32"]).installed:
        wanted.append("inswapper_fp32")
    if args.enhancer and not M.package_status(M.PACKAGE_BY_KEY["gfpgan"]).installed:
        wanted.append("gfpgan")
    if not wanted:
        print("All requested models are already installed.")
        return 0

    print(LICENCE)
    if not args.accept_license:
        try:
            answer = input("Type 'yes' to accept the licence terms and download: ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            print("Not accepted - nothing was downloaded. You can download the models later from "
                  "the app (Models button).")
            return 2

    total = sum(M.PACKAGE_BY_KEY[k].download_size for k in wanted)
    print(f"Downloading {len(wanted)} package(s), {M.human_size(total)} in total.\n")
    for key in wanted:
        pkg = M.PACKAGE_BY_KEY[key]
        print(f" > {pkg.title}")
        t0 = time.perf_counter()
        for attempt in range(1, 4):
            try:
                M.install_package(pkg, lambda d, t, ph: bar(d, t, ph, t0))
                print("\n   verified and installed")
                _last_len[0] = 0
                break
            except KeyboardInterrupt:
                print("\nInterrupted - run again to resume the download.")
                return 130
            except Exception as exc:
                print(f"\n   attempt {attempt} failed: {exc}")
                if attempt == 3:
                    print("   Giving up. Check your internet connection and run again "
                          "(partial downloads resume).")
                    return 1
                time.sleep(2 * attempt)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
