#!/usr/bin/env python3
"""
Pre-presentation health check for HareketKoçu.
Verifies models, reference videos, warm caches, audio assets, and disk hygiene.

Usage:
    .venv/bin/python scripts/preflight.py [--camera]
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.motion import cache_path
from core.moves import MoveLibrary
from core.pose_detector import MODEL_FILES


def _dir_size_mb(path):
    total = 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total / (1024 * 1024)


def main():
    ap = argparse.ArgumentParser(description="HareketKoçu pre-presentation preflight check.")
    ap.add_argument("--camera", action="store_true", help="Also verify the default webcam opens with OpenCV.")
    args = ap.parse_args()

    ok_all = True

    def check(label, passed, detail="", warn_only=False):
        nonlocal ok_all
        tag = "OK  " if passed else ("WARN" if warn_only else "FAIL")
        if not passed and not warn_only:
            ok_all = False
        print(f"[{tag}] {label}" + (f" — {detail}" if detail else ""))

    # 1. Pose model weights
    for mode, fname in MODEL_FILES.items():
        p = os.path.join(ROOT, fname)
        exists = os.path.isfile(p)
        size = f"{os.path.getsize(p) / (1024 * 1024):.1f} MB" if exists else "missing (will download on first run)"
        check(f"Model ({mode}): {fname}", exists, size)

    # 2. Library references & warm caches
    moves_dir = os.path.join(ROOT, "moves")
    cache_dir = os.path.join(ROOT, "cache")
    lib = MoveLibrary(moves_dir, cache_dir)
    ids = lib.ids()
    check("Move library", len(ids) > 0, f"{len(ids)} moves: {', '.join(ids)}")
    for mid in ids:
        ref = lib.reference_path(mid)
        have_ref = os.path.isfile(ref)
        check(f"  {mid} reference video", have_ref, os.path.basename(ref))
        if have_ref:
            cp = cache_path(ref, cache_dir, "accurate")
            check(f"  {mid} cached keypoints", os.path.isfile(cp),
                  "warm" if os.path.isfile(cp) else "cold (start app 2 min early)", warn_only=True)

    # 3. Studio voice clips
    for lang in ("tr", "en"):
        adir = os.path.join(ROOT, "static", "audio", lang)
        n = len([f for f in os.listdir(adir) if f.endswith(".mp3")]) if os.path.isdir(adir) else 0
        check(f"Voice clips ({lang})", n >= 20, f"{n} mp3 files", warn_only=True)

    # 4. Results folder hygiene
    rdir = os.path.join(ROOT, "results")
    if os.path.isdir(rdir):
        mb = _dir_size_mb(rdir)
        legacy = [f for f in os.listdir(rdir) if os.path.isfile(os.path.join(rdir, f)) and not f.startswith(".")]
        check("Results folder size", mb < 250, f"{mb:.1f} MB", warn_only=True)
        if legacy:
            check("Legacy flat files in results/", False, f"{len(legacy)} old pre-v4 files", warn_only=True)

    # 5. Optional camera check
    if args.camera:
        import cv2
        cap = cv2.VideoCapture(0)
        opened = cap.isOpened()
        ok_frame = opened and cap.read()[0]
        cap.release()
        check("Default webcam", bool(ok_frame), "frame captured" if ok_frame else "unavailable")

    print("\nPreflight:", "READY FOR PRESENTATION" if ok_all else "ACTION REQUIRED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
