#!/usr/bin/env python3
"""
Pre-presentation health check for HareketKoçu.
Verifies models, required demo reference videos, readable caches, audio assets, and disk hygiene.

Usage:
    .venv/bin/python scripts/preflight.py [--camera]
"""
import argparse
import os
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.io_utils import open_video
from core.motion import cache_path
from core.moves import MoveLibrary
from core.pose_detector import BACKEND, MODEL_FILES

REQUIRED_MOVES = ("jump-shot", "set-shot")
MIN_MODEL_BYTES = 1_000_000  # reject 0-byte or truncated stubs
MAX_DEMO_RUNS = 5  # more than this and the backup result is hard to find under "Recent analyses"


def _check_model(path):
    """Verify model exists, meets minimum size, and is a readable PyTorch ZIP archive."""
    if not os.path.isfile(path):
        return False, "missing"
    size_b = os.path.getsize(path)
    if size_b < MIN_MODEL_BYTES:
        return False, f"invalid ({size_b} B)"
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            if path.endswith(".task"):   # MediaPipe bundle: detector + landmark model
                if not any(n.endswith(".tflite") for n in names):
                    return False, "corrupt model (no .tflite inside the .task bundle)"
            elif not any(n.endswith("data.pkl") for n in names):
                return False, "corrupt model (missing data.pkl)"
    except zipfile.BadZipFile:
        return False, "corrupt model (not a valid model archive)"
    return True, f"{size_b / (1024 * 1024):.1f} MB"


def _check_video(path):
    """Verify reference video opens with OpenCV and decodes at least one frame."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False, "missing or empty"
    cap = open_video(path)
    try:
        if not cap.isOpened():
            return False, "unreadable video"
        ok, fr = cap.read()
        if not ok or fr is None or fr.size == 0:
            return False, "cannot decode frame"
        h, w = fr.shape[:2]
        return True, f"{os.path.basename(path)} ({w}×{h})"
    finally:
        cap.release()


def _dir_size_mb(path):
    total = 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total / (1024 * 1024)


def _check_npz(path):
    """Verify a cached motion .npz can be loaded and contains non-empty keypoints."""
    try:
        with np.load(path) as d:
            kpts = d["kpts"]
            _ = float(d["fps"]), int(d["w"]), int(d["h"])
            if kpts.ndim != 3 or kpts.shape[0] < 1 or kpts.shape[1:] != (17, 3):
                return False, f"unexpected shape {kpts.shape}"
            return True, f"warm ({len(kpts)} frames)"
    except Exception as e:
        return False, f"corrupt cache ({e})"


def run_preflight(root=ROOT, check_camera=False):
    ok_all = True
    lines = []

    def check(label, passed, detail="", warn_only=False):
        nonlocal ok_all
        tag = "OK  " if passed else ("WARN" if warn_only else "FAIL")
        if not passed and not warn_only:
            ok_all = False
        lines.append(f"[{tag}] {label}" + (f" — {detail}" if detail else ""))

    # 0. Pose backend: the numbers in README.md, eval_report/ and DEMO.md were measured with MediaPipe
    check("Pose model", BACKEND == "mediapipe",
          "MediaPipe" if BACKEND == "mediapipe" else
          f"{BACKEND}: MediaPipe is not installed (pip install -r requirements.txt) or YOLO was chosen in "
          "Settings; the reported numbers are MediaPipe's", warn_only=True)

    # 1. Pose model weights (valid non-empty PyTorch archives)
    for mode, fname in MODEL_FILES.items():
        valid, detail = _check_model(os.path.join(root, fname))
        check(f"Model ({mode}): {fname}", valid, detail)

    # 2. Required demo moves + library references (must decode a frame) & readable caches
    moves_dir = os.path.join(root, "moves")
    cache_dir = os.path.join(root, "cache")
    lib = MoveLibrary(moves_dir, cache_dir)
    ids = lib.ids()
    check("Move library", len(ids) > 0, f"{len(ids)} moves: {', '.join(ids)}")

    for req in REQUIRED_MOVES:
        if req not in ids:
            check(f"  {req} (required by DEMO.md)", False, "missing from moves/")

    for mid in ids:
        ref = lib.reference_path(mid)
        have_ref, vdetail = _check_video(ref)
        check(f"  {mid} reference video", have_ref, vdetail)
        if have_ref:
            cp = cache_path(ref, cache_dir, "accurate")
            if os.path.isfile(cp):
                ok_npz, msg = _check_npz(cp)
                check(f"  {mid} cached keypoints", ok_npz, msg, warn_only=False)
            else:
                check(f"  {mid} cached keypoints", False, "cold (start app 2 min early)", warn_only=True)

    # 3. Studio voice clips
    for lang in ("tr", "en"):
        adir = os.path.join(root, "static", "audio", lang)
        n = len([f for f in os.listdir(adir) if f.endswith(".mp3")]) if os.path.isdir(adir) else 0
        check(f"Voice clips ({lang})", n >= 20, f"{n} mp3 files", warn_only=True)

    # 4. Results folder hygiene
    rdir = os.path.join(root, "results")
    if os.path.isdir(rdir):
        mb = _dir_size_mb(rdir)
        legacy = [f for f in os.listdir(rdir) if os.path.isfile(os.path.join(rdir, f)) and not f.startswith(".")]
        check("Results folder size", mb < 250, f"{mb:.1f} MB", warn_only=True)
        runs = [f for f in os.listdir(rdir) if os.path.isfile(os.path.join(rdir, f, "report.json"))]
        check("Recent analyses list", len(runs) <= MAX_DEMO_RUNS,
              f"{len(runs)} saved runs" + ("" if len(runs) <= MAX_DEMO_RUNS
                                           else " — delete test runs with × so the backup is easy to find"),
              warn_only=True)
        if legacy:
            check("Legacy flat files in results/", False, f"{len(legacy)} old pre-v4 files", warn_only=True)

    # 5. Optional camera check
    if check_camera:
        import cv2
        cap = cv2.VideoCapture(0)
        opened = cap.isOpened()
        ok_frame = opened and cap.read()[0]
        cap.release()
        check("Default webcam", bool(ok_frame), "frame captured" if ok_frame else "unavailable")

    return ok_all, lines


def main():
    ap = argparse.ArgumentParser(description="HareketKoçu pre-presentation preflight check.")
    ap.add_argument("--camera", action="store_true", help="Also verify the default webcam opens with OpenCV.")
    args = ap.parse_args()
    ok_all, lines = run_preflight(ROOT, check_camera=args.camera)
    print("\n".join(lines))
    print("\nPreflight:", "READY FOR PRESENTATION" if ok_all else "ACTION REQUIRED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
