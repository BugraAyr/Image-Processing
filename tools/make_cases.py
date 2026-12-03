#!/usr/bin/env python3
"""
Controlled test cases: edited copies of a reference clip for which the correct alignment is known.

    python tools/make_cases.py                 # jump-shot reference -> moves/jump-shot/attempts/

slow-pause       the same shot with a non-uniform time warp: normal speed, then the dip at half speed,
                 a 0.6 s hold at the set point (deepest knee bend), the release at 0.7x and the
                 follow-through at 1.5x. Ground truth: the source frame of every output frame.
small-offcentre  every frame shrunk to 0.6x and moved to the lower right of a plain grey canvas of the
                 same size. Ground truth: p_case = 0.6 * p_ref + offset.

Each video gets a sidecar <name>.json with the ground truth, which scripts/alignment_check.py reads.
These are synthetic (the same person against themself): they test the alignment, not the coaching.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.aligned import video_writer  # noqa: E402
from core.features import FEATURES  # noqa: E402
from core.io_utils import open_video  # noqa: E402
from core.motion import extract_motion  # noqa: E402

SCALE, MARGIN, GREY = 0.6, 0.04, 118


def read_frames(path):
    cap = open_video(path)
    frames = []
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    finally:
        cap.release()
    return frames


def _steps(a, b, speed):
    """Source positions from a to b (inclusive start, exclusive end) played at `speed`."""
    return list(np.arange(a, b, speed))


def slow_pause_map(motion, fps):
    """Source frame per output frame, anchored at the deepest knee bend of the active range."""
    a, b = motion.active_range()
    knees = [k for k, f in enumerate(FEATURES) if f["id"] in ("left_knee", "right_knee")]
    bend = np.nanmean(motion.features[a:b + 1, knees], axis=1)
    k = a + int(np.nanargmin(bend))
    n = len(motion)
    d0, r1 = max(0, k - int(0.7 * fps)), min(n, k + int(0.8 * fps))
    pos = (_steps(0, d0, 1.0) + _steps(d0, k, 0.5) + [k] * int(round(0.6 * fps))
           + _steps(k, r1, 0.7) + _steps(r1, n, 1.5))
    return [min(n - 1, int(round(p))) for p in pos], {"set_point": k, "dip_start": d0, "release_end": r1}


def small_offcentre(frame, w, h):
    sw, sh = int(round(w * SCALE)), int(round(h * SCALE))
    dx, dy = w - sw - int(MARGIN * w), h - sh - int(MARGIN * h)
    out = np.full((h, w, 3), GREY, np.uint8)
    out[dy:dy + sh, dx:dx + sw] = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    return out, (dx, dy), (sw / w, sh / h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--move", default="jump-shot")
    args = ap.parse_args()
    mdir = os.path.join(ROOT, "moves", args.move)
    ref_path = os.path.join(mdir, "reference.mp4")
    out_dir = os.path.join(mdir, "attempts")
    os.makedirs(out_dir, exist_ok=True)

    frames = read_frames(ref_path)
    h, w = frames[0].shape[:2]
    motion = extract_motion(ref_path, cache_dir=os.path.join(ROOT, "cache"))
    fps = motion.fps

    src, marks = slow_pause_map(motion, fps)
    path = os.path.join(out_dir, "synthetic-slow-pause.mp4")
    wr = video_writer(path, w, h, fps)
    try:
        for s in src:
            wr.send(np.ascontiguousarray(frames[s]))
    finally:
        wr.close()
    truth = {"kind": "time_warp", "source": "reference.mp4", "fps": fps, "ref_frame": src, **marks,
             "ref_seconds": round(len(frames) / fps, 2), "case_seconds": round(len(src) / fps, 2)}
    with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=1)
    print(f"{path}: {len(frames)} -> {len(src)} frames, hold at reference frame {marks['set_point']}")

    path = os.path.join(out_dir, "synthetic-small-offcentre.mp4")
    wr = video_writer(path, w, h, fps)
    try:
        for f in frames:
            img, off, sc = small_offcentre(f, w, h)
            wr.send(np.ascontiguousarray(img))
    finally:
        wr.close()
    truth = {"kind": "similarity", "source": "reference.mp4", "scale": [round(sc[0], 4), round(sc[1], 4)],
             "offset": list(off), "ref_frame": list(range(len(frames)))}
    with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=1)
    print(f"{path}: scale {SCALE}, offset {off}")


if __name__ == "__main__":
    main()
