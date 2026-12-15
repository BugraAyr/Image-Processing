#!/usr/bin/env python3
"""
Lightweight stage-by-stage performance profiler for HareketKoçu.
Writes nothing to results/ (uses a temporary directory) and prints a wall-clock breakdown
of every pipeline stage so optimization passes have a repeatable baseline.

Usage:
    .venv/bin/python scripts/perf_profile.py [move] [attempt_rel] [--cold] [--no-video]
"""
import argparse
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.aligned import render_aligned
from core.analysis import analyze
from core.ball import track_basketball
from core.comparator import dtw_align, find_repetitions, get_weights, user_to_ref_map
from core.features import sequence_features, smooth_keypoints
from core.motion import extract_motion
from core.moves import MoveLibrary
from core.overlay import render_compare, render_overlay
from core.pose_detector import BACKEND, PoseDetector


def _ms(t0):
    return (time.perf_counter() - t0) * 1000.0


def main():
    ap = argparse.ArgumentParser(description="Profile HareketKoçu pipeline stages.")
    ap.add_argument("move", nargs="?", default="set-shot")
    ap.add_argument("attempt", nargs="?", default="attempts/wide-camera.mp4")
    ap.add_argument("--cold", action="store_true", help="bypass keypoint cache to measure pose detection")
    ap.add_argument("--no-video", action="store_true", help="skip video rendering stages")
    args = ap.parse_args()

    lib = MoveLibrary(os.path.join(ROOT, "moves"), os.path.join(ROOT, "cache"))
    mv = lib.get(args.move)
    ref_path = lib.reference_path(args.move, mv)
    user_path = os.path.join(ROOT, "moves", args.move, args.attempt)
    if not os.path.isfile(ref_path) or not os.path.isfile(user_path):
        sys.exit(f"missing clip: {ref_path} or {user_path}")

    cache_dir = os.path.join(ROOT, "cache")
    weights = get_weights(mv.get("focus", "full"))
    rows = []

    with tempfile.TemporaryDirectory(prefix="hk_prof_") as tmp:
        cdir = tmp if args.cold else cache_dir
        det = PoseDetector() if args.cold else None

        t0 = time.perf_counter()
        ref = extract_motion(ref_path, det, cdir, use_cache=not args.cold)
        rows.append(("extract_ref", _ms(t0), f"{len(ref)} frames ({'cold' if args.cold else 'cached'})"))

        t0 = time.perf_counter()
        user = extract_motion(user_path, det, cdir, use_cache=not args.cold)
        rows.append(("extract_user", _ms(t0), f"{len(user)} frames ({'cold' if args.cold else 'cached'})"))

        t0 = time.perf_counter()
        sm = smooth_keypoints(user.kpts_raw, user.detected, user.fps)
        rows.append(("smooth_keypoints", _ms(t0), f"{len(user)} frames"))

        t0 = time.perf_counter()
        sequence_features(user.kpts_raw, user.detected, user.fps, smoothed=sm)
        rows.append(("sequence_features", _ms(t0), f"{len(user)} frames"))

        a, b = ref.active_range()
        R = ref.features[a:b + 1]
        t0 = time.perf_counter()
        reps = find_repetitions(user.features, R, weights=weights, fps_ratio=user.fps / ref.fps)
        rows.append(("find_repetitions", _ms(t0), f"{len(reps)} reps, {len(user)}x{len(R)}"))

        t0 = time.perf_counter()
        dtw_align(user.features, R, weights=weights)
        rows.append(("dtw_align_full", _ms(t0), f"{len(user)}x{len(R)}"))

        if mv.get("category") not in ("fitness", "yoga"):
            t0 = time.perf_counter()
            track_basketball(user_path, user)
            rows.append(("track_basketball", _ms(t0), "user clip"))

        t0 = time.perf_counter()
        rep = analyze(
            ref_path, user_path, out_dir=tmp, cache_dir=cdir,
            mirror=mv.get("mirror", "auto"), focus=mv.get("focus", "full"),
            move_id=args.move, render_video=not args.no_video,
            detector=(lambda: det) if det is not None else None,
            ref_motion=ref, track_ball=mv.get("category") not in ("fitness", "yoga"),
        )
        rows.append(("analyze_e2e", _ms(t0), f"render_video={not args.no_video}, score={rep['scores']['overall']}"))

        if not args.no_video:
            u2r = user_to_ref_map([(u, r) for u, r in (reps[0]["path"] if reps else [(0, 0)])], len(user))
            t0 = time.perf_counter()
            render_aligned(ref, user, u2r, os.path.join(tmp, "aligned.mp4"))
            rows.append(("render_aligned", _ms(t0), f"{len(user)} frames"))

            frames = [{"i": i, "ref_i": int(u2r[i]), "outside": False, "joints": []} for i in range(len(user))]
            p_al = os.path.join(tmp, "ov_aligned.mp4")
            p_raw = os.path.join(tmp, "ov_raw.mp4")
            t0 = time.perf_counter()
            render_overlay(ref, user, frames, [], u2r, False, p_al, temporal="dtw", spatial="pelvis", lang="en")
            rows.append(("render_overlay_aligned", _ms(t0), f"{len(user)} frames"))

            t0 = time.perf_counter()
            render_overlay(ref, user, frames, [], u2r, False, p_raw, temporal="index", spatial="none", lang="en")
            rows.append(("render_overlay_raw", _ms(t0), f"{len(user)} frames"))

            t0 = time.perf_counter()
            render_compare(p_raw, p_al, os.path.join(tmp, "ov_compare.mp4"), lang="en")
            rows.append(("render_compare", _ms(t0), f"{len(user)} frames"))

    print(f"\nHareketKoçu perf profile  [backend={BACKEND}, move={args.move}, attempt={args.attempt}]\n")
    print(f"  {'stage':24s} {'time (ms)':>10s}  notes")
    print(f"  {'-' * 24} {'-' * 10}  {'-' * 36}")
    for name, ms, note in rows:
        print(f"  {name:24s} {ms:10.1f}  {note}")
    print()


if __name__ == "__main__":
    main()
