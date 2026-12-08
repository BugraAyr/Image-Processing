#!/usr/bin/env python3
"""
How steady are the drawn keypoints? The detector's raw output against what the app draws.

    python scripts/keypoint_stability.py   # -> eval_report/stability.md, stability.json

Every video of the library (moves/*/reference.mp4, moves/*/attempts/*.mp4), from the keypoint cache
(detected once if missing). Per video, over the 12 body joints while the person is in the picture:

  blinks      a joint changes how it is drawn (solid, dashed or not at all) from one frame to the next
  short runs  a drawing style that lasts less than 0.2 s between two others: a visible flicker
  flashes     a joint more than 0.15 torso lengths away from the midpoint of its two neighbours:
              one frame drawn somewhere else
  wobble      frame-to-frame acceleration of the solid joints, 95th percentile, in torso lengths

Solid = confidence >= MIN_CONF (0.35), dashed = >= 0.03 (a hidden limb, drawn by the browser).
The synthetic copies (tools/make_cases.py) show the reference's motion again, slowed down or smaller
and moved, with a known answer: copy frame t is reference frame ref_frame[t], carried over by a known
scale and offset. The same body seen again should give the same joints, so the distance between the
copy's joints and the reference's joints carried over (detector output on both, or drawn on both), in
torso lengths, measures how consistent the keypoints are.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.features import MIN_CONF  # noqa: E402
from core.motion import extract_motion  # noqa: E402

BODY = list(range(5, 17))
DASHED = 0.03
METRICS = ("blinks", "short_runs", "flashes", "wobble_p95")


def _scale(k, det):
    tor = np.linalg.norm((k[:, 5, :2] + k[:, 6, :2]) / 2 - (k[:, 11, :2] + k[:, 12, :2]) / 2, axis=1)
    ok = det & (tor > 1) & (k[:, [5, 6, 11, 12], 2] >= MIN_CONF).all(axis=1)
    return float(np.median(tor[ok])) if ok.any() else float("nan")


def stability(k, det, fps, scale):
    """The four numbers above for keypoints k (T, 17, 3), the person present where det."""
    T = len(k)
    solid = (k[:, :, 2] >= MIN_CONF) & det[:, None]
    dashed = (k[:, :, 2] >= DASHED) & ~solid & det[:, None]
    style = np.where(solid, 2, np.where(dashed, 1, 0))[:, BODY]
    both = det[1:] & det[:-1]
    blinks = int(((style[1:] != style[:-1]) & both[:, None]).sum())
    r = max(2, int(round(0.2 * fps)))
    short = 0
    for s in style.T:
        t = 0
        while t < T:
            e = t
            while e + 1 < T and s[e + 1] == s[t] and det[e + 1]:
                e += 1
            if t > 0 and e < T - 1 and det[t - 1] and det[e + 1] and e - t + 1 < r:
                short += 1
            t = e + 1
    drawn = (solid | dashed)[:, BODY]
    xy = k[:, BODY, :2].astype(np.float64)
    ok3 = drawn[:-2] & drawn[1:-1] & drawn[2:]
    mid = np.linalg.norm(xy[1:-1] - (xy[:-2] + xy[2:]) / 2, axis=-1) / scale
    acc = np.linalg.norm(xy[:-2] - 2 * xy[1:-1] + xy[2:], axis=-1) / scale
    sol3 = ok3 & solid[1:-1, BODY]
    return {"blinks": blinks, "short_runs": short, "flashes": int(((mid > 0.15) & ok3).sum()),
            "wobble_p95": round(float(np.percentile(acc[sol3], 95)), 4) if sol3.any() else None}


def known_answer(copy_path, ref_path, cache):
    """Mean distance of the copy's joints to the reference's joints carried over: detector output on
    both (raw) and drawn on both (drawn)."""
    with open(copy_path[:-4] + ".json", encoding="utf-8") as fh:
        t = json.load(fh)
    mc, mr = extract_motion(copy_path, cache_dir=cache), extract_motion(ref_path, cache_dir=cache)
    n = min(len(mc), len(t["ref_frame"]))
    rf = np.minimum(np.asarray(t["ref_frame"][:n]), len(mr) - 1)
    out = {}
    for name, k, truth in (("raw", mc.kpts_raw, mr.kpts_raw), ("drawn", mc.kpts, mr.kpts)):
        k, truth = k[:n].astype(np.float64), truth[rf].astype(np.float64)
        if t["kind"] == "similarity":
            truth[:, :, :2] = truth[:, :, :2] * np.asarray(t["scale"]) + np.asarray(t["offset"])
        sc = _scale(truth, mr.detected[rf])
        ok = (k[:, BODY, 2] >= MIN_CONF) & (truth[:, BODY, 2] >= MIN_CONF) & mc.detected[:n, None] & mr.detected[rf][:, None]
        d = np.linalg.norm(k[:, BODY, :2] - truth[:, BODY, :2], axis=-1)[ok] / sc
        out[name] = {"mean": round(float(d.mean()), 4), "p95": round(float(np.percentile(d, 95)), 4), "joints": int(ok.sum())}
    out["kind"] = t["kind"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "eval_report"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache"))
    a = ap.parse_args()
    videos = sorted(glob.glob(os.path.join(ROOT, "moves", "*", "reference.mp4")) +
                    glob.glob(os.path.join(ROOT, "moves", "*", "attempts", "*.mp4")))
    rows = []
    for p in videos:
        m = extract_motion(p, cache_dir=a.cache)
        sc = _scale(m.kpts, m.detected)
        rel = os.path.relpath(p, os.path.join(ROOT, "moves"))
        row = {"video": rel, "move": rel.split(os.sep)[0], "frames": len(m),
               "raw": stability(m.kpts_raw, m.detected, m.fps, sc), "drawn": stability(m.kpts, m.detected, m.fps, sc)}
        if os.path.basename(p).startswith("synthetic-") and os.path.isfile(p[:-4] + ".json"):
            row["known_answer"] = known_answer(p, os.path.join(os.path.dirname(os.path.dirname(p)), "reference.mp4"), a.cache)
        rows.append(row)
        print(f"{rel}: {row['raw']} -> {row['drawn']}", flush=True)

    total = {w: {k: int(sum(r[w][k] for r in rows)) for k in METRICS[:3]} for w in ("raw", "drawn")}
    for w in ("raw", "drawn"):
        v = [r[w]["wobble_p95"] for r in rows if r[w]["wobble_p95"] is not None]
        total[w]["wobble_p95_median"] = round(float(np.median(v)), 4)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "stability.json"), "w", encoding="utf-8") as fh:
        json.dump({"min_conf": MIN_CONF, "total": total, "videos": rows}, fh, indent=1)

    L = ["# Keypoint stability: detector output against the drawn keypoints", "",
         "Generated by `scripts/keypoint_stability.py`. Blinks, short runs and flashes are counts over the 12 body "
         "joints; wobble is the 95th percentile of frame-to-frame acceleration of solid joints, in torso lengths.", "",
         "## All videos", "",
         f"{len(rows)} videos, {sum(r['frames'] for r in rows)} frames.", "",
         "| | blinks | short runs (< 0.2 s) | flashes | wobble (median of videos) |", "|---|---:|---:|---:|---:|"]
    for w, name in (("raw", "detector output"), ("drawn", "drawn (after cleaning)")):
        t = total[w]
        L.append(f"| {name} | {t['blinks']} | {t['short_runs']} | {t['flashes']} | {t['wobble_p95_median']} |")
    L += ["", "## The same motion seen again (synthetic copies)", "",
          "Mean distance between the copy's joints and the reference's joints carried over by the known "
          "timing, scale and offset, torso lengths (95th percentile in brackets).", "",
          "| Copy | detector output | drawn |", "|---|---:|---:|"]
    for r in rows:
        k = r.get("known_answer")
        if k:
            L.append(f"| `{r['video']}` | {k['raw']['mean']} ({k['raw']['p95']}) | **{k['drawn']['mean']}** ({k['drawn']['p95']}) |")
    L += ["", "## Per video", "", "| Video | frames | blinks | short runs | flashes | wobble |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        f = lambda k: f"{r['raw'][k]} → **{r['drawn'][k]}**"
        L.append(f"| `{r['video']}` | {r['frames']} | {f('blinks')} | {f('short_runs')} | {f('flashes')} | {f('wobble_p95')} |")
    with open(os.path.join(a.out, "stability.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"\n{os.path.join(a.out, 'stability.md')}: raw {total['raw']} -> drawn {total['drawn']}")


if __name__ == "__main__":
    main()
