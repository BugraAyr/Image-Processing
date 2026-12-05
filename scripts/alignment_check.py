#!/usr/bin/env python3
"""
Alignment check on the controlled test cases (tools/make_cases.py), where the right answer is known.

    python scripts/alignment_check.py            # -> eval_report/alignment.md, alignment.json, videos

Temporal: for every frame inside the movement, |matched reference frame - true source frame|, for the
DTW match and for equal frame numbers.
Spatial: distance between the drawn reference joints and the user's detected joints, in torso lengths,
with the pelvis/torso alignment and without it. The test person is the reference person, so a correct
alignment leaves only detector noise. Also: recovered torso scale vs the true scale.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.analysis import analyze  # noqa: E402
from core.features import MIN_CONF  # noqa: E402
from core.motion import extract_motion  # noqa: E402
from core.overlay import (VARIANTS, clip_scale, median_torso, pelvis_track, raw_to_user,  # noqa: E402
                          ref_to_user, temporal_map)

BODY = list(range(5, 17))   # shoulders to ankles (the face points are not drawn)


def joint_error(ref, user, jmap, aligned, scale, rp, up):
    """Mean distance (in user torso lengths) between drawn reference joints and detected user joints."""
    torso = median_torso(user)
    errs = []
    for i in range(len(user)):
        uk, rk = user.kp(i), ref.kp(int(jmap[i]))
        if uk is None or rk is None:
            continue
        d = (ref_to_user(rk, rp[jmap[i]], up[i], scale) if aligned
             else raw_to_user(rk, (ref.width, ref.height), (user.width, user.height)))
        m = (uk[BODY, 2] >= MIN_CONF) & (rk[BODY, 2] >= MIN_CONF)
        if m.any():
            errs.append(float(np.linalg.norm(d[BODY][m, :2] - uk[BODY][m, :2], axis=1).mean()))
    return round(float(np.mean(errs)) / torso, 3) if errs else None


def frame_stats(err):
    err = np.abs(np.asarray(err, float))
    return {"mean": round(float(err.mean()), 2), "median": round(float(np.median(err)), 1),
            "max": int(err.max()), "within_2": round(float(np.mean(err <= 2)) * 100, 1)}


def check(case_json, out_dir, cache, lang):
    truth = json.load(open(case_json, encoding="utf-8"))
    mdir = os.path.dirname(os.path.dirname(case_json))
    ref_path, case_path = os.path.join(mdir, truth["source"]), case_json[:-5] + ".mp4"
    name = os.path.basename(case_json)[:-5]
    r = analyze(ref_path, case_path, out_dir, cache, move_id=os.path.basename(mdir), overlay_lang=lang,
                overlays=tuple(VARIANTS))
    ref, user = extract_motion(ref_path, cache_dir=cache), extract_motion(case_path, cache_dir=cache)
    n, nr = len(user), len(ref)
    true_j = np.asarray(truth["ref_frame"][:n])
    u2r = np.asarray(r["frames"]["ref_i"])
    inside = np.asarray(r["frames"]["rep"]) > 0
    dtw_map, idx_map = temporal_map(u2r, n, nr, "dtw"), temporal_map(u2r, n, nr, "index")
    rp, _ = pelvis_track(ref)
    up, _ = pelvis_track(user)
    s = clip_scale(ref, user, dtw_map)
    true_map = np.minimum(true_j, nr - 1)
    row = {
        "case": name, "kind": truth["kind"], "result": r["id"], "frames": n, "ref_frames": nr,
        "mirrored": r["mirrored"], "score": r["scores"]["overall"],
        "temporal": {"dtw": frame_stats((dtw_map - true_j)[inside]), "equal_frames": frame_stats((idx_map - true_j)[inside]),
                     "frames_compared": int(inside.sum())},
        "spatial": {
            "scale_found": round(s, 3) if s else None,
            "scale_true": round(float(np.mean(truth["scale"])), 3) if "scale" in truth else 1.0,
            "joint_err_torso": {
                "both_aligned": joint_error(ref, user, dtw_map, True, s, rp, up),
                "time_only": joint_error(ref, user, dtw_map, False, s, rp, up),
                "space_only": joint_error(ref, user, idx_map, True, s, rp, up),
                "none": joint_error(ref, user, idx_map, False, s, rp, up),
                "true_time_aligned_space": joint_error(ref, user, true_map, True, s, rp, up),
            }},
        "videos": {k: b.get("video") for k, b in r["blends"].items()},
    }
    # an example frame pair for the report: inside the movement, where DTW and equal frames differ most
    # (only for a time warp: with unchanged timing every pair is trivially i = i)
    row["example_pair"] = None
    if truth["kind"] == "time_warp":
        i = int(np.argmax(np.where(inside, np.abs(dtw_map - idx_map), -1)))
        row["example_pair"] = {"user": i, "ref_dtw": int(dtw_map[i]), "ref_true": int(true_j[i]),
                               "ref_equal": int(idx_map[i])}
    return row


def write_md(rows, path):
    L = ["# Alignment check (controlled cases)", "",
         "Synthetic copies of the reference clip with a known answer (`tools/make_cases.py`). "
         "Temporal error in frames inside the movement; joint error = mean distance between the drawn "
         "reference joints and the detected user joints, in torso lengths.", ""]
    for r in rows:
        t, sp = r["temporal"], r["spatial"]
        e = sp["joint_err_torso"]
        L += [f"## {r['case']}", "",
              f"{r['frames']} frames (reference {r['ref_frames']}); {t['frames_compared']} inside the movement.", "",
              "| Temporal match | mean err (frames) | median | max | within 2 frames |", "|---|---|---|---|---|",
              *[f"| {k.replace('_', ' ')} | {v['mean']} | {v['median']} | {v['max']} | {v['within_2']}% |"
                for k, v in (("DTW", t["dtw"]), ("equal frame numbers", t["equal_frames"]))], "",
              f"Torso scale found {sp['scale_found']} (true {sp['scale_true']}).", "",
              "| Overlay | joint error (torso lengths) |", "|---|---|",
              f"| time + space aligned | {e['both_aligned']} |", f"| time only | {e['time_only']} |",
              f"| space only | {e['space_only']} |", f"| none | {e['none']} |",
              f"| true timing + space aligned (detector noise floor) | {e['true_time_aligned_space']} |", "",
              (f"Example pair: user frame {r['example_pair']['user']} = reference frame {r['example_pair']['ref_dtw']} "
               f"by DTW (true {r['example_pair']['ref_true']}; equal frame numbers would give {r['example_pair']['ref_equal']})."
               if r["example_pair"] else "Timing unchanged in this case: it tests the spatial alignment only."),
              "", "Videos: " + ", ".join(f"`{v}`" for v in r["videos"].values() if v), ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--move", default="jump-shot")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval_report"))
    ap.add_argument("--lang", choices=["en", "tr"], default="en")
    args = ap.parse_args()
    cases = sorted(glob.glob(os.path.join(ROOT, "moves", args.move, "attempts", "synthetic-*.json")))
    if not cases:
        sys.exit("no cases: run python tools/make_cases.py first")
    runs = os.path.join(args.out, "alignment")
    shutil.rmtree(runs, ignore_errors=True)
    os.makedirs(runs)
    rows = [check(c, runs, os.path.join(ROOT, "cache"), args.lang) for c in cases]
    for r in rows:
        r["videos"] = {k: v and os.path.relpath(os.path.join(runs, v), ROOT) for k, v in r["videos"].items()}
    with open(os.path.join(args.out, "alignment.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    write_md(rows, os.path.join(args.out, "alignment.md"))
    print(open(os.path.join(args.out, "alignment.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
