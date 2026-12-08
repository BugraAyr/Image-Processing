#!/usr/bin/env python3
"""
Alignment check on the controlled test cases (tools/make_cases.py), where the right answer is known.

    python scripts/alignment_check.py            # -> eval_report/alignment.md, alignment.json, videos
    python scripts/alignment_check.py --move jump-shot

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
from core.evidence import example_pair, joint_error  # noqa: E402
from core.motion import extract_motion  # noqa: E402
from core.overlay import VARIANTS, clip_scale, pelvis_track, temporal_map  # noqa: E402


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
    # an example frame pair for the demonstration (core/evidence.py: DTW right, equal frames far off)
    row["example_pair"] = None
    if truth["kind"] == "time_warp":
        i = example_pair(dtw_map, true_j, inside, ref.detected)
        if i is not None:
            row["example_pair"] = {"user": i, "ref_dtw": int(dtw_map[i]), "ref_true": int(true_j[i]),
                                   "ref_equal": int(idx_map[i])}
    return row


def write_md(rows, path, backend):
    L = ["# Alignment check (controlled cases)", "",
         "Synthetic copies of a reference clip with a known answer (`tools/make_cases.py`). "
         "Temporal error in frames inside the movement; joint error = mean distance between the drawn "
         f"reference joints and the detected user joints, in torso lengths. Pose model: {backend}.", "",
         "| Move | Case | DTW error, mean (max) | equal frame numbers, mean (max) | scale found (true) | joint error aligned / unaligned |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        t, sp = r["temporal"], r["spatial"]
        e = sp["joint_err_torso"]
        L.append(f"| {r['move']} | {r['case']} | {t['dtw']['mean']} ({t['dtw']['max']}) | "
                 f"{t['equal_frames']['mean']} ({t['equal_frames']['max']}) | {sp['scale_found']} ({sp['scale_true']}) | "
                 f"{e['both_aligned']} / {e['none']} |")
    L.append("")
    for r in rows:
        t, sp = r["temporal"], r["spatial"]
        e = sp["joint_err_torso"]
        L += [f"## {r['move']}: {r['case']}", "",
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
              "", "Videos (written by this script on your machine; not in the repository): " + ", ".join(f"`{v}`" for v in r["videos"].values() if v), ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--move", default="jump-shot,warrior-ii", help="comma-separated move ids")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval_report"))
    ap.add_argument("--lang", choices=["en", "tr"], default="en")
    args = ap.parse_args()
    runs = os.path.join(args.out, "alignment")
    shutil.rmtree(runs, ignore_errors=True)
    rows = []
    for move in args.move.split(","):
        cases = sorted(glob.glob(os.path.join(ROOT, "moves", move, "attempts", "synthetic-*.json")))
        cases = [c for c in cases if os.path.isfile(c[:-5] + ".mp4")]
        if not cases:
            print(f"[{move}] no cases: run python tools/fetch_moves.py (or tools/make_cases.py --move {move})")
            continue
        mdir = os.path.join(runs, move)
        os.makedirs(mdir)
        for c in cases:
            row = check(c, mdir, os.path.join(ROOT, "cache"), args.lang)
            row["move"] = move
            row["videos"] = {k: v and os.path.relpath(os.path.join(mdir, v), ROOT).replace(os.sep, "/")
                             for k, v in row["videos"].items()}
            rows.append(row)
    if not rows:
        sys.exit("no cases")
    from core.pose_detector import MODEL_NAMES
    with open(os.path.join(args.out, "alignment.json"), "w", encoding="utf-8") as f:
        json.dump({"model": MODEL_NAMES["accurate"], "rows": rows}, f, indent=1)
    write_md(rows, os.path.join(args.out, "alignment.md"), MODEL_NAMES["accurate"])
    print(open(os.path.join(args.out, "alignment.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
