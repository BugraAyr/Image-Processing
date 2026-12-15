"""
Labelled benchmark: does the score rank correct takes above deliberately wrong ones?

Dataset layout (HareketKocu_dogru_yanlis):
  <exercise>/orijinal_dogru.mp4            reference
  <exercise>/test1_dogru.mp4               another correct take (same person, camera, room)
  <exercise>/testN_YANLIS_<what>.mp4       a deliberately wrong take
  basketbol/<NN_case>/orijinal.mp4 + test.mp4

Checks
  fitness:    every *_dogru test scores higher than every *YANLIS* test of the same exercise
  basketball: 01 > 04 ≈ 02 > 05 > 07 > 06 > 09 (see basketbol/BENIOKU_basketbol.md); here the
              robust part is checked: 01, 02, 04 above 06, 07 and 09; 09 lowest

Usage:
  python scripts/benchmark.py <dataset_dir> [--backend mediapipe|yolo] [--json out.json]
The backend can also be chosen with POSE_BACKEND; it must be set before core is imported.
"""
import argparse
import glob
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--backend", choices=["mediapipe", "yolo"])
    ap.add_argument("--json")
    ap.add_argument("--only", help="comma-separated folder names")
    args = ap.parse_args()
    if args.backend:
        os.environ["POSE_BACKEND"] = args.backend
    sys.path.insert(0, ROOT)
    from core.analysis import analyze
    from core.pose_detector import BACKEND, PoseDetector

    det = PoseDetector()
    rows, checks = [], []
    only = set(args.only.split(",")) if args.only else None

    with tempfile.TemporaryDirectory(prefix="hk_bench_") as bench_out:
        def run(ref, test, group, label):
            t = time.time()
            r = analyze(ref, test, out_dir=bench_out, cache_dir=os.path.join(ROOT, "cache"),
                        detector=lambda: det, render_video=False)
            s = r["scores"]
            row = {"group": group, "test": label, "overall": s["overall"], "pose": s["pose"], "rom": s["rom"],
                   "timing": s["timing"], "coverage": s["coverage"], "reps": len(r["reps"]), "mirrored": r["mirrored"],
                   "events": len(r["events"]), "bad": sum(e["severity"] == "bad" for e in r["events"]),
                   "match": (r.get("match") or {}).get("ok"), "sec": round(time.time() - t, 1)}
            rows.append(row)
            print(f"  {label:48s} {s['overall']!s:>5}  pose {s['pose']!s:>5}  rom {s['rom']!s:>5}  "
                  f"reps {row['reps']}  ev {row['events']} (bad {row['bad']})  match {row['match']}", flush=True)
            return row

        for d in sorted(glob.glob(os.path.join(args.dataset, "*"))):
            name = os.path.basename(d)
            if not os.path.isdir(d) or (only and name not in only):
                continue
            if name == "basketbol":
                print(f"[{name}]", flush=True)
                res = {}
                for case in sorted(glob.glob(os.path.join(d, "*"))):
                    if os.path.isfile(os.path.join(case, "test.mp4")):
                        res[os.path.basename(case)[:2]] = run(os.path.join(case, "orijinal.mp4"), os.path.join(case, "test.mp4"),
                                                              name, os.path.basename(case))["overall"] or 0
                if res:
                    good, bad = [res.get(k) for k in ("01", "02", "04")], [res.get(k) for k in ("06", "07", "09")]
                    ok = min(x for x in good if x is not None) > max(x for x in bad if x is not None)
                    checks.append({"group": name, "check": "01/02/04 > 06/07/09", "ok": bool(ok)})
                    ranked = {k: v for k, v in res.items() if k in ("01", "02", "04", "05", "06", "07", "09")}
                    if "09" in ranked:   # 03 (five shots) and 08 (other angle) are not part of the ranking
                        checks.append({"group": name, "check": "09 lowest of the ranked cases", "ok": ranked["09"] == min(ranked.values())})
                continue
            ref = os.path.join(d, "orijinal_dogru.mp4")
            if not os.path.isfile(ref):
                continue
            print(f"[{name}]", flush=True)
            good, bad = [], []
            for test in sorted(glob.glob(os.path.join(d, "test*.mp4"))):
                label = os.path.basename(test)[:-4]
                sc = run(ref, test, name, label)["overall"] or 0
                (bad if "YANLIS" in label else good).append(sc)
            if good and bad:
                checks.append({"group": name, "check": "correct > every wrong", "ok": min(good) > max(bad),
                               "margin": round(min(good) - max(bad), 1)})

    print(f"\nbackend: {BACKEND}")
    for c in checks:
        print(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['group']:22s} {c['check']}"
              + (f"  (margin {c['margin']})" if "margin" in c else ""))
    print(f"  {sum(c['ok'] for c in checks)}/{len(checks)} checks passed")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"backend": BACKEND, "rows": rows, "checks": checks}, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
