"""
HareketKoçu — command line.

    python main.py moves                                       # list the move library
    python main.py analyze set-shot moves/set-shot/attempts/other-player.mp4
    python main.py analyze --ref reference.mp4 any-attempt.mp4 --strictness hard
    python main.py analyze jump-shot moves/jump-shot/attempts/teammate-take.mp4 --overlays all --lang en

The web interface (python app.py) is the main way to use the project; this is for batch runs
and for checking numbers in the course report.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("moves", help="list the move library")
    a = sub.add_parser("analyze", help="compare an attempt video with a reference")
    a.add_argument("move", nargs="?", help="move id from the library (or use --ref)")
    a.add_argument("attempt", help="attempt video")
    a.add_argument("--ref", help="reference video (instead of a library move)")
    a.add_argument("--strictness", choices=["easy", "normal", "hard"], default="normal")
    a.add_argument("--mirror", choices=["auto", "on", "off"], default="auto")
    a.add_argument("--no-video", action="store_true", help="skip the aligned comparison video")
    a.add_argument("--overlays", default="aligned,raw",
                   help="overlay videos to render: comma list of aligned, raw, time_only, space_only, or 'all' "
                        "(with aligned and raw, overlay_compare.mp4 shows the two side by side)")
    a.add_argument("--lang", choices=["en", "tr"], default="en", help="language of the labels in the overlay videos")
    a.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = ap.parse_args()

    from core.moves import MoveLibrary
    lib = MoveLibrary(os.path.join(ROOT, "moves"), os.path.join(ROOT, "cache"))
    if args.cmd == "moves":
        for mid in lib.ids():
            m = lib.get(mid)
            ok = "ok " if os.path.exists(lib.reference_path(mid)) else "missing"
            print(f"{mid:12s} {ok:8s} {m['name'].get('en', mid)}")
        return

    from core.analysis import analyze
    from core.overlay import VARIANTS
    overlays = list(VARIANTS) if args.overlays == "all" else [v.strip() for v in args.overlays.split(",") if v.strip()]
    bad = [v for v in overlays if v not in VARIANTS]
    if bad:
        ap.error(f"unknown overlay {bad[0]!r}; choose from {', '.join(VARIANTS)} or all")
    if args.ref:
        ref, move_id, focus, track_ball = args.ref, None, "full", True
    elif args.move:
        mv = lib.get(args.move)
        ref, move_id, focus = lib.reference_path(args.move, mv), args.move, mv.get("focus", "full")
        track_ball = mv.get("category") not in ("fitness", "yoga")
    else:
        ap.error("give a move id or --ref")

    def progress(stage, p, info):
        sys.stdout.write(f"\r{stage:<12} {'#' * int(p * 30):<30} {int(p * 100):3d}%")
        sys.stdout.flush()

    r = analyze(ref, args.attempt, os.path.join(ROOT, "results"), os.path.join(ROOT, "cache"), progress,
                mirror=args.mirror, strictness=args.strictness, focus=focus, move_id=move_id,
                render_video=not args.no_video, overlay_lang=args.lang, overlays=overlays, track_ball=track_ball)
    print()
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return
    s = r["scores"]
    print(f"\noverall {s['overall']}  ({s['verdict']})   pose {s['pose']}   range of motion {s['rom']}   timing {s['timing']}")
    print(f"repetitions {len(r['reps'])}, mirrored {r['mirrored']}, timings {r['timings']}")
    for e in r["events"]:
        print(f"  frame {e['peak_i']:4d}  {e['severity']:4s}  {e['id']}.{e['dir']:4s}  you {e['user']}°  ref {e['ref']}°")
    for name, b in (r.get("blends") or {}).items():
        if b.get("video") and "temporal" not in b:
            print(f"overlay {name:<10} results/{b['video']}  ({b['left']} | {b['right']}, side by side)")
        elif b.get("video"):
            print(f"overlay {name:<10} results/{b['video']}  (time {b['temporal']}, space {b['spatial']}"
                  + (f", torso scale x{b['scale']}" if b.get("scale") else "") + (", reflected" if b.get("reflected") else "") + ")")
        else:
            print(f"overlay {name:<10} FAILED: {b.get('error')}")
    print(f"\nreport: results/{r['id']}/report.json")


if __name__ == "__main__":
    main()
