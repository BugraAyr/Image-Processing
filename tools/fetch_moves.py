"""
Downloads and trims the stock clips of the move library.

    python tools/fetch_moves.py            # every move, skips clips that already exist
    python tools/fetch_moves.py --force    # re-create all clips

Each moves/<id>/move.json may contain
    "sources": {"<target file>": {"url": "...", "start": 3.6, "end": 6.1, "crop": [x, y, w, h]}, ...}
("crop" is optional: a pixel window of the source, e.g. one of two people filmed side by side.)
Clips are re-encoded to H.264 without audio, so every browser can play them and seeking is exact.
Downloads are kept in moves/.downloads/ so trimming can be re-tuned offline.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOVES = os.path.join(ROOT, "moves")
DL = os.path.join(MOVES, ".downloads")


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def download(url):
    os.makedirs(DL, exist_ok=True)
    dst = os.path.join(DL, url.rstrip("/").split("/")[-1])
    if not os.path.exists(dst):
        print(f"  downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; course-project)"})
        with urllib.request.urlopen(req, timeout=60) as r, open(dst + ".part", "wb") as fh:
            fh.write(r.read())
        os.replace(dst + ".part", dst)
    return dst


def trim(src, dst, start, end, crop=None):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    vf = "scale='min(1280,iw)':-2"
    if crop:
        x, y, w, h = (int(v) for v in crop)
        vf = f"crop={w}:{h}:{x}:{y}," + vf
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-ss", str(start), "-to", str(end), "-i", src, "-an",
           "-vf", vf, "-c:v", "libx264", "-crf", "20", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for mid in sorted(os.listdir(MOVES)):
        mf = os.path.join(MOVES, mid, "move.json")
        if not os.path.isfile(mf):
            continue
        with open(mf, encoding="utf-8") as fh:
            spec = json.load(fh)
        sources = spec.get("sources", {})
        for target, s in sources.items():
            dst = os.path.join(MOVES, mid, target)
            if os.path.exists(dst) and not args.force:
                continue
            print(f"[{mid}] {target}")
            try:
                trim(download(s["url"]), dst, s["start"], s["end"], s.get("crop"))
            except Exception as e:
                print(f"  failed: {e}", file=sys.stderr)
        # synthetic attempts made from the (downloaded) reference by tools/make_cases.py
        if spec.get("make_cases") and os.path.exists(os.path.join(MOVES, mid, spec.get("reference", "reference.mp4"))):
            missing = [a["file"] for a in spec.get("attempts", []) if "synthetic" in a["file"]
                       and not os.path.exists(os.path.join(MOVES, mid, a["file"]))]
            if missing or args.force:
                print(f"[{mid}] synthetic attempts (tools/make_cases.py)")
                subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_cases.py"), "--move", mid])
    print("done")


if __name__ == "__main__":
    main()
