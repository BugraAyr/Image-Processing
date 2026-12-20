"""
Downloads and trims the stock clips of the move library.

    python tools/fetch_moves.py            # every move, skips clips that already exist
    python tools/fetch_moves.py --force    # re-create all clips

Each moves/<id>/move.json may contain
    "sources": {"<target file>": {"url": "...", "start": 3.6, "end": 6.1, "crop": [x, y, w, h]}, ...}
("crop" is optional: a pixel window of the source, e.g. one of two people filmed side by side.
"cover" is optional: [[x, y, w, h], ...] boxes of the source painted white, e.g. a caption burned into it;
"clean", "inpaint" and "plain" are optional too: captions and a logo removed from the cropped clip, see _cleaner().)
A YouTube url is fetched with yt-dlp (pip install yt-dlp): video track only, at most 1080p.
Clips are re-encoded to H.264 without audio, so every browser can play them and seeking is exact.
Downloads are kept in moves/.downloads/ so trimming can be re-tuned offline.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOVES = os.path.join(ROOT, "moves")
DL = os.path.join(MOVES, ".downloads")


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def youtube_id(url):
    m = re.search(r"(?:youtube\.com/watch\?v=|youtu\.be/)([\w-]{11})", url)
    return m.group(1) if m else None


def download_youtube(url, vid):
    dst = os.path.join(DL, f"youtube-{vid}.mp4")
    if not os.path.exists(dst):
        exe = shutil.which("yt-dlp")
        cmd = [exe] if exe else [sys.executable, "-m", "yt_dlp"]
        print(f"  downloading {url} (yt-dlp)")
        subprocess.run(cmd + ["-q", "-f", "bestvideo[height<=1080][ext=mp4][vcodec^=avc1]/bestvideo[height<=1080][ext=mp4]",
                              "-o", dst + ".part.mp4", url], check=True)
        os.replace(dst + ".part.mp4", dst)
    return dst


def download(url):
    os.makedirs(DL, exist_ok=True)
    vid = youtube_id(url)
    if vid:
        return download_youtube(url, vid)
    dst = os.path.join(DL, url.rstrip("/").split("/")[-1])
    if not os.path.exists(dst):
        print(f"  downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; course-project)"})
        with urllib.request.urlopen(req, timeout=60) as r, open(dst + ".part", "wb") as fh:
            fh.write(r.read())
        os.replace(dst + ".part", dst)
    return dst


ENCODE = ["-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
SCALE = "scale='min(1280,iw)':-2"


def _source_filters(crop, cover):
    vf = [f"drawbox=x={int(x)}:y={int(y)}:w={int(w)}:h={int(h)}:color=white:t=fill" for x, y, w, h in cover or ()]
    if crop:
        x, y, w, h = (int(v) for v in crop)
        vf.append(f"crop={w}:{h}:{x}:{y}")
    return vf


def _frame_size(src, vf):
    import cv2
    cap = cv2.VideoCapture(src)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    for f in vf:
        if f.startswith("crop="):
            w, h = (int(v) for v in f[5:].split(":")[:2])
    return w, h


def _decode(src, start, end, vf, w, h, frames=None):
    """Frames of src (start..end, or `frames` frames from start) after the filters, as BGR arrays."""
    import numpy as np
    cmd = [ffmpeg(), "-loglevel", "error", "-ss", str(start)] + (["-to", str(end)] if end is not None else [])
    cmd += ["-i", src, "-an"] + (["-vf", ",".join(vf)] if vf else []) + (["-frames:v", str(frames)] if frames else [])
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


def _cleaner(src, vf, w, h, clean, inpaint, plain=()):
    """
    Removes captions and logos burned into a clip (boxes in the cropped clip's pixels):
      clean   {"plate": t, "boxes": [...]}: copy the boxes from the frame at source time t, one without the
              captions (the camera is fixed and the person holds still, so the plate matches the body)
      inpaint [...]: dark marks (a logo) inside the boxes are filled from their surroundings (cv2.inpaint)
      plain   [...]: boxes of plain background set to their median colour (what inpainting smeared into them)
    """
    import cv2
    import numpy as np
    blend = plate = None
    if clean:
        plate = next(_decode(src, clean["plate"], None, vf, w, h, frames=1)).astype(np.float32)
        m = np.zeros((h, w), np.float32)
        for x, y, bw, bh in clean["boxes"]:
            m[int(y):int(y + bh), int(x):int(x + bw)] = 1.0
        blend = cv2.GaussianBlur(m, (0, 0), 6)[..., None]          # soft edge, no visible seam
    marks = np.zeros((h, w), np.uint8)
    for x, y, bw, bh in inpaint or ():
        marks[int(y):int(y + bh), int(x):int(x + bw)] = 255

    def apply(frame):
        out = frame
        if blend is not None:
            out = (out.astype(np.float32) * (1 - blend) + plate * blend).astype(np.uint8)
        if inpaint:
            dark = out.max(axis=2) < 165                                # near-black marks only, not a coloured mat
            mask = cv2.dilate((dark & (marks > 0)).astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
            out = cv2.inpaint(out, mask, 7, cv2.INPAINT_TELEA)
        for x, y, bw, bh in plain or ():
            box = out[int(y):int(y + bh), int(x):int(x + bw)]
            box[:] = np.median(frame[int(y):int(y + bh), int(x):int(x + bw)].reshape(-1, 3), axis=0)
        return out
    return apply


def trim(src, dst, start, end, crop=None, cover=(), clean=None, inpaint=None, plain=None):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    vf = _source_filters(crop, cover)
    if not clean and not inpaint and not plain:
        cmd = [ffmpeg(), "-y", "-loglevel", "error", "-ss", str(start), "-to", str(end), "-i", src, "-an",
               "-vf", ",".join(vf + [SCALE])] + ENCODE + [dst]
        subprocess.run(cmd, check=True)
        return
    import cv2
    fps = cv2.VideoCapture(src).get(cv2.CAP_PROP_FPS) or 30
    w, h = _frame_size(src, vf)
    apply = _cleaner(src, vf, w, h, clean, inpaint, plain)
    enc = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-", "-vf", SCALE] + ENCODE + [dst],
                           stdin=subprocess.PIPE)
    for frame in _decode(src, start, end, vf, w, h):
        enc.stdin.write(apply(frame).tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg could not encode {dst}")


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
                trim(download(s["url"]), dst, s["start"], s["end"], s.get("crop"), s.get("cover"),
                     s.get("clean"), s.get("inpaint"), s.get("plain"))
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
