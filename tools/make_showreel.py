"""
The output video of the submission: the four test cases of the course brief, each shown as the
unaligned | aligned overlay of its newest result (the evidence page's cases), played once and then
held on the frame that demonstrates it, with its numbers; then the spatial-transform comparison.

Only footage the repository may redistribute goes in: the project group's jump-shot recordings and
the MIT-licensed biceps-curl clips (Exercise-Correction). The Mixkit clips (yoga, set shot) are
downloaded by tools/fetch_moves.py and are not redistributed, so they are not used here.
Every text comes from static/i18n/<lang>.json, the same wording as the app's evidence page.

  python tools/make_showreel.py                  # English: docs/media/showreel_en.mp4
  python tools/make_showreel.py --lang tr        # Turkish: docs/media/showreel_tr.mp4
  python tools/make_showreel.py --analyze        # analyze the four cases first

Without --analyze the newest results of the four cases are used (results/, as the evidence page
finds them); a case that was never analyzed is analyzed.
"""
import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.evidence import CASES, evidence  # noqa: E402
from core.io_utils import open_video  # noqa: E402
from core.overlay import draw_texts, text_width, ui_texts  # noqa: E402

W, VH, STRIP = 1080, 720, 112          # the side-by-side video and the caption strip under it
H = VH + STRIP
FPS = 30
BG, INK, MUTED, ACCENT = (247, 245, 244), (36, 31, 27), (112, 101, 93), (191, 95, 31)   # BGR: --bg, --text, --muted, --accent
HOLD_S, CARD_S = 3.5, 2.6


def video_writer(path, w, h, fps, crf=28):
    """H.264 at constant quality: the held frames and title cards cost almost nothing, so the whole
    minute stays a few megabytes (small enough to keep in the repository)."""
    import imageio_ffmpeg
    gen = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec="libx264", pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
                                      quality=None, macro_block_size=8,
                                      output_params=["-crf", str(crf), "-preset", "slow", "-movflags", "+faststart"])
    gen.send(None)
    return gen


def fmt(v, d, lang):
    s = f"{v:.{d}f}"
    return s.replace(".", ",") if lang == "tr" else s


class Text:
    """The app's strings of one language ({name} placeholders filled like the browser does)."""

    def __init__(self, lang):
        self.lang, self.d = lang, ui_texts(lang)

    def __call__(self, key, **kw):
        s = self.d.get(key, key)
        for k, v in kw.items():
            s = s.replace("{" + k + "}", str(v))
        return s


def wrap(text, size, width):
    """Lines of `text` no wider than `width` pixels at font `size`."""
    lines, cur = [], ""
    for w in text.split():
        nxt = f"{cur} {w}".strip()
        if cur and text_width(nxt, size) > width:
            lines.append(cur)
            cur = w
        else:
            cur = nxt
    return lines + ([cur] if cur else [])


def canvas():
    return np.full((H, W, 3), BG, np.uint8)


def card(lines):
    """A plain title card: [(text, size, colour)], centred block, left-aligned text."""
    img = canvas()
    items, y = [], 0
    blocks = []
    for text, size, col in lines:
        for ln in wrap(text, size, W - 240):
            blocks.append((ln, size, col))
    total = sum(int(s * 1.45) for _, s, _ in blocks)
    y = (H - total) // 2
    for ln, size, col in blocks:
        items.append((ln, (120, y), size, col))
        y += int(size * 1.45)
    draw_texts(img, items)
    return img


def strip(img, title, body, counter):
    """The caption strip under the video: case title, then one or two lines of text."""
    img[VH:] = BG
    cv2.line(img, (0, VH), (W, VH), (226, 222, 223), 1)
    items = [(title, (24, VH + 14), 22, INK), (counter, (W - 24 - int(text_width(counter, 15)), VH + 18), 15, MUTED)]
    for k, ln in enumerate(wrap(body, 17, W - 48)[:3]):
        items.append((ln, (24, VH + 48 + k * 22), 17, MUTED))
    draw_texts(img, items)


def frames_of(path):
    cap = open_video(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[1] != W or f.shape[0] != VH:
            s = min(W / f.shape[1], VH / f.shape[0])
            f2 = cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
            f = np.zeros((VH, W, 3), np.uint8)
            y0, x0 = (VH - f2.shape[0]) // 2, (W - f2.shape[1]) // 2
            f[y0:y0 + f2.shape[0], x0:x0 + f2.shape[1]] = f2
        out.append(f)
    cap.release()
    return out


def joint_list(T, ids):
    """Joint names in a sentence: "Right elbow, right shoulder" (the names are capitalised as labels)."""
    names = [T("joint." + j) for j in ids]
    return ", ".join([names[0]] + [n[:1].lower() + n[1:] for n in names[1:]]) if names else ""


def facts_text(c, T, lang):
    """The numbers of a case, in one or two sentences (the evidence page's rows)."""
    f, k = c["facts"] or {}, c["key"]
    if k == "speed" and f.get("pair_ref") is not None:
        return T("reel.speed", pair=T("ev.pair", r=f["pair_ref"], u=f["pair_user"]), correct=T("ev.correct_frame", t=f["pair_true"]),
                 d=fmt(f["dtw_err"], 1, lang), dm=f["dtw_max"], pair0=T("ev.pair", r=f["pair_equal"], u=f["pair_user"]),
                 e=fmt(f["equal_err"], 1, lang), em=f["equal_max"])
    if k == "space" and f.get("err_aligned") is not None:
        return (f"{T('ev.row.scale')}: {T('ev.scale_found', s=fmt(f['scale'], 2, lang), t=fmt(f['scale_true'], 2, lang))}. "
                f"{T('ev.row.joint_err')}: {T('ev.torso', v=fmt(f['err_aligned'], 2, lang))} ({T('ev.col_without')}: "
                f"{T('ev.torso', v=fmt(f['err_none'], 2, lang))}).")
    if k == "difference" and f.get("joint"):
        return (f"{T('ev.row.angle', joint=T('joint.' + f['joint']))}: {T('ev.angle_pair', u=round(f['user']), r=round(f['ref']))}. "
                f"{T('ev.row.marked')}: {T('ev.marked', cue=T('cue.' + f['joint'] + '.' + f['dir']))}.")
    if k == "difficult":
        parts = []
        if f.get("unreliable_joints"):
            js = joint_list(T, f["unreliable_joints"])
            parts.append(T("ev.hidden", joints=js, span=T("ev.span", a=f["unreliable_from"], b=f["unreliable_to"])) + ".")
        if f.get("hidden_joints"):
            js = joint_list(T, f["hidden_joints"])
            parts.append(T("ev.hidden_release_na" if f.get("release_elbow_na") else "ev.hidden_release", joints=js,
                           at=T("ev.at", i=f["release"]), c=fmt(f["hidden_conf"], 2, lang),
                           span=T("ev.span", a=f["hidden_from"], b=f["hidden_to"])))
        if f.get("leaves_after") is not None and f.get("absent_from") is not None:
            parts.append(T("ev.leaves", a=f["leaves_after"] + 1, b=f["absent_from"]))
        return " ".join(parts)
    return ""


def analyze_case(c, lang):
    from core.analysis import analyze
    from core.moves import MoveLibrary
    lib = MoveLibrary(os.path.join(ROOT, "moves"), os.path.join(ROOT, "cache"))
    mv = lib.get(c["move"])
    path = os.path.join("moves", c["move"], c["attempt"].split(":", 1)[1])
    print(f"analyzing {c['move']} {os.path.basename(path)} ...", flush=True)
    analyze(lib.reference_path(c["move"], mv), path, os.path.join(ROOT, "results"), os.path.join(ROOT, "cache"),
            move_id=c["move"], mirror=mv.get("mirror", "auto"), focus=mv.get("focus", "full"), overlay_lang=lang)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["en", "tr"], default="en")
    ap.add_argument("--analyze", action="store_true", help="analyze the four cases first")
    ap.add_argument("--out", default=None, help="default docs/media/showreel_<lang>.mp4")
    a = ap.parse_args()
    os.chdir(ROOT)
    lang, T = a.lang, Text(a.lang)
    results = os.path.join(ROOT, "results")
    cases = evidence(results, lang, ROOT)
    for c in cases:
        if c["available"] and (a.analyze or c["result"] is None or c["result"].get("lang") != lang):
            analyze_case(c, lang)
    cases = evidence(results, lang, ROOT)

    out = a.out or os.path.join(ROOT, "docs", "media", f"showreel_{lang}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    wr = video_writer(out, W, H, FPS)
    n = 0

    def put(img, times=1):
        nonlocal n
        for _ in range(times):
            wr.send(np.ascontiguousarray(img))
            n += 1

    title = "HareketKoçu"
    put(card([(title, 44, INK), (T("ev.lead"), 21, MUTED),
              ("", 12, MUTED), (T("reel.legend"), 19, INK)]), int(5 * FPS))
    shown = [c for c in cases if c["result"]]
    for k, c in enumerate(shown):
        counter = f"{k + 1} / {len(shown)}"
        name = T(f"ev.{c['key']}.title")
        brief = T(f"ev.{c['key']}.brief")
        rec = T(f"ev.{c['key']}.rec", u=fmt((c['facts'] or {}).get('user_sec') or 0, 1, lang),
                r=fmt((c['facts'] or {}).get('ref_sec') or 0, 1, lang),
                s=fmt((c['facts'] or {}).get('scale_true') or 0.6, 1, lang))
        put(card([(counter, 17, MUTED), (name, 38, INK), (f"{T('ev.brief')} {brief}", 20, MUTED), ("", 10, MUTED), (rec, 18, MUTED)]),
            int(CARD_S * FPS))
        video = os.path.join(results, c["result"]["id"], "overlay_compare.mp4")
        frames = frames_of(video)
        if not frames:
            continue
        key = min(len(frames) - 1, (c["facts"] or {}).get("frame", 0))
        facts = facts_text(c, T, lang)
        for i, f in enumerate(frames):            # once at full speed, the brief's sentence under it
            img = canvas()
            img[:VH] = f
            strip(img, name, brief, counter)
            put(img)
            if i == key:                          # ... held on the frame that shows it, with its numbers
                hold = img.copy()
                strip(hold, name, facts or brief, counter)
                cv2.rectangle(hold, (2, 2), (W - 3, VH - 3), ACCENT, 3)
                put(hold, int(HOLD_S * FPS))

    fig = os.path.join(ROOT, "docs", "media", "spatial_transforms" + ("_tr" if lang == "tr" else "") + ".png")
    if os.path.isfile(fig):
        im = cv2.imread(fig)
        s = min((W - 80) / im.shape[1], (VH - 60) / im.shape[0])
        im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        img = canvas()
        y0, x0 = (VH - im.shape[0]) // 2 + 20, (W - im.shape[1]) // 2
        img[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        strip(img, T("ev.spatial.title"), T("ev.spatial.lead"), "")
        put(img, int(6 * FPS))

    credits = {"en": ["Jump shot: recorded by the project group.",
                      "Biceps curl: Exercise-Correction demo videos (NgoQuocBao1010), MIT license.",
                      "Pose: MediaPipe Pose Landmarker (Google, Apache-2.0). Rendered by tools/make_showreel.py."],
               "tr": ["Sıçrayarak şut: proje grubunun çekimi.",
                      "Biceps curl: Exercise-Correction demo videoları (NgoQuocBao1010), MIT lisansı.",
                      "Poz: MediaPipe Pose Landmarker (Google, Apache-2.0). tools/make_showreel.py ile üretildi."]}[lang]
    put(card([(title, 34, INK)] + [(ln, 18, MUTED) for ln in credits]), int(4 * FPS))
    wr.close()
    print(f"{out}: {n} frames, {n / FPS:.1f} s, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
