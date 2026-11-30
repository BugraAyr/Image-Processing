"""
Overlay ("on top of each other") video: the user's frame is warped onto the DTW-matched reference
frame and blended 50/50 with cv2.addWeighted, so form differences show as ghosting.

Alignment: a similarity transform (scale + rotation + translation) user -> reference is fitted to
the shoulder and hip keypoints (cv2.estimateAffinePartial2D, LMEDS). Frames without enough reliable
anchors reuse the last valid transform (marked "alignment: estimate"); with no transform at all the
frame is only fitted to the canvas and marked "NO ALIGNMENT", so a misaligned blend never looks
correct. The parameter track is smoothed forward and backward (exponential, zero lag).

Skeletons: reference blue, user orange, joints judged "bad" in the comparison red, plus the Turkish
correction cue of the current event. The video has exactly one frame per user frame, so its timeline
equals the side-by-side video's timeline.
"""
import json
import os

import cv2
import numpy as np

from core.aligned import video_writer
from core.features import FEATURES, MIN_CONF, mirror_keypoints
from core.io_utils import open_video
from core.motion import Cancelled
from core.pose_detector import KP, SKELETON_PAIRS

ANCHORS = [KP["LEFT_SHOULDER"], KP["RIGHT_SHOULDER"], KP["LEFT_HIP"], KP["RIGHT_HIP"]]
C_USER = (0, 140, 255)     # orange (BGR)
C_REF = (230, 180, 40)     # blue (BGR)
C_BAD = (60, 60, 235)      # red (BGR)
C_WARN = (0, 200, 255)     # amber (BGR)
OUT_MAX_H = 720
ALPHA = 0.5
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALIGN_OK, ALIGN_ESTIMATE, ALIGN_NONE = 0, 1, 2


def estimate_similarity(user_kpts, ref_kpts, min_conf=MIN_CONF):
    """User -> reference similarity transform (2x3), or None without >= 2 reliable shared anchors."""
    if user_kpts is None or ref_kpts is None:
        return None
    ok = [k for k in ANCHORS if user_kpts[k][2] >= min_conf and ref_kpts[k][2] >= min_conf]
    if len(ok) < 2:
        return None
    src = np.array([user_kpts[k][:2] for k in ok], np.float32)
    dst = np.array([ref_kpts[k][:2] for k in ok], np.float32)
    if len(ok) == 2 and np.linalg.norm(src[0] - src[1]) < 1e-3:
        return None
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None or not np.all(np.isfinite(M)):
        return None
    if not 0.05 < float(np.hypot(M[0, 0], M[1, 0])) < 20:
        return None
    return M.astype(np.float64)


def _to_params(M):
    return np.array([np.hypot(M[0, 0], M[1, 0]), np.arctan2(M[1, 0], M[0, 0]), M[0, 2], M[1, 2]])


def _to_matrix(p):
    s, th, tx, ty = p
    return np.array([[s * np.cos(th), -s * np.sin(th), tx], [s * np.sin(th), s * np.cos(th), ty]])


def align_sequence(mats, alpha=0.4):
    """
    mats: per frame a 2x3 matrix or None. Gaps take the previous valid transform (the first valid one
    at the start), then forward-backward exponential smoothing of (scale, angle, tx, ty).
    Returns (matrices, status); status 0 = measured, 1 = estimate (last valid), 2 = no alignment at all.
    """
    n = len(mats)
    status = np.zeros(n, np.int8)
    valid = [i for i, m in enumerate(mats) if m is not None]
    if not valid:
        return [None] * n, np.full(n, ALIGN_NONE, np.int8)
    P = np.zeros((n, 4))
    last = _to_params(mats[valid[0]])
    for i in range(n):
        if mats[i] is not None:
            last = _to_params(mats[i])
        else:
            status[i] = ALIGN_ESTIMATE
        P[i] = last

    def ema(a):
        out = a.copy()
        for i in range(1, len(a)):
            out[i] = alpha * a[i] + (1 - alpha) * out[i - 1]
        return out
    P = (ema(P) + ema(P[::-1])[::-1]) / 2
    return [_to_matrix(p) for p in P], status


def warp_points(kpts, M):
    k = np.array(kpts, np.float64, copy=True)
    k[:, :2] = k[:, :2] @ M[:, :2].T + M[:, 2]
    return k


# ------------------------------------------------------------------ text (Turkish, via PIL)
_FONTS = {}
_TR = None


def tr_texts():
    """Turkish UI strings (cues, joint names) shared with the browser."""
    global _TR
    if _TR is None:
        try:
            with open(os.path.join(ROOT, "static", "i18n", "tr.json"), encoding="utf-8") as f:
                raw = json.load(f)
            _TR = {k: v for sect in raw.values() if isinstance(sect, dict) for k, v in sect.items()}
        except (OSError, ValueError):
            _TR = {}
    return _TR


def _font(size):
    from PIL import ImageFont
    if size in _FONTS:
        return _FONTS[size]
    names = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
             "/Library/Fonts/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"]
    f = None
    for n in names:
        try:
            f = ImageFont.truetype(n, size)
            break
        except OSError:
            continue
    if f is None:
        try:
            f = ImageFont.load_default(size)
        except TypeError:
            f = ImageFont.load_default()
    _FONTS[size] = f
    return f


def draw_texts(img, items):
    """items: (text, (x, y), size, bgr). Draws on `img` in place with PIL so Turkish letters render."""
    from PIL import Image, ImageDraw
    if not items:
        return
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for text, xy, size, col in items:
        d.text(xy, text, font=_font(size), fill=(col[2], col[1], col[0]))
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def text_width(text, size):
    f = _font(size)
    try:
        return f.getlength(text)
    except AttributeError:
        return len(text) * size * 0.6


def cue_message(ev):
    """Turkish message of an event, e.g. 'Sağ dirsek: Sağ dirseğini daha fazla bük'."""
    tr = tr_texts()
    name = tr.get(f"joint.{ev['id']}", ev["id"])
    cue = tr.get(f"cue.{ev['id']}.{ev['dir']}")
    return f"{name}: {cue}" if cue else name


# ------------------------------------------------------------------ drawing
def _pt(k, i):
    return int(round(k[i][0])), int(round(k[i][1]))


def draw_skeleton(img, k, color, bad_ids=(), thickness=3, min_conf=MIN_CONF):
    """Skeleton in one colour; bones and joint of each id in `bad_ids` in red."""
    red_bones, red_dots = set(), []
    for f in FEATURES:
        if f["id"] not in bad_ids:
            continue
        pts = [KP[p] for p in f["points"]]
        if f["kind"] == "angle":
            red_bones |= {tuple(sorted((pts[0], pts[1]))), tuple(sorted((pts[1], pts[2])))}
            red_dots.append(pts[1])
        else:
            red_bones |= {(5, 6), (11, 12), (5, 11), (6, 12)}
            red_dots += [5, 6]
    for a, b in SKELETON_PAIRS:
        if k[a][2] < min_conf or k[b][2] < min_conf:
            continue
        col = C_BAD if tuple(sorted((a, b))) in red_bones else color
        cv2.line(img, _pt(k, a), _pt(k, b), col, thickness, cv2.LINE_AA)
    for i in range(5, 17):
        if k[i][2] >= min_conf:
            cv2.circle(img, _pt(k, i), thickness + 1, color, -1, cv2.LINE_AA)
    for i in red_dots:
        if k[i][2] >= min_conf:
            cv2.circle(img, _pt(k, i), thickness + 6, C_BAD, 2, cv2.LINE_AA)
            cv2.circle(img, _pt(k, i), thickness + 1, C_BAD, -1, cv2.LINE_AA)


def _shade(img, x0, y0, x1, y1, alpha=0.6):
    roi = img[y0:y1, x0:x1]
    cv2.addWeighted(np.zeros_like(roi), alpha, roi, 1 - alpha, 0, roi)


# ------------------------------------------------------------------ render
def compute_alignment(ref, user, u2r, mirrored):
    """Smoothed per-user-frame transforms (user px -> reference px) and their status codes."""
    uw = int(user.width)
    mats = []
    for i in range(len(user)):
        k = user.kp(i)
        if k is not None and mirrored:
            k = k.copy()
            k[:, 0] = uw - 1 - k[:, 0]
            k = mirror_keypoints(k)
        mats.append(estimate_similarity(k, ref.kp(int(u2r[min(i, len(u2r) - 1)]))))
    return align_sequence(mats)


def render_overlay(ref, user, frames, events, u2r, mirrored, out_path, progress_cb=None, should_stop=None,
                   alpha=ALPHA):
    """Writes the overlay video; returns its metadata dict. Raises Cancelled, or ValueError on bad input."""
    rw, rh = int(ref.width), int(ref.height)
    so = min(1.0, OUT_MAX_H / rh)
    W, H = max(2, int(rw * so) // 2 * 2), max(2, int(rh * so) // 2 * 2)
    S3 = np.array([[W / rw, 0, 0], [0, H / rh, 0], [0, 0, 1]], np.float64)
    n, uw, fps = len(user), int(user.width), user.fps
    mats, astat = compute_alignment(ref, user, u2r, mirrored)

    # reference frames at output size, JPEG-compressed in memory (visited in DTW order)
    needed = {int(u2r[min(i, len(u2r) - 1)]) for i in range(n)}
    ref_img = {}
    cap = open_video(ref.video_path)
    try:
        j = 0
        while j <= max(needed):
            ok, fr = cap.read()
            if not ok:
                break
            if j in needed:
                ref_img[j] = cv2.imencode(".jpg", cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA),
                                          [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
            j += 1
    finally:
        cap.release()
    if not ref_img:
        raise ValueError("cannot_open_video:reference")

    bad_event = {}
    for e in events:
        if e.get("severity") == "bad":
            for i in range(e["start_i"], e["end_i"] + 1):
                bad_event.setdefault(i, e)

    writer = video_writer(out_path, W, H, fps)
    cap = open_video(user.video_path)
    written = 0
    try:
        for i in range(n):
            if should_stop and should_stop():
                raise Cancelled()
            ok, fu = cap.read()
            if not ok:
                break
            j = min(int(u2r[min(i, len(u2r) - 1)]), max(ref_img))
            base = cv2.imdecode(ref_img[j] if j in ref_img else next(iter(ref_img.values())), cv2.IMREAD_COLOR)
            if mirrored:
                fu = cv2.flip(fu, 1)
            M = None
            if mats[i] is not None:
                M = (S3 @ np.vstack([mats[i], [0, 0, 1]]))[:2]
                warped = cv2.warpAffine(fu, M, (W, H), flags=cv2.INTER_LINEAR)
                inside = cv2.warpAffine(np.full(fu.shape[:2], 255, np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
            else:   # no alignment at all: only fit the frame to the canvas (and say so)
                warped = cv2.resize(fu, (W, H), interpolation=cv2.INTER_AREA)
                inside = np.ones((H, W), bool)
            blend = cv2.addWeighted(base, 1 - alpha, warped, alpha, 0)
            canvas = base.copy()
            canvas[inside] = blend[inside]

            rk = ref.kp(j)
            if rk is not None:
                k = rk.copy()
                k[:, :2] *= so
                draw_skeleton(canvas, k, C_REF)
            uk = user.kp(i)
            if uk is not None and M is not None:
                k = uk.copy()
                if mirrored:
                    k[:, 0] = uw - 1 - k[:, 0]   # flipped image; labels keep the person's real left/right
                bad = {jd["id"] for jd in frames[i]["joints"] if jd["status"] == "bad"}
                draw_skeleton(canvas, warp_points(k, M), C_USER, bad)

            items = [("Referans (mavi)", (12, 10), 16, C_REF), ("Sen (turuncu)", (12, 34), 16, C_USER),
                     ("Kırmızı: hatalı eklem", (12, 58), 14, (90, 90, 255)),
                     (f"Saydamlık %{int(round(alpha * 100))}", (12, 80), 13, (200, 200, 200))]
            if astat[i] == ALIGN_NONE:
                items.append(("HİZALAMA YOK", (12, 102), 16, (90, 90, 255)))
            elif astat[i] == ALIGN_ESTIMATE:
                items.append(("hizalama: tahmin", (12, 102), 14, C_WARN))
            _shade(canvas, 0, 0, 190, 128 if astat[i] else 104)
            e = bad_event.get(i)
            if e is not None:
                msg = cue_message(e)
                size = 26
                while text_width(msg, size) > W - 48 and size > 14:
                    size -= 1
                _shade(canvas, 0, H - 58, W, H, 0.7)
                items.append((msg, (24, H - 48), size, (255, 255, 255)))
            draw_texts(canvas, items)
            writer.send(np.ascontiguousarray(canvas))
            written += 1
            if progress_cb and i % 5 == 0:
                progress_cb(i / max(1, n))
    finally:
        cap.release()
        writer.close()
    if written == 0:
        raise ValueError("cannot_open_video:user")
    return {"size": [W, H], "alpha": alpha, "frames": written,
            "align": {"measured": int((astat == ALIGN_OK).sum()), "estimated": int((astat == ALIGN_ESTIMATE).sum()),
                      "none": int((astat == ALIGN_NONE).sum())}}
