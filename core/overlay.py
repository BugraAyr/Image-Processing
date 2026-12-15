"""
Overlay video: the reference movement drawn on top of the user's own video.

Two alignment stages, each of which can be switched off to show what it contributes:

Temporal  "dtw"    user frame i shows reference frame u2r[i], the DTW match of the joint-angle
                   sequences (core/comparator.py), so the same phase is compared at any speed.
          "index"  reference frame i next to user frame i (equal frame numbers): the naive baseline.

Spatial   "pelvis" the reference pose is brought INTO the user's image coordinates with one
                   whole-body transform per frame:
                       p_user = s * F * (p_ref - pelvis_ref[j]) + pelvis_user[i]
                   pelvis = midpoint of the two hips (translation, per frame, so both people's
                   jumps line up); s = median of user torso length / reference torso length
                   over the DTW-matched frame pairs, i.e. measured in the same pose (one scale for
                   the clip, so a stretched arm stays visible);
                   F = horizontal reflection only when the analysis found that the user mirrors the
                   reference (other shooting hand or facing the other way), otherwise identity.
                   No rotation: both cameras are level, and a rotation fitted to the torso would
                   cancel exactly the torso lean we want to compare. Limbs are never moved one by one.
          "none"   the reference skeleton at its own image position (only resized to the frame).

Missing or low-confidence hips (confidence < MIN_CONF) are interpolated from neighbouring frames and
the frame is marked "position estimated"; with no usable pelvis at all the spatial stage falls back to
"none" and the video says so, so a misaligned overlay never looks correct.

Drawing: the user's frame (slightly dimmed), the reference skeleton as a wide translucent blue band
(cv2.addWeighted), the user's skeleton in orange on top. Joints the DTW comparison judged out of
tolerance are red (amber: borderline), and a red line joins the reference and user position of the
limb end that differs. Every frame carries the frame correspondence ("Ref f42 = User f57") and a small
plot of the DTW path against the equal-frame diagonal.
"""
import json
import os

import cv2
import numpy as np

from core.aligned import _cut, compute_crops, panel_size, video_writer
from core.features import FEATURES, MIN_CONF, mirror_keypoints
from core.io_utils import open_video
from core.motion import Cancelled
from core.pose_detector import KP, SKELETON_PAIRS

C_USER = (0, 140, 255)     # orange (BGR)
C_REF = (235, 160, 40)     # blue (BGR)
C_BAD = (60, 60, 235)      # red (BGR)
C_WARN = (0, 200, 255)     # amber (BGR)
C_TEXT = (240, 240, 240)
C_DIM = (170, 170, 170)
OUT_MAX_H = 720
CROP_ASPECT = 0.75         # output width / height: a person-following crop of the user video
CROP_PAD = 1.7             # crop height / height of the drawn bodies (user + reference)
REF_ALPHA = 0.55           # opacity of the reference skeleton band
DIM = 0.82                 # user frame brightness under the skeletons
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALIGN_OK, ALIGN_ESTIMATE, ALIGN_NONE, ALIGN_ABSENT = 0, 1, 2, 3
MAX_GAP_SEC = 0.5          # longest hip gap that is interpolated; beyond it the reference is not drawn
TEMPORAL = ("dtw", "index")
SPATIAL = ("pelvis", "none")
# the renderings the analysis can produce: name -> (temporal, spatial)
VARIANTS = {"aligned": ("dtw", "pelvis"), "raw": ("index", "none"),
            "time_only": ("dtw", "none"), "space_only": ("index", "pelvis")}
VARIANT_FILES = {"aligned": "overlay.mp4", "raw": "overlay_raw.mp4",
                 "time_only": "overlay_time_only.mp4", "space_only": "overlay_space_only.mp4",
                 "compare": "overlay_compare.mp4"}
# videos made from two rendered variants: name -> (left, right), shown side by side frame for frame
COMPOSITES = {"compare": ("raw", "aligned")}

L_HIP, R_HIP, L_SH, R_SH = KP["LEFT_HIP"], KP["RIGHT_HIP"], KP["LEFT_SHOULDER"], KP["RIGHT_SHOULDER"]


# ------------------------------------------------------------------ geometry
def pelvis(k, min_conf=MIN_CONF):
    """Midpoint of the hips, or None when either hip is unreliable."""
    if k is None or k[L_HIP][2] < min_conf or k[R_HIP][2] < min_conf:
        return None
    return (k[L_HIP][:2] + k[R_HIP][:2]) / 2.0


def torso_length(k, min_conf=MIN_CONF):
    """Distance mid-shoulder to mid-hip, or None. Stays readable from the side, unlike shoulder width."""
    if k is None or min(k[i][2] for i in (L_HIP, R_HIP, L_SH, R_SH)) < min_conf:
        return None
    d = float(np.linalg.norm((k[L_SH][:2] + k[R_SH][:2]) / 2.0 - (k[L_HIP][:2] + k[R_HIP][:2]) / 2.0))
    return d if d > 1.0 else None


def median_torso(motion):
    v = [t for t in (torso_length(motion.kp(i)) for i in range(len(motion))) if t is not None]
    return float(np.median(v)) if v else None


def clip_scale(ref, user, pairs=None):
    """
    One scale for the whole clip (None if unmeasurable). With `pairs` (user frame -> reference frame,
    the DTW match): median of torso_user(i) / torso_ref(pairs[i]), so both torsos are measured in the
    same pose and foreshortening (a leaning torso looks shorter) cancels, whatever the tempo.
    Without: median user torso / median reference torso, which a pause in a leaning pose would bias.
    """
    if pairs is not None:
        r = [tu / tr for tu, tr in ((torso_length(user.kp(i)), torso_length(ref.kp(int(j))))
                                    for i, j in enumerate(pairs)) if tu and tr]
        if r:
            return float(np.median(r))
    tu, tr = median_torso(user), median_torso(ref)
    if not tu or not tr:
        return None
    return tu / tr


def pelvis_track(motion, max_gap=None):
    """
    (T,2) pelvis per frame and its status: 0 measured, 1 estimated, 2 none (no hips in the whole clip),
    3 absent. Gaps up to `max_gap` frames (default MAX_GAP_SEC) are interpolated and marked estimated;
    frames in a longer gap, or further than `max_gap` before the first / after the last measurement,
    are absent: the person is not there, so nothing should be drawn as if they were.
    """
    if max_gap is None:
        max_gap = max(1, int(round(MAX_GAP_SEC * getattr(motion, "fps", 30.0))))
    T = len(motion)
    P = np.full((T, 2), np.nan)
    for i in range(T):
        p = pelvis(motion.kp(i))
        if p is not None:
            P[i] = p
    ok = ~np.isnan(P[:, 0])
    if not ok.any():
        return P, np.full(T, ALIGN_NONE, np.int8)
    idx = np.arange(T)
    for c in range(2):
        P[:, c] = np.interp(idx, idx[ok], P[ok, c])
    st = np.where(ok, ALIGN_OK, ALIGN_ESTIMATE).astype(np.int8)
    i = 0
    while i < T:                                   # runs of missing frames
        if ok[i]:
            i += 1
            continue
        j = i
        while j < T and not ok[j]:
            j += 1
        if i == 0:                                 # before the first measurement: keep the last max_gap
            st[:max(0, j - max_gap)] = ALIGN_ABSENT
        elif j == T:                               # after the last one: keep the first max_gap
            st[i + max_gap:] = ALIGN_ABSENT
        elif j - i > max_gap:
            st[i:j] = ALIGN_ABSENT
        i = j
    return P, st


def ref_to_user(ref_k, ref_pelvis, user_pelvis, s, reflect=False):
    """Whole-body transform of reference keypoints into user image coordinates (see module doc)."""
    k = np.array(ref_k, np.float64, copy=True)
    d = k[:, :2] - np.asarray(ref_pelvis, np.float64)
    if reflect:
        d[:, 0] = -d[:, 0]
    k[:, :2] = s * d + np.asarray(user_pelvis, np.float64)
    # after a reflection the labels follow it, so index i faces the user's joint i (as the comparison did)
    return mirror_keypoints(k) if reflect else k


def raw_to_user(ref_k, ref_size, user_size):
    """No spatial alignment: the reference skeleton at its own image position, resized to the frame."""
    k = np.array(ref_k, np.float64, copy=True)
    k[:, 0] *= user_size[0] / ref_size[0]
    k[:, 1] *= user_size[1] / ref_size[1]
    return k


def temporal_map(u2r, n_user, n_ref, mode):
    if mode == "index":
        return np.minimum(np.arange(n_user), n_ref - 1).astype(np.int32)
    u2r = np.asarray(u2r, np.int32)
    return np.array([int(u2r[min(i, len(u2r) - 1)]) for i in range(n_user)], np.int32)


class _Bodies:
    """User + drawn reference keypoints as one 'motion' for compute_crops (34 points per frame)."""

    def __init__(self, user, ref_src):
        z = np.zeros((17, 3), np.float32)
        self.width, self.height, self.fps = user.width, user.height, user.fps
        self.detected = np.array([user.detected[i] or ref_src[i] is not None for i in range(len(user))])
        self.kpts = np.stack([np.vstack([user.kpts[i] if user.detected[i] else z,
                                         z if ref_src[i] is None else ref_src[i]]) for i in range(len(user))])

    def __len__(self):
        return len(self.kpts)


def follow_crops(user, ref_src):
    """Smooth crop window per frame that follows both drawn bodies, fixed size (no pumping)."""
    return compute_crops(_Bodies(user, ref_src), aspect=CROP_ASPECT, pad=CROP_PAD)


# ------------------------------------------------------------------ text
_FONTS = {}
_TEXTS = {}
LABELS = {
    "en": {"ref": "Reference", "user": "User", "bad": "red: out of tolerance",
           "pair": "Ref f{j}  =  User f{i}",
           "time.dtw": "Time: DTW match", "time.index": "Time: equal frame numbers (no alignment)",
           "space.pelvis": "Space: pelvis-centred, torso scale ×{s}",
           "space.none": "Space: none (reference at its own position)",
           "reflected": "reference reflected (user mirrors it)",
           "estimate": "position estimated (hips not visible)",
           "absent": "user not visible: no reference drawn",
           "absent.ref": "reference not visible: nothing drawn",
           "no_align": "NO SPATIAL ALIGNMENT", "plot": "DTW path", "plot.x": "user frame", "plot.y": "ref frame",
           "cmp.raw": "Without alignment", "cmp.aligned": "With alignment: time + space"},
    "tr": {"ref": "Referans", "user": "Kullanıcı", "bad": "kırmızı: tolerans dışı",
           "pair": "Ref k{j}  =  Kullanıcı k{i}",
           "time.dtw": "Zaman: DTW eşleşmesi", "time.index": "Zaman: aynı kare numarası (hizalama yok)",
           "space.pelvis": "Konum: pelvis merkezli, gövde ölçeği ×{s}",
           "space.none": "Konum: hizalama yok (referans kendi yerinde)",
           "reflected": "referans aynalandı (kullanıcı ayna görüntüsü)",
           "estimate": "konum tahmini (kalçalar görünmüyor)",
           "absent": "kullanıcı görünmüyor: referans çizilmedi",
           "absent.ref": "referans görünmüyor: çizilmedi",
           "no_align": "UZAYSAL HİZALAMA YOK", "plot": "DTW yolu", "plot.x": "kullanıcı karesi", "plot.y": "ref karesi",
           "cmp.raw": "Hizalama yok", "cmp.aligned": "Hizalı: zaman + konum"},
}


def ui_texts(lang="tr"):
    """UI strings of a language (cues, joint names) shared with the browser."""
    if lang not in _TEXTS:
        try:
            with open(os.path.join(ROOT, "static", "i18n", f"{lang}.json"), encoding="utf-8") as f:
                raw = json.load(f)
            _TEXTS[lang] = {k: v for sect in raw.values() if isinstance(sect, dict) for k, v in sect.items()}
        except (OSError, ValueError):
            _TEXTS[lang] = {}
    return _TEXTS[lang]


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


def cue_message(ev, lang="tr"):
    """Message of an event, e.g. 'Sağ diz: Sağ dizini biraz düzleştir'."""
    tx = ui_texts(lang)
    name = tx.get(f"joint.{ev['id']}", ev["id"])
    cue = tx.get(f"cue.{ev['id']}.{ev['dir']}")
    return f"{name}: {cue}" if cue else name


# ------------------------------------------------------------------ drawing
def _pt(k, i):
    return int(round(k[i][0])), int(round(k[i][1]))


def _build_feature_marks():
    marks = {}
    for f in FEATURES:
        pts = [KP[p] for p in f["points"]]
        if f["kind"] == "angle":
            bones = {tuple(sorted((pts[0], pts[1]))), tuple(sorted((pts[1], pts[2])))}
            marks[f["id"]] = (bones, [pts[1]], [pts[2]])
        else:
            marks[f["id"]] = ({(5, 6), (11, 12), (5, 11), (6, 12)}, [5, 6], [5, 6])
    return marks


_FEATURE_MARKS = _build_feature_marks()


def _feature_marks(ids):
    """Bones and joints belonging to the given feature ids."""
    bones, dots, ends = set(), [], []
    for fid in ids:
        entry = _FEATURE_MARKS.get(fid)
        if entry is not None:
            bones |= entry[0]
            dots.extend(entry[1])
            ends.extend(entry[2])
    return bones, dots, ends


def draw_skeleton(img, k, color, bad_ids=(), warn_ids=(), thickness=3, min_conf=MIN_CONF):
    """Skeleton in one colour; bones/joints of `bad_ids` red, of `warn_ids` amber."""
    bad_b, bad_d, _ = _feature_marks(set(bad_ids))
    warn_b, warn_d, _ = _feature_marks(set(warn_ids) - set(bad_ids))
    for a, b in SKELETON_PAIRS:
        if k[a][2] < min_conf or k[b][2] < min_conf:
            continue
        key = tuple(sorted((a, b)))
        col = C_BAD if key in bad_b else C_WARN if key in warn_b else color
        cv2.line(img, _pt(k, a), _pt(k, b), col, thickness, cv2.LINE_AA)
    for i in range(5, 17):
        if k[i][2] >= min_conf:
            cv2.circle(img, _pt(k, i), thickness + 1, color, -1, cv2.LINE_AA)
    for ids, col in ((warn_d, C_WARN), (bad_d, C_BAD)):
        for i in ids:
            if k[i][2] >= min_conf:
                cv2.circle(img, _pt(k, i), thickness + 6, col, 2, cv2.LINE_AA)
                cv2.circle(img, _pt(k, i), thickness + 1, col, -1, cv2.LINE_AA)


def draw_reference(canvas, k, thickness, min_conf=MIN_CONF, alpha=REF_ALPHA):
    """Reference skeleton as a wide translucent band, blended with cv2.addWeighted."""
    layer = canvas.copy()
    for a, b in SKELETON_PAIRS:
        if k[a][2] >= min_conf and k[b][2] >= min_conf:
            cv2.line(layer, _pt(k, a), _pt(k, b), C_REF, thickness, cv2.LINE_AA)
    for i in range(5, 17):
        if k[i][2] >= min_conf:
            cv2.circle(layer, _pt(k, i), int(thickness * 0.75), C_REF, -1, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, canvas, 1 - alpha, 0, dst=canvas)


def draw_offsets(canvas, rk, uk, ids, min_conf=MIN_CONF):
    """Red line from the reference position to the user position of each differing limb end."""
    _, _, ends = _feature_marks(set(ids))
    for i in set(ends):
        if rk[i][2] >= min_conf and uk[i][2] >= min_conf:
            cv2.line(canvas, _pt(rk, i), _pt(uk, i), C_BAD, 2, cv2.LINE_AA)
            cv2.circle(canvas, _pt(rk, i), 4, C_BAD, 1, cv2.LINE_AA)


def _shade(img, x0, y0, x1, y1, alpha=0.6):
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(img.shape[1], x1), min(img.shape[0], y1)
    roi = img[y0:y1, x0:x1]
    cv2.addWeighted(np.zeros_like(roi), alpha, roi, 1 - alpha, 0, roi)


class PathPlot:
    """Small plot of the reference frame matched to each user frame: DTW path vs equal frame numbers."""

    def __init__(self, dtw_map, n_ref, w, h, x0, y0):
        self.w, self.h, self.x0, self.y0 = w, h, x0, y0
        self.n_user, self.n_ref = len(dtw_map), max(1, n_ref)
        self.dtw = self._poly(dtw_map)
        self.diag = self._poly(np.minimum(np.arange(self.n_user), self.n_ref - 1))

    def xy(self, i, j):
        return (int(self.x0 + i / max(1, self.n_user - 1) * self.w),
                int(self.y0 + self.h - min(j, self.n_ref - 1) / max(1, self.n_ref - 1) * self.h))

    def _poly(self, m):
        return np.array([self.xy(i, int(j)) for i, j in enumerate(m)], np.int32).reshape(-1, 1, 2)

    def draw(self, img, i, j, mode):
        x0, y0, w, h = self.x0, self.y0, self.w, self.h
        _shade(img, x0 - 10, y0 - 26, x0 + w + 10, y0 + h + 22, 0.65)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (110, 110, 110), 1, cv2.LINE_AA)
        dtw_col, diag_col = (C_REF, (150, 150, 150)) if mode == "dtw" else ((140, 110, 60), (235, 235, 235))
        cv2.polylines(img, [self.diag], False, diag_col, 1, cv2.LINE_AA)
        cv2.polylines(img, [self.dtw], False, dtw_col, 2, cv2.LINE_AA)
        px, py = self.xy(i, j)
        cv2.line(img, (px, y0), (px, y0 + h), (90, 90, 90), 1)
        cv2.circle(img, (px, py), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (px, py), 5, C_BAD if mode == "index" else C_REF, 2, cv2.LINE_AA)


# ------------------------------------------------------------------ render
def render_overlay(ref, user, frames, events, u2r, mirrored, out_path, progress_cb=None, should_stop=None,
                   temporal="dtw", spatial="pelvis", lang="tr"):
    """Writes the overlay video; returns its metadata dict. Raises Cancelled, or ValueError on bad input."""
    if temporal not in TEMPORAL or spatial not in SPATIAL:
        raise ValueError(f"bad_overlay_mode:{temporal}/{spatial}")
    L = LABELS.get(lang, LABELS["en"])
    uw, uh = int(user.width), int(user.height)
    n, nr = len(user), len(ref)
    jmap = temporal_map(u2r, n, nr, temporal)
    dtw_map = temporal_map(u2r, n, nr, "dtw")

    scale = clip_scale(ref, user, dtw_map) if spatial == "pelvis" else None
    if spatial == "pelvis":
        up, ust = pelvis_track(user)
        rp, rst = pelvis_track(ref)
        if scale is None or (ust == ALIGN_NONE).all() or (rst == ALIGN_NONE).all():   # whole clip: fall back
            astat = np.full(n, ALIGN_NONE, np.int8)
        else:
            astat = np.array([max(ust[i], rst[jmap[i]]) for i in range(n)], np.int8)
    else:
        astat = np.full(n, ALIGN_NONE, np.int8)
    # which side is missing when a frame is ABSENT (the label names it)
    user_absent = (ust == ALIGN_ABSENT) if spatial == "pelvis" else np.zeros(n, bool)
    # the reflection is part of the spatial transform: without one (fallback to "none") nothing is reflected
    reflect = bool(mirrored) and spatial == "pelvis" and bool((astat != ALIGN_NONE).any())

    bad_event = {}
    if temporal == "dtw":
        for e in events:
            if e.get("severity") == "bad":
                for i in range(e["start_i"], e["end_i"] + 1):
                    bad_event.setdefault(i, e)

    # reference keypoints in user source pixels, for every frame (also needed for the crop)
    ref_src = []
    for i in range(n):
        j = int(jmap[i])
        rk = ref.kp(j)
        if rk is not None:
            if astat[i] == ALIGN_ABSENT:
                rk = None                          # the user is not there: draw no reference either
            else:
                rk = (ref_to_user(rk, rp[j], up[i], scale, reflect) if astat[i] != ALIGN_NONE
                      else raw_to_user(rk, (ref.width, ref.height), (uw, uh)))
        ref_src.append(rk)
    crops = follow_crops(user, ref_src)
    W, H = panel_size(OUT_MAX_H, CROP_ASPECT)

    th_user = max(2, int(round(H / 240)))
    th_ref = th_user * 3
    pw, ph = int(W * 0.24), int(H * 0.16)
    plot = PathPlot(dtw_map, nr, pw, ph, W - pw - 18, H - ph - (78 if bad_event else 30))
    s_txt = (f"{scale:.2f}".replace(".", ",") if lang == "tr" else f"{scale:.2f}") if scale else "?"
    lines = [L["time." + temporal]]
    lines.append(L["space.pelvis"].format(s=s_txt) if spatial == "pelvis" and scale else L["space.none"])

    writer = video_writer(out_path, W, H, user.fps)
    cap = open_video(user.video_path)
    written = 0
    try:
        for i in range(n):
            if should_stop and should_stop():
                raise Cancelled()
            ok, fu = cap.read()
            if not ok:
                break
            x, y, w, h = (int(v) for v in crops[i])
            canvas = _cut(fu, crops[i], W, H)
            canvas = cv2.convertScaleAbs(canvas, alpha=DIM)
            j = int(jmap[i])
            sx, sy = W / w, H / h

            rk, uk = ref_src[i], user.kp(i)
            if rk is not None:
                rk = rk.copy()
                rk[:, 0] = (rk[:, 0] - x) * sx
                rk[:, 1] = (rk[:, 1] - y) * sy
                draw_reference(canvas, rk, th_ref)

            bad, warn = set(), set()
            if temporal == "dtw" and not frames[i].get("outside"):
                bad = {jd["id"] for jd in frames[i]["joints"] if jd["status"] == "bad"}
                warn = {jd["id"] for jd in frames[i]["joints"] if jd["status"] == "warn"}
            if uk is not None:
                uk = np.array(uk, np.float64, copy=True)
                uk[:, 0] = (uk[:, 0] - x) * sx
                uk[:, 1] = (uk[:, 1] - y) * sy
                if rk is not None and astat[i] != ALIGN_NONE and bad:
                    draw_offsets(canvas, rk, uk, bad)
                draw_skeleton(canvas, uk, C_USER, bad, warn, thickness=th_user)

            # legend and alignment state
            items = [(L["ref"], (48, 10), 18, C_TEXT), (L["user"], (48, 36), 18, C_TEXT),
                     (L["bad"], (48, 64), 14, C_DIM)]
            y = 92
            for ln in lines:
                items.append((ln, (14, y), 14, C_TEXT))
                y += 20
            if reflect:
                items.append((L["reflected"], (14, y), 13, C_DIM))
                y += 20
            if spatial == "pelvis" and astat[i] == ALIGN_NONE:
                items.append((L["no_align"], (14, y), 15, (90, 90, 255)))
                y += 20
            elif astat[i] == ALIGN_ABSENT:
                items.append((L["absent"] if user_absent[i] else L["absent.ref"], (14, y), 13, C_WARN))
                y += 20
            elif astat[i] == ALIGN_ESTIMATE:
                items.append((L["estimate"], (14, y), 13, C_WARN))
                y += 20
            box_w = 24 + max(text_width(t, s) + x for t, (x, _), s, _ in items)
            _shade(canvas, 0, 0, int(box_w), y + 4)
            for yy, col, t in ((21, C_REF, th_ref), (47, C_USER, th_user + 1), (72, C_BAD, th_user + 1)):
                cv2.line(canvas, (18, yy), (34, yy), col, min(t, 10), cv2.LINE_AA)

            # frame correspondence, bottom left, level with the DTW plot it belongs to
            pair = L["pair"].format(i=i, j=j)
            psz = max(16, int(H / 30))
            while text_width(pair, psz) > plot.x0 - 48 and psz > 12:
                psz -= 1
            pb = plot.y0 + plot.h + 22                      # bottom edge of the plot's panel
            _shade(canvas, 0, pb - psz - 22, int(text_width(pair, psz) + 30), pb, 0.65)
            items.append((pair, (16, pb - psz - 13), psz, (255, 255, 255)))

            plot.draw(canvas, i, j, temporal)
            items.append((L["plot"], (plot.x0, plot.y0 - 22), 13, C_TEXT))
            yl = "↑ " + L["plot.y"]
            items.append((yl, (int(plot.x0 + plot.w - text_width(yl, 11)), plot.y0 - 20), 11, C_DIM))
            items.append((L["plot.x"] + " →", (plot.x0, plot.y0 + plot.h + 3), 11, C_DIM))

            e = bad_event.get(i)
            if e is not None:
                msg = cue_message(e, lang)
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
    return {"size": [W, H], "frames": written, "temporal": temporal, "spatial": spatial, "lang": lang,
            "scale": None if scale is None else round(float(scale), 3), "reflected": reflect,
            "rotation": None, "ref_alpha": REF_ALPHA,
            "align": {"measured": int((astat == ALIGN_OK).sum()), "estimated": int((astat == ALIGN_ESTIMATE).sum()),
                      "none": int((astat == ALIGN_NONE).sum()),
                      "absent": int((astat == ALIGN_ABSENT).sum())}}


# ------------------------------------------------------------------ composite
def render_compare(left_path, right_path, out_path, lang="tr", progress_cb=None, should_stop=None,
                   labels=("cmp.raw", "cmp.aligned")):
    """
    Two rendered overlay videos side by side, frame for frame: both halves show the same user
    frame, the left one without alignment, the right one with both stages. Two 3:4 overlays make a
    3:2 picture, the shape of the results player. Returns metadata; raises Cancelled or ValueError.
    """
    L = LABELS.get(lang, LABELS["en"])
    ca, cb = open_video(left_path), open_video(right_path)
    fps = ca.get(cv2.CAP_PROP_FPS) or 30.0
    total = max(1, int(ca.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    writer, written, W, H = None, 0, 0, 0
    badges = None  # pre-rendered static header label masks: [(x1, x2, text_mask)]
    try:
        while True:
            if should_stop and should_stop():
                raise Cancelled()
            ok_a, a = ca.read()
            ok_b, b = cb.read()
            if not (ok_a and ok_b):
                break
            if b.shape != a.shape:
                b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
            frame = np.hstack([a, b])
            H, W = frame.shape[:2]
            half = W // 2
            cv2.line(frame, (half, 0), (half, H), (16, 16, 16), 4)
            if badges is None:
                badges = []
                for x0, key in ((0, labels[0]), (half, labels[1])):
                    text, size = L[key], 17
                    tw = text_width(text, size)
                    x2 = x0 + half - 12
                    x1 = max(x0, int(x2 - tw - 20))
                    patch = np.zeros((30, x2 - x1, 3), np.uint8)
                    draw_texts(patch, [(text, (10, 5), size, (255, 255, 255))])
                    badges.append((x1, x2, patch))
            for x1, x2, patch in badges:
                _shade(frame, x1, 10, x2, 40, 0.78)
                roi = frame[10:40, x1:x2]
                mask = patch > 0
                roi[mask] = patch[mask]
            if writer is None:
                writer = video_writer(out_path, W, H, fps)
            writer.send(np.ascontiguousarray(frame))
            written += 1
            if progress_cb and written % 10 == 0:
                progress_cb(min(1.0, written / total))
    finally:
        ca.release()
        cb.release()
        if writer is not None:
            writer.close()
    if written == 0:
        raise ValueError("cannot_open_video:overlay")
    return {"size": [W, H], "frames": written, "lang": lang, "left": labels[0].removeprefix("cmp."), "right": labels[1].removeprefix("cmp.")}
