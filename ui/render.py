"""
Görselleştirme yardımcıları: renkli iskelet, referans "hayalet" iskelet, Türkçe yazı (PIL).
"""
import os

import cv2
import numpy as np

from core.pose_detector import SKELETON_PAIRS, KP
from core.features import FEATURES, anchor_point, MIN_CONF

# BGR renkler
C_OK = (94, 197, 34)
C_WARN = (11, 158, 245)
C_BAD = (68, 68, 239)
C_NEUTRAL = (235, 235, 235)
C_REF = (248, 189, 56)
C_DARK = (23, 16, 11)
STATUS_COLOR = {"ok": C_OK, "warn": C_WARN, "bad": C_BAD}
_RANK = {"ok": 0, "warn": 1, "bad": 2}

# Kemik -> o kemiğin rengini belirleyen özellikler
BONE_FEATURES = {
    (5, 7): ["left_shoulder", "left_elbow"], (7, 9): ["left_elbow"],
    (6, 8): ["right_shoulder", "right_elbow"], (8, 10): ["right_elbow"],
    (11, 13): ["left_hip", "left_knee"], (13, 15): ["left_knee"],
    (12, 14): ["right_hip", "right_knee"], (14, 16): ["right_knee"],
    (5, 11): ["torso"], (6, 12): ["torso"], (5, 6): ["torso"], (11, 12): ["torso"],
}

# ---------------------------------------------------------------- Türkçe yazı
_FONT_CANDIDATES = {
    False: ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    True: ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
           "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
}
try:  # her platformda bulunan yedek: matplotlib (Ultralytics ile gelir) DejaVu yazı tipini içerir
    import matplotlib as _mpl
    _d = os.path.join(os.path.dirname(_mpl.__file__), "mpl-data", "fonts", "ttf")
    _FONT_CANDIDATES[False].append(os.path.join(_d, "DejaVuSans.ttf"))
    _FONT_CANDIDATES[True].append(os.path.join(_d, "DejaVuSans-Bold.ttf"))
except Exception:  # pragma: no cover
    pass
_font_cache = {}

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except ImportError:  # pragma: no cover
    _HAS_PIL = False

_TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ°", "cgiosuCGIOSU ")


def _font(size, bold=False):
    key = (size, bold)
    if key not in _font_cache:
        f = None
        for p in _FONT_CANDIDATES[bold]:
            if os.path.exists(p):
                try:
                    f = ImageFont.truetype(p, size)
                    break
                except Exception:
                    pass
        _font_cache[key] = f or ImageFont.load_default()
    return _font_cache[key]


def draw_texts(img, items):
    """
    items: [(text, (x,y), size, bgr, bold)] -> hepsini tek seferde çizer (Türkçe karakter destekli).
    """
    if not items:
        return img
    if not _HAS_PIL:
        for text, (x, y), size, color, bold in items:
            cv2.putText(img, text.translate(_TR_ASCII), (int(x), int(y + size)), cv2.FONT_HERSHEY_SIMPLEX,
                        size / 30.0, color, 2 if bold else 1, cv2.LINE_AA)
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for text, (x, y), size, color, bold in items:
        d.text((int(x), int(y)), text, font=_font(size, bold), fill=(color[2], color[1], color[0]))
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img


def text_width(text, size, bold=False):
    if not _HAS_PIL:
        return len(text) * size * 0.55
    return _font(size, bold).getlength(text)


def blend_rect(img, p1, p2, color, alpha=0.6):
    x1, y1 = max(0, p1[0]), max(0, p1[1])
    x2, y2 = min(img.shape[1], p2[0]), min(img.shape[0], p2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)


# ---------------------------------------------------------------- iskelet
def draw_skeleton(img, kpts, joint_status=None, base_color=C_NEUTRAL, thickness=3, scale=1.0):
    """
    joint_status: {feature_id: "ok"/"warn"/"bad"} -> kemikler ve eklemler buna göre renklenir.
    """
    if kpts is None:
        return img
    t = max(1, int(thickness * scale))
    for a, b in SKELETON_PAIRS:
        if kpts[a][2] < MIN_CONF or kpts[b][2] < MIN_CONF:
            continue
        color = base_color
        if joint_status:
            sts = [joint_status.get(fid) for fid in BONE_FEATURES.get((a, b), [])]
            sts = [s for s in sts if s]
            if sts:
                color = STATUS_COLOR[max(sts, key=lambda s: _RANK[s])]
        p1 = (int(kpts[a][0]), int(kpts[a][1]))
        p2 = (int(kpts[b][0]), int(kpts[b][1]))
        cv2.line(img, p1, p2, C_DARK, t + 3, cv2.LINE_AA)
        cv2.line(img, p1, p2, color, t, cv2.LINE_AA)
    # baş
    nose = kpts[KP["NOSE"]]
    if nose[2] >= MIN_CONF:
        cv2.circle(img, (int(nose[0]), int(nose[1])), max(3, int(5 * scale)), base_color, -1, cv2.LINE_AA)
    for i in range(5, 17):
        x, y, c = kpts[i]
        if c >= MIN_CONF:
            cv2.circle(img, (int(x), int(y)), max(2, int(4 * scale)), C_DARK, -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), max(1, int(3 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
    # Hatalı eklemlerde halka
    if joint_status:
        for f in FEATURES:
            st = joint_status.get(f["id"])
            if st in ("warn", "bad"):
                p = anchor_point(kpts, f)
                if p:
                    r = int((13 if st == "bad" else 10) * scale)
                    cv2.circle(img, p, r, STATUS_COLOR[st], max(2, int(3 * scale)), cv2.LINE_AA)
    return img


def _body_frame(kpts):
    """Gövde merkezi (kalça ortası) ve ölçek (gövde uzunluğu)."""
    if kpts is None:
        return None
    ls, rs, lh, rh = (kpts[KP[n]] for n in ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP"))
    if min(ls[2], rs[2], lh[2], rh[2]) < MIN_CONF:
        return None
    sh = (ls[:2] + rs[:2]) / 2
    hp = (lh[:2] + rh[:2]) / 2
    scale = float(np.linalg.norm(sh - hp))
    if scale < 5:
        return None
    return hp, scale


def draw_ghost(img, ref_kpts, user_kpts, flip=False, alpha=0.55):
    """
    Referans iskeleti kullanıcının vücuduna oturtup yarı saydam çizer:
    kullanıcı olması gereken pozu kendi üzerinde görür.
    """
    rf, uf = _body_frame(ref_kpts), _body_frame(user_kpts)
    if rf is None or uf is None:
        return img
    (rc, rs), (uc, us) = rf, uf
    g = ref_kpts.copy()
    rel = (g[:, :2] - rc) * (us / rs)
    if flip:
        rel[:, 0] *= -1
    g[:, :2] = rel + uc
    layer = img.copy()
    for a, b in SKELETON_PAIRS:
        if g[a][2] < MIN_CONF or g[b][2] < MIN_CONF:
            continue
        cv2.line(layer, (int(g[a][0]), int(g[a][1])), (int(g[b][0]), int(g[b][1])), C_REF, 6, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, img)
    return img


def fit_height(img, h):
    if img.shape[0] == h:
        return img
    s = h / img.shape[0]
    return cv2.resize(img, (max(2, int(round(img.shape[1] * s / 2)) * 2), h), interpolation=cv2.INTER_AREA)


def scale_kpts(kpts, s):
    if kpts is None:
        return None
    k = kpts.copy()
    k[:, :2] *= s
    return k


def score_color(score):
    if score is None:
        return C_NEUTRAL
    if score >= 75:
        return C_OK
    if score >= 50:
        return C_WARN
    return C_BAD


# ---------------------------------------------------------------- düzeltme oku
def dashed_line(img, p1, p2, color, thickness=3, dash=12, gap=8):
    p1, p2 = np.array(p1, np.float32), np.array(p2, np.float32)
    d = p2 - p1
    L = float(np.linalg.norm(d))
    if L < 1:
        return
    u = d / L
    t = 0.0
    while t < L:
        a = p1 + u * t
        b = p1 + u * min(L, t + dash)
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), color, thickness, cv2.LINE_AA)
        t += dash + gap


def _rot(v, deg):
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]], np.float32)


def _ang(a, b, c):
    ba, bc = a - b, c - b
    n = np.linalg.norm(ba) * np.linalg.norm(bc)
    if n < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / n, -1, 1))))


def correction_target(kpts, feature, target):
    """
    Kullanıcının eklemini referans açıya getirmek için uzvun olması gereken konumu hesaplar.
    Dönüş: (pivot, mevcut_uç, hedef_uç) veya None
    """
    if kpts is None or target is None:
        return None
    if feature["kind"] == "angle":
        ids = [KP[p] for p in feature["points"]]
        if min(kpts[i][2] for i in ids) < MIN_CONF:
            return None
        A, B, C = (kpts[i][:2].astype(np.float32) for i in ids)
        cur = _ang(A, B, C)
        v = C - B
        best = None
        for sgn in (1, -1):
            c2 = B + _rot(v, sgn * (target - cur))
            e = abs(_ang(A, B, c2) - target)
            if best is None or e < best[0]:
                best = (e, c2)
        return B, C, best[1]
    if feature["kind"] == "lean":
        ls, rs, lh, rh = (kpts[KP[n]] for n in ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP"))
        if min(ls[2], rs[2], lh[2], rh[2]) < MIN_CONF:
            return None
        sh = (ls[:2] + rs[:2]) / 2
        hp = (lh[:2] + rh[:2]) / 2
        v = (sh - hp).astype(np.float32)
        L = float(np.linalg.norm(v))
        if L < 1:
            return None
        cur = float(np.degrees(np.arccos(np.clip(-v[1] / L, -1, 1))))
        side = 1 if v[0] >= 0 else -1  # eğilme yönünü koru
        r = np.radians(target)
        tgt = hp + np.array([side * np.sin(r) * L, -np.cos(r) * L], np.float32)
        return hp.astype(np.float32), sh.astype(np.float32), tgt
    return None


def draw_correction(img, kpts, feature, target, color=C_REF, scale=1.0):
    """Hatalı uzvun üzerine 'olması gereken' konumu kesikli çizgi + yay ok ile çizer."""
    res = correction_target(kpts, feature, target)
    if res is None:
        return img
    B, C, C2 = res
    t = max(2, int(4 * scale))
    # mevcut uzuv kırmızı vurgulu
    cv2.line(img, tuple(int(x) for x in B), tuple(int(x) for x in C), C_DARK, t + 6, cv2.LINE_AA)
    cv2.line(img, tuple(int(x) for x in B), tuple(int(x) for x in C), C_BAD, t + 2, cv2.LINE_AA)
    # hedef uzuv kesikli mavi
    dashed_line(img, B, C2, C_DARK, t + 4, int(14 * scale), int(8 * scale))
    dashed_line(img, B, C2, color, t, int(14 * scale), int(8 * scale))
    cv2.circle(img, tuple(int(x) for x in C2), int(9 * scale), color, -1, cv2.LINE_AA)
    cv2.circle(img, tuple(int(x) for x in C2), int(9 * scale), (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
    # yay ok: mevcut uçtan hedef uca
    r = float(np.linalg.norm(C - B)) * 0.75
    a1 = np.degrees(np.arctan2(C[1] - B[1], C[0] - B[0]))
    a2 = np.degrees(np.arctan2(C2[1] - B[1], C2[0] - B[0]))
    d = (a2 - a1 + 180) % 360 - 180
    if abs(d) > 4:
        pts = [B + r * np.array([np.cos(np.radians(a1 + d * k / 20)), np.sin(np.radians(a1 + d * k / 20))])
               for k in range(21)]
        pts = np.array(pts, np.int32)
        cv2.polylines(img, [pts], False, C_DARK, t + 4, cv2.LINE_AA)
        cv2.polylines(img, [pts], False, (255, 255, 255), t, cv2.LINE_AA)
        tip = pts[-1].astype(np.float32)
        prev = pts[-4].astype(np.float32)
        dirv = tip - prev
        n = np.linalg.norm(dirv)
        if n > 0:
            dirv /= n
            perp = np.array([-dirv[1], dirv[0]])
            s = 13 * scale
            tri = np.array([tip + dirv * s, tip - dirv * s * 0.4 + perp * s * 0.8,
                            tip - dirv * s * 0.4 - perp * s * 0.8], np.int32)
            cv2.fillPoly(img, [tri], (255, 255, 255), cv2.LINE_AA)
    # pivot halkası
    cv2.circle(img, tuple(int(x) for x in B), int(15 * scale), C_BAD, max(2, int(3 * scale)), cv2.LINE_AA)
    return img


def highlight_joint(img, kpts, feature, color=C_REF, scale=1.0):
    p = anchor_point(kpts, feature)
    if p:
        cv2.circle(img, p, int(18 * scale), C_DARK, max(3, int(6 * scale)), cv2.LINE_AA)
        cv2.circle(img, p, int(18 * scale), color, max(2, int(3 * scale)), cv2.LINE_AA)
    return img


def rounded_rect(img, p1, p2, color, radius=14, alpha=0.85, border=None, border_th=2):
    """Yarı saydam yuvarlatılmış kart."""
    x1, y1 = p1
    x2, y2 = p2
    mask = np.zeros(img.shape[:2], np.uint8)
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.rectangle(mask, (x1 + r, y1), (x2 - r, y2), 255, -1)
    cv2.rectangle(mask, (x1, y1 + r), (x2, y2 - r), 255, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    m = mask.astype(np.float32)[..., None] / 255.0 * alpha
    img[:] = (img * (1 - m) + np.array(color, np.float32) * m).astype(np.uint8)
    if border is not None:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, border, border_th, cv2.LINE_AA)
    return img
