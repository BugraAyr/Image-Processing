"""
Ayrıntı ölçümleri: eklem açılarının yakalamadığı farklar.

Ticari hareket analizi ürünleri (HomeCourt: bacak açısı, çıkış hızı, sıçrama; Sportsbox: kalça
kayması/"sway", kalça yüksekliği/"lift", yana eğilme; Uplift: açısal hız, hareket sırası) yalnızca
eklem açılarına değil, duruşa ve vücut bölümlerinin birbirine göre konumuna da bakar. Bu modül
aynı türden ölçümleri 2B iskeletten çıkarır:

  - kare kare karşılaştırılan ölçümler (DETAILS): ayak aralığı, diz aralığı, el yükseklikleri,
    eller arası mesafe, omuz/kalça hattı eğimi, kalça yüksekliği, ağırlık aktarımı, gövde dönüşü
  - hareket başına özet ölçümler (measures): en derin diz açısı, en yüksek el seviyesi,
    kalça iniş-çıkışı, en fazla gövde eğimi, en hızlı dirsek/diz açılması

Uzunluklar gövde boyuna (omuz ortası–kalça ortası) bölünür; böylece kişinin boyu ve kameraya
uzaklığı sonucu etkilemez. Kamera hareketinden etkilenmemesi için konumlar kadraja göre değil,
kişinin kendi ayaklarına/omuzlarına göre ölçülür (bu yüzden sıçrama yüksekliği ölçülmez).
"""
import numpy as np

from core.features import FEATURES, MIN_CONF, fill_gaps, mask_unreliable, mirror_keypoints, smooth_features, spans
from core.pose_detector import KP

_F = {f["id"]: i for i, f in enumerate(FEATURES)}

# ok: bu farka kadar doğru · bad: üzeri "hata" · speed: güvenilirlik denetimi için imkânsız hız (birim/sn)
# low: kullanıcı değeri referanstan KÜÇÜKSE verilen uyarı · high: BÜYÜKSE
DETAILS = [
    {"id": "stance", "label": "Ayak Aralığı", "unit": "x", "ok": 0.22, "bad": 0.45, "speed": 9.0,
     "low": "Ayaklarını daha fazla aç", "high": "Ayaklarını biraz kapat"},
    {"id": "knee_gap", "label": "Diz Aralığı", "unit": "x", "ok": 0.18, "bad": 0.36, "speed": 9.0,
     "low": "Dizlerini daha fazla aç", "high": "Dizlerini birbirine yaklaştır"},
    {"id": "hand_l", "label": "Sol El Yüksekliği", "unit": "x", "ok": 0.28, "bad": 0.55, "speed": 12.0,
     "low": "Sol elini daha yukarı kaldır", "high": "Sol elini biraz indir", "partner": "hand_r",
     "arm": ("left_elbow", "left_shoulder")},
    {"id": "hand_r", "label": "Sağ El Yüksekliği", "unit": "x", "ok": 0.28, "bad": 0.55, "speed": 12.0,
     "low": "Sağ elini daha yukarı kaldır", "high": "Sağ elini biraz indir", "partner": "hand_l",
     "arm": ("right_elbow", "right_shoulder")},
    {"id": "hands_gap", "label": "Eller Arası Mesafe", "unit": "x", "ok": 0.28, "bad": 0.55, "speed": 12.0,
     "low": "Ellerini birbirinden uzaklaştır", "high": "Ellerini birbirine yaklaştır",
     "arm": ("left_elbow", "left_shoulder", "right_elbow", "right_shoulder")},
    {"id": "shoulder_tilt", "label": "Omuz Hattı Eğimi", "unit": "°", "ok": 8.0, "bad": 16.0, "speed": 300.0,
     "low": "Sol omzunu biraz kaldır (omuz hattın referanstan farklı)",
     "high": "Sağ omzunu biraz kaldır (omuz hattın referanstan farklı)", "flip": True},
    {"id": "hip_tilt", "label": "Kalça Hattı Eğimi", "unit": "°", "ok": 8.0, "bad": 16.0, "speed": 300.0,
     "low": "Sol kalçanı biraz kaldır (kalça hattın referanstan farklı)",
     "high": "Sağ kalçanı biraz kaldır (kalça hattın referanstan farklı)", "flip": True},
    {"id": "pelvis_height", "label": "Kalça Yüksekliği", "unit": "x", "ok": 0.18, "bad": 0.36, "speed": 9.0,
     "low": "Bu kadar çökme, kalçanı yükselt", "high": "Daha fazla çök, kalçanı indir"},
    {"id": "sway", "label": "Ağırlık Aktarımı", "unit": "x", "ok": 0.15, "bad": 0.30, "speed": 9.0,
     "low": "Ağırlığını sol ayağına doğru kaydır", "high": "Ağırlığını sağ ayağına doğru kaydır", "flip": True},
    {"id": "rotation", "label": "Gövde Dönüşü", "unit": "x", "ok": 0.14, "bad": 0.28, "speed": 6.0,
     "low": "Gövdeni kameraya referanstaki kadar çevir (daha açık dur)",
     "high": "Gövdeni referanstaki kadar yan çevir"},
]
ND = len(DETAILS)
_D = {d["id"]: i for i, d in enumerate(DETAILS)}
STRICT_FACTOR = {"easy": 1.4, "normal": 1.0, "hard": 0.7}


def compute_details(kpts, min_conf=MIN_CONF):
    """kpts: (17,3) veya None -> (ND,) float32, hesaplanamayanlar NaN."""
    out = np.full(ND, np.nan, dtype=np.float32)
    if kpts is None:
        return out

    def pt(name):
        p = kpts[KP[name]]
        return p[:2].astype(np.float64) if p[2] >= min_conf else None

    ls, rs, lh, rh = pt("LEFT_SHOULDER"), pt("RIGHT_SHOULDER"), pt("LEFT_HIP"), pt("RIGHT_HIP")
    if ls is None or rs is None or lh is None or rh is None:
        return out
    msh, mhip = (ls + rs) / 2, (lh + rh) / 2
    T = float(np.linalg.norm(msh - mhip))
    if T < 1e-3:
        return out
    la, ra, lk, rk = pt("LEFT_ANKLE"), pt("RIGHT_ANKLE"), pt("LEFT_KNEE"), pt("RIGHT_KNEE")
    lw, rw = pt("LEFT_WRIST"), pt("RIGHT_WRIST")

    def tilt(left, right):  # + : kişinin SAĞ tarafı daha aşağıda (görüntüde y aşağı doğru artar)
        return float(np.degrees(np.arctan2(right[1] - left[1], abs(right[0] - left[0]) + 1e-6)))

    if la is not None and ra is not None:
        out[_D["stance"]] = np.linalg.norm(la - ra) / T
        mank = (la + ra) / 2
        out[_D["pelvis_height"]] = (mank[1] - mhip[1]) / T
        base = la - ra
        n = np.linalg.norm(base)
        if n > 0.15 * T:  # ayaklar bitişikken yön belirsiz
            out[_D["sway"]] = float(np.dot(mhip - mank, base / n)) / T  # + : sol ayağa doğru
    if lk is not None and rk is not None:
        out[_D["knee_gap"]] = np.linalg.norm(lk - rk) / T
    if lw is not None:
        out[_D["hand_l"]] = (ls[1] - lw[1]) / T   # + : el omuz hizasının üstünde
    if rw is not None:
        out[_D["hand_r"]] = (rs[1] - rw[1]) / T
    if lw is not None and rw is not None:
        out[_D["hands_gap"]] = np.linalg.norm(lw - rw) / T
    out[_D["shoulder_tilt"]] = tilt(ls, rs)
    out[_D["hip_tilt"]] = tilt(lh, rh)
    out[_D["rotation"]] = np.linalg.norm(ls - rs) / T
    return out


def sequence_details(motion, mirror=False):
    """Videonun tüm kareleri için ayrıntı ölçümleri (güvenilmez bölümler NaN, kısa boşluklar dolu, yumuşatılmış)."""
    T = len(motion.kpts)
    if not T:
        return np.zeros((0, ND), np.float32)
    ks = [(mirror_keypoints(k) if mirror else k) if d else None for k, d in zip(motion.kpts, motion.detected)]
    raw = np.stack([compute_details(k) for k in ks])
    arm_mask = motion.mirrored_features()[1] if mirror else motion.unreliable
    pts = {"hand_l": ["LEFT_WRIST"], "hand_r": ["RIGHT_WRIST"], "hands_gap": ["LEFT_WRIST", "RIGHT_WRIST"],
           "stance": ["LEFT_ANKLE", "RIGHT_ANKLE"], "pelvis_height": ["LEFT_ANKLE", "RIGHT_ANKLE"],
           "sway": ["LEFT_ANKLE", "RIGHT_ANKLE"], "knee_gap": ["LEFT_KNEE", "RIGHT_KNEE"]}
    torso = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP"]
    for k, d in enumerate(DETAILS):
        idx = [KP[p] for p in torso + pts.get(d["id"], [])]
        conf = np.array([float(np.min(kp[idx, 2])) if kp is not None else 0.0 for kp in ks], np.float32)[:, None]
        col, _ = mask_unreliable(raw[:, k:k + 1], conf, motion.fps, min_speed=d["speed"],
                                 floor=d["speed"] / 45.0)
        raw[:, k] = col[:, 0]
        for fid in d.get("arm", ()):  # kol açısı güvenilmezse el ölçümleri de güvenilmezdir
            raw[arm_mask[:, _F[fid]], k] = np.nan
    return smooth_features(fill_gaps(raw, max_gap=max(2, int(round(motion.fps * 0.13)))), window=5)


def _own(d, mirrored):
    """Uyarı metinleri kullanıcının KENDİ sağ/soluna göre: (etiket, low, high)."""
    if mirrored and d.get("partner"):
        p = DETAILS[_D[d["partner"]]]
        return p["label"], p["low"], p["high"]
    if mirrored and d.get("flip"):
        return d["label"], d["high"], d["low"]
    return d["label"], d["low"], d["high"]


def fmt(value, unit):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:.0f}°" if unit == "°" else (f"{value:.0f}" if unit in ("°/sn", "%") else f"{value:.2f}".replace(".", ","))


def compare_details(ud, rd, frames, fps, mirrored=False, strictness="normal", max_events=4):
    """
    ud/rd: kullanıcı ve referans ayrıntı dizileri; frames: offline'daki hizalanmış kare listesi.
    Dönüş: (istatistikler, hata anları, kare başına ayrıntı puanı dizisi)
    """
    k_tol = STRICT_FACTOR.get(strictness if isinstance(strictness, str) else "normal", 1.0)
    n = len(frames)
    diff = np.full((n, ND), np.nan, np.float32)
    for f in frames:
        if f["score"] is None or f.get("outside"):
            continue
        diff[f["i"]] = ud[f["i"]] - rd[f["ref_i"]]
    ok = np.array([d["ok"] for d in DETAILS], np.float32) * k_tol
    bad = np.array([d["bad"] for d in DETAILS], np.float32) * k_tol
    err = np.abs(diff)
    sim = np.clip(1.0 - (err - ok) / (bad * 1.8 - ok), 0.0, 1.0)
    with np.errstate(invalid="ignore"):
        pen = np.where(np.isnan(sim), np.nan, (1.0 - sim) ** 2)
        cnt = (~np.isnan(pen)).sum(axis=1)
        frame_score = np.where(cnt >= 3, 100.0 * (1.0 - np.sqrt(np.nansum(pen, axis=1) / np.maximum(cnt, 1))), np.nan)

    stats, events = [], []
    rep_at = np.array([f.get("rep", 0) for f in frames])
    min_len = max(4, int(0.25 * fps))
    for k, d in enumerate(DETAILS):
        col, valid = diff[:, k], ~np.isnan(diff[:, k])
        if valid.sum() < 5:
            continue
        label, low, high = _own(d, mirrored)
        e = err[valid, k]
        wrong = e > ok[k]
        signed = float(np.mean(col[valid][wrong])) if wrong.any() else 0.0
        ratio = float(np.mean(wrong))
        idx = np.flatnonzero(valid)
        stats.append({
            "id": d["id"], "label": label, "unit": d["unit"],
            "user": round(float(np.mean(ud[idx, k])), 2),
            "ref": round(float(np.mean([rd[frames[i]["ref_i"], k] for i in idx])), 2),
            "mean_error": round(float(e.mean()), 2), "max_error": round(float(e.max()), 2),
            "wrong_ratio": round(ratio * 100, 1),
            "score": round(float(np.mean(sim[valid, k])) * 100, 1),
            "tip": (low if signed < 0 else high) if ratio > 0.2 else None,
        })
        for sign in (-1, 1):
            flags = valid & (col * sign > bad[k])
            for a, b in spans(flags, min_len=1, join=max(1, int(0.1 * fps))):
                if b - a + 1 < min_len or rep_at[a] != rep_at[b]:
                    continue
                seg = np.where(np.isnan(col[a:b + 1]), 0, np.abs(col[a:b + 1]))
                peak = a + int(np.argmax(seg))
                fr = frames[peak]
                events.append({
                    "start_i": int(a), "end_i": int(b), "peak_i": int(peak),
                    "start": round(a / fps, 2), "end": round((b + 1) / fps, 2), "peak_t": round(peak / fps, 2),
                    "joint": label, "joint_id": "detail:" + d["id"], "kind": "detail",
                    "message": low if sign < 0 else high,
                    "user_angle": None, "ref_angle": None,
                    "user_value": round(float(ud[peak, k]), 2), "ref_value": round(float(rd[fr["ref_i"], k]), 2),
                    "unit": d["unit"], "score": round(float(fr["score"]), 1), "ref_i": fr["ref_i"],
                    "severity": "bad", "also": [], "_sev": float(abs(col[peak]) / bad[k]),
                })
    events.sort(key=lambda x: -x["_sev"])
    picked = []
    for e in events:  # aynı ölçümün art arda gelen parçalarını ve fazlasını ele
        if len(picked) >= max_events:
            break
        if any(p["joint_id"] == e["joint_id"] and abs(p["peak_i"] - e["peak_i"]) < fps for p in picked):
            continue
        picked.append(e)
    for e in picked:
        e.pop("_sev", None)
    stats.sort(key=lambda s: s["score"])
    return stats, picked, frame_score


# ---------------------------------------------------------------- özet ölçümler
_SEQ = [("Bacak", ("left_knee", "right_knee")), ("Kalça", ("left_hip", "right_hip")),
        ("Omuz", ("left_shoulder", "right_shoulder")), ("Dirsek", ("left_elbow", "right_elbow"))]


def _peak_speed(feats, ids, fps):
    """Açının en hızlı ARTIŞI (°/sn) ve gerçekleştiği kare; NaN'lara dayanıklı."""
    best, at = np.nan, None
    for fid in ids:
        col = feats[:, _F[fid]]
        if (~np.isnan(col)).sum() < max(6, 0.8 * len(col)):   # çoğu karede güvenilir olmalı
            continue
        v = (col[2:] - col[:-2]) * fps / 2.0
        if np.all(np.isnan(v)):
            continue
        i = int(np.nanargmax(v))
        if np.isnan(best) or v[i] > best:
            best, at = float(v[i]), i + 1
    return best, at


def jump_height(motion, a, b):
    """
    [a, b] kare aralığındaki sıçrama yüksekliği, gövde boyunun yüzdesi olarak.
    Yerde kalan (en alttaki) ayağın en yüksek noktası ile zemin seviyesi arasındaki fark ölçülür;
    kamera kayması CameraTracker ile çıkarılır, böylece elde tutulan / kişiyi takip eden kamerada da
    çalışır. Ölçüm güvenilir değilse (None, neden) döner.
    """
    if motion.cam is None:
        return None, "kamera hareketi bilgisi yok"
    a, b = int(max(0, a)), int(min(len(motion) - 1, b))
    if b - a < 8:
        return None, "bölüm çok kısa"
    cam = motion.cam[a:b + 1]
    if float(np.mean(cam[1:, 2])) < 0.85:
        return None, "kamera hareketi güvenilir izlenemedi (arka plan düz ya da çok hızlı kayıyor)"
    shift = np.cumsum(np.where(cam[:, 2] > 0, cam[:, 1], 0.0))
    shift -= shift[0]
    k = motion.kpts[a:b + 1]
    la, ra = k[:, KP["LEFT_ANKLE"]], k[:, KP["RIGHT_ANKLE"]]
    ok = (la[:, 2] >= MIN_CONF) & (ra[:, 2] >= MIN_CONF)
    sh = (k[:, KP["LEFT_SHOULDER"], :2] + k[:, KP["RIGHT_SHOULDER"], :2]) / 2
    hp = (k[:, KP["LEFT_HIP"], :2] + k[:, KP["RIGHT_HIP"], :2]) / 2
    tor_ok = np.min(k[:, [KP["LEFT_SHOULDER"], KP["RIGHT_SHOULDER"], KP["LEFT_HIP"], KP["RIGHT_HIP"]], 2], axis=1) >= MIN_CONF
    if ok.mean() < 0.7 or tor_ok.sum() < 5:
        return None, "ayaklar yeterince net görünmüyor"
    torso = float(np.median(np.linalg.norm(sh - hp, axis=1)[tor_ok]))
    if torso < 1e-3:
        return None, "gövde ölçülemedi"
    foot = np.maximum(la[:, 1], ra[:, 1]) - shift          # en alttaki ayak, kamera kayması çıkarılmış
    foot = foot[ok]
    if len(foot) >= 5:                                      # tek karelik sıçramaları yumuşat
        foot = np.convolve(np.pad(foot, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    # Zemin seviyesi tepe noktasının hemen öncesi/sonrasından (kalkış ve iniş) alınır; böylece kişinin
    # kameraya yaklaşıp uzaklaşması ya da yürümesi sıçrama sanılmaz.
    i = int(np.argmin(foot))
    w = max(3, int(0.45 * motion.fps))
    sides = [float(np.max(x)) for x in (foot[max(0, i - w):i], foot[i + 1:i + w + 1]) if len(x) >= 2]
    if not sides:
        return None, "sıçrama anı bölümün kenarında kaldı"
    return max(0.0, (float(np.mean(sides)) - float(foot[i])) / torso * 100.0), None


def _segment_measures(feats, det, fps):
    def col(i):
        return feats[:, _F[i]]

    def nan(fn, x):
        x = x[~np.isnan(x)]
        return float(fn(x)) if len(x) >= 3 else np.nan

    knees = np.fmin(col("left_knee"), col("right_knee"))
    hands = np.fmax(det[:, _D["hand_l"]], det[:, _D["hand_r"]])
    ph = det[:, _D["pelvis_height"]]
    elbow_v, _ = _peak_speed(feats, ("left_elbow", "right_elbow"), fps)
    knee_v, _ = _peak_speed(feats, ("left_knee", "right_knee"), fps)
    order = []
    for name, ids in _SEQ:
        v, at = _peak_speed(feats, ids, fps)
        if at is not None and v >= 120.0:   # yalnız belirgin ve güvenilir ölçülen bölümler
            order.append((at, name))
    return {
        "knee_min": nan(lambda x: np.percentile(x, 3), knees),
        "hand_max": nan(lambda x: np.percentile(x, 97), hands) * 100,
        "stance_max": nan(lambda x: np.percentile(x, 97), det[:, _D["stance"]]) * 100,
        "pelvis_range": (nan(lambda x: np.percentile(x, 97), ph) - nan(lambda x: np.percentile(x, 3), ph)) * 100,
        "torso_max": nan(lambda x: np.percentile(x, 97), col("torso")),
        "elbow_speed": elbow_v, "knee_speed": knee_v,
        "sequence": [n for _, n in sorted(order)],
    }


_MEASURES = [
    # id, etiket, birim, ok, bad, göreli mi, low, high
    ("knee_min", "En derin diz açısı", "°", 10, 20, False,
     "Referanstan daha derin çöktün", "Dizlerini referans kadar bükmedin (daha az çöktün)"),
    ("pelvis_range", "Kalça iniş-çıkışı (gövde boyunun %'si)", "%", 12, 25, False,
     "Kalçan referanstan daha az inip çıktı", "Kalçan referanstan daha fazla inip çıktı"),
    ("hand_max", "En yüksek el seviyesi (omuza göre, gövde %'si)", "%", 20, 40, False,
     "Elini referans kadar yukarı çıkarmadın", "Elini referanstan daha yukarı çıkardın"),
    ("torso_max", "En fazla gövde eğimi", "°", 8, 16, False,
     "Gövdeni referans kadar eğmedin", "Gövdeni referanstan fazla eğdin"),
    ("elbow_speed", "En hızlı dirsek açılması", "°/sn", 0.25, 0.5, True,
     "Kolunu referanstan daha yavaş açtın", "Kolunu referanstan daha hızlı açtın"),
    ("knee_speed", "En hızlı diz açılması", "°/sn", 0.25, 0.5, True,
     "Bacaklarını referanstan daha yavaş açtın (daha az patlayıcı)", "Bacaklarını referanstan daha hızlı açtın"),
]


def _na(mid, label, reason):
    return {"id": mid, "label": label, "unit": "", "user": None, "ref": None, "diff": None,
            "status": "na", "note": "Ölçülemedi: " + reason}


def summary_measures(ref_feats, ref_det, ref_fps, user_feats, user_det, user_fps, rep_ranges, strictness="normal",
                     jumps=None):
    """
    Ürünlerdeki "ölçüm kartları" gibi: hareket başına tek sayılar, referansla yan yana.
    rep_ranges: kullanıcı videosundaki tekrarların (başlangıç, bitiş_dahil) kare aralıkları.
    """
    k_tol = STRICT_FACTOR.get(strictness if isinstance(strictness, str) else "normal", 1.0)
    r = _segment_measures(ref_feats, ref_det, ref_fps)
    us = [_segment_measures(user_feats[a:b + 1], user_det[a:b + 1], user_fps) for a, b in rep_ranges if b - a >= 5]
    if not us:
        return []
    out = []
    for mid, label, unit, ok, bad, relative, low, high in _MEASURES:
        vals = [u[mid] for u in us if not np.isnan(u[mid])]
        if not vals or np.isnan(r[mid]):
            continue
        u = float(np.mean(vals))
        d = u - r[mid]
        e = abs(d) / max(abs(r[mid]), 1e-6) if relative else abs(d)
        status = "ok" if e <= ok * k_tol else ("warn" if e <= bad * k_tol else "bad")
        out.append({"id": mid, "label": label, "unit": unit, "user": round(u, 1), "ref": round(float(r[mid]), 1),
                    "diff": round(d, 1), "status": status,
                    "note": None if status == "ok" else (low if d < 0 else high)})

    # ---- sıçrama yüksekliği (jumps: ((referans değeri, neden), [(kullanıcı değeri, neden), ...]))
    label = "Sıçrama yüksekliği (gövde boyunun %'si)"
    if jumps is not None:
        (rj, r_why), uj = jumps
        uv = [v for v, _ in uj if v is not None]
        if rj is None:
            out.append(_na("jump", label, "referans videoda " + r_why))
        elif not uv:
            out.append(_na("jump", label, "senin videonda " + (uj[0][1] if uj else "tekrar bulunamadı")))
        elif max(rj, max(uv)) < 8.0:   # iki tarafta da sıçrama yok: gösterilecek bir fark da yok
            pass
        else:
            u = float(np.mean(uv))
            d = u - rj
            status = "ok" if abs(d) <= 8 * k_tol else ("warn" if abs(d) <= 16 * k_tol else "bad")
            out.append({"id": "jump", "label": label, "unit": "%", "user": round(u, 1), "ref": round(rj, 1),
                        "diff": round(d, 1), "status": status,
                        "note": None if status == "ok" else ("Referans kadar yükseğe sıçramadın" if d < 0
                                                             else "Referanstan daha yükseğe sıçradın")})

    # ---- hareket sırası: vücut bölümlerinin en hızlı açıldığı anların sırası (kinematik zincir)
    label = "Hareket sırası (en hızlı açılma anları)"
    rs, usq = r["sequence"], us[0]["sequence"]
    common = [x for x in rs if x in usq]
    if len(common) < 3:
        who = "referans videoda" if len(rs) < 3 else "senin videonda"
        out.append(_na("sequence", label, who + " en az üç vücut bölümünün hareketi net izlenemedi"))
    else:
        mine = [x for x in usq if x in common]
        same = common == mine
        out.append({"id": "sequence", "label": label, "unit": "", "user": " → ".join(mine), "ref": " → ".join(common),
                    "diff": None, "status": "ok" if same else "warn",
                    "note": None if same else "Vücut bölümlerini referanstan farklı sırayla hareket ettirdin"})
    return out
