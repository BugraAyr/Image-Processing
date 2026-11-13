"""
Pozdan karşılaştırılabilir özellik (açı) vektörü çıkarımı.

Özellikler kamera konumundan / kişinin boyundan / kadrajdaki yerinden bağımsız olacak
şekilde seçilmiştir: eklem açıları + gövde eğimi. Böylece referans videodaki kişi ile
kullanıcı farklı boyda, farklı uzaklıkta olsa bile hareket karşılaştırılabilir.
"""
import numpy as np

from core.pose_detector import KP

MIN_CONF = 0.35

# Her özellik: hangi noktalardan hesaplanır, ekranda hangi eklemde gösterilir,
# kullanıcı açısı referanstan KÜÇÜKSE (low) / BÜYÜKSE (high) hangi uyarı verilir.
FEATURES = [
    {
        "id": "left_elbow", "label": "Sol Dirsek", "kind": "angle",
        "points": ("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"), "anchor": "LEFT_ELBOW", "weight": 1.0,
        "low": "Sol kolunu daha fazla aç (uzat)", "high": "Sol dirseğini daha fazla bük",
    },
    {
        "id": "right_elbow", "label": "Sağ Dirsek", "kind": "angle",
        "points": ("RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"), "anchor": "RIGHT_ELBOW", "weight": 1.0,
        "low": "Sağ kolunu daha fazla aç (uzat)", "high": "Sağ dirseğini daha fazla bük",
    },
    {
        "id": "left_shoulder", "label": "Sol Omuz / Kol Yüksekliği", "kind": "angle",
        "points": ("LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW"), "anchor": "LEFT_SHOULDER", "weight": 1.0,
        "low": "Sol kolunu daha yukarı kaldır", "high": "Sol kolunu biraz indir",
    },
    {
        "id": "right_shoulder", "label": "Sağ Omuz / Kol Yüksekliği", "kind": "angle",
        "points": ("RIGHT_HIP", "RIGHT_SHOULDER", "RIGHT_ELBOW"), "anchor": "RIGHT_SHOULDER", "weight": 1.0,
        "low": "Sağ kolunu daha yukarı kaldır", "high": "Sağ kolunu biraz indir",
    },
    {
        "id": "left_hip", "label": "Sol Kalça / Bacak Kaldırma", "kind": "angle",
        "points": ("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"), "anchor": "LEFT_HIP", "weight": 0.9,
        "low": "Sol bacağını biraz indir, kalçanı aç", "high": "Sol dizini daha yukarı çek",
    },
    {
        "id": "right_hip", "label": "Sağ Kalça / Bacak Kaldırma", "kind": "angle",
        "points": ("RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"), "anchor": "RIGHT_HIP", "weight": 0.9,
        "low": "Sağ bacağını biraz indir, kalçanı aç", "high": "Sağ dizini daha yukarı çek",
    },
    {
        "id": "left_knee", "label": "Sol Diz", "kind": "angle",
        "points": ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"), "anchor": "LEFT_KNEE", "weight": 1.0,
        "low": "Sol dizini biraz daha düzleştir", "high": "Sol dizini daha fazla bük",
    },
    {
        "id": "right_knee", "label": "Sağ Diz", "kind": "angle",
        "points": ("RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"), "anchor": "RIGHT_KNEE", "weight": 1.0,
        "low": "Sağ dizini biraz daha düzleştir", "high": "Sağ dizini daha fazla bük",
    },
    {
        "id": "torso", "label": "Gövde Eğimi", "kind": "lean",
        "points": ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP"), "anchor": "MID_SHOULDER",
        "weight": 0.8,
        # lean: 0 = dik, büyüdükçe daha eğik
        "low": "Gövdeni biraz daha öne eğ", "high": "Gövdeni daha dik tut",
    },
]
FEATURE_IDS = [f["id"] for f in FEATURES]
FEATURE_WEIGHTS = np.array([f["weight"] for f in FEATURES], dtype=np.float32)
N_FEATURES = len(FEATURES)

# Ayna (sol <-> sağ) için anahtar nokta eşleşmeleri
_MIRROR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def mirror_keypoints(kpts):
    """Sol ve sağ etiketlerini yer değiştirir (kişi aynadaki gibi hareket ediyorsa)."""
    if kpts is None:
        return None
    m = kpts.copy()
    for a, b in _MIRROR_PAIRS:
        m[[a, b]] = kpts[[b, a]]
    return m


def _angle(a, b, c):
    ba, bc = a - b, c - b
    n = np.linalg.norm(ba) * np.linalg.norm(bc)
    if n < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / n, -1.0, 1.0))))


def compute_features(kpts, min_conf=MIN_CONF):
    """
    kpts: (17,3) [x, y, conf] veya None
    Dönüş: (N_FEATURES,) float32 dizisi, görünmeyen eklemler NaN.
    """
    out = np.full(N_FEATURES, np.nan, dtype=np.float32)
    if kpts is None:
        return out
    xy = kpts[:, :2].astype(np.float64)
    conf = kpts[:, 2]
    for i, f in enumerate(FEATURES):
        idx = [KP[p] for p in f["points"]]
        if np.any(conf[idx] < min_conf):
            continue
        if f["kind"] == "angle":
            out[i] = _angle(xy[idx[0]], xy[idx[1]], xy[idx[2]])
        elif f["kind"] == "lean":
            sh = (xy[idx[0]] + xy[idx[1]]) / 2
            hip = (xy[idx[2]] + xy[idx[3]]) / 2
            v = sh - hip  # yukarı doğru gövde vektörü (görüntüde y aşağı)
            n = np.linalg.norm(v)
            if n < 1e-6:
                continue
            out[i] = float(np.degrees(np.arccos(np.clip(-v[1] / n, -1.0, 1.0))))
    return out


def anchor_point(kpts, feature, min_conf=MIN_CONF):
    """Özelliğin ekranda gösterileceği piksel koordinatı."""
    if kpts is None:
        return None
    a = feature["anchor"]
    if a == "MID_SHOULDER":
        l, r = kpts[KP["LEFT_SHOULDER"]], kpts[KP["RIGHT_SHOULDER"]]
        if l[2] < min_conf or r[2] < min_conf:
            return None
        return int((l[0] + r[0]) / 2), int((l[1] + r[1]) / 2)
    p = kpts[KP[a]]
    if p[2] < min_conf:
        return None
    return int(p[0]), int(p[1])


def smooth_features(seq, window=5):
    """NaN'lara duyarlı hareketli ortalama (titremeyi azaltır). seq: (T, F)"""
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) < 3 or window <= 1:
        return seq.copy()
    half = window // 2
    out = np.full_like(seq, np.nan)
    valid = ~np.isnan(seq)
    vals = np.where(valid, seq, 0.0)
    cs = np.vstack([np.zeros((1, seq.shape[1])), np.cumsum(vals, axis=0)])
    cn = np.vstack([np.zeros((1, seq.shape[1])), np.cumsum(valid, axis=0)])
    T = len(seq)
    for t in range(T):
        a, b = max(0, t - half), min(T, t + half + 1)
        n = cn[b] - cn[a]
        s = cs[b] - cs[a]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    out[~valid] = np.nan  # yalnızca gerçekten görülen kareleri doldur
    return out


def fill_gaps(seq, max_gap=4):
    """
    Kısa süreli (≤ max_gap kare) eksik değerleri doğrusal ara değerle doldurur.
    Bir eklem bir-iki karede algılanamadığında puanlamada boşluk oluşmasını önler;
    uzun boşluklara (eklem gerçekten görünmüyor) dokunulmaz.
    """
    seq = np.asarray(seq, dtype=np.float32).copy()
    T = len(seq)
    if T < 3:
        return seq
    for k in range(seq.shape[1]):
        col = seq[:, k]
        nan = np.isnan(col)
        if not nan.any() or nan.all():
            continue
        t = 0
        while t < T:
            if not nan[t]:
                t += 1
                continue
            e = t
            while e < T and nan[e]:
                e += 1
            if t > 0 and e < T and (e - t) <= max_gap:
                col[t:e] = np.interp(np.arange(t, e), [t - 1, e], [col[t - 1], col[e]])
            t = e
    return seq
