"""
Referans hareket ile kullanıcı hareketini karşılaştıran motor.

- compare_frame: tek bir kullanıcı pozunu tek bir referans pozuyla kıyaslar (eklem bazlı puan + uyarı)
- dtw_align:     iki hareket dizisini zaman olarak hizalar (biri daha hızlı/yavaş yapsa bile)
"""
from collections import namedtuple

import numpy as np

from core.features import FEATURES, FEATURE_WEIGHTS, N_FEATURES

# Açı farkı eşikleri (derece)
#   ok   : bu farka kadar "doğru" kabul edilir
#   warn : bu farka kadar "küçük hata" (sarı), üzeri "hatalı" (kırmızı)
#   zero : bu fark ve üzeri eklem puanı 0
Tolerance = namedtuple("Tolerance", "ok warn zero")
# AIFit (CVPR'21) yaklaşımındaki "strictness" parametresi gibi: seviye ve poz tahmin
# doğruluğuna göre geri bildirimin ne kadar katı olacağı ayarlanabilir.
TOLERANCES = {
    "easy": Tolerance(18.0, 38.0, 65.0),    # Başlangıç
    "normal": Tolerance(12.0, 28.0, 50.0),  # Orta
    "hard": Tolerance(8.0, 20.0, 38.0),     # İleri
}
DEFAULT_TOL = TOLERANCES["normal"]
TOL_OK, TOL_WARN, ZERO_AT = DEFAULT_TOL  # geriye dönük uyumluluk
MIN_COMMON = 3    # puan hesaplamak için ortak görünen en az eklem sayısı

STATUS_OK, STATUS_WARN, STATUS_BAD = "ok", "warn", "bad"


def get_tolerance(level):
    if isinstance(level, Tolerance):
        return level
    return TOLERANCES.get(level or "normal", DEFAULT_TOL)


def joint_similarity(err, tol=DEFAULT_TOL):
    """Mutlak açı farkını 0..1 benzerliğe çevirir."""
    return np.clip(1.0 - (err - tol.ok) / (tol.zero - tol.ok), 0.0, 1.0)


def combine(sims, weights):
    """
    Eklem benzerliklerini tek skora çevirir. Ağırlıklı RMS ceza kullanılır:
    tek bir eklemdeki büyük hata, birçok küçük hatadan daha fazla puan düşürür.
    """
    sims, weights = np.asarray(sims, np.float32), np.asarray(weights, np.float32)
    pen = 1.0 - sims
    return float(100.0 * (1.0 - np.sqrt(np.sum(pen ** 2 * weights) / np.sum(weights))))


def status_of(err, tol=DEFAULT_TOL):
    if err <= tol.ok + 3:
        return STATUS_OK
    if err <= tol.warn:
        return STATUS_WARN
    return STATUS_BAD


def frame_score(user_feat, ref_feat, tol=DEFAULT_TOL):
    """Hızlı skaler skor (0..100) veya ortak eklem yoksa NaN."""
    m = ~np.isnan(user_feat) & ~np.isnan(ref_feat)
    if m.sum() < MIN_COMMON:
        return np.nan
    err = np.abs(user_feat[m] - ref_feat[m])
    return combine(joint_similarity(err, tol), FEATURE_WEIGHTS[m])


_ID_INDEX = {f["id"]: i for i, f in enumerate(FEATURES)}


def _swap_side(fid):
    return fid.replace("left", "#").replace("right", "left").replace("#", "right")


# ayna modunda: karşılaştırılan özellik i, kullanıcının kendi vücudunda PARTNER[i] eklemidir
MIRROR_PARTNER = [_ID_INDEX.get(_swap_side(f["id"]), i) for i, f in enumerate(FEATURES)]


def compare_frame(user_feat, ref_feat, mirrored=False, tol=DEFAULT_TOL):
    """
    mirrored=True ise kullanıcı referansın ayna görüntüsünü yapıyordur; çıktıdaki eklem
    isimleri ve uyarılar kullanıcının KENDİ sol/sağ tarafına göre verilir.
    Dönüş: dict
        score: 0..100 (veya None)
        joints: [{id,label,user,ref,diff,status,message}]
        feedback: en önemli düzeltme cümlesi (veya None)
        worst_id: en hatalı özelliğin id'si
    """
    joints = []
    worst, worst_val = None, 0.0
    sims, ws = [], []
    for i in range(N_FEATURES):
        f = FEATURES[MIRROR_PARTNER[i]] if mirrored else FEATURES[i]
        u, r = user_feat[i], ref_feat[i]
        if np.isnan(u) or np.isnan(r):
            continue
        diff = float(u - r)
        err = abs(diff)
        st = status_of(err, tol)
        msg = None
        if st != STATUS_OK:
            msg = f["low"] if diff < 0 else f["high"]
            weighted = err * f["weight"]
            if weighted > worst_val:
                worst_val, worst = weighted, (f, msg, err, float(u), float(r))
        sims.append(float(joint_similarity(err, tol)))
        ws.append(f["weight"])
        joints.append({
            "id": f["id"], "label": f["label"],
            "user": round(float(u), 1), "ref": round(float(r), 1),
            "diff": round(diff, 1), "status": st, "message": msg,
        })

    if len(joints) < MIN_COMMON:
        return {"score": None, "joints": joints, "feedback": None, "worst_id": None, "level": None,
                "worst": None}

    score = combine(sims, ws)
    feedback, worst_id, worst_info = None, None, None
    if worst is not None:
        f, msg, err, uu, rr = worst
        feedback = f"{msg} (~{int(round(err))}°)"
        worst_id = f["id"]
        worst_info = {"id": f["id"], "label": f["label"], "message": msg,
                      "user": round(uu, 1), "ref": round(rr, 1), "err": round(err, 1)}
    level = None
    if worst is not None:
        level = "bad" if worst[2] > tol.warn else "warn"
    return {"score": round(score, 1), "joints": joints, "feedback": feedback, "worst_id": worst_id,
            "level": level, "worst": worst_info}


def _cost_matrix(U, R, missing_cost=55.0):
    """U: (n,F), R: (m,F) -> (n,m) ortalama ağırlıklı açı farkı."""
    Uv, Rv = ~np.isnan(U), ~np.isnan(R)
    U0, R0 = np.nan_to_num(U), np.nan_to_num(R)
    w = FEATURE_WEIGHTS
    num = np.zeros((len(U), len(R)), dtype=np.float32)
    den = np.zeros_like(num)
    for k in range(N_FEATURES):
        both = Uv[:, k][:, None] & Rv[:, k][None, :]
        d = np.abs(U0[:, k][:, None] - R0[:, k][None, :])
        num += np.where(both, np.minimum(d, 90.0) * w[k], 0.0)
        den += both * w[k]
    cost = np.where(den >= MIN_COMMON * 0.8, num / np.maximum(den, 1e-6), missing_cost)
    u_empty = Uv.sum(1) == 0
    r_empty = Rv.sum(1) == 0
    cost[np.ix_(u_empty, r_empty)] = 0.0  # ikisinde de kişi yok -> eşleşebilir
    return cost


def dtw_align(U, R, band_ratio=0.6):
    """
    Dinamik Zaman Bükmesi (DTW) ile iki hareket dizisini hizalar.
    Dönüş: path [(u_idx, r_idx), ...], toplam ortalama maliyet
    """
    n, m = len(U), len(R)
    if n == 0 or m == 0:
        return [], np.inf
    C = _cost_matrix(U, R)
    band = max(int(max(n, m) * band_ratio), abs(n - m) + 5)
    INF = np.float32(1e12)
    D = np.full((n + 1, m + 1), INF, dtype=np.float32)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        c = i * m / n
        j0 = max(1, int(c - band))
        j1 = min(m, int(c + band))
        row = C[i - 1]
        for j in range(j0, j1 + 1):
            best = D[i - 1, j - 1]
            if D[i - 1, j] < best:
                best = D[i - 1, j]
            if D[i, j - 1] < best:
                best = D[i, j - 1]
            D[i, j] = row[j - 1] + best
    # geri izleme
    i, j = n, m
    path = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        steps = (D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
        k = int(np.argmin(steps))
        if k == 0:
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return path, float(D[n, m] / len(path))


def user_to_ref_map(path, n_user):
    """Her kullanıcı karesi için eşleşen referans karesi (medyan)."""
    buckets = [[] for _ in range(n_user)]
    for u, r in path:
        buckets[u].append(r)
    out = np.zeros(n_user, dtype=np.int32)
    last = 0
    for i, b in enumerate(buckets):
        if b:
            last = int(np.median(b))
        out[i] = last
    return out


def timing_analysis(path, n_user, ref_fps, user_fps, phase_edges):
    """
    Zamanlama (senkron) analizi. Literatürde (ör. SyncUp, POSTECH dans değerlendirmesi)
    poz doğruluğu ile zamanlama ayrı değerlendirilir. Her faz için kullanıcının o fazı
    referansa göre ne kadar sürede yaptığı DTW yolundan çıkarılır.
    Dönüş: (zamanlama_skoru 0..100, faz listesi [{ref_sec, user_sec, ratio, score}])
    """
    path = np.asarray(path)
    out = []
    for k in range(len(phase_edges) - 1):
        lo, hi = phase_edges[k], phase_edges[k + 1]
        sel = path[(path[:, 1] >= lo) & (path[:, 1] < hi)]
        if len(sel) == 0:
            out.append(None)
            continue
        ref_sec = (hi - lo) / ref_fps
        user_sec = (sel[:, 0].max() - sel[:, 0].min() + 1) / user_fps
        ratio = user_sec / max(ref_sec, 1e-3)
        sc = float(np.clip(1.0 - abs(np.log2(max(ratio, 1e-3))) / 1.5, 0.0, 1.0) * 100)
        out.append({"ref_sec": round(float(ref_sec), 2), "user_sec": round(float(user_sec), 2),
                    "ratio": round(float(ratio), 2), "score": round(sc, 1)})
    vals = [o["score"] for o in out if o]
    return (round(float(np.mean(vals)), 1) if vals else None), out
