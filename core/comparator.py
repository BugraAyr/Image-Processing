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


# Odak bölgesi: yalnızca seçilen vücut bölgesi değerlendirilir (ör. basketbolda kol formu)
FOCUS_GROUPS = {
    "full": None,
    "upper": {"left_elbow", "right_elbow", "left_shoulder", "right_shoulder", "torso"},
    "lower": {"left_hip", "right_hip", "left_knee", "right_knee", "torso"},
}


def get_weights(focus="full"):
    """Odak bölgesine göre özellik ağırlıkları (seçilmeyen eklemler 0)."""
    keep = FOCUS_GROUPS.get(focus or "full")
    if keep is None:
        return FEATURE_WEIGHTS.copy()
    return np.array([f["weight"] if f["id"] in keep else 0.0 for f in FEATURES], dtype=np.float32)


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


def _min_common(weights):
    return min(MIN_COMMON, int(np.sum(weights > 0)))


def frame_score(user_feat, ref_feat, tol=DEFAULT_TOL, weights=None):
    """Hızlı skaler skor (0..100) veya ortak eklem yoksa NaN."""
    w = FEATURE_WEIGHTS if weights is None else weights
    m = ~np.isnan(user_feat) & ~np.isnan(ref_feat) & (w > 0)
    if m.sum() < max(1, _min_common(w)):
        return np.nan
    err = np.abs(user_feat[m] - ref_feat[m])
    return combine(joint_similarity(err, tol), w[m])


_ID_INDEX = {f["id"]: i for i, f in enumerate(FEATURES)}


def _swap_side(fid):
    return fid.replace("left", "#").replace("right", "left").replace("#", "right")


# ayna modunda: karşılaştırılan özellik i, kullanıcının kendi vücudunda PARTNER[i] eklemidir
MIRROR_PARTNER = [_ID_INDEX.get(_swap_side(f["id"]), i) for i, f in enumerate(FEATURES)]


def compare_frame(user_feat, ref_feat, mirrored=False, tol=DEFAULT_TOL, weights=None):
    """
    mirrored=True ise kullanıcı referansın ayna görüntüsünü yapıyordur; çıktıdaki eklem
    isimleri ve uyarılar kullanıcının KENDİ sol/sağ tarafına göre verilir.
    Dönüş: dict
        score: 0..100 (veya None)
        joints: [{id,label,user,ref,diff,status,message}]
        feedback: en önemli düzeltme cümlesi (veya None)
        worst_id: en hatalı özelliğin id'si
    """
    wv = FEATURE_WEIGHTS if weights is None else weights
    joints = []
    worst, worst_val = None, 0.0
    sims, ws = [], []
    for i in range(N_FEATURES):
        f = FEATURES[MIRROR_PARTNER[i]] if mirrored else FEATURES[i]
        u, r = user_feat[i], ref_feat[i]
        if np.isnan(u) or np.isnan(r) or wv[i] <= 0:
            continue
        diff = float(u - r)
        err = abs(diff)
        st = status_of(err, tol)
        msg = None
        if st != STATUS_OK:
            msg = f["low"] if diff < 0 else f["high"]
            weighted = err * float(wv[i])
            if weighted > worst_val:
                worst_val, worst = weighted, (f, msg, err, float(u), float(r))
        sims.append(float(joint_similarity(err, tol)))
        ws.append(float(wv[i]))
        joints.append({
            "id": f["id"], "label": f["label"],
            "user": round(float(u), 1), "ref": round(float(r), 1),
            "diff": round(diff, 1), "status": st, "message": msg,
        })

    if len(joints) < max(1, _min_common(wv)):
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


def _cost_matrix(U, R, missing_cost=55.0, weights=None):
    """U: (n,F), R: (m,F) -> (n,m) ortalama ağırlıklı açı farkı."""
    Uv, Rv = ~np.isnan(U), ~np.isnan(R)
    U0, R0 = np.nan_to_num(U), np.nan_to_num(R)
    w = FEATURE_WEIGHTS if weights is None else weights
    num = np.zeros((len(U), len(R)), dtype=np.float32)
    den = np.zeros_like(num)
    for k in range(N_FEATURES):
        if w[k] <= 0:
            continue
        both = Uv[:, k][:, None] & Rv[:, k][None, :]
        d = np.abs(U0[:, k][:, None] - R0[:, k][None, :])
        num += np.where(both, np.minimum(d, 90.0) * w[k], 0.0)
        den += both * w[k]
    need = min(MIN_COMMON * 0.8, 0.8 * float(np.sum(w)))
    cost = np.where(den >= need, num / np.maximum(den, 1e-6), missing_cost).astype(np.float32)
    u_empty = Uv.sum(1) == 0
    r_empty = Rv.sum(1) == 0
    cost[np.ix_(u_empty, r_empty)] = 0.0  # ikisinde de kişi yok -> eşleşebilir
    return cost


MAX_DTW_CELLS = 2_000_000  # bundan büyük dizilerde (uzun videolar) seyreltilmiş DTW kullanılır


def dtw_align(U, R, band_ratio=0.6, weights=None):
    """
    Dinamik Zaman Bükmesi (DTW) ile iki hareket dizisini hizalar.
    Uzun videolarda bellek/süre sınırını aşmamak için diziler seyreltilip hizalanır,
    sonra yol tam çözünürlüğe genişletilir.
    Dönüş: path [(u_idx, r_idx), ...], toplam ortalama maliyet
    """
    n, m = len(U), len(R)
    if n == 0 or m == 0:
        return [], np.inf
    if n * m > MAX_DTW_CELLS:
        s = int(np.ceil(np.sqrt(n * m / MAX_DTW_CELLS)))
        sub_path, cost = _dtw_core(U[::s], R[::s], band_ratio, weights)
        return _expand_path(sub_path, s, n, m), cost
    return _dtw_core(U, R, band_ratio, weights)


def _expand_path(sub_path, s, n, m):
    """Seyreltilmiş yolu tam kare çözünürlüğüne genişletir (doğrusal ara değer)."""
    su = np.array([p[0] for p in sub_path], dtype=np.float64) * s
    sr = np.array([p[1] for p in sub_path], dtype=np.float64) * s
    # her kullanıcı karesi için referans karesi
    ui = np.arange(n)
    # aynı u değerine birden çok r eşleşebilir: monoton artan bir eşleme için ortalamasını al
    uniq_u, idx = np.unique(su, return_index=True)
    r_at = np.array([sr[su == u].mean() for u in uniq_u])
    r_full = np.interp(ui, uniq_u, r_at)
    r_full = np.clip(np.round(r_full), 0, m - 1).astype(int)
    r_full = np.maximum.accumulate(r_full)
    path = []
    prev_r = r_full[0]
    for u in range(n):
        r = int(r_full[u])
        for rr in range(prev_r + 1 if u > 0 else 0, r):  # atlanan referans karelerini de yola ekle
            path.append((max(0, u - 1), rr))
        path.append((u, r))
        prev_r = r
    for rr in range(prev_r + 1, m):
        path.append((n - 1, rr))
    return path


def _dtw_core(U, R, band_ratio, weights):
    n, m = len(U), len(R)
    C = _cost_matrix(U, R, weights=weights)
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


# ====================================================================== alt-dizi hizalama / tekrarlar
MAX_SUBSEQ_CELLS = 700_000
MIN_REP_ROM = 0.3  # bir bölümün "tekrar" sayılması için referanstaki hareket genliğinin en az bu kadarı olmalı


def range_of_motion(Useg, R, weights=None):
    """
    Hareket genliği oranı (0..1): referansta belirgin değişen her açının (5–95. yüzdelik aralığı)
    ne kadarı kullanıcıda da var? Sabit duran kullanıcıda 0'a yaklaşır.
    Referansta belirgin hareket yoksa (statik poz) 1 döner.
    """
    import warnings
    w = FEATURE_WEIGHTS if weights is None else weights
    if len(Useg) == 0 or len(R) == 0:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_rng = np.nanpercentile(R, 95, axis=0) - np.nanpercentile(R, 5, axis=0)
        u_rng = np.nanpercentile(Useg, 95, axis=0) - np.nanpercentile(Useg, 5, axis=0)
    m = ~np.isnan(r_rng) & (r_rng > 20) & (w > 0)
    if not m.any():
        return 1.0
    u = np.where(np.isnan(u_rng), 0.0, u_rng)
    return float(np.sum(np.minimum(u[m], r_rng[m])) / np.sum(r_rng[m]))


def find_repetitions(U, R, weights=None, fps_ratio=1.0, step_pen=1.0, max_reps=20, min_len_ratio=0.35):
    """
    Referans hareketi (R) kullanıcı dizisi (U) içinde arar (alt-dizi DTW).

    Klasik DTW iki videonun baştan sona aynı hareket olduğunu varsayar. Gerçek kullanımda ise
    kullanıcı videosunda hareketten önce/sonra bekleme olur ya da hareket birkaç kez tekrarlanır.
    Burada referansın tamamı, kullanıcı videosunun HERHANGİ bir bölümüyle eşleşebilir. Maliyeti düşük,
    yeterince hareket içeren ve birbiriyle çakışmayan eşleşmeler ayrı birer "tekrar" olarak döner.
    Her tekrarın sınırları, referansın ilk/son pozuna benzeyen komşu karelerle (bekleme) genişletilir
    ve bölüm içinde klasik DTW ile kesin hizalama yapılır.

    fps_ratio = kullanıcı_fps / referans_fps
    Dönüş: [{"path": [(u, r), ...], "cost", "start", "end", "rom"}, ...] (zamana göre sıralı);
           uygun bölüm bulunamazsa boş liste.
    """
    n, m = len(U), len(R)
    if n == 0 or m == 0:
        return []
    s = 1
    if n * m > MAX_SUBSEQ_CELLS:
        s = int(np.ceil(np.sqrt(n * m / MAX_SUBSEQ_CELLS)))
    segs = _subseq_core(U[::s], R[::s], weights, fps_ratio, step_pen, max_reps, min_len_ratio)
    if not segs:
        return []
    segs = [(u0 * s, min(n - 1, u1 * s + s - 1), c) for u0, u1, c in segs]

    out = []
    for u0, u1, c in segs:
        path, cost = dtw_align(U[u0:u1 + 1], R, weights=weights)
        out.append({"path": [(u + u0, r) for u, r in path], "cost": float(cost), "start": int(u0), "end": int(u1),
                    "rom": round(range_of_motion(U[u0:u1 + 1], R, weights), 3)})
    return out


def _subseq_core(U, R, weights, fps_ratio, step_pen, max_reps, min_len_ratio):
    """Dönüş: [(u_başlangıç, u_bitiş, maliyet)] zamana göre sıralı."""
    n, m = len(U), len(R)
    C = _cost_matrix(U, R, weights=weights).T.astype(np.float64)  # (m, n): satır = referans karesi
    # Asimetrik adım düzeni: her referans karesi tam bir kez eşleşir (maliyet m'ye bölünerek adil
    # karşılaştırılır). Kullanıcı kare ilerleyişi: 0 (kullanıcı daha hızlı), 1, 2 veya 3 (3 kata kadar yavaş).
    pen_v, pen_s = float(step_pen) * 2.0, float(step_pen) * 0.5
    acc = np.empty((m, n), dtype=np.float64)
    acc[0] = C[0]  # başlangıç serbest: hareket videonun herhangi bir anında başlayabilir
    for j in range(1, m):
        prev = acc[j - 1]
        best = prev + pen_v
        best[1:] = np.minimum(best[1:], prev[:-1])
        if n > 2:
            best[2:] = np.minimum(best[2:], prev[:-2] + pen_s)
        if n > 3:
            best[3:] = np.minimum(best[3:], prev[:-3] + 2 * pen_s)
        acc[j] = best + C[j]
    end_cost = acc[m - 1] / m

    def backtrack_start(i_end):
        i = i_end
        for j in range(m - 1, 0, -1):
            prev = acc[j - 1]
            cands = [(prev[i] + pen_v, 0)]
            if i >= 1:
                cands.append((prev[i - 1], 1))
            if i >= 2:
                cands.append((prev[i - 2] + pen_s, 2))
            if i >= 3:
                cands.append((prev[i - 3] + 2 * pen_s, 3))
            i -= min(cands)[1]
        return i

    min_len = max(3, int(min_len_ratio * m * fps_ratio))
    target = int(round(m * fps_ratio))
    segs, taken, limit = [], np.zeros(n, dtype=bool), None
    for i_end in np.argsort(end_cost):
        c = float(end_cost[i_end])
        if c >= 50.0 or (limit is not None and c > limit) or len(segs) >= max_reps:
            break
        if taken[i_end]:
            continue
        if (i_end > 0 and end_cost[i_end - 1] < c) or (i_end < n - 1 and end_cost[i_end + 1] < c):
            continue  # yalnızca yerel minimumlar tekrar sonu olabilir
        u0, u1 = backtrack_start(int(i_end)), int(i_end)
        if u1 - u0 + 1 < min_len or taken[u0:u1 + 1].mean() > 0.15:
            continue
        if range_of_motion(U[u0:u1 + 1], R, weights) < MIN_REP_ROM:
            continue  # hareketsiz bölüm (bekleme) tekrar sayılmaz
        if limit is None:
            limit = min(45.0, max(c * 1.6, c + 6.0))
        # sınırları genişlet: referansın ilk / son pozunda bekleyen komşu kareler tekrara dahildir
        # (en fazla, tekrar referansla aynı süreye ulaşana kadar)
        thr = max(12.0, c * 1.3)
        budget = max(0, target - (u1 - u0 + 1))
        while budget > 0 and u0 > 0 and not taken[u0 - 1] and C[0, u0 - 1] <= thr:
            u0 -= 1
            budget -= 1
        while budget > 0 and u1 < n - 1 and not taken[u1 + 1] and C[m - 1, u1 + 1] <= thr:
            u1 += 1
            budget -= 1
        taken[u0:u1 + 1] = True
        segs.append((u0, u1, c))
    segs.sort()
    return segs
