"""
Video <-> Video karşılaştırma (çevrimdışı analiz).

1. Referans ve kullanıcı videolarından iskelet çıkarılır
2. DTW ile iki hareket zaman olarak hizalanır (farklı hız / başlama anı sorun olmaz)
3. Her kare için eklem eklem karşılaştırma yapılır
4. Poz doğruluğu, zamanlama ve hareket genliği ayrı ayrı puanlanır
5. Rapor + yan yana karşılaştırma videosu (yavaş çekim, hata anlarında duraklatma) +
   her hata anı için açıklamalı görsel üretilir
"""
import csv
import json
import os
import time
import uuid
import warnings
from collections import Counter

import numpy as np

from core.comparator import (MIRROR_PARTNER, compare_frame, dtw_align, find_repetitions, frame_score,
                             get_tolerance, get_weights, joint_similarity, range_of_motion, timing_analysis,
                             user_to_ref_map)
from core.details import compare_details, jump_height, sequence_details, summary_measures
from core.features import FEATURES, spans
from core.motion import extract_motion
from core.pose_detector import PoseDetector

PHASE_NAMES = ["Başlangıç", "Hazırlık", "Ana Hareket", "Bitiş"]
FEATURE_BY_ID = {f["id"]: f for f in FEATURES}


def _nanmean(x):
    x = np.asarray(x, np.float32)
    x = x[~np.isnan(x)]
    return round(float(x.mean()), 1) if len(x) else None


def _verdict(score):
    if score is None:
        return "Değerlendirilemedi", "Videoda kişi yeterince net görünmedi."
    if score >= 85:
        return "Mükemmel", "Hareketi referansa çok yakın yaptın."
    if score >= 70:
        return "İyi", "Hareket büyük ölçüde doğru, küçük düzeltmeler var."
    if score >= 50:
        return "Geliştirilmeli", "Hareketin bazı bölümlerinde belirgin farklar var."
    return "Hatalı", "Hareket referanstan önemli ölçüde farklı."


def _user_features(motion, mirrored):
    return motion.mirrored_features()[0] if mirrored else motion.features


def _reliability(mask, fps, who, mirrored=False):
    """Algılamanın güvenilmez olduğu (o eklemlerin değerlendirilmediği) zaman aralıkları."""
    out = []
    if not len(mask):
        return out
    for lo, hi in spans(mask.any(axis=1), min_len=max(3, int(0.15 * fps)), join=3):
        ks = np.flatnonzero(mask[lo:hi + 1].any(axis=0))
        labels = [FEATURES[MIRROR_PARTNER[k] if mirrored else k]["label"] for k in ks]
        out.append({"who": who, "start": round(lo / fps, 2), "end": round((hi + 1) / fps, 2), "joints": labels})
    return out


def phase_boundaries(ref, n_phases=len(PHASE_NAMES)):
    """
    Referansın aktif kısmını fazlara böler. Eşit bölme noktalarının yakınındaki
    "hareketin yavaşladığı" anlara (açı hızının yerel minimumu = anahtar poz) kaydırılır.
    """
    a, b = ref.active_range()
    edges = np.linspace(a, b + 1, n_phases + 1)
    F = ref.features
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        speed = np.nanmean(np.abs(np.diff(F, axis=0)), axis=1)
    speed = np.nan_to_num(speed, nan=np.nanmax(speed) if np.isfinite(speed).any() else 0)
    if len(speed) > 5:
        speed = np.convolve(speed, np.ones(5) / 5, mode="same")
    span = (b - a + 1) / n_phases * 0.3
    for k in range(1, n_phases):
        lo, hi = int(max(a + 1, edges[k] - span)), int(min(b - 1, edges[k] + span))
        if hi > lo and hi < len(speed):
            edges[k] = lo + int(np.argmin(speed[lo:hi + 1]))
    edges = np.maximum.accumulate(edges)
    return edges


def _detect_events(frames, user_fps, tol, weights=None, max_bad=10, max_warn=8):
    """
    Referanstan farklılaşan anları bulur. HER eklem ayrı ayrı izlenir (yalnızca karedeki en kötü
    eklem değil), böylece aynı anda birden fazla eklemde olan hatalar da yakalanır.

    - "bad":  eklem farkı tol.warn üzerinde ve ≥0,2 sn sürüyor  (videoda durup açıklanır)
    - "warn": fark tol.ok+3 üzerinde ve ≥0,5 sn sürüyor         (küçük ama süren sapma; listelenir)
    Aynı ana denk gelen farklı eklemler tek "hata anı"nda toplanır: en ciddisi ana hata,
    diğerleri e["also"] listesinde.
    """
    wv = {f["id"]: float(f["weight"] if weights is None else weights[k]) for k, f in enumerate(FEATURES)}
    gap = max(1, int(0.1 * user_fps))
    min_bad, min_warn = max(3, int(0.2 * user_fps)), max(5, int(0.5 * user_fps))
    per = {}  # eklem -> {kare: joint dict}
    for f in frames:
        if f["score"] is None or f.get("outside"):
            continue
        for jd in f["joints"]:
            per.setdefault(jd["id"], {})[f["i"]] = jd
    rep_at = {f["i"]: f.get("rep", 0) for f in frames}

    def runs_of(jid, thr, min_len):
        out, cur = [], None
        for i in sorted(per[jid]):
            jd = per[jid][i]
            if abs(jd["diff"]) <= thr:
                continue
            sign = 1 if jd["diff"] > 0 else -1
            if cur and i - cur["end"] <= gap + 1 and sign == cur["sign"] and rep_at.get(i) == cur["rep"]:
                cur["end"] = i
                cur["idx"].append(i)
            else:
                if cur:
                    out.append(cur)
                cur = {"id": jid, "start": i, "end": i, "idx": [i], "sign": sign, "rep": rep_at.get(i)}
        if cur:
            out.append(cur)
        res = []
        for c in out:
            if c["end"] - c["start"] + 1 < min_len:
                continue
            c["peak"] = max(c["idx"], key=lambda i: abs(per[jid][i]["diff"]))
            c["err"] = abs(per[jid][c["peak"]]["diff"])
            c["sev"] = c["err"] * wv.get(jid, 1.0)
            res.append(c)
        return res

    bad, warn = [], []
    for jid in per:
        if wv.get(jid, 0) <= 0:
            continue
        b = runs_of(jid, tol.warn, min_bad)
        bad += b
        for w in runs_of(jid, tol.ok + 3, min_warn):
            # içinde zaten "bad" bölüm olan sapmalar tekrar listelenmez
            if not any(x["start"] <= w["end"] and w["start"] <= x["end"] for x in b):
                # uzun süren ve tepe noktası büyük olan sapma da "hata" sayılır
                (bad if w["err"] > tol.warn else warn).append(w)

    def moments(runs, severity, limit):
        runs = sorted(runs, key=lambda c: -c["sev"])
        used, out = set(), []
        for k, c in enumerate(runs):
            if k in used:
                continue
            used.add(k)
            also = []
            for m, o in enumerate(runs):
                if m in used or o["id"] == c["id"]:
                    continue
                if o["start"] - gap <= c["peak"] <= o["end"] + gap or abs(o["peak"] - c["peak"]) <= 0.35 * user_fps:
                    used.add(m)
                    c["start"], c["end"] = min(c["start"], o["start"]), max(c["end"], o["end"])
                    i = o["peak"] if c["peak"] not in per[o["id"]] else c["peak"]
                    jd = per[o["id"]][i]
                    if abs(jd["diff"]) <= tol.ok + 3:
                        jd = per[o["id"]][o["peak"]]
                    also.append({"joint": jd["label"], "joint_id": o["id"], "message": jd["message"],
                                 "user_angle": jd["user"], "ref_angle": jd["ref"]})
            jd = per[c["id"]][c["peak"]]
            fr = frames[c["peak"]]
            out.append({
                "start_i": c["start"], "end_i": c["end"], "peak_i": c["peak"],
                "start": round(c["start"] / user_fps, 2), "end": round((c["end"] + 1) / user_fps, 2),
                "peak_t": round(c["peak"] / user_fps, 2),
                "joint": jd["label"], "joint_id": c["id"], "message": jd["message"],
                "user_angle": jd["user"], "ref_angle": jd["ref"],
                "score": round(float(fr["score"]), 1), "ref_i": fr["ref_i"],
                "severity": severity, "also": also, "_sev": c["sev"],
            })
        out.sort(key=lambda e: -e["_sev"])
        return out[:limit]

    events = moments(bad, "bad", max_bad)
    taken = {e["peak_i"] for e in events}
    events += [e for e in moments(warn, "warn", max_warn) if e["peak_i"] not in taken]
    events.sort(key=lambda e: e["start"])
    for k, e in enumerate(events):
        e.pop("_sev", None)
        e["index"] = k + 1
    return events


FOCUS_NAMES = {"full": "Tüm vücut", "upper": "Üst vücut (kollar + gövde)", "lower": "Alt vücut (bacaklar + gövde)"}


def analyze_videos(ref_path, user_path, out_dir="results", cache_dir="cache", progress_cb=None,
                   mirror="auto", render_video=True, strictness="normal", slow=0.5, pause_on_errors=True,
                   focus="full", should_stop=None, quality="fast"):
    """
    strictness: "easy" | "normal" | "hard"  -> eşik değerleri
    slow:       karşılaştırma videosunun oynatma hızı (0.5 = 2 kat yavaş)
    focus:      "full" | "upper" | "lower" -> değerlendirilecek vücut bölgesi
    """
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    tol = get_tolerance(strictness)
    weights = get_weights(focus)
    if focus not in FOCUS_NAMES:
        focus = "full"

    def prog(stage, p):
        if progress_cb:
            progress_cb(stage, float(np.clip(p, 0, 1)))

    detector = PoseDetector(quality=quality)
    ref = extract_motion(ref_path, detector, cache_dir, lambda p: prog("Referans video analiz ediliyor", p * 0.35),
                         should_stop=should_stop)
    user = extract_motion(user_path, detector, cache_dir,
                          lambda p: prog("Senin videon analiz ediliyor", 0.35 + p * 0.35), should_stop=should_stop)
    if not ref.detected.any():
        raise ValueError("Referans videoda kişi tespit edilemedi. Tüm vücudun göründüğü bir video seçin.")
    if not user.detected.any():
        raise ValueError("Senin videonda kişi tespit edilemedi. Tüm vücudun göründüğü bir video seçin.")
    if int(ref.detected.sum()) < 8:
        raise ValueError("Referans videoda kişi çok az karede görünüyor (en az ~0,3 sn gerekli).")
    if int(user.detected.sum()) < 4:
        raise ValueError("Senin videonda kişi çok az karede görünüyor.")

    # ---------------- Hizalama: hareketi kullanıcı videosunda bul (ön/son bekleme, çoklu tekrar)
    prog("Hareketler hizalanıyor (DTW)", 0.72)
    a, b = ref.active_range()
    R = ref.features[a:b + 1]
    ua, ub = user.active_range()

    def align(feats):
        reps = find_repetitions(feats, R, weights=weights, fps_ratio=user.fps / ref.fps)
        if not reps:  # belirgin bir eşleşme yok: tüm videoyu tek hareket say (klasik DTW)
            path, cost = dtw_align(feats[ua:ub + 1], R, weights=weights)
            reps = [{"path": [(u + ua, r) for u, r in path], "cost": float(cost), "start": ua, "end": ub,
                     "rom": round(range_of_motion(feats[ua:ub + 1], R, weights), 3)}]
        lens = np.array([r["end"] - r["start"] + 1 for r in reps], dtype=np.float64)
        cost = float(np.sum(lens * np.array([r["cost"] for r in reps])) / lens.sum())
        return reps, cost, float(lens.sum())

    # Ayna kararı: yalnızca maliyete bakmak simetrik hareketlerde yanıltır (bir yön, hareketin küçük bir
    # parçasını düşük maliyetle eşleştirebilir). Bu yüzden eşleşen toplam süre de hesaba katılır.
    reps, cost_n, cov_n = align(user.features)
    mirrored, uf = False, user.features
    if mirror in ("auto", True, "on"):
        uf_m = _user_features(user, True)
        reps_m, cost_m, cov_m = align(uf_m)
        cov = max(cov_n, cov_m)
        adj_n = cost_n * (1 + 0.5 * (1 - cov_n / cov))
        adj_m = cost_m * (1 + 0.5 * (1 - cov_m / cov))
        if mirror in (True, "on") or adj_m < adj_n * 0.9:
            mirrored, uf, reps = True, uf_m, reps_m
    for rp in reps:  # referans indekslerini videonun tamamına göre ifade et
        rp["path"] = [(u, r + a) for u, r in rp["path"]]
    multi = len(reps) > 1

    # her kullanıcı karesi için: hangi tekrar, hangi referans karesi
    u2r = np.full(len(user), a, dtype=np.int32)
    rep_of = np.zeros(len(user), dtype=np.int32)  # 0 = hareket dışı
    for k, rp in enumerate(reps):
        seg_map = user_to_ref_map([(u - rp["start"], r) for u, r in rp["path"]], rp["end"] - rp["start"] + 1)
        u2r[rp["start"]:rp["end"] + 1] = seg_map
        rep_of[rp["start"]:rp["end"] + 1] = k + 1
    u2r[reps[-1]["end"] + 1:] = b

    # ---------------- Kare kare karşılaştırma
    frames = []
    for i in range(len(user)):
        j = int(u2r[i])
        base_f = {"i": i, "t": round(i / user.fps, 3), "ref_i": j, "rep": int(rep_of[i]), "outside": rep_of[i] == 0}
        if rep_of[i] == 0 or not user.detected[i] or not ref.detected[j]:
            frames.append({**base_f, "score": None, "feedback": None, "worst_id": None, "level": None,
                           "joints": [], "worst": None})
            continue
        c = compare_frame(uf[i], ref.features[j], mirrored, tol, weights)
        c.update(base_f)
        frames.append(c)
    scored = [f for f in frames if f["score"] is not None]

    # ---------------- Ayrıntı ölçümleri (duruş, el konumu, kalça, gövde dönüşü…)
    ud, rd = sequence_details(user, mirrored), sequence_details(ref)
    if focus == "full":
        detail_stats, detail_events, detail_frame = compare_details(ud, rd, frames, user.fps, mirrored, strictness)
    else:  # odak bölgesi seçiliyken yalnız seçilen eklem açıları değerlendirilir
        detail_stats, detail_events, detail_frame = [], [], np.full(len(frames), np.nan, np.float32)

    # ---------------- Tekrar başına puanlar
    # Poz doğruluğu referans merkezlidir: referanstaki HER hareket anı kullanıcıda karşılık bulmalı;
    # hareketin bir kısmını hiç yapmayan / sabit duran kullanıcı düşük puan alır.
    edges = phase_boundaries(ref)
    rep_rows, ref_scores_all, timing_all = [], [], []
    for k, rp in enumerate(reps):
        rs = np.full(len(ref), np.nan, dtype=np.float32)
        acc = {}
        for ui, rj in rp["path"]:
            if not ref.detected[rj]:
                continue
            sc = frame_score(uf[ui], ref.features[rj], tol, weights) if user.detected[ui] else 0.0
            if not np.isnan(sc):
                acc.setdefault(rj, []).append(sc)
        for rj, v in acc.items():
            rs[rj] = max(v)
        pose_k = _nanmean(rs[a:b + 1])
        timing_k, tphases_k = timing_analysis(rp["path"], len(user), ref.fps, user.fps, edges)
        rom_k = float(rp["rom"])
        if pose_k is not None:
            base_k = pose_k * (0.55 + 0.45 * rom_k)
            overall_k = 0.85 * base_k + 0.15 * (timing_k if timing_k is not None else base_k)
        else:
            overall_k = None
        detail_k = _nanmean(detail_frame[rp["start"]:rp["end"] + 1])
        if overall_k is not None and detail_k is not None:
            overall_k = 0.8 * overall_k + 0.2 * detail_k   # duruş/konum farkları da puana yansır
        overall_k = round(overall_k, 1) if overall_k is not None else None
        fs = [f for f in scored if f["rep"] == k + 1]
        msgs = Counter(f["feedback"].split(" (~")[0] for f in fs if f["feedback"] and f["level"] == "bad")
        rep_rows.append({
            "index": k + 1, "start": round(rp["start"] / user.fps, 2), "end": round((rp["end"] + 1) / user.fps, 2),
            "start_i": int(rp["start"]), "end_i": int(rp["end"]),
            "duration": round((rp["end"] - rp["start"] + 1) / user.fps, 2),
            "score": overall_k, "pose_score": pose_k, "timing_score": timing_k,
            "range_of_motion": round(rom_k * 100, 1), "detail_score": detail_k,
            "top_issue": msgs.most_common(1)[0][0] if msgs else None,
        })
        ref_scores_all.append(rs)
        timing_all.append(tphases_k)

    def _mean(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_scores = np.nanmean(np.stack(ref_scores_all), axis=0)
    pose_score = _mean([r["pose_score"] for r in rep_rows])
    timing_score = _mean([r["timing_score"] for r in rep_rows])
    timing_score = round(timing_score, 1) if timing_score is not None else None
    rom = float(np.mean([r["range_of_motion"] for r in rep_rows])) / 100.0
    overall = _mean([r["score"] for r in rep_rows])
    overall = round(overall, 1) if overall is not None else None
    valid_reps = [r for r in rep_rows if r["score"] is not None]
    best_rep = max(valid_reps, key=lambda r: r["score"]) if valid_reps else None

    # ---------------- Fazlar (tekrarların ortalaması)
    phases = []
    for k, name in enumerate(PHASE_NAMES):
        lo, hi = edges[k], edges[k + 1]
        fs = [f for f in scored if lo <= f["ref_i"] < hi]
        msgs = Counter(f["feedback"].split(" (~")[0] for f in fs if f["feedback"] and f["level"] == "bad")
        tps = [t[k] for t in timing_all if k < len(t) and t[k]]
        tp = None
        if tps:
            tp = {"ref_sec": tps[0]["ref_sec"], "user_sec": round(float(np.mean([t["user_sec"] for t in tps])), 2),
                  "ratio": round(float(np.mean([t["ratio"] for t in tps])), 2),
                  "score": round(float(np.mean([t["score"] for t in tps])), 1)}
        tempo_note = None
        if tp:
            if tp["ratio"] < 0.8:
                tempo_note = "Bu bölümü acele yaptın"
            elif tp["ratio"] > 1.25:
                tempo_note = "Bu bölümde geç kaldın / yavaş yaptın"
        phases.append({
            "name": name,
            "ref_start": round(lo / ref.fps, 2), "ref_end": round(hi / ref.fps, 2),
            "score": _nanmean(ref_scores[int(lo):int(np.ceil(hi))]),
            "frames": len(fs),
            "top_issue": msgs.most_common(1)[0][0] if msgs else None,
            "timing": tp, "tempo_note": tempo_note,
        })

    # ---------------- Eklem istatistikleri
    joints = []
    for feat in FEATURES:
        diffs = np.array([jd["diff"] for f in scored for jd in f["joints"] if jd["id"] == feat["id"]])
        if len(diffs) == 0:
            continue
        err = np.abs(diffs)
        bad = err > tol.ok + 3
        bad_ratio = float(np.mean(bad))
        mean_signed = float(np.mean(diffs[bad])) if bad.any() else 0.0
        tip = (feat["low"] if mean_signed < 0 else feat["high"]) if bad_ratio > 0.15 else None
        joints.append({
            "id": feat["id"], "label": feat["label"],
            "mean_error": round(float(err.mean()), 1), "max_error": round(float(err.max()), 1),
            "wrong_ratio": round(bad_ratio * 100, 1),
            "score": round(float(np.mean(joint_similarity(err, tol)) * 100), 1),
            "tip": tip,
        })
    joints.sort(key=lambda x: x["score"])

    events = _detect_events(frames, user.fps, tol, weights, max_bad=10 if not multi else 14,
                            max_warn=8 if not multi else 10)
    # ayrıntı farkları: yakınında eklem hatası varsa ona eklenir, yoksa ayrı bir hata anı olur
    near = int(0.35 * user.fps)
    for de in detail_events:
        host = next((e for e in events if e["severity"] == "bad" and abs(e["peak_i"] - de["peak_i"]) <= near), None)
        if host is not None:
            host["also"].append({"joint": de["joint"], "joint_id": de["joint_id"], "message": de["message"],
                                 "user_angle": None, "ref_angle": None, "user_value": de["user_value"],
                                 "ref_value": de["ref_value"], "unit": de["unit"]})
        else:
            events.append(de)
    events.sort(key=lambda e: e["start"])
    for k, e in enumerate(events):
        e["index"] = k + 1
        e["rep"] = int(rep_of[e["peak_i"]])
    detail_score = _mean([r["detail_score"] for r in rep_rows])
    measures = summary_measures(ref.features[a:b + 1], rd[a:b + 1], ref.fps, uf, ud, user.fps,
                                [(r["start_i"], r["end_i"]) for r in rep_rows], strictness,
                                jumps=(jump_height(ref, a, b), [jump_height(user, r["start_i"], r["end_i"])
                                                                for r in rep_rows])) if focus == "full" else []

    # ---------------- Tempo (genel)
    ref_dur = (b - a + 1) / ref.fps
    user_dur = float(np.mean([r["duration"] for r in rep_rows]))
    ratio = user_dur / ref_dur if ref_dur > 0 else 1.0
    if ratio < 0.85:
        tempo_msg = f"Hareketi referanstan %{int(round((1 - ratio) * 100))} daha hızlı yaptın, biraz yavaşla."
    elif ratio > 1.15:
        tempo_msg = f"Hareketi referanstan %{int(round((ratio - 1) * 100))} daha yavaş yaptın."
    else:
        tempo_msg = "Genel tempon referansla uyumlu."
    rushed = [p["name"] for p in phases if p["tempo_note"]]
    if rushed:
        tempo_msg += " Zamanlaması farklı bölümler: " + ", ".join(rushed) + "."

    verdict, verdict_desc = _verdict(overall)
    if multi and overall is not None:
        scs = [r["score"] for r in valid_reps]
        verdict_desc += f" {len(reps)} tekrar bulundu; en iyisi %{max(scs):.0f}, en düşüğü %{min(scs):.0f}."
    tips = [j["tip"] for j in joints if j["tip"]][:3]
    tips += [d["tip"] for d in detail_stats if d["tip"] and d["score"] < 85][:2]

    def stem(p):
        st = os.path.splitext(os.path.basename(p))[0]
        st = "".join(ch if (ch.isascii() and (ch.isalnum() or ch in "-_")) else "_" for ch in st)
        return st[:40] or "video"
    base = f"{stem(user_path)}_vs_{stem(ref_path)}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    report = {
        "reference": os.path.basename(ref_path), "user": os.path.basename(user_path),
        "overall_score": overall, "verdict": verdict, "verdict_desc": verdict_desc,
        "type": "video", "created": time.time(),
        "mirrored": mirrored, "strictness": strictness if isinstance(strictness, str) else "custom",
        "focus": focus, "focus_name": FOCUS_NAMES[focus], "quality": detector.quality,
        "pose_score": round(pose_score, 1) if pose_score is not None else None,
        "timing_score": timing_score,
        "range_of_motion": round(rom * 100, 1),
        "detail_score": round(detail_score, 1) if detail_score is not None else None,
        "details": detail_stats, "measures": measures,
        "coverage": round(100 * len(scored) / max(1, int((rep_of > 0).sum())), 1),
        "reps": rep_rows, "best_rep": best_rep["index"] if best_rep else None,
        "rep_std": round(float(np.std([r["score"] for r in valid_reps])), 1) if len(valid_reps) > 1 else None,
        "tempo": {"ref_sec": round(ref_dur, 2), "user_sec": round(user_dur, 2),
                  "ratio": round(ratio, 2), "message": tempo_msg},
        "phases": phases, "joints": joints, "events": events, "tips": tips,
        "timeline": [{"t": f["t"], "score": f["score"], "ref_t": round(f["ref_i"] / ref.fps, 3),
                      "rep": f["rep"]} for f in frames],
        "series": _angle_series(frames, ref, user, uf, u2r, mirrored, weights),
        "key_poses": [],
        "reliability": _reliability(ref.unreliable, ref.fps, "ref")
        + _reliability(user.mirrored_features()[1] if mirrored else user.unreliable, user.fps, "user", mirrored),
        "fps": user.fps, "video": None, "video_times": None, "slow": slow, "elapsed_sec": None,
    }

    # Anahtar pozlar: faz geçişlerindeki (hareketin yavaşladığı) anlar, en iyi tekrarda
    key_poses = []
    if best_rep is not None:
        rp = reps[best_rep["index"] - 1]
        r2u = {}
        for u, r in rp["path"]:
            r2u.setdefault(r, []).append(u)
        names = ["Başlangıç pozu", "Hazırlığa geçiş", "Ana harekete geçiş", "Bitişe geçiş"]
        targets = [a + max(1, int(0.03 * (b - a))), int(edges[1]), int(edges[2]), int(edges[3])]
        for name, rj in zip(names, targets):
            rj = int(np.clip(rj, a, b))
            us = r2u.get(rj)
            if not us:
                continue
            ui = int(np.median(us))
            key_poses.append({"name": name, "ref_i": rj, "user_i": ui, "ref_t": round(rj / ref.fps, 2),
                              "user_t": round(ui / user.fps, 2), "score": frames[ui]["score"],
                              "feedback": frames[ui]["feedback"], "image": None})
    report["key_poses"] = key_poses

    if render_video:
        from ui.video_composer import render_comparison_video
        vid_name = base + ".mp4"
        vt, snaps = render_comparison_video(
            ref, user, frames, u2r, mirrored, events, report, os.path.join(out_dir, vid_name),
            key_poses=key_poses,
            slow=slow, pause_on_errors=pause_on_errors, snapshot_prefix=os.path.join(out_dir, base),
            progress_cb=lambda p: prog("Karşılaştırma videosu oluşturuluyor", 0.75 + 0.25 * p))
        report["video"] = vid_name
        report["video_times"] = vt
        for e, s in zip(events, snaps):
            e["snapshot"] = os.path.basename(s) if s else None
            e["video_t"] = vt[e["peak_i"]] if e["peak_i"] < len(vt) else None

    # Kare kare açı tablosu (Excel / Kinovea benzeri dışa aktarım)
    csv_name = base + "_acilar.csv"
    _write_csv(os.path.join(out_dir, csv_name), frames, ref, user, uf, u2r, mirrored)
    report["csv"] = csv_name

    report["elapsed_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, base + ".json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    report["report_file"] = base + ".json"
    prog("Tamamlandı", 1.0)
    return report


def _angle_series(frames, ref, user, uf, u2r, mirrored, weights, max_points=400):
    """Arayüzdeki açı grafikleri için: her eklemin zaman içindeki açısı (sen / referans)."""
    n = len(frames)
    step = max(1, int(np.ceil(n / max_points)))
    idx = list(range(0, n, step))

    def val(v):
        return None if np.isnan(v) else round(float(v), 1)
    out = {"t": [round(i / user.fps, 3) for i in idx], "joints": []}
    for k, f in enumerate(FEATURES):
        if weights[k] <= 0:
            continue
        own = FEATURES[MIRROR_PARTNER[k]] if mirrored else f
        out["joints"].append({
            "id": own["id"], "label": own["label"],
            "user": [val(uf[i][k]) for i in idx],
            "ref": [None if frames[i]["outside"] else val(ref.features[int(u2r[i])][k]) for i in idx],
        })
    return out


def _write_csv(path, frames, ref, user, uf, u2r, mirrored):
    cols = []
    for i, f in enumerate(FEATURES):
        uid = FEATURES[MIRROR_PARTNER[i]]["id"] if mirrored else f["id"]
        cols.append((i, uid))
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        head = ["kare", "zaman_sn", "tekrar", "referans_kare", "referans_zaman_sn", "benzerlik"]
        for _, uid in cols:
            head += [f"{uid}_sen", f"{uid}_referans"]
        w.writerow(head)
        for fr in frames:
            i, j = fr["i"], int(u2r[fr["i"]])
            num = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")  # Türkçe Excel ondalık virgül kullanır
            out = fr.get("outside")
            row = [i, num(i / user.fps, 3), fr.get("rep") or "", "" if out else j, "" if out else num(j / ref.fps, 3),
                   "" if fr["score"] is None else num(fr["score"])]
            for k, _ in cols:
                a, b = uf[i][k], (np.nan if out else ref.features[j][k])
                row += ["" if np.isnan(a) else num(a), "" if np.isnan(b) else num(b)]
            w.writerow(row)
