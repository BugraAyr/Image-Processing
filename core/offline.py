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

from core.comparator import (compare_frame, dtw_align, frame_score, get_tolerance, get_weights,
                             joint_similarity, timing_analysis, user_to_ref_map)
from core.features import FEATURES, compute_features, mirror_keypoints, smooth_features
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
    if not mirrored:
        return motion.features
    raw = np.stack([compute_features(mirror_keypoints(k) if d else None)
                    for k, d in zip(motion.kpts, motion.detected)])
    return smooth_features(raw, 5)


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


def _detect_events(frames, user_fps, max_events=6):
    """Aynı eklemde ≥0.2 sn süren hataları 'hata anı' olarak gruplar (1-2 karelik boşluklar tolere edilir)."""
    min_len = max(3, int(0.2 * user_fps))
    gap = max(1, int(0.08 * user_fps))
    events, cur = [], None

    def close(c):
        if c and c["end"] - c["start"] + 1 >= min_len:
            peak = min(c["frames"], key=lambda i: frames[i]["score"])
            w = frames[peak]["worst"] or {}
            events.append({
                "start_i": c["start"], "end_i": c["end"], "peak_i": peak,
                "start": round(c["start"] / user_fps, 2), "end": round((c["end"] + 1) / user_fps, 2),
                "peak_t": round(peak / user_fps, 2),
                "joint": FEATURE_BY_ID[c["id"]]["label"], "joint_id": c["id"],
                "message": w.get("message") or c["msg"],
                "user_angle": w.get("user"), "ref_angle": w.get("ref"),
                "score": round(float(np.mean([frames[i]["score"] for i in c["frames"]])), 1),
                "ref_i": frames[peak]["ref_i"],
            })

    for f in frames:
        wid = f["worst_id"] if (f["score"] is not None and f["score"] < 85 and f["level"] == "bad") else None
        if cur and wid == cur["id"]:
            cur["end"] = f["i"]
            cur["frames"].append(f["i"])
            continue
        if cur and wid is None and f["i"] - cur["end"] <= gap:
            continue  # kısa boşluk
        close(cur)
        cur = {"id": wid, "start": f["i"], "end": f["i"], "frames": [f["i"]],
               "msg": (f["feedback"] or "").split(" (~")[0]} if wid else None
    close(cur)
    # en ciddi olanları seç, zamana göre sırala
    events.sort(key=lambda e: e["score"])
    events = sorted(events[:max_events], key=lambda e: e["start"])
    for k, e in enumerate(events):
        e["index"] = k + 1
    return events


FOCUS_NAMES = {"full": "Tüm vücut", "upper": "Üst vücut (kollar + gövde)", "lower": "Alt vücut (bacaklar + gövde)"}


def analyze_videos(ref_path, user_path, out_dir="results", cache_dir="cache", progress_cb=None,
                   mirror="auto", render_video=True, strictness="normal", slow=0.5, pause_on_errors=True,
                   focus="full", should_stop=None):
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

    detector = PoseDetector()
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

    # ---------------- Hizalama (normal / ayna)
    prog("Hareketler hizalanıyor (DTW)", 0.72)
    path_n, cost_n = dtw_align(user.features, ref.features, weights=weights)
    mirrored, path, uf = False, path_n, user.features
    if mirror in ("auto", True, "on"):
        uf_m = _user_features(user, True)
        path_m, cost_m = dtw_align(uf_m, ref.features, weights=weights)
        if mirror in (True, "on") or cost_m < cost_n * 0.9:
            mirrored, path, uf = True, path_m, uf_m
    u2r = user_to_ref_map(path, len(user))

    # ---------------- Kare kare karşılaştırma
    frames = []
    for i in range(len(user)):
        j = int(u2r[i])
        if not user.detected[i] or not ref.detected[j]:
            frames.append({"i": i, "t": round(i / user.fps, 3), "ref_i": j, "score": None, "feedback": None,
                           "worst_id": None, "level": None, "joints": [], "worst": None})
            continue
        c = compare_frame(uf[i], ref.features[j], mirrored, tol, weights)
        c.update({"i": i, "t": round(i / user.fps, 3), "ref_i": j})
        frames.append(c)
    scored = [f for f in frames if f["score"] is not None]

    # ---------------- Poz doğruluğu (referans merkezli)
    # Referanstaki HER hareket anı kullanıcıda karşılık bulmalı; hareketin bir kısmını
    # hiç yapmayan / sabit duran kullanıcı düşük puan alır.
    a, b = ref.active_range()
    ref_scores = np.full(len(ref), np.nan, dtype=np.float32)
    acc = {}
    for ui, rj in path:
        if not ref.detected[rj]:
            continue
        sc = frame_score(uf[ui], ref.features[rj], tol, weights) if user.detected[ui] else 0.0
        if not np.isnan(sc):
            acc.setdefault(rj, []).append(sc)
    for rj, v in acc.items():
        ref_scores[rj] = max(v)
    valid_ref = ref_scores[a:b + 1][~np.isnan(ref_scores[a:b + 1])]
    pose_score = float(np.mean(valid_ref)) if len(valid_ref) else None

    # ---------------- Hareket genliği (range of motion)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_rng = np.nanpercentile(ref.features[a:b + 1], 95, axis=0) - np.nanpercentile(ref.features[a:b + 1], 5, axis=0)
        u_rng = np.nanpercentile(uf[user.detected], 95, axis=0) - np.nanpercentile(uf[user.detected], 5, axis=0)
    m = ~np.isnan(r_rng) & ~np.isnan(u_rng) & (r_rng > 20) & (weights > 0)
    rom = float(np.sum(np.minimum(u_rng[m], r_rng[m])) / np.sum(r_rng[m])) if m.any() else 1.0

    # ---------------- Fazlar + zamanlama
    edges = phase_boundaries(ref)
    timing_score, timing_phases = timing_analysis(path, len(user), ref.fps, user.fps, edges)

    phases = []
    for k, name in enumerate(PHASE_NAMES):
        lo, hi = edges[k], edges[k + 1]
        fs = [f for f in scored if lo <= f["ref_i"] < hi]
        msgs = Counter(f["feedback"].split(" (~")[0] for f in fs if f["feedback"] and f["level"] == "bad")
        tp = timing_phases[k] if k < len(timing_phases) else None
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

    # ---------------- Genel skor
    if pose_score is not None:
        base_score = pose_score * (0.55 + 0.45 * rom)
        overall = round(0.85 * base_score + 0.15 * (timing_score if timing_score is not None else base_score), 1)
    else:
        overall = None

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

    events = _detect_events(frames, user.fps)

    # ---------------- Tempo (genel)
    ua, ub = user.active_range()
    ref_dur = (b - a + 1) / ref.fps
    user_dur = (ub - ua + 1) / user.fps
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
    tips = [j["tip"] for j in joints if j["tip"]][:3]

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
        "focus": focus, "focus_name": FOCUS_NAMES[focus],
        "pose_score": round(pose_score, 1) if pose_score is not None else None,
        "timing_score": timing_score,
        "range_of_motion": round(rom * 100, 1),
        "coverage": round(100 * len(scored) / max(1, len(frames)), 1),
        "tempo": {"ref_sec": round(ref_dur, 2), "user_sec": round(user_dur, 2),
                  "ratio": round(ratio, 2), "message": tempo_msg},
        "phases": phases, "joints": joints, "events": events, "tips": tips,
        "timeline": [{"t": f["t"], "score": f["score"], "ref_t": round(f["ref_i"] / ref.fps, 3)} for f in frames],
        "fps": user.fps, "video": None, "video_times": None, "slow": slow, "elapsed_sec": None,
    }

    if render_video:
        from ui.video_composer import render_comparison_video
        vid_name = base + ".mp4"
        vt, snaps = render_comparison_video(
            ref, user, frames, u2r, mirrored, events, report, os.path.join(out_dir, vid_name),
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


def _write_csv(path, frames, ref, user, uf, u2r, mirrored):
    from core.comparator import MIRROR_PARTNER
    cols = []
    for i, f in enumerate(FEATURES):
        uid = FEATURES[MIRROR_PARTNER[i]]["id"] if mirrored else f["id"]
        cols.append((i, uid))
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        head = ["kare", "zaman_sn", "referans_kare", "referans_zaman_sn", "benzerlik"]
        for _, uid in cols:
            head += [f"{uid}_sen", f"{uid}_referans"]
        w.writerow(head)
        for fr in frames:
            i, j = fr["i"], int(u2r[fr["i"]])
            num = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")  # Türkçe Excel ondalık virgül kullanır
            row = [i, num(i / user.fps, 3), j, num(j / ref.fps, 3),
                   "" if fr["score"] is None else num(fr["score"])]
            for k, _ in cols:
                a, b = uf[i][k], ref.features[j][k]
                row += ["" if np.isnan(a) else num(a), "" if np.isnan(b) else num(b)]
            w.writerow(row)
