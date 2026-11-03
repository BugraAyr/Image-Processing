"""
Video <-> Video karşılaştırma (çevrimdışı analiz).

1. Referans ve kullanıcı videolarından iskelet çıkarılır
2. DTW ile iki hareket zaman olarak hizalanır (farklı hız / başlama anı sorun olmaz)
3. Her kare için eklem eklem karşılaştırma yapılır
4. Rapor (skor, faz skorları, eklem hataları, zaman çizelgesi, uyarılar) ve
   yan yana karşılaştırma videosu üretilir
"""
import json
import os
import time
from collections import Counter

import cv2
import numpy as np

from core.comparator import compare_frame, dtw_align, user_to_ref_map, joint_similarity, frame_score, TOL_WARN
from core.features import FEATURES, compute_features, mirror_keypoints, smooth_features
from core.motion import extract_motion
from core.pose_detector import PoseDetector
from ui import render as R

PHASE_NAMES = ["Başlangıç", "Hazırlık", "Ana Hareket", "Bitiş"]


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


def _video_writer(path, w, h, fps):
    """Tarayıcıda oynatılabilen H.264 (imageio-ffmpeg) veya yedek olarak mp4v."""
    try:
        import imageio_ffmpeg
        gen = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                          pix_fmt_out="yuv420p", quality=7, macro_block_size=2,
                                          output_params=["-movflags", "+faststart"])
        gen.send(None)
        return "ffmpeg", gen
    except Exception as e:  # pragma: no cover
        print(f"[offline] imageio-ffmpeg kullanılamadı ({e}); mp4v ile yazılıyor (tarayıcıda oynamayabilir).")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        return "cv2", vw


def analyze_videos(ref_path, user_path, out_dir="results", cache_dir="cache", progress_cb=None,
                   mirror="auto", render_video=True):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    def prog(stage, p):
        if progress_cb:
            progress_cb(stage, float(np.clip(p, 0, 1)))

    detector = PoseDetector()
    ref = extract_motion(ref_path, detector, cache_dir, lambda p: prog("Referans video analiz ediliyor", p * 0.35))
    user = extract_motion(user_path, detector, cache_dir,
                          lambda p: prog("Senin videon analiz ediliyor", 0.35 + p * 0.35))
    if not ref.detected.any():
        raise ValueError("Referans videoda kişi tespit edilemedi.")
    if not user.detected.any():
        raise ValueError("Kullanıcı videosunda kişi tespit edilemedi.")

    # ---------------- Hizalama (normal / ayna)
    prog("Hareketler hizalanıyor (DTW)", 0.72)
    uf_n = user.features
    path_n, cost_n = dtw_align(uf_n, ref.features)
    mirrored = False
    path, uf = path_n, uf_n
    if mirror in ("auto", True, "on"):
        uf_m = _user_features(user, True)
        path_m, cost_m = dtw_align(uf_m, ref.features)
        if mirror in (True, "on") or cost_m < cost_n * 0.9:
            mirrored, path, uf = True, path_m, uf_m
    u2r = user_to_ref_map(path, len(user))

    # ---------------- Kare kare karşılaştırma
    frames = []
    for i in range(len(user)):
        j = int(u2r[i])
        if not user.detected[i] or not ref.detected[j]:
            frames.append({"i": i, "t": round(i / user.fps, 3), "ref_i": j, "score": None,
                           "feedback": None, "worst_id": None, "level": None, "joints": []})
            continue
        c = compare_frame(uf[i], ref.features[j], mirrored)
        c.update({"i": i, "t": round(i / user.fps, 3), "ref_i": j})
        frames.append(c)

    scored = [f for f in frames if f["score"] is not None]

    # Referans merkezli skor: referanstaki HER hareket anı kullanıcıda karşılık bulmalı.
    # (Kullanıcı hareketin bir kısmını hiç yapmazsa / sabit durursa puanı düşer.)
    a, b = ref.active_range()
    ref_scores = np.full(len(ref), np.nan, dtype=np.float32)
    acc = {}
    for ui, rj in path:
        if not ref.detected[rj]:
            continue
        sc = frame_score(uf[ui], ref.features[rj]) if user.detected[ui] else 0.0
        if not np.isnan(sc):
            acc.setdefault(rj, []).append(sc)
    for rj, v in acc.items():
        ref_scores[rj] = max(v)
    valid_ref = ref_scores[a:b + 1][~np.isnan(ref_scores[a:b + 1])]
    pose_score = float(np.mean(valid_ref)) if len(valid_ref) else None

    # Hareket genliği: referanstaki açı değişim aralığının ne kadarı kullanıcıda var?
    def _rng(F):
        lo = np.nanpercentile(F, 5, axis=0)
        hi = np.nanpercentile(F, 95, axis=0)
        return hi - lo
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_rng = _rng(ref.features[a:b + 1])
            u_rng = _rng(uf[user.detected])
    m = ~np.isnan(r_rng) & ~np.isnan(u_rng) & (r_rng > 20)
    rom = float(np.sum(np.minimum(u_rng[m], r_rng[m])) / np.sum(r_rng[m])) if m.any() else 1.0
    overall = round(pose_score * (0.55 + 0.45 * rom), 1) if pose_score is not None else None

    # ---------------- Eklem istatistikleri
    joints = []
    for feat in FEATURES:
        diffs = [jd["diff"] for f in scored for jd in f["joints"] if jd["id"] == feat["id"]]
        if not diffs:
            continue
        diffs = np.array(diffs)
        err = np.abs(diffs)
        bad_ratio = float(np.mean(err > 15))
        mean_signed = float(np.mean(diffs[err > 15])) if bad_ratio > 0 else 0.0
        tip = None
        if bad_ratio > 0.15:
            tip = feat["low"] if mean_signed < 0 else feat["high"]
        joints.append({
            "id": feat["id"], "label": feat["label"],
            "mean_error": round(float(err.mean()), 1),
            "max_error": round(float(err.max()), 1),
            "wrong_ratio": round(bad_ratio * 100, 1),
            "score": round(float(np.mean(joint_similarity(err)) * 100), 1),
            "tip": tip,
        })
    joints.sort(key=lambda x: x["score"])

    # ---------------- Fazlar (referansın aktif kısmı 4'e bölünür)
    edges = np.linspace(a, b + 1, len(PHASE_NAMES) + 1)
    phases = []
    for k, name in enumerate(PHASE_NAMES):
        lo, hi = edges[k], edges[k + 1]
        fs = [f for f in scored if lo <= f["ref_i"] < hi]
        msgs = Counter(f["feedback"].split(" (~")[0] for f in fs if f["feedback"])
        phases.append({
            "name": name,
            "ref_start": round(lo / ref.fps, 2), "ref_end": round(hi / ref.fps, 2),
            "score": _nanmean(ref_scores[int(lo):int(np.ceil(hi))]),
            "frames": len(fs),
            "top_issue": msgs.most_common(1)[0][0] if msgs else None,
        })

    # ---------------- Uyarı olayları (aynı hata >= 0.25 sn sürerse)
    events = []
    min_len = max(2, int(0.25 * user.fps))
    cur = None
    for f in frames + [{"worst_id": None, "i": len(frames), "feedback": None, "score": None}]:
        wid = f["worst_id"] if (f.get("score") is not None and f["score"] < 85) else None
        if cur and wid == cur["id"]:
            cur["end"] = f["i"]
            cur["scores"].append(f["score"])
            continue
        if cur and cur["end"] - cur["start"] + 1 >= min_len:
            feat = next(x for x in FEATURES if x["id"] == cur["id"])
            events.append({
                "start": round(cur["start"] / user.fps, 2), "end": round((cur["end"] + 1) / user.fps, 2),
                "joint": feat["label"], "joint_id": cur["id"], "message": cur["msg"],
                "score": round(float(np.mean(cur["scores"])), 1),
            })
        cur = {"id": wid, "start": f["i"], "end": f["i"], "msg": (f["feedback"] or "").split(" (~")[0],
               "scores": [f["score"]]} if wid else None
    events.sort(key=lambda e: e["score"])
    events = sorted(events[:8], key=lambda e: e["start"])

    # ---------------- Tempo
    ua, ub = user.active_range()
    ref_dur = (b - a + 1) / ref.fps
    user_dur = (ub - ua + 1) / user.fps
    ratio = user_dur / ref_dur if ref_dur > 0 else 1.0
    if ratio < 0.85:
        tempo_msg = f"Hareketi referanstan %{int(round((1 - ratio) * 100))} daha hızlı yaptın, biraz yavaşla."
    elif ratio > 1.15:
        tempo_msg = f"Hareketi referanstan %{int(round((ratio - 1) * 100))} daha yavaş yaptın."
    else:
        tempo_msg = "Hareket temponu referansla uyumlu."

    verdict, verdict_desc = _verdict(overall)
    tips = [j["tip"] for j in joints if j["tip"]][:3]

    base = f"{os.path.splitext(os.path.basename(user_path))[0]}_vs_{os.path.splitext(os.path.basename(ref_path))[0]}_{int(time.time())}"
    report = {
        "reference": os.path.basename(ref_path),
        "user": os.path.basename(user_path),
        "overall_score": overall,
        "verdict": verdict, "verdict_desc": verdict_desc,
        "mirrored": mirrored,
        "pose_score": round(pose_score, 1) if pose_score is not None else None,
        "range_of_motion": round(rom * 100, 1),
        "coverage": round(100 * len(scored) / max(1, len(frames)), 1),
        "tempo": {"ref_sec": round(ref_dur, 2), "user_sec": round(user_dur, 2),
                  "ratio": round(ratio, 2), "message": tempo_msg},
        "phases": phases, "joints": joints, "events": events, "tips": tips,
        "timeline": [{"t": f["t"], "score": f["score"], "ref_t": round(f["ref_i"] / ref.fps, 3)} for f in frames],
        "fps": user.fps,
        "video": None,
        "elapsed_sec": None,
    }

    if render_video:
        vid_name = base + ".mp4"
        render_comparison_video(ref, user, frames, u2r, mirrored, os.path.join(out_dir, vid_name),
                                lambda p: prog("Karşılaştırma videosu oluşturuluyor", 0.75 + 0.25 * p))
        report["video"] = vid_name

    report["elapsed_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, base + ".json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    report["report_file"] = base + ".json"
    prog("Tamamlandı", 1.0)
    return report


# ====================================================================== video
PANEL_H = 720
PANEL_MAX_W = 640
BAR_H = 92


def _panel(frame, kpts, max_w=PANEL_MAX_W, max_h=PANEL_H):
    h, w = frame.shape[:2]
    s = min(max_w / w, max_h / h)
    nw, nh = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return img, R.scale_kpts(kpts, s), s


def _chip(texts, img, x, y, label, color, size=18):
    tw = int(R.text_width(label, size, True))
    R.blend_rect(img, (x, y), (x + tw + 24, y + size + 16), (20, 20, 20), 0.7)
    cv2.rectangle(img, (x, y), (x + 4, y + size + 16), color, -1)
    texts.append((label, (x + 13, y + 6), size, (255, 255, 255), True))


def render_comparison_video(ref, user, frames, u2r, mirrored, out_path, progress_cb=None):
    cap_u = cv2.VideoCapture(user.video_path)
    cap_r = cv2.VideoCapture(ref.video_path)
    ref_frames = []
    while True:
        ok, fr = cap_r.read()
        if not ok:
            break
        ref_frames.append(fr)
    cap_r.release()
    if not ref_frames:
        raise ValueError("Referans video okunamadı")

    # Panel boyutları
    _, _, s_r = _panel(ref_frames[0], None)
    ok, f0 = cap_u.read()
    cap_u.set(cv2.CAP_PROP_POS_FRAMES, 0)
    pr, _, _ = _panel(ref_frames[0], None)
    pu, _, _ = _panel(f0, None)
    ph = max(pr.shape[0], pu.shape[0])
    W = pr.shape[1] + pu.shape[1] + 12
    W += W % 2
    H = ph + BAR_H
    H += H % 2

    kind, writer = _video_writer(out_path, W, H, user.fps)
    n = len(user)
    recent = []
    shown_msg, shown_level, shown_until = None, None, -1

    for i in range(n):
        ok, fu = cap_u.read()
        if not ok:
            break
        fr = frames[i] if i < len(frames) else {"score": None, "joints": [], "feedback": None}
        j = int(u2r[min(i, len(u2r) - 1)])
        rimg = ref_frames[min(j, len(ref_frames) - 1)]

        rp, rk, _ = _panel(rimg, ref.kp(j))
        up, uk, _ = _panel(fu, user.kp(i))
        status = {jd["id"]: jd["status"] for jd in fr["joints"]}

        R.draw_skeleton(rp, rk, None, base_color=R.C_REF)
        if uk is not None and rk is not None:
            R.draw_ghost(up, rk, uk, flip=mirrored, alpha=0.45)
        R.draw_skeleton(up, uk, status)

        canvas = np.full((H, W, 3), (23, 16, 11), np.uint8)
        canvas[0:rp.shape[0], 0:rp.shape[1]] = rp
        ox = rp.shape[1] + 12
        canvas[0:up.shape[0], ox:ox + up.shape[1]] = up

        texts = []
        _chip(texts, canvas, 12, 12, "REFERANS", R.C_REF)
        _chip(texts, canvas, ox + 12, 12, "SEN", (255, 255, 255))

        # skor rozeti (kayan ortalama)
        if fr["score"] is not None:
            recent.append(fr["score"])
        recent = recent[-8:]
        sc = float(np.mean(recent)) if recent else None
        col = R.score_color(sc)
        bx2 = ox + up.shape[1] - 12
        R.blend_rect(canvas, (bx2 - 118, 12), (bx2, 74), (20, 20, 20), 0.75)
        cv2.rectangle(canvas, (bx2 - 118, 12), (bx2, 74), col, 2)
        texts.append(("BENZERLİK", (bx2 - 108, 17), 13, (200, 200, 200), True))
        texts.append((f"%{int(round(sc))}" if sc is not None else "--", (bx2 - 108, 33), 30, col, True))

        # alt bar: geri bildirim
        y0 = ph
        cv2.rectangle(canvas, (0, y0), (W, H), (30, 23, 17), -1)
        if fr["feedback"]:
            shown_msg, shown_level, shown_until = fr["feedback"], fr["level"], i + int(user.fps * 0.8)
        elif i > shown_until:
            shown_msg = None
        if shown_msg is None:
            stripe, tag = R.C_OK, "KOÇ"
        elif shown_level == "bad":
            stripe, tag = R.C_BAD, "UYARI"
        else:
            stripe, tag = R.C_WARN, "İPUCU"
        cv2.rectangle(canvas, (0, y0), (6, H), stripe, -1)
        texts.append((tag, (20, y0 + 12), 14, stripe, True))
        msg = shown_msg or ("Harika! Referansla uyumlu." if fr["score"] is not None else "Kişi algılanamadı")
        size = 24
        while R.text_width(msg, size, True) > W - 40 and size > 14:
            size -= 1
        texts.append((msg, (20, y0 + 34), size, (255, 255, 255), True))
        # ilerleme çubuğu
        px = int((W - 40) * (i + 1) / n)
        cv2.rectangle(canvas, (20, H - 14), (W - 20, H - 9), (60, 52, 45), -1)
        cv2.rectangle(canvas, (20, H - 14), (20 + px, H - 9), col, -1)

        R.draw_texts(canvas, texts)
        if kind == "ffmpeg":
            writer.send(np.ascontiguousarray(canvas))
        else:
            writer.write(canvas)
        if progress_cb and i % 5 == 0:
            progress_cb(i / n)

    cap_u.release()
    if kind == "ffmpeg":
        writer.close()
    else:
        writer.release()
    if progress_cb:
        progress_cb(1.0)
