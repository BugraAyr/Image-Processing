"""
Reproducible quantitative evaluation & ablation benchmarks for HareketKoçu.

Every experiment reuses the exact production functions from core.* so reported
numbers match the live application 1-to-1.
"""
import os
import tempfile

import cv2
import numpy as np

from core.analysis import FORMULA, analyze
from core.comparator import (dtw_align, find_repetitions, frame_score,
                             get_tolerance, get_weights, range_of_motion,
                             user_to_ref_map)
from core.features import compute_features, sequence_features
from core.io_utils import open_video
from core.motion import Motion, extract_motion
from core.moves import MoveLibrary
from core.pose_detector import PoseDetector


def linear_align(n_user, n_ref):
    """Naive uniform frame-to-frame pairing (baseline without DTW)."""
    if n_user <= 0 or n_ref <= 0:
        return []
    if n_user == 1:
        return [(0, 0)]
    return [(u, int(round(u * (n_ref - 1) / (n_user - 1)))) for u in range(n_user)]


def score_alignment(U, R, path, tol=None, weights=None):
    """Mean pose score (0..100) and mean absolute angle error (deg) along a path."""
    tol = get_tolerance("normal") if tol is None else tol
    w = get_weights("full") if weights is None else weights
    if not path:
        return {"pose_score": None, "mean_err_deg": None, "n_pairs": 0}
    scores, errs = [], []
    for u, r in path:
        sc = frame_score(U[u], R[r], tol=tol, weights=w)
        if np.isfinite(sc):
            scores.append(float(sc))
        m = ~np.isnan(U[u]) & ~np.isnan(R[r]) & (w > 0)
        if m.any():
            errs.append(float(np.sum(np.abs(U[u][m] - R[r][m]) * w[m]) / np.sum(w[m])))
    return {
        "pose_score": round(float(np.mean(scores)), 2) if scores else None,
        "mean_err_deg": round(float(np.mean(errs)), 2) if errs else None,
        "n_pairs": len(path),
    }


def mean_angle_jitter(feats, weights=None):
    """Mean frame-to-frame absolute angle change (deg/frame) over valid adjacent frames."""
    F = np.asarray(feats, dtype=np.float32)
    if len(F) < 2:
        return 0.0
    w = get_weights("full") if weights is None else weights
    keep = w > 0
    F = F[:, keep]
    diffs = np.abs(np.diff(F, axis=0))
    valid = ~np.isnan(diffs)
    if not valid.any():
        return 0.0
    return round(float(diffs[valid].mean()), 3)


def eval_geometric_invariance(ref_motion, scales=(0.5, 0.75, 1.0, 1.5, 2.0), shift=(180.0, -120.0)):
    """
    Experiment B1: Scale & translation invariance.
    Compares joint-angle scoring against a naive normalized pixel-coordinate baseline
    when the same performer is scaled and shifted in the image plane.
    """
    a, b = ref_motion.active_range()
    R_kpts = ref_motion.kpts[a:b + 1]
    R_feat = ref_motion.features[a:b + 1]
    diag = float(np.hypot(ref_motion.width, ref_motion.height)) or 1.0
    tol = get_tolerance("normal")
    w = get_weights("full")
    path = [(i, i) for i in range(len(R_feat))]

    rows = []
    for sc in scales:
        k_tf = R_kpts.copy()
        valid = k_tf[:, :, 2] > 0
        # scale around frame center, then translate
        cx, cy = ref_motion.width / 2.0, ref_motion.height / 2.0
        dx, dy = (0.0, 0.0) if sc == 1.0 else shift
        k_tf[:, :, 0] = np.where(valid, (k_tf[:, :, 0] - cx) * sc + cx + dx, 0.0)
        k_tf[:, :, 1] = np.where(valid, (k_tf[:, :, 1] - cy) * sc + cy + dy, 0.0)
        U_feat = np.stack([compute_features(k_tf[t]) if valid[t].any() else np.full(R_feat.shape[1], np.nan, np.float32)
                           for t in range(len(k_tf))])
        ang = score_alignment(U_feat, R_feat, path, tol=tol, weights=w)

        # naive pixel-coordinate similarity (100 at 0 px diff, 0 at >= 15% of frame diagonal)
        pix_dists = []
        for t in range(len(R_kpts)):
            m = (R_kpts[t, :, 2] > 0.35) & (k_tf[t, :, 2] > 0.35)
            if m.any():
                d = np.linalg.norm(k_tf[t, m, :2] - R_kpts[t, m, :2], axis=1).mean() / diag
                pix_dists.append(float(d))
        mean_pix_norm = float(np.mean(pix_dists)) if pix_dists else 0.0
        pix_score = round(float(np.clip(1.0 - mean_pix_norm / 0.15, 0.0, 1.0) * 100.0), 2)
        rows.append({
            "scale": float(sc),
            "shift_px": [float(dx), float(dy)],
            "angle_score": ang["pose_score"],
            "angle_err_deg": ang["mean_err_deg"],
            "pixel_score": pix_score,
            "pixel_err_pct_diag": round(mean_pix_norm * 100.0, 2),
        })
    return rows


def _resample_features(F, speed):
    """Resample (T, D) feature sequence by speed factor (>1 = faster/shorter, <1 = slower/longer)."""
    T, D = F.shape
    new_T = max(6, int(round(T / float(speed))))
    src_x = np.linspace(0.0, T - 1, T)
    dst_x = np.linspace(0.0, T - 1, new_T)
    out = np.full((new_T, D), np.nan, dtype=np.float32)
    for d in range(D):
        col = F[:, d]
        valid = ~np.isnan(col)
        if valid.sum() >= 2:
            out[:, d] = np.interp(dst_x, src_x[valid], col[valid])
        elif valid.sum() == 1:
            out[:, d] = col[valid][0]
    return out


def eval_speed_warp(ref_motion, speeds=(0.6, 0.75, 1.0, 1.25, 1.5), pad_sec=1.0):
    """
    Experiment B2: Temporal speed-warp + idle-padding invariance.
    Compares Subsequence DTW (production) vs. Classic DTW vs. Linear Alignment.
    """
    a, b = ref_motion.active_range()
    R = ref_motion.features[a:b + 1]
    pad_n = max(0, int(round(pad_sec * ref_motion.fps)))
    tol = get_tolerance("normal")
    w = get_weights("full")

    rows = []
    for sp in speeds:
        warped = _resample_features(R, sp)
        if pad_n > 0:
            # idle before and after (holding first and last poses)
            pre = np.repeat(warped[:1], pad_n, axis=0)
            post = np.repeat(warped[-1:], pad_n, axis=0)
            U = np.vstack([pre, warped, post])
        else:
            U = warped

        # 1. Production: Subsequence DTW -> refines rep with DTW
        reps = find_repetitions(U, R, weights=w, fps_ratio=1.0)
        if reps:
            best_rep = min(reps, key=lambda r: r["cost"])
            sub_res = score_alignment(U, R, best_rep["path"], tol=tol, weights=w)
        else:
            p, _ = dtw_align(U, R, weights=w)
            sub_res = score_alignment(U, R, p, tol=tol, weights=w)

        # 2. Classic DTW (no subsequence trimming)
        dtw_path, _ = dtw_align(U, R, weights=w)
        dtw_res = score_alignment(U, R, dtw_path, tol=tol, weights=w)

        # 3. Naive Linear pairing (no DTW)
        lin_path = linear_align(len(U), len(R))
        lin_res = score_alignment(U, R, lin_path, tol=tol, weights=w)

        rows.append({
            "speed": float(sp),
            "pad_sec": float(pad_sec),
            "user_frames": len(U),
            "ref_frames": len(R),
            "subseq_dtw_score": sub_res["pose_score"],
            "subseq_dtw_err_deg": sub_res["mean_err_deg"],
            "classic_dtw_score": dtw_res["pose_score"],
            "classic_dtw_err_deg": dtw_res["mean_err_deg"],
            "linear_score": lin_res["pose_score"],
            "linear_err_deg": lin_res["mean_err_deg"],
        })
    return rows


def eval_noise_smoothing(ref_motion, sigmas=(0.0, 3.0, 6.0, 10.0), dropout_rates=(0.0, 0.1, 0.2), seed=42):
    """
    Experiment B3: Keypoint jitter & frame-dropout ablation.
    Compares raw unsmoothed features vs. zero-lag smoothed features (Motion).
    """
    rng = np.random.default_rng(seed)
    a, b = ref_motion.active_range()
    R_feat = ref_motion.features[a:b + 1]
    clean_kpts = ref_motion.kpts_raw.copy()
    tol = get_tolerance("normal")
    w = get_weights("full")
    path = [(i, i) for i in range(len(R_feat))]

    rows = []
    for drop in dropout_rates:
        for sigma in sigmas:
            noisy = clean_kpts.copy()
            valid = noisy[:, :, 2] > 0
            if sigma > 0:
                noise = rng.normal(0.0, sigma, size=noisy[:, :, :2].shape).astype(np.float32)
                noisy[:, :, :2] = np.where(valid[:, :, None], noisy[:, :, :2] + noise, 0.0)
            if drop > 0:
                # drop random single frames (excluding endpoints so active_range matches)
                drop_mask = rng.random(len(noisy)) < drop
                drop_mask[:a + 2] = False
                drop_mask[b - 1:] = False
                noisy[drop_mask] = 0.0

            m = Motion(ref_motion.video_path, noisy, ref_motion.fps, ref_motion.width, ref_motion.height)
            U_raw = m.features_raw[a:b + 1]
            U_smooth = m.features[a:b + 1]

            raw_res = score_alignment(U_raw, R_feat, path, tol=tol, weights=w)
            sm_res = score_alignment(U_smooth, R_feat, path, tol=tol, weights=w)
            jit_raw = mean_angle_jitter(U_raw, weights=w)
            jit_sm = mean_angle_jitter(U_smooth, weights=w)
            jit_red = round((1.0 - jit_sm / jit_raw) * 100.0, 1) if jit_raw > 1e-6 else 0.0

            rows.append({
                "sigma_px": float(sigma),
                "dropout_rate": float(drop),
                "raw_score": raw_res["pose_score"],
                "smooth_score": sm_res["pose_score"],
                "score_gain": round((sm_res["pose_score"] or 0) - (raw_res["pose_score"] or 0), 2),
                "raw_err_deg": raw_res["mean_err_deg"],
                "smooth_err_deg": sm_res["mean_err_deg"],
                "jitter_raw": jit_raw,
                "jitter_smooth": jit_sm,
                "jitter_reduction_pct": jit_red,
            })
    return rows


def eval_library_clips(moves_dir, cache_dir, detector=None):
    """
    Experiment A: Evaluate all built-in library (move, attempt) pairs.
    Reports full pipeline scores plus Linear Alignment baseline on each clip.
    """
    lib = MoveLibrary(moves_dir, cache_dir)
    rows = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for mid in lib.ids():
            mv = lib.get(mid)
            if mv.get("custom") or not mv.get("attempts"):
                continue
            ref_path = lib.reference_path(mid, mv)
            if not os.path.exists(ref_path):
                continue
            ref_m = extract_motion(ref_path, detector=detector, cache_dir=cache_dir)
            a, b = ref_m.active_range()
            R = ref_m.features[a:b + 1]
            w = get_weights(mv.get("focus", "full"))
            tol = get_tolerance("normal")

            for att in mv.get("attempts", []):
                att_path = os.path.join(moves_dir, mid, att["file"])
                if not os.path.exists(att_path):
                    continue
                rep = analyze(
                    ref_path, att_path, out_dir=tmpdir, cache_dir=cache_dir,
                    mirror=mv.get("mirror", "auto"), strictness="normal",
                    focus=mv.get("focus", "full"), move_id=mid,
                    render_video=False, detector=detector, ref_motion=ref_m,
                )
                user_m = extract_motion(att_path, detector=detector, cache_dir=cache_dir)
                ua, ub = user_m.active_range()
                mirrored = bool(rep.get("mirrored"))
                uf = user_m.mirrored_features()[0] if mirrored else user_m.features
                U_act = uf[ua:ub + 1]

                # Apples-to-apples alignment comparison: score BOTH DTW and linear paths
                # with the exact same `score_alignment` scorer and joint weights.
                reps_eval = find_repetitions(uf, R, weights=w, fps_ratio=user_m.fps / ref_m.fps)
                if not reps_eval:
                    p_fb, _ = dtw_align(U_act, R, weights=w)
                    dtw_path = [(u + ua, r) for u, r in p_fb]
                else:
                    dtw_path = [pair for rp in reps_eval for pair in rp["path"]]
                dtw_res = score_alignment(uf, R, dtw_path, tol=tol, weights=w)
                lin_res = score_alignment(U_act, R, linear_align(len(U_act), len(R)), tol=tol, weights=w)

                rows.append({
                    "move_id": mid,
                    "attempt_file": att["file"],
                    "label": att["label"].get("en") or att["file"],
                    "overall": rep["scores"]["overall"],
                    "pose_prod": rep["scores"]["pose"],
                    "pose": dtw_res["pose_score"],
                    "rom": rep["scores"]["rom"],
                    "timing": rep["scores"]["timing"],
                    "reps": len(rep["reps"]),
                    "mirrored": mirrored,
                    "dtw_err_deg": dtw_res["mean_err_deg"],
                    "linear_pose": lin_res["pose_score"],
                    "linear_err_deg": lin_res["mean_err_deg"],
                    "jitter_raw": mean_angle_jitter(user_m.features_raw[ua:ub + 1], weights=w),
                    "jitter_smooth": mean_angle_jitter(user_m.features[ua:ub + 1], weights=w),
                })
    return rows


def eval_crop_refinement(video_paths, detector=None, max_frames=20):
    """
    Experiment C: Measure two-pass crop refinement confidence gain & runtime
    on sampled real frames.
    """
    det = detector or PoseDetector(quality="accurate", refine=True)
    results = []
    for vpath in video_paths:
        if not os.path.exists(vpath):
            continue
        cap = open_video(vpath)
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            cap.release()
            continue
        indices = np.linspace(0, total - 1, min(total, max_frames), dtype=int)
        det.reset_tracking()
        before_confs, after_confs, t1_list, t2_list = [], [], [], []
        n_detected = 0
        n_refined = 0
        n_accepted = 0
        try:
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok:
                    continue
                k, info = det.detect(frame, trace=True)
                if k is None:
                    continue
                n_detected += 1
                if "first_pass" in info["ms"]:
                    t1_list.append(info["ms"]["first_pass"])
                ref_info = info.get("refine")
                if ref_info and ref_info.get("conf_before") is not None and ref_info.get("conf_after") is not None:
                    n_refined += 1
                    if ref_info.get("accepted"):
                        n_accepted += 1
                    before_confs.append(ref_info["conf_before"])
                    after_confs.append(ref_info["conf_after"])
                    if "refine_pass" in info["ms"]:
                        t2_list.append(info["ms"]["refine_pass"])
        finally:
            cap.release()

        mean_b = round(float(np.mean(before_confs)), 4) if before_confs else None
        mean_a = round(float(np.mean(after_confs)), 4) if after_confs else None
        delta = round(mean_a - mean_b, 4) if (mean_b is not None and mean_a is not None) else None
        results.append({
            "video": os.path.relpath(vpath),
            "frames_sampled": len(indices),
            "frames_detected": n_detected,
            "frames_refined": n_refined,
            "frames_accepted": n_accepted,
            "refine_rate_pct": round(100.0 * n_refined / max(n_detected, 1), 1),
            "conf_before": mean_b,
            "conf_after": mean_a,
            "conf_delta": delta,
            "first_pass_ms": round(float(np.mean(t1_list)), 1) if t1_list else None,
            "second_pass_ms": round(float(np.mean(t2_list)), 1) if t2_list else None,
            "samples_before": [round(x, 4) for x in before_confs],
            "samples_after": [round(x, 4) for x in after_confs],
        })
    return results
