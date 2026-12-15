"""
Video <-> video analysis.

Pipeline
  1. Pose extraction    MediaPipe Pose Landmarker (or YOLOv8-Pose) on every frame of both videos (cached)
  2. Features           9 joint angles per frame, cleaned (unreliable-segment rejection,
                        gap filling, smoothing)
  3. Alignment          subsequence DTW finds every repetition of the reference movement inside
                        the user video; classic DTW then aligns each repetition frame-to-frame
  4. Comparison         per-frame, per-joint angle difference -> similarity -> weighted RMS score
  5. Scores             pose accuracy, range of motion, timing -> overall score
  6. Output             report JSON + an aligned side-by-side video (raw pixels; the browser
                        draws all overlays from the keypoints stored in the report) + the overlay
                        videos (core/overlay.py): the reference skeleton drawn on the user's video
                        with both alignments, without them ("raw"), and the two side by side

The report is language-neutral: joints are ids, corrections are "<id>.<low|high>", phases and
verdicts are keys. The browser localizes everything.
"""
import json
import os
import shutil
import time
import uuid
import warnings

import numpy as np

from core.aligned import render_aligned
from core.ball import track_basketball
from core.biomechanics import compare_biomechanics, key_shot_moments, viewpoint_check
from core.comparator import (MIRROR_PARTNER, compare_frame, diagonal_cost, dtw_align, find_repetitions, frame_score,
                             get_tolerance, get_weights, joint_similarity, range_of_motion, timing_analysis,
                             user_to_ref_map, _cost_matrix)
from core.features import FEATURES, sequence_features, spans
from core.form_checks import form_events
from core.io_utils import atomic_write_text
from core.motion import Cancelled, extract_motion
from core.overlay import COMPOSITES, VARIANT_FILES, VARIANTS, render_compare, render_overlay
from core.pose_detector import PoseDetector

PHASES = ["start", "prep", "main", "finish"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_path(path):
    """Path stored in reports: relative to the project with '/' separators (portable across OS and
    working directories); absolute if the file lives elsewhere (e.g. another Windows drive)."""
    try:
        rel = os.path.relpath(os.path.abspath(path), ROOT)
    except ValueError:
        return os.path.abspath(path)
    return os.path.abspath(path) if rel.startswith("..") else rel.replace(os.sep, "/")

# overall = W_POSE_BLOCK * pose * (ROM_FLOOR + (1 - ROM_FLOOR) * rom) + W_TIMING * timing
ROM_FLOOR = 0.55
W_TIMING = 0.15
FORMULA = {"rom_floor": ROM_FLOOR, "w_timing": W_TIMING, "w_pose": 1 - W_TIMING}


def verdict_key(score):
    if score is None:
        return "none"
    if score >= 85:
        return "excellent"
    if score >= 70:
        return "good"
    if score >= 50:
        return "fair"
    return "poor"


def _nanmean(x):
    x = np.asarray(x, np.float32)
    x = x[~np.isnan(x)]
    return round(float(x.mean()), 1) if len(x) else None


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return round(float(np.mean(vals)), 1) if vals else None


def _f(v, d=1):
    if v is None:
        return None
    v = float(v)                     # numpy scalars too: their NaN is not a Python float
    return None if not np.isfinite(v) else round(v, d)


def _json_safe(o):
    """NaN/inf -> None everywhere: browsers reject the NaN literal that json.dumps writes."""
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def phase_boundaries(ref, n_phases=len(PHASES)):
    """
    Splits the reference's active part into phases. Equal split points are moved to nearby
    moments where the movement slows down (local minimum of angular speed = a key pose).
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
    return np.maximum.accumulate(edges)


def _own_id(k, mirrored):
    return FEATURES[MIRROR_PARTNER[k] if mirrored else k]["id"]


def _detect_events(frames, fps, tol, weights, max_bad=10, max_warn=8):
    """
    Moments where the user deviates from the reference. Every joint is tracked separately, so
    simultaneous deviations in several joints are all caught and grouped into one moment.
      bad:  |Δ| > tol.warn   lasting ≥ 0.2 s
      warn: |Δ| > tol.ok + 3 lasting ≥ 0.5 s (small but persistent)
    """
    wv = {f["id"]: 0.0 for f in FEATURES}
    for k, f in enumerate(FEATURES):
        wv[f["id"]] = float(weights[k])
    gap = max(1, int(0.1 * fps))
    min_bad, min_warn = max(3, int(0.2 * fps)), max(5, int(0.5 * fps))
    per = {}
    for f in frames:
        if f["score"] is None or f["outside"]:
            continue
        for jd in f["joints"]:
            per.setdefault(jd["id"], {})[f["i"]] = jd
    rep_at = {f["i"]: f["rep"] for f in frames}

    def runs_of(jid, thr, min_len):
        out, cur = [], None
        for i in sorted(per[jid]):
            d = per[jid][i]["diff"]
            if abs(d) <= thr:
                continue
            sign = 1 if d > 0 else -1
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
            if not any(x["start"] <= w["end"] and w["start"] <= x["end"] for x in b):
                (bad if w["err"] > tol.warn else warn).append(w)

    def joint_entry(jid, i):
        jd = per[jid][i]
        return {"id": jid, "dir": "low" if jd["diff"] < 0 else "high", "user": jd["user"], "ref": jd["ref"],
                "err": round(abs(jd["diff"]), 1)}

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
                if o["start"] - gap <= c["peak"] <= o["end"] + gap or abs(o["peak"] - c["peak"]) <= 0.35 * fps:
                    used.add(m)
                    c["start"], c["end"] = min(c["start"], o["start"]), max(c["end"], o["end"])
                    i = c["peak"] if c["peak"] in per[o["id"]] and \
                        abs(per[o["id"]][c["peak"]]["diff"]) > tol.ok + 3 else o["peak"]
                    also.append(joint_entry(o["id"], i))
            fr = frames[c["peak"]]
            out.append({"start_i": c["start"], "end_i": c["end"], "peak_i": c["peak"], "ref_i": fr["ref_i"],
                        "severity": severity, "score": fr["score"], "rep": fr["rep"],
                        **joint_entry(c["id"], c["peak"]), "also": also, "_sev": c["sev"]})
        out.sort(key=lambda e: -e["_sev"])
        return out[:limit]

    events = moments(bad, "bad", max_bad)
    taken = {e["peak_i"] for e in events}
    events += [e for e in moments(warn, "warn", max_warn) if e["peak_i"] not in taken]
    events.sort(key=lambda e: e["peak_i"])
    for k, e in enumerate(events):
        e.pop("_sev", None)
        e["index"] = k + 1
    return events


MATCH_MIN_POSE = 40.0   # below this the attempt hardly resembles the reference at any moment


def _match_check(pose, viewpoint):
    """
    Is this attempt comparable with the reference at all? Not a verdict on form: a very low pose
    similarity means either a different movement (e.g. dribbling compared with a shot) or the same
    movement done very differently; a camera-angle mismatch distorts every 2D angle. The interface
    shows a warning so the corrections are read with that in mind.
    """
    reasons = []
    if pose is None or pose < MATCH_MIN_POSE:
        reasons.append("low_similarity")
    if (viewpoint or {}).get("mismatch"):
        reasons.append("viewpoint")
    return {"ok": not reasons, "reasons": reasons, "pose": pose, "min_pose": MATCH_MIN_POSE}


def _merge_events(events, fps):
    """One moment per correction: the same joint and direction in the same repetition within 0.3 s
    (two runs of one fault split by a short gap) become one, keeping the larger deviation."""
    m = 0.3 * fps
    out = []
    for e in sorted(events, key=lambda e: e["start_i"]):
        prev = next((o for o in out if o["id"] == e["id"] and o["dir"] == e["dir"] and o["rep"] == e["rep"]
                     and e["start_i"] <= o["end_i"] + m), None)
        if prev is None:
            out.append(e)
            continue
        keep, drop = (prev, e) if (prev["severity"], prev.get("err", 0)) >= (e["severity"], e.get("err", 0)) else (e, prev)
        if keep is e:
            out[out.index(prev)] = e
        keep["start_i"], keep["end_i"] = min(prev["start_i"], e["start_i"]), max(prev["end_i"], e["end_i"])
        seen = {(a["id"], a["dir"]) for a in keep["also"]}
        keep["also"] += [a for a in drop["also"] if (a["id"], a["dir"]) not in seen and a["id"] != keep["id"]]
    out.sort(key=lambda e: e["peak_i"])
    for k, e in enumerate(out):
        e["index"] = k + 1
    return out


def _segments(n, reps, events, fps):
    """
    The user video cut into consecutive segments the interface can open directly:
      outside  not part of any repetition (walking, waiting): not judged
      ok       inside a repetition, no deviation
      warn/bad an error moment (its event number in "event", 1-based, as in the event list)
    Every frame belongs to exactly one segment; segments shorter than ~0.15 s are merged into the
    previous one so the strip stays readable.
    """
    kind = ["outside"] * n
    rep = [0] * n
    for r in reps:
        for i in range(max(0, r["start_i"]), min(n, r["end_i"] + 1)):
            kind[i], rep[i] = "ok", r["index"]
    ev_at = [None] * n
    # Where moments overlap, the shorter one is painted last so it keeps its frames (a long one used to
    # swallow it, and its number vanished from the strip); bad before warn at equal length. Any moment
    # still left without frames gets a few around its peak, so every listed moment can be opened.
    order = sorted(events, key=lambda e: (-(e["end_i"] - e["start_i"]), e["severity"] == "bad"))
    for e in order:
        for i in range(max(0, e["start_i"]), min(n, e["end_i"] + 1)):
            kind[i], ev_at[i] = e["severity"], e["index"]
    for e in events:
        if e["index"] not in ev_at:
            r = max(1, int(round(0.1 * fps)))
            for i in range(max(0, e["peak_i"] - r), min(n, e["peak_i"] + r + 1)):
                kind[i], ev_at[i] = e["severity"], e["index"]
    segs = []
    for i in range(n):
        key = (kind[i], ev_at[i], rep[i])
        if segs and segs[-1]["_key"] == key:
            segs[-1]["end_i"] = i
        else:
            segs.append({"_key": key, "start_i": i, "end_i": i, "kind": kind[i], "event": ev_at[i], "rep": rep[i]})
    min_len = max(2, int(round(0.15 * fps)))
    merged = []
    for sg in segs:
        if merged and sg["event"] is None and sg["end_i"] - sg["start_i"] + 1 < min_len:
            merged[-1]["end_i"] = sg["end_i"]
            continue
        merged.append(sg)
    for k, sg in enumerate(merged):
        sg.pop("_key", None)
        sg["index"] = k + 1
        sg["t0"] = round(sg["start_i"] / fps, 2)
        sg["t1"] = round((sg["end_i"] + 1) / fps, 2)
    return merged


def _reliability(mask, fps, mirrored=False):
    """Time ranges in which some joints were excluded from judging (unreliable detection)."""
    out = []
    if not len(mask):
        return out
    for lo, hi in spans(mask.any(axis=1), min_len=max(3, int(0.15 * fps)), join=3):
        ks = np.flatnonzero(mask[lo:hi + 1].any(axis=0))
        out.append({"start_i": int(lo), "end_i": int(hi), "joints": [_own_id(int(k), mirrored) for k in ks]})
    return out


def _dtw_figure(U, R, ua, ub, a, reps, weights, max_side=140):
    """
    Data for the DTW figure: the frame-to-frame cost matrix (user active range × reference
    active range), downsampled and quantised to 0..255 (0° .. 60° mean angle difference), plus
    every repetition's warping path in full-resolution frame indices.
    """
    Us, Rs = U[ua:ub + 1], R
    su = max(1, int(np.ceil(len(Us) / max_side)))
    sr = max(1, int(np.ceil(len(Rs) / max_side)))
    C = _cost_matrix(Us[::su], Rs[::sr], weights=weights)
    q = np.clip(C / 60.0 * 255.0, 0, 255).astype(np.uint8)
    paths = []
    for rp in reps:
        p = rp["path"]
        step = max(1, len(p) // 300)
        paths.append([[int(u), int(r)] for u, r in p[::step]] + [[int(p[-1][0]), int(p[-1][1])]])
    return {"rows": int(q.shape[0]), "cols": int(q.shape[1]), "user_start": int(ua), "user_step": su,
            "ref_start": int(a), "ref_step": sr, "max_cost": 60, "cells": q.flatten().tolist(), "paths": paths}


def _series(ref, uf, uraw, frames, u2r, mirrored, weights):
    """Per joint, per user frame: user angle (raw + cleaned) and aligned reference angle."""
    def arr(x):
        return [None if np.isnan(v) else round(float(v), 1) for v in x]
    out = []
    for k, f in enumerate(FEATURES):
        if weights[k] <= 0:
            continue
        out.append({"id": _own_id(k, mirrored),
                    "user": arr(uf[:, k]), "user_raw": arr(uraw[:, k]),
                    "ref": [None if fr["outside"] else _f(ref.features[int(u2r[fr["i"]])][k]) for fr in frames]})
    return out


def _render_blends(ref, user, frames, events, u2r, mirrored, rdir, rid, progress_cb, should_stop, variants, lang):
    """
    The overlay videos (core/overlay.py) are extras: if one fails the analysis still succeeds, its
    half-written file is removed and the error is stored ({"video": None, "error": ...}) so the
    browser can show it. Only cancellation propagates. With both "aligned" and "raw" rendered, the
    "compare" video puts the two side by side. Returns {variant: meta}.
    """
    out = {}
    composites = [c for c, (a, b) in COMPOSITES.items() if a in variants and b in variants]
    steps = len(variants) + 0.3 * len(composites)          # a composite only copies frames: cheaper
    for k, name in enumerate(variants):
        temporal, spatial = VARIANTS[name]
        fname = VARIANT_FILES[name]
        path = os.path.join(rdir, fname)
        try:
            meta = render_overlay(ref, user, frames, events, u2r, mirrored, path, should_stop=should_stop,
                                  progress_cb=lambda p, k=k: progress_cb((k + p) / steps),
                                  temporal=temporal, spatial=spatial, lang=lang)
            out[name] = {"video": f"{rid}/{fname}", "error": None, **meta}
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001
            try:
                os.remove(path)
            except OSError:
                pass
            out[name] = {"video": None, "error": f"{type(e).__name__}: {e}"[:200], "temporal": temporal,
                         "spatial": spatial}
    # the unaligned and the aligned overlay side by side, frame for frame
    for k, name in enumerate(composites):
        left, right = COMPOSITES[name]
        if not (out[left].get("video") and out[right].get("video")):
            continue
        path = os.path.join(rdir, VARIANT_FILES[name])
        try:
            meta = render_compare(os.path.join(rdir, VARIANT_FILES[left]), os.path.join(rdir, VARIANT_FILES[right]),
                                  path, lang, should_stop=should_stop,
                                  progress_cb=lambda p, k=k: progress_cb((len(variants) + 0.3 * (k + p)) / steps))
            out[name] = {"video": f"{rid}/{VARIANT_FILES[name]}", "error": None, **meta}
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001
            try:
                os.remove(path)
            except OSError:
                pass
            out[name] = {"video": None, "error": f"{type(e).__name__}: {e}"[:200], "left": left, "right": right}
    return out


def prune_results(out_dir, keep=20, protected=()):
    """Remove oldest result directories beyond `keep`, skipping any ids in `protected`."""
    if not out_dir or not os.path.isdir(out_dir) or keep < 0:
        return 0
    protected = set(protected or ())
    runs = [d for d in sorted(os.listdir(out_dir), reverse=True)
            if os.path.isfile(os.path.join(out_dir, d, "report.json"))]
    removed = 0
    kept = 0
    for rid in runs:
        if rid in protected:
            continue
        kept += 1
        if kept > keep:
            shutil.rmtree(os.path.join(out_dir, rid), ignore_errors=True)
            removed += 1
    return removed


def analyze(ref_path, user_path, out_dir="results", cache_dir="cache", progress_cb=None, mirror="auto",
            strictness="normal", focus="full", should_stop=None, move_id=None, source="video", render_video=True,
            detector=None, ref_motion=None, overlay_lang="tr", overlays=("aligned", "raw"), track_ball=True):
    """
    progress_cb(stage_key, fraction, info) — stage keys: detect_ref, detect_user, align, compare, render, done
    """
    t0 = time.time()
    timings = {}
    tol = get_tolerance(strictness)
    weights = get_weights(focus)

    def prog(stage, p, info=None):
        if progress_cb:
            progress_cb(stage, float(np.clip(p, 0, 1)), info or {})

    if detector is None:
        _det = []

        def get_detector():
            if not _det:
                _det.append(PoseDetector())
            return _det[0]

        det = get_detector
    else:
        det = detector

    t = time.time()
    if ref_motion is not None:
        ref = ref_motion
        prog("detect_ref", 1.0, {"frame": len(ref), "total": len(ref), "ms_per_frame": None, "cached": True})
    else:
        ref = extract_motion(ref_path, det, cache_dir, lambda p, i: prog("detect_ref", p, i), should_stop=should_stop)
    timings["detect_ref"] = round(time.time() - t, 2)
    t = time.time()
    user = extract_motion(user_path, det, cache_dir, lambda p, i: prog("detect_user", p, i),
                          should_stop=should_stop, refine_live=True)
    timings["detect_user"] = round(time.time() - t, 2)
    if int(ref.detected.sum()) < 8:
        raise ValueError("no_person_ref")
    if int(user.detected.sum()) < 4:
        raise ValueError("no_person_user")

    # ---------------- alignment: find the movement (and its repetitions) in the user video
    prog("align", 0.1)
    t = time.time()
    a, b = ref.active_range()
    R = ref.features[a:b + 1]
    ua, ub = user.active_range()

    def align(feats):
        reps = find_repetitions(feats, R, weights=weights, fps_ratio=user.fps / ref.fps)
        if not reps:  # no clear match: treat the whole video as one attempt (classic DTW)
            path, cost = dtw_align(feats[ua:ub + 1], R, weights=weights)
            reps = [{"path": [(u + ua, r) for u, r in path], "cost": float(cost), "start": ua, "end": ub,
                     "rom": round(range_of_motion(feats[ua:ub + 1], R, weights), 3)}]
        lens = np.array([r["end"] - r["start"] + 1 for r in reps], dtype=np.float64)
        cost = float(np.sum(lens * np.array([r["cost"] for r in reps])) / lens.sum())
        return reps, cost, float(lens.sum())

    # Mirror decision: cost alone misleads for symmetric moves (one orientation can match a small
    # part of the movement cheaply), so matched coverage is taken into account too.
    reps, cost_n, cov_n = align(user.features)
    mirrored, uf = False, user.features
    if mirror in ("auto", "on", True):
        uf_m = user.mirrored_features()[0]
        reps_m, cost_m, cov_m = align(uf_m)
        cov = max(cov_n, cov_m)
        adj_n = cost_n * (1 + 0.5 * (1 - cov_n / cov))
        adj_m = cost_m * (1 + 0.5 * (1 - cov_m / cov))
        if mirror in ("on", True) or adj_m < adj_n * 0.9:
            mirrored, uf, reps = True, uf_m, reps_m
    for rp in reps:  # reference indices relative to the whole reference video
        rp["path"] = [(u, r + a) for u, r in rp["path"]]
    timings["align"] = round(time.time() - t, 2)
    prog("align", 1.0)

    u2r = np.full(len(user), a, dtype=np.int32)
    rep_of = np.zeros(len(user), dtype=np.int32)  # 0 = outside any repetition
    for k, rp in enumerate(reps):
        seg = user_to_ref_map([(u - rp["start"], r) for u, r in rp["path"]], rp["end"] - rp["start"] + 1)
        u2r[rp["start"]:rp["end"] + 1] = seg
        rep_of[rp["start"]:rp["end"] + 1] = k + 1
    first, last = min(r["start"] for r in reps), max(r["end"] for r in reps)
    u2r[last + 1:] = b
    u2r[:first] = a

    # ---------------- frame-by-frame comparison
    prog("compare", 0.2)
    t = time.time()
    frames = []
    for i in range(len(user)):
        j = int(u2r[i])
        base = {"i": i, "ref_i": j, "rep": int(rep_of[i]), "outside": bool(rep_of[i] == 0)}
        if rep_of[i] == 0 or not user.detected[i] or not ref.detected[j]:
            frames.append({**base, "score": None, "joints": [], "worst": None, "level": None})
            continue
        c = compare_frame(uf[i], ref.features[j], mirrored, tol, weights)
        frames.append({**base, **c})
    scored = [f for f in frames if f["score"] is not None]

    # ---------------- per-repetition scores (pose accuracy is reference-centred: EVERY reference
    # moment must find a counterpart; skipping part of the movement or standing still scores low)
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
        overall_k = None
        if pose_k is not None:
            base_k = pose_k * (ROM_FLOOR + (1 - ROM_FLOOR) * rom_k)
            overall_k = round((1 - W_TIMING) * base_k + W_TIMING * (timing_k if timing_k is not None else base_k), 1)
        worst = {}
        for f in scored:
            if f["rep"] == k + 1 and f["level"] == "bad" and f["worst"]:
                key = f"{f['worst']['id']}.{f['worst']['dir']}"
                worst[key] = worst.get(key, 0) + 1
        # apples-to-apples linear diagonal baseline over the exact same rep segment (O(max(n, m)) memory)
        lc = diagonal_cost(uf[rp["start"]:rp["end"] + 1], R, weights=weights)
        linear_cost_k = round(lc, 2) if lc is not None else None
        rep_rows.append({"index": k + 1, "start_i": int(rp["start"]), "end_i": int(rp["end"]),
                         "score": overall_k, "pose": pose_k, "timing": timing_k, "rom": round(rom_k * 100, 1),
                         "dtw_cost": round(rp["cost"], 2), "linear_cost": linear_cost_k,
                         "top_issue": max(worst, key=worst.get) if worst else None})
        ref_scores_all.append(rs)
        timing_all.append(tphases_k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_scores = np.nanmean(np.stack(ref_scores_all), axis=0)
    valid = [r for r in rep_rows if r["score"] is not None]
    overall = _mean([r["score"] for r in rep_rows])

    # ---------------- phases (averaged over repetitions)
    phases = []
    for k, key in enumerate(PHASES):
        lo, hi = edges[k], edges[k + 1]
        tps = [tl[k] for tl in timing_all if k < len(tl) and tl[k]]
        phases.append({"key": key, "ref_start_i": int(lo), "ref_end_i": int(np.ceil(hi)) - 1,
                       "score": _nanmean(ref_scores[int(lo):int(np.ceil(hi))]),
                       "tempo_ratio": round(float(np.mean([x["ratio"] for x in tps])), 2) if tps else None})

    # ---------------- joint statistics
    joints = []
    for k, feat in enumerate(FEATURES):
        if weights[k] <= 0:
            continue
        jid = _own_id(k, mirrored)
        diffs = np.array([jd["diff"] for f in scored for jd in f["joints"] if jd["id"] == jid])
        if len(diffs) == 0:
            continue
        err = np.abs(diffs)
        out = err > tol.ok + 3
        mean_signed = float(np.mean(diffs[out])) if out.any() else 0.0
        joints.append({"id": jid, "mean_error": round(float(err.mean()), 1), "max_error": round(float(err.max()), 1),
                       "out_ratio": round(float(np.mean(out)) * 100, 1),
                       "score": round(float(np.mean(joint_similarity(err, tol)) * 100), 1),
                       "dir": ("low" if mean_signed < 0 else "high") if np.mean(out) > 0.15 else None})
    joints.sort(key=lambda x: x["score"])
    multi = len(reps) > 1
    events = _detect_events(frames, user.fps, tol, weights, max_bad=14 if multi else 10, max_warn=10 if multi else 8)
    # faults that angles miss or misname: stance, knees caving in, hip line, knee past toes, range
    extra = form_events(ref, user, rep_rows, u2r, uf, frames, weights, tol, mirrored, _own_id, events)
    events = _merge_events(events + extra, user.fps)
    timings["compare"] = round(time.time() - t, 2)
    prog("compare", 1.0)

    ref_dur = (b - a + 1) / ref.fps
    user_dur = float(np.mean([(r["end_i"] - r["start_i"] + 1) / user.fps for r in rep_rows]))
    uraw = user.mirrored_raw_features() if mirrored else user.features_raw
    umask = user.mirrored_features()[1] if mirrored else user.unreliable

    rid = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    rdir = os.path.join(out_dir, rid)
    os.makedirs(rdir, exist_ok=True)

    best_r = max(valid, key=lambda r: r["score"]) if valid else (rep_rows[0] if rep_rows else None)
    user_seg = (best_r["start_i"], best_r["end_i"]) if best_r else (ua, ub)
    biomechanics = compare_biomechanics(ref, user, ref_seg=(a, b), user_seg=user_seg, mirrored=mirrored)
    viewpoint = viewpoint_check(ref, user, ref_seg=(a, b), user_seg=user_seg)
    key_moments = key_shot_moments(user, u2r, user_seg, [f["score"] for f in frames])

    # Classical IP basketball detection & release arc tracking (skipped for non-ball moves)
    ball_ref = track_basketball(ref_path, ref, seg=(a, b)) if track_ball and os.path.isfile(ref_path) else None
    ball_user = track_basketball(user_path, user, seg=user_seg) if track_ball and os.path.isfile(user_path) else None
    r_ang = (ball_ref or {}).get("release_angle_deg")
    u_ang = (ball_user or {}).get("release_angle_deg")
    if r_ang is not None or u_ang is not None:
        diff = round(u_ang - r_ang, 1) if (u_ang is not None and r_ang is not None) else None
        st = "na" if diff is None else ("ok" if abs(diff) <= 10.0 else "warn" if abs(diff) <= 20.0 else "bad")
        biomechanics.append({"key": "ball_release_angle", "user": u_ang, "ref": r_ang, "unit": "°",
                             "diff": diff, "status": st})

    def _ball_meta(binfo):
        if not binfo:
            return None
        # source-pixel geometry: the browser projects it through the current panel crop (overlay xf_*)
        return {"detected": True, "n_tracked": binfo["n_tracked"],
                "release_frame": binfo["release_frame"], "end_frame": binfo["end_frame"],
                "release_angle_deg": binfo["release_angle_deg"], "fit_r2": binfo["fit_r2"],
                "launch": binfo["launch"], "r": binfo["r"], "view": binfo["view"],
                "track": [[int(f), v[0], v[1]] for f, v in sorted(binfo["track"].items())],
                "arc": binfo["arc"]}

    report = {
        "id": rid, "created": time.time(), "move": move_id, "source": source,
        "reference": {"path": project_path(ref_path), "fps": ref.fps, "frames": len(ref),
                      "size": [ref.width, ref.height], "active": [a, b]},
        "user": {"path": project_path(user_path), "fps": user.fps, "frames": len(user),
                 "size": [user.width, user.height], "active": [ua, ub]},
        "mirrored": mirrored, "strictness": strictness, "focus": focus,
        "tolerance": {"ok": tol.ok, "warn": tol.warn, "zero": tol.zero},
        "weights": {f["id"]: float(weights[k]) for k, f in enumerate(FEATURES)},
        "formula": FORMULA,
        "scores": {"overall": overall, "verdict": verdict_key(overall),
                   "pose": _mean([r["pose"] for r in rep_rows]), "timing": _mean([r["timing"] for r in rep_rows]),
                   "rom": _mean([r["rom"] for r in rep_rows]),
                   "coverage": round(100 * len(scored) / max(1, int((rep_of > 0).sum())), 1),
                   "best_rep": max(valid, key=lambda r: r["score"])["index"] if valid else None},
        "tempo": {"ref_sec": round(ref_dur, 2), "user_sec": round(user_dur, 2), "ratio": round(user_dur / ref_dur, 2)},
        "biomechanics": biomechanics, "viewpoint": viewpoint, "key_moments": key_moments,
        "ball": {"ref": _ball_meta(ball_ref), "user": _ball_meta(ball_user)},
        "reps": rep_rows, "phases": phases, "joints": joints, "events": events,
        "segments": _segments(len(user), rep_rows, events, user.fps),
        "match": _match_check(_mean([r["pose"] for r in rep_rows]), viewpoint),
        "frames": {"score": [f["score"] for f in frames], "ref_i": [f["ref_i"] for f in frames],
                   "rep": [f["rep"] for f in frames], "level": [f["level"] for f in frames],
                   "status": [{j["id"]: j["status"][0] for j in f["joints"]} for f in frames]},
        "series": _series(ref, uf, uraw, frames, u2r, mirrored, weights),
        "unreliable": _reliability(umask, user.fps, mirrored),
        "dtw": _dtw_figure(uf, ref.features[a:b + 1], ua, ub, a, reps, weights),
        "timings": timings, "video": None, "overlay": None, "blend": None, "blends": {},
    }

    try:
        if render_video:
            t = time.time()
            report["overlay"] = render_aligned(ref, user, u2r, os.path.join(rdir, "aligned.mp4"),
                                               progress_cb=lambda p: prog("render", p * 0.6), should_stop=should_stop,
                                               ball_ref=ball_ref, ball_user=ball_user)
            report["video"] = f"{rid}/aligned.mp4"
            report["blends"] = _render_blends(ref, user, frames, events, u2r, mirrored, rdir, rid,
                                              lambda p: prog("render", 0.6 + 0.4 * p), should_stop,
                                              [v for v in overlays if v in VARIANTS], overlay_lang)
            report["blend"] = report["blends"].get("aligned")
            timings["render"] = round(time.time() - t, 2)
        timings["total"] = round(time.time() - t0, 2)
        atomic_write_text(os.path.join(rdir, "report.json"),
                          json.dumps(_json_safe(report), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    except BaseException:
        shutil.rmtree(rdir, ignore_errors=True)
        raise
    prog("done", 1.0)
    return _json_safe(report)
