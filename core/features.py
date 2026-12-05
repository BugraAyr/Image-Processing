"""
Pose -> comparable feature vector (joint angles).

The features are chosen to be invariant to camera distance, body size and position in the
frame: eight joint angles plus torso lean. That way a reference performer and a user of a
different height, filmed from a different distance, can still be compared.

This module is language-neutral. Every feature has an ``id``; the browser maps
``<id>.low`` / ``<id>.high`` to a localized correction ("Bend your right knee more").
  low  = user's value is SMALLER than the reference
  high = user's value is LARGER than the reference
"""
import os

import numpy as np

from core.pose_detector import BACKEND, KP

# Lowest keypoint confidence that is used (MediaPipe: min(visibility, presence), and 0 for a landmark
# outside the image; YOLO: keypoint confidence). 0.35 for both: at 0.5 MediaPipe dropped the arms in
# blurry night footage so often that the time alignment failed (teammate take), and the labelled
# benchmark separates correct and wrong takes better at 0.35. Override with MIN_CONF for experiments.
MIN_CONF = float(os.environ.get("MIN_CONF", 0.35))
# Elbow/knee angles below this are anatomically impossible: the keypoints have collapsed onto each
# other (e.g. the wrist detected on the elbow behind a ball) and the value is not used.
MIN_HINGE_DEG = 20.0

# side: which side of the body (used for stereo panning of audio cues)
# region: upper / lower body (used for the pitch register of audio cues)
FEATURES = [
    {"id": "left_elbow", "kind": "angle", "side": "left", "region": "upper", "weight": 1.0,
     "points": ("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"), "anchor": "LEFT_ELBOW"},
    {"id": "right_elbow", "kind": "angle", "side": "right", "region": "upper", "weight": 1.0,
     "points": ("RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"), "anchor": "RIGHT_ELBOW"},
    {"id": "left_shoulder", "kind": "angle", "side": "left", "region": "upper", "weight": 1.0,
     "points": ("LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW"), "anchor": "LEFT_SHOULDER"},
    {"id": "right_shoulder", "kind": "angle", "side": "right", "region": "upper", "weight": 1.0,
     "points": ("RIGHT_HIP", "RIGHT_SHOULDER", "RIGHT_ELBOW"), "anchor": "RIGHT_SHOULDER"},
    {"id": "left_hip", "kind": "angle", "side": "left", "region": "lower", "weight": 0.9,
     "points": ("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"), "anchor": "LEFT_HIP"},
    {"id": "right_hip", "kind": "angle", "side": "right", "region": "lower", "weight": 0.9,
     "points": ("RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"), "anchor": "RIGHT_HIP"},
    {"id": "left_knee", "kind": "angle", "side": "left", "region": "lower", "weight": 1.0,
     "points": ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"), "anchor": "LEFT_KNEE"},
    {"id": "right_knee", "kind": "angle", "side": "right", "region": "lower", "weight": 1.0,
     "points": ("RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"), "anchor": "RIGHT_KNEE"},
    # lean: 0° = upright, grows as the torso tilts away from vertical
    {"id": "torso", "kind": "lean", "side": "center", "region": "upper", "weight": 0.8,
     "points": ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP"), "anchor": "MID_SHOULDER"},
]
FEATURE_IDS = [f["id"] for f in FEATURES]
FEATURE_INDEX = {f["id"]: i for i, f in enumerate(FEATURES)}
FEATURE_WEIGHTS = np.array([f["weight"] for f in FEATURES], dtype=np.float32)
N_FEATURES = len(FEATURES)

# keypoint index pairs swapped when the person moves like a mirror image
_MIRROR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def feature_meta():
    """What the browser needs to draw and localize features."""
    return [{"id": f["id"], "kind": f["kind"], "side": f["side"], "region": f["region"],
             "weight": f["weight"], "points": [KP[p] for p in f["points"]]} for f in FEATURES]


def mirror_keypoints(kpts):
    """Swap left/right labels (for a person who mirrors the reference)."""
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
    """kpts: (17,3) [x, y, conf] or None -> (N_FEATURES,) float32, NaN where not visible."""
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
            a = _angle(xy[idx[0]], xy[idx[1]], xy[idx[2]])
            if f["id"].endswith(("elbow", "knee")) and a < MIN_HINGE_DEG:
                continue
            out[i] = a
        else:  # lean
            sh = (xy[idx[0]] + xy[idx[1]]) / 2
            hip = (xy[idx[2]] + xy[idx[3]]) / 2
            v = sh - hip  # torso vector pointing up (image y grows downwards)
            n = np.linalg.norm(v)
            if n < 1e-6:
                continue
            out[i] = float(np.degrees(np.arccos(np.clip(-v[1] / n, -1.0, 1.0))))
    return out


def feature_confidence(kpts):
    """Per feature: the lowest confidence among the keypoints it is computed from."""
    out = np.zeros(N_FEATURES, dtype=np.float32)
    if kpts is None:
        return out
    conf = kpts[:, 2]
    for i, f in enumerate(FEATURES):
        out[i] = float(np.min(conf[[KP[p] for p in f["points"]]]))
    return out


def smooth_features(seq, window=5):
    """NaN-aware moving average (reduces jitter). seq: (T, F)"""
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
    out[~valid] = np.nan  # only fill frames that were actually observed
    return out


def _extent(k, thr=MIN_CONF):
    """Centre and size (larger side of the box around the confident points) of one pose."""
    c = k[:, 2] > thr
    if c.sum() < 4:
        return None
    xy = k[c, :2]
    span = xy.max(0) - xy.min(0)
    return (xy.max(0) + xy.min(0)) / 2, float(max(span[0], span[1], 1.0))


def select_subject(kpts, detected, fps, max_gap_sec=0.12, min_run_sec=0.3):
    """
    Which detections belong to the person performing (recorded video).

    The detector always reports its best candidate, so when the player leaves the frame (e.g. the
    camera follows the ball) it starts reporting whatever looks most like a person: a figure
    printed on the backboard, the hoop and net, a pattern in the fence. Those detections are
    small, short-lived and appear somewhere else in the frame. Detections are chained into runs
    (consecutive within max_gap_sec, centre moving less than one body size, size changing less
    than ×1.7); the longest run is the subject. Another run is kept only if its size matches the
    subject's and it is either long (≥ min_run_sec) or starts/ends next to the subject's track.
    Returns a (T,) bool mask of the detections to keep.
    """
    T = len(kpts)
    ext = [(_extent(kpts[t]) if detected[t] else None) for t in range(T)]
    idx = [t for t in range(T) if ext[t] is not None]
    keep = np.zeros(T, bool)
    if not idx:
        return keep
    gap = max(1, int(round(max_gap_sec * fps)))
    runs, cur = [], [idx[0]]
    for a, b in zip(idx, idx[1:]):
        (ca, sa), (cb, sb) = ext[a], ext[b]
        linked = (b - a <= gap + 1 and np.linalg.norm(cb - ca) <= max(sa, sb)
                  and max(sa, sb) / min(sa, sb) <= 1.7)
        if linked:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    main = max(runs, key=len)
    size = float(np.median([ext[t][1] for t in main]))
    track = {t: ext[t][0] for t in main}
    for r in runs:
        rs = float(np.median([ext[t][1] for t in r]))
        if r is main:
            keep[r] = True
            continue
        if not (0.55 <= rs / size <= 1.8):
            continue
        if len(r) >= min_run_sec * fps:
            keep[r] = True
            continue
        # short run: keep only if it continues the subject's track nearby in time and space
        near = [t for t in track if abs(t - r[0]) <= 3 * gap or abs(t - r[-1]) <= 3 * gap]
        if any(min(np.linalg.norm(ext[r[0]][0] - track[t]), np.linalg.norm(ext[r[-1]][0] - track[t])) <= size
               for t in near):
            keep[r] = True
    return keep


def smooth_keypoints(kpts, detected, fps, half_sec=0.1, min_w=0.2):
    """
    Zero-lag temporal smoothing of keypoint trajectories for recorded video.

    The detector works frame by frame, so its keypoints jitter by a few pixels and occasionally
    drop out for one or two frames (motion blur, a hand in front of the body). For a recorded
    video the frames after t are available too, so every coordinate is fitted with a local
    quadratic over ±half_sec (a Savitzky-Golay style fit) instead of a causal filter: no delay,
    and peaks such as the top of a jump keep their height. Each sample is weighted by its
    keypoint confidence times a tricube kernel; one robust pass (bisquare on the residuals)
    stops a single wrong detection from bending the fit. A point that was below the confidence
    threshold but has confident neighbours on both sides is filled in and marked as usable.

    kpts: (T, 17, 3) with conf = 0 where nobody was detected. Returns a new (T, 17, 3) array.
    """
    kpts = np.asarray(kpts, np.float32)
    T = len(kpts)
    det = np.asarray(detected, bool)
    if T < 3:
        return kpts.copy()
    h = max(2, int(round(half_sec * fps)))
    xy = kpts[:, :, :2].astype(np.float64)
    conf = kpts[:, :, 2].astype(np.float64)
    base_w = np.where((conf >= min_w) & det[:, None], conf, 0.0)
    offs = np.arange(-h, h + 1)
    kern = (1 - (np.abs(offs) / (h + 1)) ** 3) ** 3

    def shifted(a, d):  # a[t + d], zero padded
        out = np.zeros_like(a)
        if d >= 0:
            out[:T - d] = a[d:]
        else:
            out[-d:] = a[:T + d]
        return out

    def fit(w):
        S = np.zeros((5, T, 17))
        B = np.zeros((3, T, 17, 2))
        for d, k in zip(offs, kern):
            wd = shifted(w, d) * k
            xd = shifted(xy, d)
            for p in range(5):
                S[p] += wd * float(d) ** p
            for p in range(3):
                B[p] += (wd * float(d) ** p)[..., None] * xd
        A = np.stack([np.stack([S[0], S[1], S[2]], -1), np.stack([S[1], S[2], S[3]], -1),
                      np.stack([S[2], S[3], S[4]], -1)], -2)            # (T, 17, 3, 3)
        ok = np.abs(np.linalg.det(A)) > 1e-6 * np.maximum(S[0], 1e-9) ** 3
        A[~ok] = np.eye(3)
        out = np.empty((T, 17, 2))
        for c in range(2):
            rhs = np.stack([B[0][..., c], B[1][..., c], B[2][..., c]], -1)[..., None]
            out[..., c] = np.linalg.solve(A, rhs)[..., 0, 0]
        mean = np.divide(B[0], np.maximum(S[0], 1e-9)[..., None])   # weighted mean fallback
        out[~ok] = mean[~ok]
        return out, S[0]

    sm, support = fit(base_w)
    # robust pass: down-weight samples far from the first fit (bisquare, scale from the residuals)
    torso = np.linalg.norm((xy[:, 5] + xy[:, 6]) / 2 - (xy[:, 11] + xy[:, 12]) / 2, axis=1)
    scale = np.nanmedian(np.where(det & (torso > 1), torso, np.nan))
    if np.isfinite(scale) and scale > 1:
        r = np.linalg.norm(xy - sm, axis=2) / (0.25 * scale)
        sm, support = fit(base_w * np.where(r < 1, (1 - r ** 2) ** 2, 0.0))

    out = kpts.copy()
    good = (support > 0) & det[:, None]
    out[:, :, :2] = np.where(good[..., None], sm, xy).astype(np.float32)
    # fill short dropouts: confident neighbours on both sides within the window
    valid = base_w >= MIN_CONF
    left = np.zeros((T, 17), bool)
    right = np.zeros((T, 17), bool)
    for d in range(1, h + 1):
        left |= shifted(valid.astype(float), -d) > 0
        right |= shifted(valid.astype(float), d) > 0
    fill = det[:, None] & ~(conf >= MIN_CONF) & left & right
    out[:, :, 2] = np.where(fill, MIN_CONF + 0.05, conf).astype(np.float32)
    return out


def mask_unreliable(seq, conf, fps, max_sec=0.4, low_conf=0.8, min_speed=900.0, floor=20.0):
    """
    Finds segments where the detector is unreliable (e.g. a motion-blurred arm that appears next
    to the torso for a few frames). If an angle jumps at a speed no human joint can reach
    (min_speed °/s) and jumps back within max_sec, while keypoint confidence dips, we cannot know
    which value is right: the segment becomes NaN and that joint is NOT judged there (better than
    a false correction). Short gaps are filled later by fill_gaps.
    Returns: (cleaned sequence, (T, N) bool mask)
    """
    seq = np.asarray(seq, dtype=np.float32).copy()
    mask = np.zeros(seq.shape, dtype=bool)
    L = max(2, int(round(max_sec * fps)))
    J = max(floor, min_speed / max(fps, 1.0))
    for k in range(seq.shape[1]):
        col = seq[:, k]
        v = np.flatnonzero(~np.isnan(col))
        if len(v) < 3:
            continue
        jumps = [(int(v[m]), float(col[v[m]] - col[v[m - 1]])) for m in range(1, len(v))
                 if v[m] - v[m - 1] <= 3 and abs(col[v[m]] - col[v[m - 1]]) >= J]
        for (a, da), (b, db) in zip(jumps, jumps[1:]):
            if b - a > L or da * db > 0:      # only there-and-back (opposite sign) jump pairs
                continue
            seg = col[a:b]
            c = np.where(np.isnan(seg), 0.0, conf[a:b, k])
            if len(c) and float(np.min(c)) < low_conf:
                mask[a:b, k] = True
        col[mask[:, k]] = np.nan
    return seq, mask


def fill_gaps(seq, max_gap=4):
    """Linearly interpolate short (≤ max_gap frames) missing runs; long gaps are left alone."""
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


def spans(flags, min_len=1, join=0):
    """True runs of a bool array as [(start, end_inclusive)]."""
    out, t, n = [], 0, len(flags)
    while t < n:
        if not flags[t]:
            t += 1
            continue
        e = t
        while e + 1 < n and flags[e + 1]:
            e += 1
        if out and t - out[-1][1] - 1 <= join:
            out[-1] = (out[-1][0], e)
        else:
            out.append((t, e))
        t = e + 1
    return [(a, b) for a, b in out if b - a + 1 >= min_len]


def sequence_features(kpts_seq, detected, fps, mirror=False, smoothed=None):
    """
    Features for every frame of a video. Signal-processing chain:
      raw angles (from the detector's keypoints)
      -> unreliable segments found on the raw angles (impossible there-and-back jumps)
      -> angles from the zero-lag smoothed keypoints, with those segments removed
      -> short gaps filled by linear interpolation
    smoothed: the output of smooth_keypoints for the same video (computed here if omitted).
    Returns (raw, cleaned, unreliable_mask)
    """
    if not len(kpts_seq):
        z = np.zeros((0, N_FEATURES), np.float32)
        return z, z, np.zeros((0, N_FEATURES), bool)
    detected = np.asarray(detected, bool)
    if smoothed is None:
        smoothed = smooth_keypoints(kpts_seq, detected, fps)
    flip = mirror_keypoints if mirror else (lambda k: k)
    ks = [flip(k) if d else None for k, d in zip(kpts_seq, detected)]
    raw = np.stack([compute_features(k) for k in ks])
    conf = np.stack([feature_confidence(k) for k in ks])
    _, mask = mask_unreliable(raw, conf, fps)
    sm = np.stack([compute_features(flip(k)) if d else compute_features(None) for k, d in zip(smoothed, detected)])
    sm[mask] = np.nan
    feats = fill_gaps(sm, max_gap=max(2, int(round(fps * 0.13))))
    return raw, feats, mask & np.isnan(feats)
