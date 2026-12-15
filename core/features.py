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
import warnings

import numpy as np

from core.pose_detector import KP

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
_FEATURE_PTS = [tuple(KP[p] for p in f["points"]) for f in FEATURES]
_IS_ANGLE = [f["kind"] == "angle" for f in FEATURES]
_IS_HINGE = [f["id"].endswith(("elbow", "knee")) for f in FEATURES]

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
    for i, idx in enumerate(_FEATURE_PTS):
        if any(conf[j] < min_conf for j in idx):
            continue
        if _IS_ANGLE[i]:
            a = _angle(xy[idx[0]], xy[idx[1]], xy[idx[2]])
            if _IS_HINGE[i] and a < MIN_HINGE_DEG:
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
    for i, idx in enumerate(_FEATURE_PTS):
        out[i] = float(min(conf[j] for j in idx))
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


# points that count for the size of a detection in select_subject: also the doubtful ones. With only the
# confident points the size halves whenever one extremity dips below MIN_CONF (a plank seen from the
# side: the box around the upper body when the ankle is at 0.33, around the whole body at 0.36), and
# the same person would count as somebody else every other frame
SIZE_CONF = 0.1


def _extent(k, thr=MIN_CONF):
    """Centre and size (larger side of the box around the points above thr) of one pose."""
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
    (within max_gap_sec, centre moving less than one body size, size changing less than ×1.7; a
    detection that does not fit in between does not break a run); the longest run is the subject. Another run is kept only if its size matches the
    subject's and it is either long (≥ min_run_sec) or starts/ends next to the subject's track.
    Returns a (T,) bool mask of the detections to keep.
    """
    T = len(kpts)
    ext = [(_extent(kpts[t], SIZE_CONF) if detected[t] else None) for t in range(T)]
    idx = [t for t in range(T) if ext[t] is not None]
    keep = np.zeros(T, bool)
    if not idx:
        return keep
    gap = max(1, int(round(max_gap_sec * fps)))

    def linked(a, b):
        (ca, sa), (cb, sb) = ext[a], ext[b]
        return (b - a <= gap + 1 and np.linalg.norm(cb - ca) <= max(sa, sb)
                and max(sa, sb) / min(sa, sb) <= 1.7)

    # a detection continues the longest run it links to among those still open (last frame within the
    # gap), so one wrong frame in between (a pose collapsed onto part of the body) does not cut the
    # performer's run in pieces: the wrong frame starts a run of its own and the next good frame
    # continues the performer's
    runs = []
    for b in idx:
        open_ = [r for r in runs if b - r[-1] <= gap + 1 and linked(r[-1], b)]
        if open_:
            max(open_, key=len).append(b)
        else:
            runs.append([b])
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


GLITCH_TORSO = 0.4    # a frame whose joints sit this far (median, in torso lengths) from their neighbours' is a glitch
LOW_W = 0.01          # fitting weight of a low-confidence point: it counts only where no confident one is near
MIN_SHOWN_SEC = 0.2   # a joint that becomes visible for a shorter time than this between hidden stretches is noise
# where the long fit gives way to the short one: from BLEND_NOISE[0] to BLEND_NOISE[1] times the local
# noise apart. Chosen on the known-answer copies (tools/make_cases.py): lower error on all four, and the
# jump apex, highest wrist point and top wrist speed of the jump and set shots within 2 px of the short fit
BLEND_NOISE = (3.0, 6.0)


def _torso_scale(kpts, detected):
    """Median shoulder-centre to hip-centre distance over the frames where all four are confident."""
    k = np.asarray(kpts, np.float64)
    ok = np.asarray(detected, bool) & (k[:, [5, 6, 11, 12], 2] >= MIN_CONF).all(axis=1)
    if not ok.any():
        return float("nan")
    t = np.linalg.norm((k[ok, 5, :2] + k[ok, 6, :2]) / 2 - (k[ok, 11, :2] + k[ok, 12, :2]) / 2, axis=1)
    return float(np.median(t))


def glitch_frames(kpts, detected, scale, thr=GLITCH_TORSO, k=2, min_joints=4, edge=2.5):
    """
    Frames in which the detector put the whole body somewhere else for a frame or two, with full
    confidence (e.g. a yoga pose with the arms overhead, read for one frame with the shoulders on the
    hips and the hands on the feet). Each confident body joint is compared with the median of the same
    joint over the frames t-k..t+k (t itself left out): a person moves smoothly, so in a real pose most
    joints sit close to that median, also in fast movement. A glitch frame is one where the median
    distance over at least min_joints joints exceeds thr torso lengths. At the first or last frames
    of a detection run (neighbours on one side only, e.g. the last frame before the player leaves the
    picture) the one-sided median lags behind real movement, so there the limit is edge × thr.
    Returns a (T,) bool mask.
    """
    k_ = np.asarray(kpts, np.float64)
    T = len(k_)
    det = np.asarray(detected, bool)
    out = np.zeros(T, bool)
    if T < 3 or not np.isfinite(scale) or scale <= 1:
        return out
    ok = (k_[:, :, 2] >= MIN_CONF) & det[:, None]
    xy = np.where(ok[..., None], k_[:, :, :2], np.nan)
    nb_b, nb_a = [], []
    for d in range(1, k + 1):
        b, a = np.full_like(xy, np.nan), np.full_like(xy, np.nan)
        b[d:], a[:T - d] = xy[:T - d], xy[d:]
        nb_b.append(b)
        nb_a.append(a)
    before = np.isfinite(np.stack(nb_b)[..., 0]).any(axis=0)
    after = np.isfinite(np.stack(nb_a)[..., 0]).any(axis=0)

    def median_dist(nb, m):
        """Median over the body joints of each joint's distance from the median of its neighbours `nb`,
        over the joints selected by `m`; and how many joints that was."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN neighbourhoods
            dist = np.linalg.norm(xy - np.nanmedian(np.stack(nb), axis=0), axis=-1) / scale
            m = m & ok & np.isfinite(dist)
            n = m[:, 5:].sum(axis=1)
            md = np.nanmedian(np.where(m, dist, np.nan)[:, 5:], axis=1)
        return np.nan_to_num(md), n

    md, n = median_dist(nb_b + nb_a, before & after)
    out = (n >= min_joints) & (md > thr)
    for nb, side in ((nb_b, before & ~after), (nb_a, after & ~before)):   # edges of a detection run
        md1, n1 = median_dist(nb, side)
        out |= (n < min_joints) & (n1 >= min_joints) & (md1 > edge * thr)
    return out


def short_gaps(detected, fps, max_sec=0.15):
    """Frames of a detection gap of at most max_sec with the person detected on both sides: the
    detector missed them for a moment (motion blur, a small figure); they are bridged, not shown empty."""
    det = np.asarray(detected, bool)
    T = len(det)
    g = max(1, int(round(max_sec * fps)))
    out = np.zeros(T, bool)
    for a, b in spans(~det):
        if a > 0 and b < T - 1 and b - a + 1 <= g:
            out[a:b + 1] = True
    return out


def smooth_keypoints(kpts, detected, fps, half_sec=0.1, min_w=0.2, long_sec=0.3):
    """
    Zero-lag temporal smoothing of keypoint trajectories for recorded video.

    The detector works frame by frame, so its keypoints jitter by a few pixels and occasionally
    drop out for one or two frames (motion blur, a hand in front of the body). For a recorded
    video the frames after t are available too, so every coordinate is fitted with a local
    quadratic over ±half_sec (a Savitzky-Golay style fit) instead of a causal filter: no delay,
    and peaks such as the top of a jump keep their height. Each sample is weighted by its
    keypoint confidence times a tricube kernel; one robust pass (bisquare on the residuals)
    stops a single wrong detection from bending the fit. Where fewer than three confident
    samples fall inside the window a quadratic is not determined; there the confidence-weighted
    mean of the same window is used instead (it cannot overshoot, and it keeps a fast peak that
    a longer window would flatten, e.g. the wrist at the release of a jump shot). Where the
    movement is slow (a yoga pose, a hold) a second fit over ±long_sec takes over, blended by how
    well the two agree relative to the local noise, so a still pose does not wobble and a fast
    one does not lag.

    What is shown and judged is kept steady as well:
      - glitch frames (glitch_frames: the whole body misplaced for a frame or two) and short
        detection gaps (short_gaps) are rebuilt from the frames on either side;
      - confidence is a running median over ±half_sec, so a joint does not blink on or off for
        a single frame (also the dashed hidden limbs);
      - a point that is below the confidence threshold with confident neighbours on both sides
        (within half_sec) is filled in and marked as usable;
      - a point that is confident only for a moment (< MIN_SHOWN_SEC) while the person is seen
        before and after is marked as not usable (it would blink on for a few frames);
      - low-confidence points (drawn dashed as hidden limbs) are fitted too, with a small weight,
        and take the ±long_sec fit, so they do not jump with the detector's guesses.

    kpts: (T, 17, 3) with conf = 0 where nobody was detected. Returns a new (T, 17, 3) array, which
    also covers the bridged gaps (short_gaps(detected, fps)).
    """
    kpts = np.asarray(kpts, np.float32)
    T = len(kpts)
    det = np.asarray(detected, bool)
    if T < 3:
        return kpts.copy()
    h = max(2, int(round(half_sec * fps)))
    xy = kpts[:, :, :2].astype(np.float64)
    conf = kpts[:, :, 2].astype(np.float64)
    scale = _torso_scale(kpts, det)
    glitch = glitch_frames(kpts, det, scale)
    use = det & ~glitch                       # frames whose detection is used
    rebuild = glitch | short_gaps(det, fps)   # frames drawn from their neighbours
    shown_frames = use | rebuild
    base_w = np.where(use[:, None], np.where(conf >= min_w, conf, LOW_W), 0.0)
    offs = np.arange(-h, h + 1)

    def shifted(a, d, fill=0):  # a[t + d], padded
        out = np.full_like(a, fill)
        if abs(d) >= T:   # a window longer than the clip: nothing to shift in (a slice would wrap around)
            return out
        if d >= 0:
            out[:T - d] = a[d:]
        else:
            out[-d:] = a[:T + d]
        return out

    def fit(w, hw):
        """Weighted local quadratic over ±hw frames (tricube kernel), value at the centre. Also returns
        the support (sum of the weights), the effective number of samples behind it, the share of
        the centre sample in its own fitted value (its leverage) and the weighted mean of the window."""
        S = np.zeros((5, T, 17))
        B = np.zeros((3, T, 17, 2))
        sq = np.zeros((T, 17))
        for d in range(-hw, hw + 1):
            wd = shifted(w, d) * (1 - (abs(d) / (hw + 1)) ** 3) ** 3
            sq += wd ** 2
            xd = shifted(xy, d)
            for p in range(5):
                S[p] += wd * float(d) ** p
            for p in range(3):
                B[p] += (wd * float(d) ** p)[..., None] * xd
        A = np.stack([np.stack([S[0], S[1], S[2]], -1), np.stack([S[1], S[2], S[3]], -1),
                      np.stack([S[2], S[3], S[4]], -1)], -2)            # (T, 17, 3, 3)
        ok = np.abs(np.linalg.det(A)) > 1e-6 * np.maximum(S[0], 1e-9) ** 3
        A[~ok] = np.eye(3)
        Ai = np.linalg.inv(A)
        out = np.empty((T, 17, 2))
        for c in range(2):
            rhs = np.stack([B[0][..., c], B[1][..., c], B[2][..., c]], -1)[..., None]
            out[..., c] = (Ai @ rhs)[..., 0, 0]
        mean = np.divide(B[0], np.maximum(S[0], 1e-9)[..., None])   # weighted mean fallback
        out[~ok] = mean[~ok]
        lev = np.where(ok, w * Ai[..., 0, 0], np.divide(w, np.maximum(S[0], 1e-9)))
        n_eff = np.divide(S[0] ** 2, np.maximum(sq, 1e-12))
        return out, S[0], n_eff, np.clip(lev, 0.0, 1.0), mean

    def robust_fit(hw):
        """The fit, then once more with samples far from it down-weighted (bisquare, zero beyond half a
        torso length). The distance is measured from the fit its neighbours give without the sample
        (leave-one-out: residual divided by 1 - leverage): with few confident frames in the window a
        quadratic would otherwise pass right through a wrong detection and keep it (a wrist the
        detector places alternately up and collapsed onto the forearm)."""
        sm, support, n_eff, lev, mean = fit(base_w, hw)
        if np.isfinite(scale) and scale > 1:
            r = np.linalg.norm(xy - sm, axis=2) / np.maximum(1 - lev, 0.1) / (0.5 * scale)
            sm2, support2, n_eff2, _, _ = fit(base_w * np.where(r < 1, (1 - r ** 2) ** 2, 0.0), hw)
            keep = support2 > 0
            sm = np.where(keep[..., None], sm2, sm)
            support = np.where(keep, support2, support)
            n_eff = np.where(keep, n_eff2, n_eff)
        # fewer than three confident samples cannot carry a quadratic: the weighted mean of the window,
        # with the plain confidence weights (with so few samples the robust weights are not reliable:
        # the fit without a sample is made of the doubtful ones and would reject a confident one)
        g = np.clip(n_eff - 2.0, 0.0, 1.0)[..., None]
        return g * sm + (1 - g) * mean, support, n_eff

    sm, support, _ = robust_fit(h)
    # slow movement (a yoga pose, a hold): the same fit over ±long_sec averages the detector's noise
    # over three times as many frames. It is used where it agrees with the short fit to within a few
    # times the local noise (the scatter of the detections around the short fit), and blended back to
    # the short fit as they part: in fast movement (a jump, a release) the short fit stays, with no lag.
    hl = int(round(long_sec * fps))
    if hl > h and np.isfinite(scale) and scale > 1:
        sml, supl, _ = robust_fit(hl)
        res = np.where(((support > 0) & (base_w > 0))[..., None], xy - sm, np.nan)
        res = np.linalg.norm(res, axis=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            noise = np.nanmedian(np.stack([shifted(res, d, np.nan) for d in range(-hl, hl + 1)]), axis=0)
        noise = np.maximum(np.nan_to_num(noise, nan=0.0), 0.003 * scale)
        gap = np.linalg.norm(sml - sm, axis=2)
        a = np.clip((gap / noise - BLEND_NOISE[0]) / (BLEND_NOISE[1] - BLEND_NOISE[0]), 0.0, 1.0)
        # the short fit is kept around a fast moment as well, and the blend changes over a few frames
        # instead of switching from one frame to the next (which would itself make the joint jitter)
        a = np.max(np.stack([shifted(a, d) for d in range(-h, h + 1)]), axis=0)
        a = np.mean(np.stack([shifted(a, d) for d in range(-h, h + 1)]), axis=0)
        a = a[..., None]
        sm = np.where((supl > 0)[..., None], (1 - a) * sml + a * sm, sm)
    pos = np.where(((support > 0) & use[:, None])[..., None], sm, xy)
    c = np.where(use[:, None], conf, np.nan)

    # rebuilt frames: straight line between the nearest used frames, the lower confidence of the two
    idx = np.flatnonzero(use)
    for a, b in spans(rebuild):
        j = np.searchsorted(idx, a)
        if j == 0 or j >= len(idx):
            shown_frames[a:b + 1] = False
            continue
        p, n = idx[j - 1], idx[j]
        al = ((np.arange(a, b + 1) - p) / (n - p))[:, None, None]
        pos[a:b + 1] = (1 - al) * pos[p] + al * pos[n]
        c[a:b + 1] = np.minimum(conf[p], conf[n])

    # confidence: running median over ±h of the frames shown, so it does not flicker frame to frame;
    # the window stays centred, so it narrows towards the ends of a run (the last frame before the
    # person leaves keeps its own confidence instead of taking the earlier frames')
    reach = np.zeros(T, int)
    for a, b in spans(shown_frames):
        reach[a:b + 1] = np.minimum(np.arange(a, b + 1) - a, b - np.arange(a, b + 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cs = np.nanmedian(np.stack([np.where((np.abs(d) <= reach)[:, None], shifted(c, d, np.nan), np.nan)
                                    for d in offs]), axis=0)
    cs = np.where(shown_frames[:, None] & np.isfinite(cs), cs, 0.0)

    valid = cs >= MIN_CONF
    # fill short dropouts: confident neighbours on both sides within the window
    left = np.zeros((T, 17), bool)
    right = np.zeros((T, 17), bool)
    for d in range(1, h + 1):
        left |= shifted(valid, -d, False)
        right |= shifted(valid, d, False)
    fill = shown_frames[:, None] & ~valid & left & right
    cs[fill] = MIN_CONF + 0.05
    # drop moments: visible for less than MIN_SHOWN_SEC with the person seen and the joint hidden around it
    r_min = max(2, int(round(MIN_SHOWN_SEC * fps)))
    for j in range(17):
        for a, b in spans(valid[:, j] | fill[:, j]):
            if b - a + 1 < r_min and a > 0 and b < T - 1 and shown_frames[a - 1] and shown_frames[b + 1]:
                cs[a:b + 1, j] = np.minimum(cs[a:b + 1, j], MIN_CONF - 0.05)

    # a hidden point (drawn dashed) is the detector's guess for a joint it cannot see, e.g. the far leg
    # of a person filmed from the side; it is never measured, only drawn, so it takes the ±long_sec
    # fit, blended in as the confidence falls from MIN_CONF to min_w: a guess that hops between two
    # places (the far ankle read at knee height every few frames) is drawn steady instead of jumping.
    # The plain fit, not the robust one: with two clusters of guesses the robust pass follows whichever
    # has more frames in the window and glides across when that changes.
    hid, _, n_hid, _, mean_hid = fit(base_w, max(hl, h))
    g = np.clip(n_hid - 2.0, 0.0, 1.0)[..., None]
    hid = g * hid + (1 - g) * mean_hid
    hb = np.clip((MIN_CONF - cs) / (MIN_CONF - min_w), 0.0, 1.0)[..., None]
    pos = np.where(use[:, None, None], (1 - hb) * pos + hb * hid, pos)
    out = kpts.copy()
    out[:, :, :2] = np.where(shown_frames[:, None, None], pos, xy).astype(np.float32)
    out[:, :, 2] = cs.astype(np.float32)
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
