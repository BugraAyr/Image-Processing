"""
The engine that compares the user's movement with the reference movement.

- compare_frame:    one user pose vs one reference pose (per-joint score + correction direction)
- dtw_align:        aligns two movement sequences in time (even if one is faster or slower)
- find_repetitions: subsequence DTW, finds every repetition of the reference in the user sequence
"""
from collections import namedtuple

import numpy as np

from core.features import FEATURES, FEATURE_WEIGHTS, N_FEATURES

# Angle-difference thresholds (degrees)
#   ok   : up to this difference the joint counts as correct
#   warn : up to this difference it is a small deviation, above it an error
#   zero : from this difference on the joint scores 0
Tolerance = namedtuple("Tolerance", "ok warn zero")
# Like the "strictness" parameter of AIFit (CVPR'21): how strict the feedback is can be tuned to the
# user's level and to the accuracy of pose estimation.
TOLERANCES = {
    "easy": Tolerance(18.0, 38.0, 65.0),    # beginner
    "normal": Tolerance(12.0, 28.0, 50.0),  # normal
    "hard": Tolerance(8.0, 20.0, 38.0),     # advanced
}
DEFAULT_TOL = TOLERANCES["normal"]
MIN_COMMON = 3    # minimum number of joints visible in both poses to compute a score

STATUS_OK, STATUS_WARN, STATUS_BAD = "ok", "warn", "bad"


# Focus region: only the chosen body region is judged (e.g. arm form in a basketball shot)
FOCUS_GROUPS = {
    "full": None,
    "upper": {"left_elbow", "right_elbow", "left_shoulder", "right_shoulder", "torso"},
    "lower": {"left_hip", "right_hip", "left_knee", "right_knee", "torso"},
}


def get_weights(focus="full"):
    """Feature weights for a focus region (joints outside it get 0)."""
    keep = FOCUS_GROUPS.get(focus or "full")
    if keep is None:
        return FEATURE_WEIGHTS.copy()
    return np.array([f["weight"] if f["id"] in keep else 0.0 for f in FEATURES], dtype=np.float32)


def get_tolerance(level):
    if isinstance(level, Tolerance):
        return level
    return TOLERANCES.get(level or "normal", DEFAULT_TOL)


def joint_similarity(err, tol=DEFAULT_TOL):
    """Absolute angle difference -> similarity in 0..1 (piecewise linear tolerance curve)."""
    return np.clip(1.0 - (err - tol.ok) / (tol.zero - tol.ok), 0.0, 1.0)


def combine(sims, weights):
    """
    Joint similarities -> one score with a weighted RMS penalty:
    one large error in a single joint costs more than several small ones.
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
    """Fast scalar score (0..100), NaN if too few common joints."""
    w = FEATURE_WEIGHTS if weights is None else weights
    m = ~np.isnan(user_feat) & ~np.isnan(ref_feat) & (w > 0)
    if m.sum() < max(1, _min_common(w)):
        return np.nan
    err = np.abs(user_feat[m] - ref_feat[m])
    return combine(joint_similarity(err, tol), w[m])


_ID_INDEX = {f["id"]: i for i, f in enumerate(FEATURES)}


def _swap_side(fid):
    return fid.replace("left", "#").replace("right", "left").replace("#", "right")


# mirrored mode: compared feature i is joint PARTNER[i] on the user's own body
MIRROR_PARTNER = [_ID_INDEX.get(_swap_side(f["id"]), i) for i, f in enumerate(FEATURES)]


def compare_frame(user_feat, ref_feat, mirrored=False, tol=DEFAULT_TOL, weights=None):
    """
    Compares one user pose with one reference pose, joint by joint.
    mirrored=True: the user mirrors the reference, so joint ids are reported for the user's OWN
    left/right side.
    Returns dict:
        score:  0..100 or None (too few common joints)
        joints: [{id, user, ref, diff, status}]       diff = user - ref (degrees)
        worst:  {id, dir, user, ref, err} | None       dir: "low" (user < ref) or "high"
        level:  None | "warn" | "bad"
    """
    wv = FEATURE_WEIGHTS if weights is None else weights
    joints, sims, ws = [], [], []
    worst, worst_val = None, 0.0
    for i in range(N_FEATURES):
        f = FEATURES[MIRROR_PARTNER[i]] if mirrored else FEATURES[i]
        u, r = user_feat[i], ref_feat[i]
        if np.isnan(u) or np.isnan(r) or wv[i] <= 0:
            continue
        diff = float(u - r)
        err = abs(diff)
        st = status_of(err, tol)
        if st != STATUS_OK and err * float(wv[i]) > worst_val:
            worst_val = err * float(wv[i])
            worst = {"id": f["id"], "dir": "low" if diff < 0 else "high",
                     "user": round(float(u), 1), "ref": round(float(r), 1), "err": round(err, 1)}
        sims.append(float(joint_similarity(err, tol)))
        ws.append(float(wv[i]))
        joints.append({"id": f["id"], "user": round(float(u), 1), "ref": round(float(r), 1),
                       "diff": round(diff, 1), "status": st})

    if len(joints) < max(1, _min_common(wv)):
        return {"score": None, "joints": joints, "worst": None, "level": None}
    level = None if worst is None else ("bad" if worst["err"] > tol.warn else "warn")
    return {"score": round(combine(sims, ws), 1), "joints": joints, "worst": worst, "level": level}


def _cost_matrix(U, R, missing_cost=55.0, weights=None):
    """U: (n,F), R: (m,F) -> (n,m) mean weighted angle difference (the DTW cost matrix)."""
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
    cost[np.ix_(u_empty, r_empty)] = 0.0  # nobody in either frame -> free to match
    return cost


def diagonal_cost(U, R, missing_cost=55.0, weights=None):
    """
    Mean linear-diagonal cost between U (n,F) and R (m,F) using the exact same pair cost
    as `_cost_matrix`, computed directly on the max(n, m) diagonal pairs in O(max(n, m)) memory.
    """
    n, m = len(U), len(R)
    if n == 0 or m == 0:
        return None
    n_diag = max(n, m)
    ui = np.round(np.linspace(0, n - 1, n_diag)).astype(int)
    rj = np.round(np.linspace(0, m - 1, n_diag)).astype(int)
    Ud, Rd = U[ui], R[rj]
    Uv, Rv = ~np.isnan(Ud), ~np.isnan(Rd)
    U0, R0 = np.nan_to_num(Ud), np.nan_to_num(Rd)
    w = FEATURE_WEIGHTS if weights is None else weights
    both = Uv & Rv & (w[None, :] > 0)
    d = np.minimum(np.abs(U0 - R0), 90.0)
    num = np.where(both, d * w[None, :], 0.0).sum(axis=1)
    den = (both * w[None, :]).sum(axis=1)
    need = min(MIN_COMMON * 0.8, 0.8 * float(np.sum(w)))
    c = np.where(den >= need, num / np.maximum(den, 1e-6), missing_cost).astype(np.float32)
    both_empty = (Uv.sum(1) == 0) & (Rv.sum(1) == 0)
    c[both_empty] = 0.0
    return float(c.mean())


MAX_DTW_CELLS = 2_000_000  # above this (long videos) DTW runs on a subsampled grid


def dtw_align(U, R, band_ratio=0.6, weights=None):
    """
    Aligns two movement sequences with Dynamic Time Warping (Sakoe-Chiba band).
    Long videos are aligned on a subsampled grid to bound memory and time, then the path is
    expanded back to full resolution.
    Returns: path [(u_idx, r_idx), ...], mean cost along the path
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
    """Expands a subsampled path to full frame resolution (linear interpolation)."""
    su = np.array([p[0] for p in sub_path], dtype=np.float64) * s
    sr = np.array([p[1] for p in sub_path], dtype=np.float64) * s
    # reference frame for every user frame
    ui = np.arange(n)
    # several r can match one u: average them for a monotonic mapping
    uniq_u = np.unique(su)
    r_at = np.array([sr[su == u].mean() for u in uniq_u])
    r_full = np.interp(ui, uniq_u, r_at)
    r_full = np.clip(np.round(r_full), 0, m - 1).astype(int)
    r_full = np.maximum.accumulate(r_full)
    path = []
    prev_r = r_full[0]
    for u in range(n):
        r = int(r_full[u])
        for rr in range(prev_r + 1 if u > 0 else 0, r):  # include skipped reference frames in the path
            path.append((max(0, u - 1), rr))
        path.append((u, r))
        prev_r = r
    for rr in range(prev_r + 1, m):
        path.append((n - 1, rr))
    return path


def _dtw_core(U, R, band_ratio, weights):
    n, m = len(U), len(R)
    C_rows = _cost_matrix(U, R, weights=weights).tolist()
    band = max(int(max(n, m) * band_ratio), abs(n - m) + 5)
    INF = 1e12
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(1, n + 1):
        c = i * m / n
        j0 = max(1, int(c - band))
        j1 = min(m, int(c + band))
        row = C_rows[i - 1]
        prev_row = D[i - 1]
        cur_row = D[i]
        for j in range(j0, j1 + 1):
            best = prev_row[j - 1]
            v = prev_row[j]
            if v < best:
                best = v
            v = cur_row[j - 1]
            if v < best:
                best = v
            cur_row[j] = row[j - 1] + best
    # backtrack
    i, j = n, m
    path = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        d_diag, d_up, d_left = D[i - 1][j - 1], D[i - 1][j], D[i][j - 1]
        if d_diag <= d_up and d_diag <= d_left:
            i, j = i - 1, j - 1
        elif d_up <= d_left:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return path, float(D[n][m] / len(path))


def user_to_ref_map(path, n_user):
    """The matched reference frame for every user frame (median)."""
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
    Timing analysis. As in the literature (e.g. SyncUp), pose accuracy and timing are judged
    separately: for every phase, how long the user took relative to the reference is read off the
    DTW path.
    Returns: (timing score 0..100, [{ref_sec, user_sec, ratio, score}] per phase)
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


# ====================================================================== subsequence alignment / repetitions
MAX_SUBSEQ_CELLS = 700_000
MIN_REP_ROM = 0.3  # a segment only counts as a repetition if it covers at least this much of the reference's range of motion


def range_of_motion(Useg, R, weights=None):
    """
    Range-of-motion ratio (0..1): how much of each clearly moving reference angle's range
    (5th–95th percentile) the user also covers. Tends to 0 for a user who stands still;
    1 if the reference itself is a static pose.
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
    Searches the reference movement (R) inside the user sequence (U): subsequence DTW.

    Classic DTW assumes both videos contain exactly the same movement from start to end. In practice
    the user idles before/after or repeats the movement. Here the whole reference may match ANY
    segment of the user sequence; cheap, non-overlapping matches with enough motion are returned as
    separate repetitions. Each repetition is widened over neighbouring frames that resemble the
    reference's first/last pose (waiting), then aligned precisely with classic DTW.

    fps_ratio = user_fps / reference_fps
    Returns: [{"path": [(u, r), ...], "cost", "start", "end", "rom"}, ...] sorted by time;
             an empty list if nothing matches.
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
    for u0, u1, _ in segs:
        path, cost = dtw_align(U[u0:u1 + 1], R, weights=weights)
        out.append({"path": [(u + u0, r) for u, r in path], "cost": float(cost), "start": int(u0), "end": int(u1),
                    "rom": round(range_of_motion(U[u0:u1 + 1], R, weights), 3)})
    return out


def _subseq_core(U, R, weights, fps_ratio, step_pen, max_reps, min_len_ratio):
    """Returns [(u_start, u_end, cost)] sorted by time."""
    n, m = len(U), len(R)
    C = _cost_matrix(U, R, weights=weights).T.astype(np.float64)  # (m, n): row = reference frame
    # Asymmetric step pattern: every reference frame is matched exactly once (cost divided by m keeps
    # end points comparable). User frame advance per step: 0 (user faster), 1, 2 or 3 (up to 3× slower).
    # Stalling on one user frame (di=0) costs 2 steps. A larger stall penalty (6x was tried) does not
    # stop a truncated match: it lets a path that stalls early and ends before the user's error pass
    # the start and length checks below (side-bend second-person, filmed in sync: 120 reference frames
    # crammed into user frames 0-73). Truncation is handled by the ROM-adjusted ranking instead.
    pen_v, pen_s = float(step_pen) * 2.0, float(step_pen) * 0.5
    acc = np.empty((m, n), dtype=np.float64)
    acc[0] = C[0]  # free start: the movement may begin at any frame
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
    # Collect local minima first and rank by ROM-adjusted cost: a truncated half-movement that
    # stalls on a neutral pose to dodge form errors has lower raw cost but much lower ROM than
    # the full movement, and would otherwise claim the frames and block the real repetition.
    cands = []
    for i_end in range(n):
        c = float(end_cost[i_end])
        if c >= 50.0:
            continue
        if (i_end > 0 and end_cost[i_end - 1] < c) or (i_end < n - 1 and end_cost[i_end + 1] < c):
            continue  # only local minima can end a repetition
        u0, u1 = backtrack_start(i_end), i_end
        if u1 - u0 + 1 < min_len:
            continue
        rom = range_of_motion(U[u0:u1 + 1], R, weights)
        if rom < MIN_REP_ROM:
            continue  # a motionless segment (waiting) is not a repetition
        adj = c / (0.55 + 0.45 * rom)
        cands.append((adj, c, u0, u1))
    cands.sort()

    segs, taken, limit = [], np.zeros(n, dtype=bool), None
    for _, c, u0, u1 in cands:
        if len(segs) >= max_reps:
            break
        if limit is not None and c > limit:
            continue
        if taken[u1] or taken[u0:u1 + 1].mean() > 0.15:
            continue
        if limit is None:
            limit = min(45.0, max(c * 1.6, c + 6.0))
        # widen the bounds: neighbouring frames held in the reference's first/last pose belong to the
        # repetition (at most until it is as long as the reference)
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
