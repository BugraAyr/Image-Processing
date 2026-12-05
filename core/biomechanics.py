"""
Basketball shooting biomechanics & 2D camera-viewpoint diagnostics.

All spatial distances are normalized by the performer's median torso length
(mid-shoulder to mid-hip) so every metric is invariant to camera distance and
player height.
"""
import warnings

import numpy as np

from core.features import FEATURE_INDEX, MIN_CONF
from core.pose_detector import KP

_LS, _RS = KP["LEFT_SHOULDER"], KP["RIGHT_SHOULDER"]
_LW, _RW = KP["LEFT_WRIST"], KP["RIGHT_WRIST"]
_LH, _RH = KP["LEFT_HIP"], KP["RIGHT_HIP"]


def _torso_length(kpts, min_conf=MIN_CONF):
    """Median torso length (px) over frames where both shoulders & hips are visible."""
    ok = (kpts[:, _LS, 2] >= min_conf) & (kpts[:, _RS, 2] >= min_conf) & \
         (kpts[:, _LH, 2] >= min_conf) & (kpts[:, _RH, 2] >= min_conf)
    if not ok.any():
        return None
    sh = (kpts[ok, _LS, :2] + kpts[ok, _RS, :2]) / 2.0
    hp = (kpts[ok, _LH, :2] + kpts[ok, _RH, :2]) / 2.0
    lens = np.linalg.norm(sh - hp, axis=1)
    lens = lens[lens > 5.0]
    return float(np.median(lens)) if len(lens) else None


def shooting_metrics(motion, seg=None, mirrored=False):
    """
    Extract 4 scale-invariant basketball shooting biomechanics over `seg = (start, end)`.
    Returns dict with keys: knee_load_deg, release_elbow_deg, release_height_ratio, jump_lift_ratio.
    """
    a, b = motion.active_range() if seg is None else seg
    a = max(0, int(a))
    b = min(len(motion) - 1, int(b))
    if b < a:
        return {"knee_load_deg": None, "release_elbow_deg": None,
                "release_height_ratio": None, "jump_lift_ratio": None}

    kpts = motion.kpts[a:b + 1]
    # Use unmirrored features so wrist selection (from kpts) and elbow lookup share the exact same physical arm.
    feats = motion.features[a:b + 1]
    torso = _torso_length(kpts)

    # 1. Knee-load depth: minimum mean knee angle (lower = deeper crouch)
    lk, rk = feats[:, FEATURE_INDEX["left_knee"]], feats[:, FEATURE_INDEX["right_knee"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        knee_mean = np.nanmean(np.stack([lk, rk], axis=1), axis=1)
    valid_k = knee_mean[~np.isnan(knee_mean)]
    knee_load = round(float(np.percentile(valid_k, 5)), 1) if len(valid_k) else None

    # 2 & 3. Release height & release elbow extension (using whichever wrist reaches highest)
    release_height = None
    release_elbow = None
    if torso is not None:
        sh_ok = (kpts[:, _LS, 2] >= MIN_CONF) & (kpts[:, _RS, 2] >= MIN_CONF)
        sh_y = np.where(sh_ok, (kpts[:, _LS, 1] + kpts[:, _RS, 1]) / 2.0, np.nan)

        lw_ok = (kpts[:, _LW, 2] >= MIN_CONF) & sh_ok
        rw_ok = (kpts[:, _RW, 2] >= MIN_CONF) & sh_ok
        # image y grows downwards, so higher wrist = larger (sh_y - wrist_y)
        lw_h = np.where(lw_ok, (sh_y - kpts[:, _LW, 1]) / torso, np.nan)
        rw_h = np.where(rw_ok, (sh_y - kpts[:, _RW, 1]) / torso, np.nan)

        best_h = np.fmax(lw_h, rw_h)
        if np.isfinite(best_h).any():
            peak_t = int(np.nanargmax(best_h))
            release_height = round(float(best_h[peak_t]), 2)
            # pick shooting-arm elbow around peak release (±3 frames)
            use_right = (np.isfinite(rw_h[peak_t]) and
                         (not np.isfinite(lw_h[peak_t]) or rw_h[peak_t] >= lw_h[peak_t]))
            el_key = "right_elbow" if use_right else "left_elbow"
            lo, hi = max(0, peak_t - 3), min(len(feats), peak_t + 4)
            el_win = feats[lo:hi, FEATURE_INDEX[el_key]]
            el_win = el_win[~np.isnan(el_win)]
            if len(el_win):
                release_elbow = round(float(np.max(el_win)), 1)

    # 4. Vertical jump lift: hip elevation relative to ground baseline (85th pct y - 5th pct y) / torso
    jump_lift = None
    if torso is not None:
        hp_ok = (kpts[:, _LH, 2] >= MIN_CONF) & (kpts[:, _RH, 2] >= MIN_CONF)
        if hp_ok.sum() >= 5:
            hip_y = (kpts[hp_ok, _LH, 1] + kpts[hp_ok, _RH, 1]) / 2.0
            lift = (float(np.percentile(hip_y, 85)) - float(np.percentile(hip_y, 5))) / torso
            jump_lift = round(max(0.0, lift), 2)

    return {
        "knee_load_deg": knee_load,
        "release_elbow_deg": release_elbow,
        "release_height_ratio": release_height,
        "jump_lift_ratio": jump_lift,
    }


def compare_biomechanics(ref_motion, user_motion, ref_seg=None, user_seg=None, mirrored=False):
    """Compare user vs. reference basketball shooting biomechanics."""
    rm = shooting_metrics(ref_motion, seg=ref_seg, mirrored=False)
    um = shooting_metrics(user_motion, seg=user_seg, mirrored=mirrored)

    specs = [
        ("knee_load", "knee_load_deg", "°", 12.0, 24.0),
        ("release_elbow", "release_elbow_deg", "°", 12.0, 24.0),
        ("release_height", "release_height_ratio", "×", 0.22, 0.45),
        ("jump_lift", "jump_lift_ratio", "×", 0.20, 0.40),
    ]
    rows = []
    for key, field, unit, ok_tol, warn_tol in specs:
        u, r = um[field], rm[field]
        if u is None and r is None:
            continue
        diff = round(u - r, 2) if (u is not None and r is not None) else None
        if diff is None:
            status = "na"
        elif abs(diff) <= ok_tol:
            status = "ok"
        elif abs(diff) <= warn_tol:
            status = "warn"
        else:
            status = "bad"
        rows.append({"key": key, "user": u, "ref": r, "unit": unit, "diff": diff, "status": status})
    return rows


FACING_AGREE = 0.75   # share of frames that must agree on the shoulder order to call a facing


def _viewpoint_profile(motion, seg=None):
    """
    Estimate camera viewpoint from shoulder-width / torso-length ratio and
    signed shoulder x-order (front vs. back facing).
    """
    a, b = motion.active_range() if seg is None else seg
    a, b = max(0, int(a)), min(len(motion) - 1, int(b))
    kpts = motion.kpts[a:b + 1]
    ok = (kpts[:, _LS, 2] >= MIN_CONF) & (kpts[:, _RS, 2] >= MIN_CONF) & \
         (kpts[:, _LH, 2] >= MIN_CONF) & (kpts[:, _RH, 2] >= MIN_CONF)
    if ok.sum() < 4:
        return None
    ls, rs = kpts[ok, _LS, :2], kpts[ok, _RS, :2]
    sh = (ls + rs) / 2.0
    hp = (kpts[ok, _LH, :2] + kpts[ok, _RH, :2]) / 2.0
    torso = np.linalg.norm(sh - hp, axis=1)
    good = torso > 5.0
    if good.sum() < 4:
        return None
    dx = (ls[good, 0] - rs[good, 0]) / torso[good]
    # The aspect is measured on the most upright frames only (torso length in its top 40 %): bending
    # forward shortens the torso in a front view (a squat, a bow), which would otherwise read as a
    # different camera angle.
    tg = torso[good]
    upright = tg >= np.percentile(tg, 60)
    aspect = float(np.median(np.abs(dx[upright]))) if upright.sum() >= 3 else float(np.median(np.abs(dx)))
    # Front-facing in image coords: person's left shoulder is to the right of right shoulder (dx > 0).
    # Only a consistent shoulder order counts: a player who turns through the movement (shoulder order
    # flipping between frames) has no single facing, and the median of the signed value would be a
    # coin flip near zero.
    agree = float(max(np.mean(dx > 0), np.mean(dx < 0)))
    if aspect < 0.30:
        facing = "side"
    elif agree < FACING_AGREE:
        facing = "turning"
    else:
        facing = "front" if np.mean(dx > 0) >= FACING_AGREE else "back"
    return {"aspect": round(aspect, 2), "facing": facing, "agree": round(agree, 2)}


def viewpoint_check(ref_motion, user_motion, ref_seg=None, user_seg=None):
    """
    Detect 2D camera viewpoint mismatch between reference and user videos.
    Flags:
      - 'facing_opposite': one is filmed from front and the other from behind
      - 'angle_diff': substantial frontal-vs-profile aspect difference (|Δaspect| >= 0.28)
    """
    rp = _viewpoint_profile(ref_motion, ref_seg)
    up = _viewpoint_profile(user_motion, user_seg)
    if rp is None or up is None:
        return {"mismatch": False, "reason": None, "ref": rp, "user": up, "aspect_diff": None}

    aspect_diff = round(abs(rp["aspect"] - up["aspect"]), 2)
    if {rp["facing"], up["facing"]} == {"front", "back"}:
        return {"mismatch": True, "reason": "facing_opposite", "ref": rp, "user": up, "aspect_diff": aspect_diff}
    if aspect_diff >= 0.28:
        return {"mismatch": True, "reason": "angle_diff", "ref": rp, "user": up, "aspect_diff": aspect_diff}
    return {"mismatch": False, "reason": None, "ref": rp, "user": up, "aspect_diff": aspect_diff}


def key_shot_moments(user_motion, u2r, user_seg, frame_scores=None):
    """
    Identify 4 canonical basketball shooting moments inside `user_seg = (start, end)`:
      1. load           — deepest knee bend in the preparation phase
      2. set_point      — ball rising past shoulders between load and release
      3. release        — peak wrist elevation above mid-shoulder
      4. follow_through — ~0.2s after release (arm extension hold)
    Returns list of dicts: [{key, user_i, ref_i, score}, ...] in chronological order.
    """
    a, b = int(user_seg[0]), int(user_seg[1])
    a = max(0, a)
    b = min(len(user_motion) - 1, b)
    if b - a < 4:
        return []

    kpts = user_motion.kpts[a:b + 1]
    feats = user_motion.features[a:b + 1]
    n = b - a + 1

    # 3. Release: peak wrist elevation above mid-shoulder
    sh_ok = (kpts[:, _LS, 2] >= MIN_CONF) & (kpts[:, _RS, 2] >= MIN_CONF)
    sh_y = np.where(sh_ok, (kpts[:, _LS, 1] + kpts[:, _RS, 1]) / 2.0, np.nan)
    lw_y = np.where((kpts[:, _LW, 2] >= MIN_CONF) & sh_ok, sh_y - kpts[:, _LW, 1], np.nan)
    rw_y = np.where((kpts[:, _RW, 2] >= MIN_CONF) & sh_ok, sh_y - kpts[:, _RW, 1], np.nan)
    best_w = np.fmax(lw_y, rw_y)
    rel_off = int(np.nanargmax(best_w)) if np.isfinite(best_w).any() else int(round(0.70 * (n - 1)))
    rel_off = max(2, min(n - 1, rel_off))

    # 1. Load: minimum knee angle before release (within [0 .. rel_off])
    lk, rk = feats[:rel_off + 1, FEATURE_INDEX["left_knee"]], feats[:rel_off + 1, FEATURE_INDEX["right_knee"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        knee_mean = np.nanmean(np.stack([lk, rk], axis=1), axis=1)
    if np.isfinite(knee_mean).any():
        load_off = int(np.nanargmin(knee_mean))
    else:
        load_off = int(round(0.25 * rel_off))
    load_off = max(0, min(rel_off - 2 if rel_off >= 2 else 0, load_off))

    # 2. Set point: midpoint between load and release
    set_off = max(load_off + 1, min(rel_off - 1, (load_off + rel_off) // 2)) if rel_off - load_off >= 2 else load_off

    # 4. Follow-through: ~0.20s after release, clamped to end of rep
    ft_off = min(n - 1, rel_off + max(2, int(round(0.20 * user_motion.fps))))

    out = []
    for key, off in (("load", load_off), ("set_point", set_off), ("release", rel_off), ("follow_through", ft_off)):
        ui = a + int(off)
        ri = int(u2r[ui]) if ui < len(u2r) else 0
        sc = None
        if frame_scores is not None and ui < len(frame_scores):
            sc = frame_scores[ui]
        out.append({"key": key, "user_i": ui, "ref_i": ri, "score": sc})
    return out
