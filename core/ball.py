"""
Classical Image Processing + Pose Fusion: Basketball Detection & Release Arc Tracking.

Pipeline (runs only over the shot release window around peak wrist elevation):
  1. Pose-guided ROI & scale: estimate expected ball radius from performer torso length.
  2. Color-space segmentation: HSV orange/leather basketball thresholding.
  3. Morphological filtering: elliptical OPEN (denoise) + CLOSE (bridge black ball seams).
  4. Contour geometry: filter by area, radius band, circularity (4*pi*A/P^2), and fill ratio.
  5. Kinematic tracking: anchor near shooting wrist, then track upward release flight.
  6. Parabolic arc fit: least-squares x(t) = vx*t + x0, y(t) = a*t^2 + b*t + c (gravity a > 0)
     to recover the ball release angle (degrees above horizontal).

Degrades gracefully to None when no basketball is visible (e.g. shadow shooting without a ball).
"""
import cv2
import numpy as np

from core.biomechanics import _torso_length
from core.features import MIN_CONF
from core.io_utils import open_video
from core.pose_detector import KP

_NOSE, _LEAR, _REAR = KP["NOSE"], KP["LEFT_EAR"], KP["RIGHT_EAR"]
_LS, _RS = KP["LEFT_SHOULDER"], KP["RIGHT_SHOULDER"]
_LW, _RW = KP["LEFT_WRIST"], KP["RIGHT_WRIST"]
_LH, _RH = KP["LEFT_HIP"], KP["RIGHT_HIP"]

# HSV bounds for orange/leather basketballs (tolerates motion blur while rejecting blown-out white lamps)
_HSV_LO = np.array([2, 52, 40], dtype=np.uint8)
_HSV_HI = np.array([22, 255, 245], dtype=np.uint8)
_K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_K_DIL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


def _head_circle(kpts, torso):
    """Return (hx, hy, hr) exclusion circle around the player's head to prevent face/skin false positives."""
    head_pts = [kpts[i, :2] for i in range(5) if kpts[i, 2] >= MIN_CONF]
    if not head_pts:
        return None
    c = np.mean(head_pts, axis=0)
    return (float(c[0]), float(c[1]), float(0.42 * torso))


def _find_peak_wrist(motion, a, b, torso):
    """Locate the frame of peak wrist elevation above mid-shoulder and which wrist led."""
    kpts = motion.kpts[a:b + 1]
    sh_ok = (kpts[:, _LS, 2] >= MIN_CONF) & (kpts[:, _RS, 2] >= MIN_CONF)
    sh_y = np.where(sh_ok, (kpts[:, _LS, 1] + kpts[:, _RS, 1]) / 2.0, np.nan)
    lw_ok = (kpts[:, _LW, 2] >= MIN_CONF) & sh_ok
    rw_ok = (kpts[:, _RW, 2] >= MIN_CONF) & sh_ok
    lw_h = np.where(lw_ok, (sh_y - kpts[:, _LW, 1]) / torso, np.nan)
    rw_h = np.where(rw_ok, (sh_y - kpts[:, _RW, 1]) / torso, np.nan)
    best_h = np.fmax(lw_h, rw_h)
    if not np.isfinite(best_h).any():
        return None, None
    rel_t = int(np.nanargmax(best_h))
    use_right = (np.isfinite(rw_h[rel_t]) and
                 (not np.isfinite(lw_h[rel_t]) or rw_h[rel_t] >= lw_h[rel_t]))
    return a + rel_t, (_RW if use_right else _LW)


def _candidates_from_mask(crop, hsv, mask, r_min, r_max, x0=0, y0=0, head_excl=None):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < np.pi * (r_min * 0.7) ** 2:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        if not (r_min <= r <= r_max):
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 1e-3:
            continue
        circ = float(4.0 * np.pi * area / (perim * perim))
        fill = float(area / (np.pi * r * r))
        if circ < 0.36 or fill < 0.40:
            continue
        fx, fy = float(cx + x0), float(cy + y0)
        # Reject detections overlapping the player's head/face
        if head_excl is not None:
            hx, hy, hr = head_excl
            if np.hypot(fx - hx, fy - hy) < hr + 0.35 * r:
                continue
        # Reject blown-out light sources / street lamps (white hot core: V > 240, S < 50)
        # and require genuine orange/brown basketball chroma (R - B >= 30, R > G)
        bx0, by0 = max(0, int(cx - r)), max(0, int(cy - r))
        bx1, by1 = min(crop.shape[1], int(cx + r) + 1), min(crop.shape[0], int(cy + r) + 1)
        patch_hsv = hsv[by0:by1, bx0:bx1]
        patch_bgr = crop[by0:by1, bx0:bx1]
        if patch_hsv.size:
            hot_white = ((patch_hsv[:, :, 2] > 240) & (patch_hsv[:, :, 1] < 50)).mean()
            if hot_white > 0.02:
                continue
            b_m, g_m, r_m = float(patch_bgr[:, :, 0].mean()), float(patch_bgr[:, :, 1].mean()), float(patch_bgr[:, :, 2].mean())
            if not (r_m > g_m and (r_m - b_m) >= 30.0):
                continue
        out.append({
            "x": fx,
            "y": fy,
            "r": float(r),
            "circularity": round(circ, 3),
            "fill": round(fill, 3),
            "score": round(0.55 * min(1.0, circ) + 0.45 * min(1.0, fill), 3),
        })
    return out


def detect_ball_candidates(frame, r_min, r_max, roi=None, motion_mask=None, head_excl=None):
    """
    Classical IP ball detector on one BGR frame (or optional ROI (x0, y0, x1, y1)).
    Combines:
      - HSV orange-ball segmentation (rejects pale skin & blown-out white lamps)
      - Optional temporal motion mask (rejects stationary background floodlights/walls)
      - Optional head exclusion circle (rejects face/skin blobs)
      - Elliptical morphological OPEN + CLOSE + circularity & fill-ratio filtering
    Returns list of dicts: [{x, y, r, circularity, fill, score}] in full-frame pixel coords.
    """
    h, w = frame.shape[:2]
    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 - x0 < 12 or y1 - y0 < 12:
            return []
        crop = frame[y0:y1, x0:x1]
        mcrop = motion_mask[y0:y1, x0:x1] if motion_mask is not None else None
    else:
        x0, y0 = 0, 0
        crop = frame
        mcrop = motion_mask

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _HSV_LO, _HSV_HI)
    if mcrop is not None:
        mask = cv2.bitwise_and(mask, mcrop)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K_OPEN)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K_CLOSE)
    return _candidates_from_mask(crop, hsv, mask, r_min, r_max, x0, y0, head_excl)


def fit_release_arc(track, fps, peak_frame, wrist_xy_by_frame, torso):
    """
    Given tracked ball detections [(frame_i, x, y, r), ...], isolate the best post-release
    flight segment near `peak_frame` and fit a gravity-consistent parabola
    y(t) = a*t^2 + b*t + c, x(t) = vx*t + x0 to recover the release angle above horizontal.
    """
    if len(track) < 4:
        return None
    track = sorted(track, key=lambda p: p[0])

    # Split into contiguous temporal runs
    max_gap = max(3, int(round(0.25 * fps)))
    runs, cur = [], [track[0]]
    for pt in track[1:]:
        if pt[0] - cur[-1][0] <= max_gap:
            cur.append(pt)
        else:
            runs.append(cur)
            cur = [pt]
    runs.append(cur)

    win_lo = peak_frame - int(round(0.35 * fps))
    win_hi = peak_frame + int(round(0.85 * fps))
    best = None

    for run in runs:
        if len(run) < 4 or run[-1][0] < win_lo or run[0][0] > win_hi:
            continue
        # Try candidate release windows [s:e] within this run (up to 15 frames of flight)
        for s in range(0, len(run) - 3):
            if run[s][0] < win_lo:
                continue
            for e in range(s + 4, min(len(run), s + 18) + 1):
                seg = run[s:e]
                f0 = seg[0][0]
                ts = np.array([(p[0] - f0) / fps for p in seg], dtype=np.float64)
                if ts[-1] < 0.08:
                    continue
                xs = np.array([p[1] for p in seg], dtype=np.float64)
                ys = np.array([p[2] for p in seg], dtype=np.float64)
                # Must travel a real basketball flight distance (>= 0.55 torso) and launch upward
                travel = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
                if travel < 0.55 * torso or ys[min(2, len(ys) - 1)] >= ys[0] - 3.0:
                    continue
                vx, x0 = np.polyfit(ts, xs, 1)
                a, b, c = np.polyfit(ts, ys, 2)
                # Image y grows down: upward launch requires b < -40 px/s and realistic gravity (a >= -100)
                if b > -40.0 or a < -100.0:
                    continue
                y_pred = a * ts ** 2 + b * ts + c
                ss_res = float(np.sum((ys - y_pred) ** 2))
                ss_tot = float(np.sum((ys - ys.mean()) ** 2))
                if ss_tot < 25.0:
                    continue
                r2 = 1.0 - ss_res / ss_tot
                if r2 < 0.80:
                    continue
                angle_deg = float(np.degrees(np.arctan2(-b, max(abs(vx), 1e-3))))
                if not (15.0 <= angle_deg <= 84.0):
                    continue
                prox = max(0.0, 1.0 - abs(f0 - peak_frame) / max(fps, 1.0))
                rank = len(seg) * r2 + 2.5 * prox
                if best is None or rank > best[0]:
                    f_end = seg[-1][0]
                    arc = []
                    for fi in range(f0, f_end + 1):
                        t = (fi - f0) / fps
                        arc.append([int(fi), round(float(vx * t + x0), 1), round(float(a * t * t + b * t + c), 1)])
                    best = (rank, {
                        "release_frame": int(f0),
                        "end_frame": int(f_end),
                        "release_angle_deg": round(angle_deg, 1),
                        "fit_r2": round(float(r2), 3),
                        "n_points": len(seg),
                        # launch velocity at t=0 in px/s (image y grows down): direction of the release tangent
                        "launch": [round(float(vx), 1), round(float(b), 1)],
                        "arc": arc,
                    })

    return best[1] if best is not None else None


def track_basketball(video_path, motion, seg=None):
    """
    Track the basketball around the shot release window of `motion` and fit its release arc.
    Returns dict {detected: bool, release_angle_deg, release_frame, end_frame, fit_r2, launch: [vx, vy] px/s,
    r: median ball radius, view: [x, y, w, h], track: {frame_i: [x,y,r]}, arc: [[f,x,y], ...]}
    or None if no reliable ball trajectory is found.
    """
    a, b = motion.active_range() if seg is None else seg
    a, b = max(0, int(a)), min(len(motion) - 1, int(b))
    if b - a < 6:
        return None
    torso = _torso_length(motion.kpts[a:b + 1])
    if torso is None or torso < 20.0:
        return None

    peak_f, wrist_kp = _find_peak_wrist(motion, a, b, torso)
    if peak_f is None:
        return None

    r_min = max(7.0, 0.12 * torso)
    r_max = max(r_min + 8.0, 0.42 * torso)
    # Focus exclusively on the post-release flight window (above shoulders -> eliminates court paint & body)
    win_lo = max(a, peak_f - 3)
    win_hi = min(len(motion) - 1, peak_f + int(round(1.0 * motion.fps)))

    cap = open_video(video_path)
    if not cap.isOpened():
        return None

    wrist_xy = {}
    sh_y_by_f = {}
    for fi in range(win_lo, win_hi + 1):
        k = motion.kpts[fi]
        if k[wrist_kp, 2] >= MIN_CONF:
            wrist_xy[fi] = (float(k[wrist_kp, 0]), float(k[wrist_kp, 1]))
        if k[_LS, 2] >= MIN_CONF and k[_RS, 2] >= MIN_CONF:
            sh_y_by_f[fi] = float((k[_LS, 1] + k[_RS, 1]) / 2.0)

    # Fallback shoulder y from peak frame if player leaves frame while ball is in flight
    peak_sh_y = sh_y_by_f.get(peak_f)
    if peak_sh_y is None and sh_y_by_f:
        peak_sh_y = float(np.median(list(sh_y_by_f.values())))
    peak_wx = wrist_xy[peak_f][0] if peak_f in wrist_xy else motion.width / 2.0

    track = []  # [(fi, x, y, r)]
    prev = None  # (fi, x, y, vx, vy)
    gray_ring = []  # recent grayscale frames for temporal frame differencing
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, win_lo - 2))
        for fi in range(max(0, win_lo - 2), win_hi + 1):
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion_mask = None
            if len(gray_ring) >= 1:
                diff = cv2.absdiff(gray, gray_ring[-1])
                _, motion_mask = cv2.threshold(diff, 14, 255, cv2.THRESH_BINARY)
                motion_mask = cv2.dilate(motion_mask, _K_DIL)
            gray_ring.append(gray)
            if len(gray_ring) > 2:
                gray_ring.pop(0)
            if fi < win_lo:
                continue

            h_fr, w_fr = frame.shape[:2]
            # Strict upper-flight ceiling: after release the ball is ABOVE the player's head/wrists!
            head_excl = _head_circle(motion.kpts[fi], torso)
            top_body_y = sh_y_by_f.get(fi, peak_sh_y if peak_sh_y is not None else h_fr * 0.55)
            if head_excl is not None:
                top_body_y = min(top_body_y, head_excl[1] - 0.35 * torso)
            if fi in wrist_xy:
                top_body_y = min(top_body_y, wrist_xy[fi][1] - 0.20 * torso)
            y_floor = max(40.0, top_body_y)

            if prev is not None:
                dt = max(1, fi - prev[0])
                px = prev[1] + prev[3] * dt
                py = prev[2] + prev[4] * dt
                pad = max(2.8 * r_max, 1.6 * torso) * min(3.0, 1.0 + 0.35 * dt)
                roi = (px - pad, max(0.0, py - pad), px + pad, min(y_floor, py + pad))
            else:
                wx = wrist_xy[fi][0] if fi in wrist_xy else peak_wx
                # Search the upper flight sky strictly above the player's head & hands
                roi = (max(0.0, wx - 4.5 * torso), 0.0, min(float(w_fr), wx + 4.5 * torso), y_floor)

            cands = detect_ball_candidates(frame, r_min, r_max, roi=roi, motion_mask=motion_mask, head_excl=head_excl)
            if not cands:
                if prev is not None and fi - prev[0] > max(6, int(round(0.30 * motion.fps))):
                    prev = None
                continue

            best_c, best_val = None, -1e9
            for c in cands:
                if prev is not None:
                    dt = max(1, fi - prev[0])
                    px, py = prev[1] + prev[3] * dt, prev[2] + prev[4] * dt
                    dist = np.hypot(c["x"] - px, c["y"] - py) / max(torso, 1.0)
                    # Cap jump radius so a multi-frame gap cannot snap to the orange hoop rim below
                    if dist > min(2.0, 0.9 * dt):
                        continue
                    val = c["score"] - 1.0 * dist
                else:
                    wx, wy = wrist_xy.get(fi, (peak_wx, y_floor))
                    dist = np.hypot(c["x"] - wx, c["y"] - wy) / max(torso, 1.0)
                    if dist > 4.0:
                        continue
                    val = c["score"] - 0.35 * dist
                if val > best_val:
                    best_c, best_val = c, val

            if best_c is None:
                continue

            if prev is not None:
                dt = max(1, fi - prev[0])
                vx = (best_c["x"] - prev[1]) / dt
                vy = (best_c["y"] - prev[2]) / dt
                prev = (fi, best_c["x"], best_c["y"], 0.65 * vx + 0.35 * prev[3], 0.65 * vy + 0.35 * prev[4])
            else:
                prev = (fi, best_c["x"], best_c["y"], 0.0, 0.0)
            track.append((fi, round(best_c["x"], 1), round(best_c["y"], 1), round(best_c["r"], 1)))
    finally:
        cap.release()

    if len(track) < 4:
        return None

    arc_info = fit_release_arc(track, motion.fps, peak_f, wrist_xy, torso)
    if arc_info is None:
        return None
    # Keep only the validated release-flight detections so stray pre-shot blobs never render
    lo_f, hi_f = arc_info["release_frame"], arc_info["end_frame"]
    flight_track = {int(fi): [x, y, r] for fi, x, y, r in track if lo_f <= fi <= hi_f}
    r_med = float(np.median([v[2] for v in flight_track.values()])) if flight_track else r_min
    return {
        "detected": True,
        "peak_wrist_frame": int(peak_f),
        "n_tracked": len(flight_track),
        "track": flight_track,
        "release_angle_deg": arc_info["release_angle_deg"],
        "release_frame": arc_info["release_frame"],
        "fit_r2": arc_info["fit_r2"],
        "arc": arc_info["arc"],
        "end_frame": int(hi_f),
        "launch": arc_info["launch"],
        "r": round(r_med, 1),
        "view": flight_view(motion, lo_f, arc_info["arc"], flight_track, r_med),
    }


def flight_view(motion, release_frame, arc, track, r):
    """
    Source-pixel box [x, y, w, h] framing the whole flight plus the shooter at release:
    the window a static "ball flight" figure needs so nothing is cut off.
    """
    W, H = float(motion.width), float(motion.height)
    xs = [p[1] for p in arc] + [v[0] for v in track.values()]
    ys = [p[2] for p in arc] + [v[1] for v in track.values()]
    k = motion.kpts[int(np.clip(release_frame, 0, len(motion) - 1))]
    vis = k[k[:, 2] >= MIN_CONF]
    if len(vis):
        xs += list(vis[:, 0]); ys += list(vis[:, 1])
    m = 2.0 * r
    x0, x1 = max(0.0, min(xs) - m), min(W, max(xs) + m)
    y0, y1 = max(0.0, min(ys) - m), min(H, max(ys) + m)
    pad = 0.06 * max(x1 - x0, y1 - y0)
    x0, y0 = max(0.0, x0 - pad), max(0.0, y0 - pad)
    x1, y1 = min(W, x1 + pad), min(H, y1 + pad)
    return [int(x0), int(y0), int(round(x1 - x0)), int(round(y1 - y0))]


def inspect_ball_frame(frame, kpts=None):
    """
    Run the classical IP basketball pipeline on one frame and return intermediate outputs
    for the "How it works" inspector:
      - hsv_mask:   raw HSV orange/leather threshold mask (uint8 0/255)
      - morph_mask: mask after elliptical OPEN (3x3) + CLOSE (7x7) (uint8 0/255)
      - meta:       {hsv_lo, hsv_hi, hsv_pixels, morph_pixels, r_min, r_max, torso, candidates}
    """
    h, w = frame.shape[:2]
    torso = None
    head_excl = None
    if kpts is not None:
        k = np.asarray(kpts, dtype=np.float32)
        if k.shape[0] >= 13 and all(k[idx, 2] >= MIN_CONF for idx in (_LS, _RS, _LH, _RH)):
            sh = (k[_LS, :2] + k[_RS, :2]) / 2.0
            hp = (k[_LH, :2] + k[_RH, :2]) / 2.0
            t_len = float(np.linalg.norm(sh - hp))
            if t_len > 10.0:
                torso = t_len
                head_excl = _head_circle(k, torso)
    eff_torso = torso if torso is not None else float(0.22 * h)
    r_min = max(7.0, 0.12 * eff_torso)
    r_max = max(r_min + 8.0, 0.42 * eff_torso)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hsv_mask = cv2.inRange(hsv, _HSV_LO, _HSV_HI)
    morph_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN, _K_OPEN)
    morph_mask = cv2.morphologyEx(morph_mask, cv2.MORPH_CLOSE, _K_CLOSE)

    cands = _candidates_from_mask(frame, hsv, morph_mask, r_min, r_max, head_excl=head_excl)
    cands.sort(key=lambda c: c["score"], reverse=True)
    meta = {
        "hsv_lo": [int(v) for v in _HSV_LO],
        "hsv_hi": [int(v) for v in _HSV_HI],
        "hsv_pixels": int(np.count_nonzero(hsv_mask)),
        "morph_pixels": int(np.count_nonzero(morph_mask)),
        "total_pixels": int(h * w),
        "r_min": round(float(r_min), 1),
        "r_max": round(float(r_max), 1),
        "torso": round(float(torso), 1) if torso is not None else None,
        "candidates": cands[:6],
    }
    return meta, hsv_mask, morph_mask
