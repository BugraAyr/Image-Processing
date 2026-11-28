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

_LS, _RS = KP["LEFT_SHOULDER"], KP["RIGHT_SHOULDER"]
_LW, _RW = KP["LEFT_WRIST"], KP["RIGHT_WRIST"]

# HSV bounds for indoor/outdoor orange & leather basketballs (OpenCV H in 0..179)
_HSV_LO = np.array([2, 45, 40], dtype=np.uint8)
_HSV_HI = np.array([25, 255, 255], dtype=np.uint8)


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


def detect_ball_candidates(frame, r_min, r_max, roi=None):
    """
    Classical IP ball detector on one BGR frame (or optional ROI (x0, y0, x1, y1)).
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
    else:
        x0, y0 = 0, 0
        crop = frame

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _HSV_LO, _HSV_HI)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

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
        if circ < 0.34 or fill < 0.38:
            continue
        out.append({
            "x": float(cx + x0),
            "y": float(cy + y0),
            "r": float(r),
            "circularity": round(circ, 3),
            "fill": round(fill, 3),
            "score": round(0.55 * min(1.0, circ) + 0.45 * min(1.0, fill), 3),
        })
    return out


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
                # Must move upward overall at launch
                if ys[min(2, len(ys) - 1)] >= ys[0] - 2.0:
                    continue
                vx, x0 = np.polyfit(ts, xs, 1)
                a, b, c = np.polyfit(ts, ys, 2)
                # Image y grows down: upward launch requires b < -25 px/s
                if b > -25.0 or a < -250.0:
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
                        "arc": arc,
                    })

    return best[1] if best is not None else None


def track_basketball(video_path, motion, seg=None):
    """
    Track the basketball around the shot release window of `motion` and fit its release arc.
    Returns dict {detected: bool, release_angle_deg, release_frame, fit_r2, track: {frame_i: [x,y,r]}, arc: [[f,x,y], ...]}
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

    r_min = max(5.0, 0.10 * torso)
    r_max = max(r_min + 4.0, 0.38 * torso)
    win_lo = max(a, peak_f - int(round(0.75 * motion.fps)))
    win_hi = min(b, peak_f + int(round(0.85 * motion.fps)))

    cap = open_video(video_path)
    if not cap.isOpened():
        return None

    wrist_xy = {}
    for fi in range(win_lo, win_hi + 1):
        k = motion.kpts[fi]
        if k[wrist_kp, 2] >= MIN_CONF:
            wrist_xy[fi] = (float(k[wrist_kp, 0]), float(k[wrist_kp, 1]))

    track = []  # [(fi, x, y, r)]
    prev = None  # (fi, x, y, vx, vy)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, win_lo)
        for fi in range(win_lo, win_hi + 1):
            ok, frame = cap.read()
            if not ok:
                break
            # Build search ROI around previous ball position or shooting wrist
            if prev is not None:
                dt = max(1, fi - prev[0])
                px = prev[1] + prev[3] * dt
                py = prev[2] + prev[4] * dt
                pad = max(2.2 * r_max, 0.9 * torso) * min(2.0, 1.0 + 0.2 * dt)
                roi = (px - pad, py - pad, px + pad, py + pad)
            elif fi in wrist_xy:
                wx, wy = wrist_xy[fi]
                pad = 1.6 * torso
                roi = (wx - pad, wy - 1.8 * torso, wx + pad, wy + 0.8 * torso)
            else:
                continue

            cands = detect_ball_candidates(frame, r_min, r_max, roi=roi)
            if not cands:
                if prev is not None and fi - prev[0] > max(4, int(round(0.2 * motion.fps))):
                    prev = None
                continue

            # Score candidates by continuity with previous ball or proximity to shooting wrist
            best_c, best_val = None, -1e9
            for c in cands:
                if prev is not None:
                    dt = max(1, fi - prev[0])
                    px, py = prev[1] + prev[3] * dt, prev[2] + prev[4] * dt
                    dist = np.hypot(c["x"] - px, c["y"] - py) / max(torso, 1.0)
                    if dist > 0.9 * dt:
                        continue
                    val = c["score"] - 1.2 * dist
                else:
                    wx, wy = wrist_xy[fi]
                    dist = np.hypot(c["x"] - wx, c["y"] - wy) / max(torso, 1.0)
                    if dist > 1.2:
                        continue
                    val = c["score"] - 1.0 * dist
                if val > best_val:
                    best_c, best_val = c, val

            if best_c is None:
                continue

            if prev is not None:
                dt = max(1, fi - prev[0])
                vx = (best_c["x"] - prev[1]) / dt
                vy = (best_c["y"] - prev[2]) / dt
                prev = (fi, best_c["x"], best_c["y"], 0.6 * vx + 0.4 * prev[3], 0.6 * vy + 0.4 * prev[4])
            else:
                prev = (fi, best_c["x"], best_c["y"], 0.0, 0.0)
            track.append((fi, round(best_c["x"], 1), round(best_c["y"], 1), round(best_c["r"], 1)))
    finally:
        cap.release()

    if len(track) < 4:
        return None

    arc_info = fit_release_arc(track, motion.fps, peak_f, wrist_xy, torso)
    return {
        "detected": True,
        "peak_wrist_frame": int(peak_f),
        "n_tracked": len(track),
        "track": {int(fi): [x, y, r] for fi, x, y, r in track},
        "release_angle_deg": arc_info["release_angle_deg"] if arc_info else None,
        "release_frame": arc_info["release_frame"] if arc_info else None,
        "fit_r2": arc_info["fit_r2"] if arc_info else None,
        "arc": arc_info["arc"] if arc_info else [],
    }
