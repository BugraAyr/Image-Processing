"""
Aligned side-by-side video: for every user frame i, the reference frame DTW matched to it
(u2r[i]) on the left and the user frame on the right. Each panel follows the person with a
smooth crop (auto zoom), so a distant subject still fills the panel.

Only raw pixels are written. The keypoints are transformed into panel coordinates and returned,
so the browser draws skeletons, angles and corrections as vector graphics on top.
"""
import cv2
import numpy as np

from core.io_utils import open_video
from core.motion import Cancelled

PANEL_H = 720
PANEL_ASPECT = 0.75  # width / height (3:4)


def video_writer(path, w, h, fps):
    import imageio_ffmpeg
    gen = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                      pix_fmt_out="yuv420p", quality=7, macro_block_size=2,
                                      output_params=["-movflags", "+faststart"])
    gen.send(None)
    return gen


def compute_crops(motion, aspect=PANEL_ASPECT, pad=1.5, min_frac=0.4):
    """
    A smooth person-following crop window per frame: (T,4) int array [x, y, w, h].
    Centre is the keypoint bounding-box centre (interpolated over gaps, moving-average smoothed);
    the size is fixed for the whole video (90th percentile of body height × pad), so the zoom
    does not pump.
    """
    W, H = motion.width, motion.height
    T = len(motion)
    cx, cy, hh = np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan)
    for t in range(T):
        if not motion.detected[t]:
            continue
        k = motion.kpts[t]
        v = k[k[:, 2] > 0.3]
        if len(v) < 4:
            continue
        x1, y1, x2, y2 = v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max()
        cx[t], cy[t] = (x1 + x2) / 2, (y1 + y2) / 2
        hh[t] = max(y2 - y1, (x2 - x1) / aspect)
    valid = ~np.isnan(cx)
    if not valid.any():
        ch = float(H)
        cw = min(W, ch * aspect)
        return np.tile(np.array([int((W - cw) / 2), 0, int(cw), int(cw / aspect)]), (T, 1))
    idx = np.arange(T)
    cx = np.interp(idx, idx[valid], cx[valid])
    cy = np.interp(idx, idx[valid], cy[valid])
    win = max(3, int(motion.fps * 0.5)) | 1
    ker = np.ones(win) / win
    cx = np.convolve(np.pad(cx, win // 2, mode="edge"), ker, mode="valid")
    cy = np.convolve(np.pad(cy, win // 2, mode="edge"), ker, mode="valid")
    ch = float(np.clip(np.nanpercentile(hh[valid], 90) * pad, H * min_frac, H))
    cw = ch * aspect
    if cw > W:
        cw = float(W)
        ch = cw / aspect
    out = np.zeros((T, 4), np.int32)
    for t in range(T):
        x = int(np.clip(cx[t] - cw / 2, 0, W - cw))
        # Leave headroom above the shooter's hands so raised arms & basketball release stay in frame
        y = int(np.clip(cy[t] - ch / 2 - ch * 0.08, 0, H - ch))
        out[t] = (x, y, int(cw), int(ch))
    return out


def panel_size(panel_h=PANEL_H, aspect=PANEL_ASPECT):
    return int(round(panel_h * aspect)) // 2 * 2, panel_h


def _cut(frame, crop, pw, ph):
    x, y, w, h = (int(v) for v in crop)
    sub = frame[max(0, y):y + h, max(0, x):x + w]
    if sub.shape[0] != h or sub.shape[1] != w:  # crop larger than the frame (portrait/landscape mix): pad
        pad = np.zeros((h, w, 3), np.uint8)
        pad[:sub.shape[0], :sub.shape[1]] = sub
        sub = pad
    return cv2.resize(sub, (pw, ph), interpolation=cv2.INTER_AREA)


def panel_kpts(kpts, crop, pw):
    """Keypoints -> panel pixel coordinates, flattened [x, y, conf*100, ...] ints (None if absent)."""
    if kpts is None or kpts[:, 2].max() <= 0:
        return None
    x, y, w, _ = crop
    s = pw / float(w)
    out = []
    for px, py, c in kpts:
        out += [int(round((px - x) * s)), int(round((py - y) * s)), int(round(c * 100))]
    return out


def panel_ball(pt, crop, pw):
    """Ball [x, y, r] or [x, y] -> panel coordinates [px, py, pr?] ints."""
    if pt is None:
        return None
    x, y, w, _ = crop
    s = pw / float(w)
    out = [int(round((pt[0] - x) * s)), int(round((pt[1] - y) * s))]
    if len(pt) >= 3:
        out.append(max(2, int(round(pt[2] * s))))
    return out


def render_aligned(ref, user, u2r, out_path, panel_h=PANEL_H, progress_cb=None, should_stop=None,
                   ball_ref=None, ball_user=None):
    pw, ph = panel_size(panel_h)
    rc, uc = compute_crops(ref), compute_crops(user)

    # reference panels, JPEG-compressed in memory (they are revisited in arbitrary order)
    ref_jpg = []
    cap = open_video(ref.video_path)
    try:
        for i in range(len(ref)):
            ok, fr = cap.read()
            if not ok:
                break
            ref_jpg.append(cv2.imencode(".jpg", _cut(fr, rc[i], pw, ph), [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
    finally:
        cap.release()
    if not ref_jpg:
        raise ValueError("cannot_open_video:reference")

    writer = video_writer(out_path, pw * 2, ph, user.fps)
    cap = open_video(user.video_path)
    ref_k, user_k = [], []
    ref_b, user_b = [], []
    br_track = (ball_ref or {}).get("track") or {}
    bu_track = (ball_user or {}).get("track") or {}
    decoded = {}
    try:
        n = len(user)
        for i in range(n):
            if should_stop and should_stop():
                raise Cancelled()
            ok, fr = cap.read()
            if not ok:
                break
            j = int(min(u2r[i], len(ref_jpg) - 1))
            if j not in decoded:
                if len(decoded) > 64:
                    decoded.clear()
                decoded[j] = cv2.imdecode(ref_jpg[j], cv2.IMREAD_COLOR)
            writer.send(np.ascontiguousarray(np.hstack([decoded[j], _cut(fr, uc[i], pw, ph)])))
            ref_k.append(panel_kpts(ref.kp(j), rc[j], pw))
            user_k.append(panel_kpts(user.kp(i), uc[i], pw))
            ref_b.append(panel_ball(br_track.get(j), rc[j], pw) if j in br_track else None)
            user_b.append(panel_ball(bu_track.get(i), uc[i], pw) if i in bu_track else None)
            if progress_cb and i % 5 == 0:
                progress_cb(i / max(1, n))
    finally:
        cap.release()
        writer.close()

    def _proj_arc(ball_info, crops):
        if not ball_info or not ball_info.get("arc"):
            return []
        out = []
        for fi, ax, ay in ball_info["arc"]:
            idx = int(np.clip(fi, 0, len(crops) - 1))
            px, py = panel_ball((ax, ay), crops[idx], pw)
            out.append([int(fi), px, py])
        return out

    ov = {"panel": [pw, ph], "fps": user.fps, "frames": len(user_k), "ref": ref_k, "user": user_k}
    if any(ref_b) or any(user_b):
        ov["ball_ref"] = ref_b
        ov["ball_user"] = user_b
        ov["arc_ref"] = _proj_arc(ball_ref, rc)
        ov["arc_user"] = _proj_arc(ball_user, uc)
    return ov
