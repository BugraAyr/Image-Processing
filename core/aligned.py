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
                                      output_params=["-preset", "veryfast", "-movflags", "+faststart"])
    gen.send(None)
    return gen


def compute_crops(motion, aspect=PANEL_ASPECT, pad=1.5, min_frac=0.4, ball=None):
    """
    A smooth person-following crop window per frame: (T,4) int array [x, y, w, h].
    Centre is the keypoint bounding-box centre (interpolated over gaps, moving-average smoothed);
    the size is fixed for the whole video (90th percentile of body height × pad), so the zoom
    does not pump. The one exception is a tracked ball flight (`ball`, from track_basketball):
    around it the window eases out to a still view that holds both the shooter and the arc.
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
    # Size from the 95th percentile of the body extent. A person wider than a 3:4 window of the frame
    # can hold (arms spread in a landscape close-up) used to be cut at the panel edge; now the window
    # may grow past the frame height, up to the full frame width, and the area outside the frame is
    # shown as black bars (see _cut), so the whole body stays visible.
    ch = float(max(np.nanpercentile(hh[valid], 95) * pad, H * min_frac))
    ch = min(ch, max(float(H), W / aspect))
    cw = ch * aspect
    if cw > W:
        cw = float(W)
        ch = cw / aspect
    out = np.zeros((T, 4), np.int32)
    for t in range(T):
        x = int(np.clip(cx[t] - cw / 2, 0, W - cw))
        if ch <= H:
            # Leave headroom above the shooter's hands so raised arms & basketball release stay in frame
            y = int(np.clip(cy[t] - ch / 2 - ch * 0.08, 0, H - ch))
        else:
            y = int(round((H - ch) / 2))   # taller than the frame: centred, black bars above and below
        out[t] = (x, y, int(cw), int(ch))
    if ball and ball.get("arc"):
        _ease_to_flight(out, ball, W, H, aspect, motion.fps)
    return out


def _smoothstep(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def _ease_to_flight(crops, ball, W, H, aspect, fps):
    """
    In place: blend the crops into one fixed window covering the ball flight and the shooter's crops
    over it. Eases out before release (the flight is known in advance), holds still during the
    flight so the arc is read against a steady background, then eases back to following the person.
    """
    T = len(crops)
    arc = ball["arc"]
    f0, f1 = int(arc[0][0]), int(arc[-1][0])
    if f1 < 0 or f0 >= T:
        return
    ramp = max(3, int(round(0.4 * fps)))
    hold = max(2, int(round(0.3 * fps)))
    m = 2.0 * float(ball.get("r") or 10.0)
    pts = [(p[1], p[2]) for p in arc] + [(v[0], v[1]) for v in (ball.get("track") or {}).values()]
    lo, hi = max(0, f0), min(T - 1, f1 + hold)
    span = crops[lo:hi + 1]
    x0 = min(min(p[0] for p in pts) - m, float(span[:, 0].min()))
    y0 = min(min(p[1] for p in pts) - m, float(span[:, 1].min()))
    x1 = max(max(p[0] for p in pts) + m, float((span[:, 0] + span[:, 2]).max()))
    y1 = max(max(p[1] for p in pts) + m, float((span[:, 1] + span[:, 3]).max()))
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
    w, h = x1 - x0, y1 - y0
    if w / max(h, 1.0) < aspect:  # widen (centred) to the panel aspect
        nw = h * aspect
        x0 -= (nw - w) / 2
        w = nw
    else:
        nh = w / aspect
        y0 -= (nh - h) / 2
        h = nh
    if w > W:
        w, h = float(W), W / aspect
    if h > H:
        h, w = float(H), H * aspect
    x0 = float(np.clip(x0, 0, W - w))
    y0 = float(np.clip(y0, 0, H - h))
    target = np.array([x0, y0, w, h])
    for t in range(max(0, f0 - ramp), min(T, f1 + hold + ramp + 1)):
        if t < f0:
            k = _smoothstep((t - (f0 - ramp)) / ramp)
        elif t <= f1 + hold:
            k = 1.0
        else:
            k = _smoothstep(1.0 - (t - (f1 + hold)) / ramp)
        crops[t] = np.round((1 - k) * crops[t] + k * target).astype(np.int32)


def panel_size(panel_h=PANEL_H, aspect=PANEL_ASPECT):
    return int(round(panel_h * aspect)) // 2 * 2, panel_h


def _cut(frame, crop, pw, ph):
    """The crop window of `frame`, resized to the panel. Parts of the window outside the frame
    (a person wider than a 3:4 panel of the video can hold) are filled with black."""
    x, y, w, h = (int(v) for v in crop)
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 == x and y0 == y and x1 == x + w and y1 == y + h:
        sub = frame[y:y + h, x:x + w]
    else:
        sub = np.zeros((h, w, 3), np.uint8)
        if x1 > x0 and y1 > y0:
            sub[y0 - y:y1 - y, x0 - x:x1 - x] = frame[y0:y1, x0:x1]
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


def panel_xf(crop, pw):
    """Source -> panel transform of one crop as [x, y, s]: panel = (source - (x, y)) * s."""
    x, y, w, _ = crop
    return [int(x), int(y), round(pw / float(w), 5)]


def render_aligned(ref, user, u2r, out_path, panel_h=PANEL_H, progress_cb=None, should_stop=None,
                   ball_ref=None, ball_user=None):
    pw, ph = panel_size(panel_h)
    rc, uc = compute_crops(ref, ball=ball_ref), compute_crops(user, ball=ball_user)

    # reference panels, JPEG-compressed in memory (only frames referenced by u2r)
    n_ref = len(ref)
    used_ref = {int(min(max(0, j), n_ref - 1)) for j in u2r} if n_ref else set()
    ref_jpg = {}
    last_ref = -1
    cap = open_video(ref.video_path)
    try:
        for i in range(n_ref):
            if i in used_ref:
                ok, fr = cap.read()
                if not ok:
                    break
                ref_jpg[i] = cv2.imencode(".jpg", _cut(fr, rc[i], pw, ph), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
                last_ref = i
            else:
                if not cap.grab():
                    break
    finally:
        cap.release()
    if not ref_jpg:
        raise ValueError("cannot_open_video:reference")

    writer = video_writer(out_path, pw * 2, ph, user.fps)
    cap = open_video(user.video_path)
    ref_k, user_k = [], []
    ref_xf, user_xf = [], []
    decoded = {}
    try:
        n = len(user)
        for i in range(n):
            if should_stop and should_stop():
                raise Cancelled()
            ok, fr = cap.read()
            if not ok:
                break
            j = int(min(u2r[i], last_ref))
            if j not in ref_jpg:
                j = last_ref
            if j not in decoded:
                if len(decoded) > 64:
                    decoded.clear()
                decoded[j] = cv2.imdecode(ref_jpg[j], cv2.IMREAD_COLOR)
            writer.send(np.ascontiguousarray(np.hstack([decoded[j], _cut(fr, uc[i], pw, ph)])))
            ref_k.append(panel_kpts(ref.kp(j), rc[j], pw))
            user_k.append(panel_kpts(user.kp(i), uc[i], pw))
            ref_xf.append(panel_xf(rc[j], pw))
            user_xf.append(panel_xf(uc[i], pw))
            if progress_cb and i % 5 == 0:
                progress_cb(i / max(1, n))
    finally:
        cap.release()
        writer.close()

    ov = {"panel": [pw, ph], "fps": user.fps, "frames": len(user_k), "ref": ref_k, "user": user_k}
    if ball_ref or ball_user:
        # the ball geometry stays in source pixels (report["ball"]); every frame is drawn through
        # that frame's own crop, so a trail never drifts when the crop moves
        ov["xf_ref"] = ref_xf
        ov["xf_user"] = user_xf
    return ov
