"""
A video's motion: the main person's skeleton in every frame plus the derived angle features.
Results are cached in cache/ (keyed by path, size, mtime and model), so a reference video is
analysed once and loads instantly afterwards.
"""
import hashlib
import os
import time

import cv2
import numpy as np

from core.features import select_subject, sequence_features, short_gaps, smooth_keypoints
from core.io_utils import atomic_save_npz, open_video
from core.pose_detector import PoseDetector, backend_tag

CACHE_VERSION = 10  # v10: a collapsed pose is detected again in a crop around the person
REFINE_MARGIN_SEC = 0.3   # re-detected around each live repetition as well


class Cancelled(Exception):
    """The user cancelled the operation."""


class Motion:
    def __init__(self, video_path, kpts, fps, width, height):
        self.video_path = video_path
        kpts = np.asarray(kpts, np.float32)   # detector output, (T,17,3); conf = 0 where nobody was detected
        self.fps = float(fps) or 30.0
        self.width, self.height = int(width), int(height)
        found = kpts[:, :, 2].max(axis=1) > 0
        # drop detections that are not the performer (backboard logo, hoop, fence after they leave)
        self.detected = select_subject(kpts, found, self.fps)
        self.rejected = found & ~self.detected
        self.kpts_raw = np.where(self.detected[:, None, None], kpts, 0).astype(np.float32)
        # zero-lag smoothed trajectories: what is drawn and what the angles are computed from
        self.kpts = smooth_keypoints(self.kpts_raw, self.detected, self.fps)
        # a detection gap of a few frames inside the performance is bridged by the smoothing (drawn and
        # judged from the frames on either side) instead of the skeleton vanishing for a moment
        self.detected = self.detected | short_gaps(self.detected, self.fps)
        self.features_raw, self.features, self.unreliable = sequence_features(
            self.kpts_raw, self.detected, self.fps, smoothed=self.kpts)
        self._mirrored = None
        self._mirrored_raw = None

    def mirrored_features(self):
        """Features and unreliability mask of the left/right-mirrored person."""
        if self._mirrored is None:
            raw, f, m = sequence_features(self.kpts_raw, self.detected, self.fps, mirror=True, smoothed=self.kpts)
            self._mirrored = (f, m)
            self._mirrored_raw = raw
        return self._mirrored

    def mirrored_raw_features(self):
        """Raw (unsmoothed) angle features of the left/right-mirrored person."""
        self.mirrored_features()
        return self._mirrored_raw

    def __len__(self):
        return len(self.kpts)

    @property
    def duration(self):
        return len(self) / self.fps

    def kp(self, i):
        i = int(np.clip(i, 0, len(self) - 1))
        return self.kpts[i] if self.detected[i] else None

    def active_range(self):
        """First and last frame in which the person is visible."""
        idx = np.where(self.detected)[0]
        if len(idx) == 0:
            return 0, max(0, len(self) - 1)
        return int(idx[0]), int(idx[-1])


def cache_path(video_path, cache_dir, quality="accurate"):
    st = os.stat(video_path)
    key = f"{os.path.abspath(video_path)}|{st.st_size}|{int(st.st_mtime)}|v{CACHE_VERSION}|{quality}|{backend_tag()}"
    h = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
    stem = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(cache_dir, f"{stem}_{h}.npz")


def save_motion_cache(video_path, kpts, fps, w, h, cache_dir, quality="accurate", active=None):
    """Store keypoints that were computed elsewhere (e.g. during a live session) as the video's cache.
    `active`: per frame, inside a repetition (live recordings), for refine_live."""
    os.makedirs(cache_dir, exist_ok=True)
    extra = {} if active is None else {"active": np.asarray(active, bool)}
    atomic_save_npz(cache_path(video_path, cache_dir, quality), kpts=np.asarray(kpts, np.float32), fps=fps, w=w, h=h,
                    **extra)


def refine_live_fn(video_path, kpts, active, fps, detector=None, progress_cb=None, should_stop=None):
    """
    Re-detects the frames of a live recording that matter (the repetitions, ±REFINE_MARGIN_SEC) with
    the accurate model; the other frames keep the fast live keypoints. The live model is fast enough
    for the camera but less precise; the accurate one (~10 fps on a laptop CPU) is not fast enough live,
    so it runs here, once, on the part of the recording that is compared.
    """
    kpts = np.array(kpts, np.float32, copy=True)
    T = len(kpts)
    want = np.ones(T, bool) if active is None else np.asarray(active, bool)[:T]
    m = int(round(REFINE_MARGIN_SEC * fps))
    if m and want.any():
        idx = np.where(want)[0]
        for i in idx:
            want[max(0, i - m):i + m + 1] = True
    total = int(want.sum())
    if total == 0:
        return kpts
    det = detector() if callable(detector) else (detector or PoseDetector(quality="accurate"))
    cap = open_video(video_path)
    done, t_det, prev = 0, 0.0, False
    try:
        for i in range(T):
            if should_stop and should_stop():
                raise Cancelled()
            if want[i]:
                ok, frame = cap.read()
                if not ok:
                    break
                if not prev:
                    det.reset_tracking()          # each window starts without a stale track
                t0 = time.perf_counter()
                k = det.detect(frame)
                t_det += time.perf_counter() - t0
                kpts[i] = k if k is not None else 0.0
                done += 1
                if progress_cb and done % 3 == 0:
                    progress_cb(min(0.999, done / total), {"frame": done, "total": total,
                                                          "ms_per_frame": round(1000 * t_det / done, 1),
                                                          "cached": False})
            elif not cap.grab():
                break
            prev = want[i]
    finally:
        cap.release()
    if progress_cb:
        progress_cb(1.0, {"frame": done, "total": total,
                          "ms_per_frame": round(1000 * t_det / max(done, 1), 1), "cached": False})
    return kpts


def extract_motion(video_path, detector=None, cache_dir="cache", progress_cb=None, use_cache=True,
                   should_stop=None, refine_live=False):
    """
    Runs pose detection on every frame.
    progress_cb(fraction, info) with info = {frame, total, ms_per_frame, cached};
    should_stop() returning True cancels.
    refine_live: a live recording that only has the fast live keypoints gets its repetition frames
    re-detected with the accurate model (once; the result is cached as the accurate cache).
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    os.makedirs(cache_dir, exist_ok=True)
    quality = "accurate" if callable(detector) else getattr(detector, "quality", "accurate")
    cpath = cache_path(video_path, cache_dir, quality)
    # a live recording carries the keypoints found during the session (fast model): reuse them
    live_path = cache_path(video_path, cache_dir, "fast")
    hit = cpath if os.path.exists(cpath) else live_path if os.path.exists(live_path) else None
    if use_cache and hit:
        cpath_used = hit
        loaded = None
        try:
            with np.load(cpath_used) as d:
                loaded = (d["kpts"], float(d["fps"]), int(d["w"]), int(d["h"]),
                          d["active"] if "active" in d.files else None)
            m = Motion(video_path, *loaded[:4])
        except Exception:
            loaded = None
            try:  # corrupt / half-written cache: recompute
                os.remove(cpath_used)
            except OSError:
                pass
        if loaded is not None:
            if refine_live and quality == "accurate" and cpath_used == live_path and cpath != live_path:
                # outside the try: a cancel here must not delete the live keypoints
                kp, fps0, w0, h0, active = loaded
                kp = refine_live_fn(video_path, kp, active, fps0, detector, progress_cb, should_stop)
                atomic_save_npz(cpath, kpts=kp, fps=fps0, w=w0, h=h0)
                return Motion(video_path, kp, fps0, w0, h0)
            if progress_cb:
                progress_cb(1.0, {"frame": len(m), "total": len(m), "ms_per_frame": None, "cached": True})
            return m

    cap = open_video(video_path)
    if not cap.isOpened():
        raise ValueError(f"cannot_open_video:{os.path.basename(video_path)}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1.0 <= fps <= 240.0):
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    det = detector() if callable(detector) else (detector or PoseDetector(quality="accurate"))
    det.reset_tracking()
    kpts_list = []
    i = 0
    t_det = 0.0
    try:
        while True:
            if should_stop and should_stop():
                raise Cancelled()
            ok, frame = cap.read()
            if not ok:
                break
            if i == 0:  # rotated videos: the real frame size can differ from the metadata
                h, w = frame.shape[:2]
            t0 = time.perf_counter()
            k = det.detect(frame)
            t_det += time.perf_counter() - t0
            kpts_list.append(k if k is not None else np.zeros((17, 3), np.float32))
            i += 1
            if progress_cb and i % 3 == 0:
                progress_cb(min(0.999, i / max(total, i + 1)),
                            {"frame": i, "total": max(total, i), "ms_per_frame": round(1000 * t_det / i, 1),
                             "cached": False})
    finally:
        cap.release()

    if not kpts_list:
        raise ValueError(f"no_frames:{os.path.basename(video_path)}")
    kpts = np.stack(kpts_list)
    atomic_save_npz(cpath, kpts=kpts, fps=fps, w=w, h=h)
    if progress_cb:
        progress_cb(1.0, {"frame": i, "total": i, "ms_per_frame": round(1000 * t_det / max(i, 1), 1), "cached": False})
    return Motion(video_path, kpts, fps, w, h)
