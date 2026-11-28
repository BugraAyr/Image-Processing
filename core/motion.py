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

from core.features import select_subject, sequence_features, smooth_keypoints
from core.io_utils import atomic_save_npz, open_video
from core.pose_detector import PoseDetector

CACHE_VERSION = 7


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
    key = f"{os.path.abspath(video_path)}|{st.st_size}|{int(st.st_mtime)}|v{CACHE_VERSION}|{quality}"
    h = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
    stem = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(cache_dir, f"{stem}_{h}.npz")


def save_motion_cache(video_path, kpts, fps, w, h, cache_dir, quality="accurate"):
    """Store keypoints that were computed elsewhere (e.g. during a live session) as the video's cache."""
    os.makedirs(cache_dir, exist_ok=True)
    atomic_save_npz(cache_path(video_path, cache_dir, quality), kpts=np.asarray(kpts, np.float32), fps=fps, w=w, h=h)


def extract_motion(video_path, detector=None, cache_dir="cache", progress_cb=None, use_cache=True,
                   should_stop=None):
    """
    Runs pose detection on every frame.
    progress_cb(fraction, info) with info = {frame, total, ms_per_frame, cached};
    should_stop() returning True cancels.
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
        try:
            with np.load(cpath_used) as d:
                m = Motion(video_path, d["kpts"], float(d["fps"]), int(d["w"]), int(d["h"]))
            if progress_cb:
                progress_cb(1.0, {"frame": len(m), "total": len(m), "ms_per_frame": None, "cached": True})
            return m
        except Exception:
            try:  # corrupt / half-written cache: recompute
                os.remove(cpath_used)
            except OSError:
                pass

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
