"""
Live comparison, driven by the browser.

The browser owns the camera (getUserMedia) and plays the reference video. For every camera
frame it POSTs a JPEG plus the reference playback time; this module:

  1. detects the user's keypoints (on the UN-mirrored frame, so left/right labels stay correct)
  2. smooths them with a One Euro filter (no jitter at rest, no lag in fast motion)
  3. compares them against the reference frames around the current playback time — a window
     [t - lag, t + lead] allows for reaction delay — in both normal and mirrored orientation
  4. returns score, per-joint status and a debounced correction cue

The session keeps every received frame with its raw keypoints and whether it was inside a
repetition. When it ends they are written as a video plus a keypoint cache of the fast live model;
the detailed analysis then re-detects only the repetition frames with the accurate model
(core/motion.py, refine_live), so a live attempt is measured as precisely as a recorded video.
"""
import os
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

from core.aligned import video_writer
from core.comparator import compare_frame, frame_score, get_tolerance, get_weights
from core.features import compute_features, mirror_keypoints
from core.filters import KeypointSmoother
from core.motion import save_motion_cache
from core.pose_detector import KP, PoseDetector

MAX_RECORD_SEC = 120

_fast_det = None
_fast_det_lock = threading.Lock()


def _get_fast_detector():
    """Shared fast detector for live sessions (loaded and warmed once per backend)."""
    global _fast_det
    with _fast_det_lock:
        if _fast_det is None:
            _fast_det = PoseDetector(quality="fast")
            _fast_det.detect(np.zeros((480, 640, 3), np.uint8))  # warm-up once
            _fast_det.reset_tracking()
        return _fast_det


def reset_live_detector():
    """Close and drop the shared fast detector (called when the pose backend changes)."""
    global _fast_det
    with _fast_det_lock:
        if _fast_det is not None:
            _fast_det.close()
            _fast_det = None


class _EMA:
    def __init__(self, alpha):
        self.a, self.v = alpha, None

    def update(self, x):
        if x is None:
            return self.v
        self.v = x if self.v is None else self.v + self.a * (x - self.v)
        return self.v


MIN_PERSON_HEIGHT = 0.12   # fraction of the frame height; below it a detection is ignored live


def framing_hint(kpts, h, w, thr=0.35, focus="full"):
    """Camera placement guidance as a key (localized in the browser), or None when framing is fine."""
    if kpts is None:
        return "step_in"
    c = kpts[:, 2]
    seen = lambda *names: any(c[KP[n]] > thr for n in names)  # noqa: E731
    if focus != "upper":
        if not seen("LEFT_KNEE", "RIGHT_KNEE"):
            return "step_back"
        if not seen("LEFT_ANKLE", "RIGHT_ANKLE"):
            return "show_feet"
    if focus != "lower":
        if not seen("NOSE", "LEFT_EYE", "RIGHT_EYE") or not (c[KP["LEFT_SHOULDER"]] > thr and c[KP["RIGHT_SHOULDER"]] > thr):
            return "show_head"
    vis = kpts[c > thr]
    if len(vis) >= 4:
        min_h = 0.16 if focus in ("upper", "lower") else 0.25
        if (vis[:, 1].max() - vis[:, 1].min()) / max(1, h) < min_h:
            return "step_closer"
        cx = (vis[:, 0].min() + vis[:, 0].max()) / 2 / max(1, w)
        if cx < 0.18 or cx > 0.82:
            return "center"
    return None


def _flat(k):
    if k is None:
        return None
    return [int(round(v)) for x, y, c in k for v in (x, y, c * 100)]


class LiveSession:
    def __init__(self, ref, strictness="normal", focus="full", mirror="auto", lag_sec=0.8, lead_sec=0.25,
                 detector=None):
        self.ref = ref
        self.tol = get_tolerance(strictness)
        self.weights = get_weights(focus)
        self.strictness, self.focus = strictness, focus
        self.mirror_mode = mirror
        self.lag = int(lag_sec * ref.fps)
        self.lead = int(lead_sec * ref.fps)
        self.detector = detector if detector is not None else _get_fast_detector()
        self.detector.reset_tracking()
        self.smoother = KeypointSmoother()
        self.score_ema, self.ema_n, self.ema_m = _EMA(0.25), _EMA(0.1), _EMA(0.1)
        self.mirrored = mirror in ("on", True)
        self.recent = deque()
        self.shown, self.shown_level, self.shown_since = None, None, 0.0
        self.cue_seq, self.last_cue = 0, 0.0
        self.rep_scores, self.rep_issues = {}, {}
        self.frames, self.t0 = [], None   # recording: (t, jpeg bytes, raw kpts, inside a repetition)
        self.size = None
        self.ms = _EMA(0.2)
        self.started = time.time()
        self._lock = threading.Lock()

    def process(self, jpeg, ref_t, active, rep):
        with self._lock:
            return self._process_locked(jpeg, ref_t, active, rep)

    def _process_locked(self, jpeg, ref_t, active, rep):
        t_start = time.perf_counter()
        now = time.time()
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("bad_frame")
        h, w = frame.shape[:2]
        self.size = (w, h)
        with _fast_det_lock:
            raw = self.detector.detect(frame)
        if raw is not None:
            # a person this small is not the one in front of the camera (poster, someone far behind)
            vis = raw[raw[:, 2] > 0.35]
            if len(vis) < 4 or (vis[:, 1].max() - vis[:, 1].min()) < MIN_PERSON_HEIGHT * h:
                raw = None
        if active and self.t0 is None:
            self.t0 = now
        if self.t0 is not None and now - self.t0 < MAX_RECORD_SEC:
            self.frames.append((now - self.t0, jpeg, raw, bool(active)))
        kpts = self.smoother(raw, now)

        ref = self.ref
        n_ref = len(ref)
        ref_idx = int(np.clip(ref_t * ref.fps, 0, n_ref - 1))
        result = {"score": None, "joints": [], "worst": None, "level": None}
        best_j, ref_has_person = ref_idx, True
        if kpts is not None:
            fn, fm = compute_features(kpts), compute_features(mirror_keypoints(kpts))
            lo, hi = max(0, ref_idx - self.lag), min(n_ref - 1, ref_idx + self.lead)
            cands = [j for j in range(lo, hi + 1) if ref.detected[j]]
            ref_has_person = bool(cands)
            if cands:
                sn = np.array([frame_score(fn, ref.features[j], self.tol, self.weights) for j in cands])
                sm = np.array([frame_score(fm, ref.features[j], self.tol, self.weights) for j in cands])
                bn = None if np.all(np.isnan(sn)) else float(np.nanmax(sn))
                bm = None if np.all(np.isnan(sm)) else float(np.nanmax(sm))
                self.ema_n.update(bn)
                self.ema_m.update(bm)
                if self.mirror_mode == "auto" and self.ema_n.v is not None and self.ema_m.v is not None:
                    if not self.mirrored and self.ema_m.v > self.ema_n.v + 6:
                        self.mirrored = True
                    elif self.mirrored and self.ema_n.v > self.ema_m.v + 6:
                        self.mirrored = False
                arr = sm if self.mirrored else sn
                if not np.all(np.isnan(arr)):
                    best_j = cands[int(np.nanargmax(arr))]
                    result = compare_frame(fm if self.mirrored else fn, ref.features[best_j], self.mirrored,
                                           self.tol, self.weights)

        sc = self.score_ema.update(result["score"])
        if active:
            if result["score"] is not None:
                self.rep_scores.setdefault(rep, []).append(result["score"])
            elif kpts is None and ref.detected[ref_idx]:
                self.rep_scores.setdefault(rep, []).append(0.0)

        # debounce corrections: majority vote over the last 0.9 s, change at most once a second
        key = f"{result['worst']['id']}.{result['worst']['dir']}" if result["worst"] else None
        self.recent.append((now, key, result["level"]))
        while self.recent and now - self.recent[0][0] > 0.9:
            self.recent.popleft()
        votes = Counter(k for _, k, _ in self.recent)
        want, cnt = votes.most_common(1)[0]
        if want is None or cnt / len(self.recent) < 0.4:
            want = None if votes.get(None, 0) / len(self.recent) >= 0.5 else self.shown
        if want != self.shown and now - self.shown_since >= 1.0:
            self.shown = want
            self.shown_level = next((lv for _, k, lv in reversed(self.recent) if k == want), None)
            self.shown_since = now
            if active and want and now - self.last_cue >= 3.5 and (sc or 100) < 85:
                self.cue_seq += 1
                self.last_cue = now
        if active and self.shown and self.shown_level == "bad":
            iss = self.rep_issues.setdefault(rep, Counter())
            iss[self.shown] += 1

        self.ms.update((time.perf_counter() - t_start) * 1000)
        return {
            "kpts": _flat(kpts), "size": [w, h],
            "score": None if sc is None else round(sc, 1), "frame_score": result["score"],
            "joints": result["joints"], "worst": result["worst"], "level": result["level"],
            "ref_j": int(best_j), "ref_has_person": ref_has_person, "mirrored": self.mirrored,
            "hint": framing_hint(kpts, h, w, focus=self.focus),
            "cue": {"key": self.shown, "level": self.shown_level, "seq": self.cue_seq},
            "ms": round(self.ms.v or 0, 1),
        }

    def summary(self):
        with self._lock:
            reps = []
            for r in sorted(self.rep_scores):
                v = self.rep_scores[r]
                if len(v) < 3:
                    continue
                iss = self.rep_issues.get(r)
                reps.append({"index": len(reps) + 1, "score": round(float(np.mean(v)), 1),
                             "top_issue": iss.most_common(1)[0][0] if iss else None})
            allv = [x for v in self.rep_scores.values() for x in v]
            return {"reps": reps, "average": round(float(np.mean(allv)), 1) if allv else None,
                    "duration": round(time.time() - self.started, 1), "frames": len(self.frames),
                    "mirrored": self.mirrored}

    def save_recording(self, path, cache_dir):
        """Writes the received frames as a video (fps = measured frame rate) and stores the keypoints
        detected live as that video's cache. Returns the path, or None if too short."""
        with self._lock:
            frames = list(self.frames)
            size = self.size
            quality = self.detector.quality
        if len(frames) < 10 or size is None:
            return None
        dur = frames[-1][0] - frames[0][0]
        fps = float(np.clip((len(frames) - 1) / max(dur, 1e-3), 5, 60))
        w, h = size
        w2, h2 = w - w % 2, h - h % 2
        writer = video_writer(path, w2, h2, fps)
        kp, act = [], []
        try:
            for _, jpeg, raw, active in frames:
                fr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if fr.shape[1] != w or fr.shape[0] != h:
                    fr = cv2.resize(fr, (w, h))
                writer.send(np.ascontiguousarray(fr[:h2, :w2]))
                kp.append(raw if raw is not None else np.zeros((17, 3), np.float32))
                act.append(active)
        finally:
            writer.close()
        # the repetition frames are re-detected with the accurate model when the attempt is analyzed
        save_motion_cache(path, np.stack(kp), fps, w2, h2, cache_dir, quality, active=np.array(act, bool))
        return path
