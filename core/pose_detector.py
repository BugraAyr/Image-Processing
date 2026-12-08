import os
import time
import urllib.request

import cv2
import numpy as np

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COCO_KEYPOINTS = [
    "NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE",
]
KP = {name: i for i, name in enumerate(COCO_KEYPOINTS)}

SKELETON_PAIRS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


# Pose backend: MediaPipe Pose Landmarker (default, 33 landmarks) or Ultralytics YOLOv8-Pose (17).
# Choose with the environment variable POSE_BACKEND=mediapipe|yolo. The rest of the program works on
# the 17 COCO body points either way; MediaPipe's 33 landmarks are mapped onto them (MP_TO_COCO).
# Choose with POSE_BACKEND=mediapipe|yolo, or in the app's settings (saved in cache/settings.json and
# switched at run time with set_backend); the environment variable wins.
import importlib.util
import json as _json

BACKENDS = ("mediapipe", "yolo")
_SETTINGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "settings.json")


def available_backends():
    """The backends whose package is installed."""
    mods = {"mediapipe": "mediapipe", "yolo": "ultralytics"}
    return [b for b in BACKENDS if importlib.util.find_spec(mods[b]) is not None]


def _initial_backend():
    want = os.environ.get("POSE_BACKEND", "").strip().lower()
    if not want:
        try:
            with open(_SETTINGS, encoding="utf-8") as fh:
                want = str(_json.load(fh).get("backend", "")).lower()
        except (OSError, ValueError):
            want = ""
    want = want if want in BACKENDS else "mediapipe"
    have = available_backends()
    if want not in have and have:
        print(f"[PoseDetector] {want} is not installed; using {have[0]}.")
        want = have[0]
    return want


BACKEND = _initial_backend()

# fast: live camera (speed first); accurate: recorded video, detected once and cached
YOLO_FILES = {"fast": "yolov8n-pose.pt", "accurate": "yolov8m-pose.pt"}
YOLO_NAMES = {"fast": "YOLOv8n-pose", "accurate": "YOLOv8m-pose"}
MP_FILES = {"fast": "pose_landmarker_full.task", "accurate": "pose_landmarker_heavy.task"}
MP_NAMES = {"fast": "MediaPipe Pose Landmarker (full)", "accurate": "MediaPipe Pose Landmarker (heavy)"}
MP_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/{name}/float16/latest/{name}.task"
MODEL_FILES = MP_FILES if BACKEND == "mediapipe" else YOLO_FILES
MODEL_NAMES = MP_NAMES if BACKEND == "mediapipe" else YOLO_NAMES
# network input of the person detector: MediaPipe's BlazePose detector 224×224, YOLOv8 640×640
INPUT_SIZE = 224 if BACKEND == "mediapipe" else 640


def set_backend(name, save=True):
    """Switch the pose backend for detectors created from now on; returns the backend in use.
    Cached keypoints are per backend (backend_tag in the cache key), so nothing stale is reused."""
    global BACKEND, MODEL_FILES, MODEL_NAMES, INPUT_SIZE
    name = (name or "").lower()
    if name not in available_backends():
        raise ValueError(f"pose backend not available: {name}")
    BACKEND = name
    MODEL_FILES = MP_FILES if name == "mediapipe" else YOLO_FILES
    MODEL_NAMES = MP_NAMES if name == "mediapipe" else YOLO_NAMES
    INPUT_SIZE = 224 if name == "mediapipe" else 640
    if save:
        try:
            os.makedirs(os.path.dirname(_SETTINGS), exist_ok=True)
            with open(_SETTINGS, "w", encoding="utf-8") as fh:
                _json.dump({"backend": name}, fh)
        except OSError:
            pass
    return BACKEND

# MediaPipe landmark index for each COCO keypoint (nose, eyes, ears, shoulders ... ankles)
MP_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
MP_NUM_POSES = 3   # several people may be in the frame; the main person is chosen below
# a pose whose box is smaller than this share of the person's box a moment ago has collapsed (all
# points on a small part of the body): it is detected again in a crop around the person
COLLAPSED = 0.6
_ARM_PAIRS = [(5, 6), (7, 8), (9, 10)]
_LEG_PAIRS = [(11, 12), (13, 14), (15, 16)]


def backend_tag():
    """Short id of the active backend, part of the keypoint cache key."""
    return "mp" if BACKEND == "mediapipe" else "yolo"


def ensure_mp_model(path):
    """Download a MediaPipe .task model next to the project on first use (≈10–30 MB)."""
    if os.path.isfile(path) and os.path.getsize(path) > 1_000_000:
        return path
    name = os.path.splitext(os.path.basename(path))[0]
    url = MP_URL.format(name=name)
    print(f"[PoseDetector] downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; course-project)"})
    with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as fh:
        fh.write(r.read())
    os.replace(path + ".part", path)
    return path


def _read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


class _MediaPipeModel:
    """MediaPipe Pose Landmarker in IMAGE mode (each frame on its own, so any frame can be inspected)."""

    def __init__(self, model_path, max_poses=MP_NUM_POSES):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            # the model is read here and handed over as bytes: MediaPipe's own file opening fails on
            # Windows for a path with non-ASCII characters (e.g. "Masaüstü")
            base_options=BaseOptions(model_asset_buffer=_read_bytes(ensure_mp_model(model_path))),
            running_mode=vision.RunningMode.IMAGE, num_poses=max_poses,
            min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4, min_tracking_confidence=0.4)
        self._lm = vision.PoseLandmarker.create_from_options(opts)
        # close before interpreter shutdown: MediaPipe's own __del__ fails noisily once modules are gone
        import atexit
        atexit.register(self.close)

    def __call__(self, img):
        """(N,17,3) COCO-ordered [x_px, y_px, visibility], (N,33,3) all landmarks; (None, None) if nobody."""
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self._lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        self.last_full_all = None
        if not res.pose_landmarks:
            return None, None
        # confidence = min(visibility, presence); a landmark outside the image is a guess (MediaPipe
        # still returns a confident position for a body part the camera has panned away from), so it
        # counts as not visible
        def conf(p):
            v = 1.0 if p.visibility is None else p.visibility
            pr = 1.0 if getattr(p, "presence", None) is None else p.presence
            inside = -0.02 <= p.x <= 1.02 and -0.02 <= p.y <= 1.02
            return min(v, pr) if inside else 0.0
        full = np.array([[[p.x * w, p.y * h, conf(p)] for p in pose] for pose in res.pose_landmarks], np.float32)
        self.last_full_all = full
        return full[:, MP_TO_COCO], full

    def close(self):
        lm, self._lm = getattr(self, "_lm", None), None
        if lm is not None:
            try:
                lm.close()
            except Exception:
                pass
            lm.close = lambda *a, **k: None   # MediaPipe's __del__ calls close() again at shutdown


def pick_device():
    """CUDA GPU if available. Apple MPS is deliberately not used: it produced wrong keypoints
    with the pose models in our tests, so Macs run on CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return 0
    except Exception:
        pass
    return "cpu"


class PoseDetector:
    """
    Person keypoint detection (MediaPipe Pose Landmarker or YOLOv8-Pose, see BACKEND) with three
    post-processing steps:

    1. Main-person selection: with several people in the frame, keep the largest / the one
       closest to the previous frame's subject (ignores spectators in the background).
    2. Crop refinement: in high-resolution video a small person loses detail when the image is
       downscaled to the 640 px network input, so the region around the person is cropped and
       inferred a second time (≈40% lower keypoint error in our measurements).
    3. Left/right swap repair: the model occasionally swaps left and right limbs for a frame;
       consistency with the previous frame is used to swap them back.

    detect(frame, trace=True) additionally returns every intermediate result, which the
    "How it works" view renders.
    """

    # class-level defaults, so a detector built without __init__ (tests) still works
    backend = BACKEND
    last_full = None
    _full_all = None
    _prev_box = None

    def __init__(self, model_path=None, conf_threshold=0.35, device=None, quality="accurate", refine=True,
                 backend=None):
        self.backend = (backend or BACKEND).lower()
        files = MP_FILES if self.backend == "mediapipe" else YOLO_FILES
        self.quality = quality if quality in files else "fast"
        model_path = model_path or files[self.quality]
        # always use the model file inside the project, whatever the working directory
        if not os.path.isabs(model_path):
            cand = os.path.join(_PROJECT_DIR, model_path)
            if os.path.exists(cand) or not os.path.exists(model_path):
                model_path = cand  # if missing, it is downloaded here
        try:
            self.model = self._load(model_path)
        except Exception as e:
            if self.quality == "fast":
                raise
            print(f"[PoseDetector] could not load '{os.path.basename(model_path)}' ({e}); falling back to the fast model.")
            self.quality = "fast"
            self.model = self._load(os.path.join(_PROJECT_DIR, files["fast"]))
        self.last_full = None   # MediaPipe: all 33 landmarks of the chosen person in the last frame
        self.conf_threshold = conf_threshold
        self.device = device if device is not None else pick_device()
        self.refine = refine
        self.imgsz = 640
        self._prev_center = None
        self._prev_kpts = None
        self._prev_box = None
        self._prev_gap = 0
        self._full_all = None

    def reset_tracking(self):
        self._prev_center = None
        self._prev_kpts = None
        self._prev_box = None
        self._prev_gap = 0

    def _load(self, model_path):
        if self.backend == "mediapipe":
            return _MediaPipeModel(model_path)
        from ultralytics import YOLO
        return YOLO(model_path)

    # ------------------------------------------------------------------ internals
    def _infer(self, img):
        if self.backend == "mediapipe":
            kpts_all, self._full_all = self.model(img)
            return kpts_all, None
        results = self.model(img, verbose=False, conf=0.25, device=self.device, imgsz=self.imgsz)
        if not results or results[0].keypoints is None or len(results[0].keypoints) == 0:
            return None, None
        res = results[0]
        kpts_all = res.keypoints.data.cpu().numpy()  # (N,17,3)
        if kpts_all.ndim != 3 or kpts_all.shape[1] != 17:
            return None, None
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else None
        return kpts_all, boxes

    @staticmethod
    def _box(k, boxes, i):
        if boxes is not None and i < len(boxes):
            return boxes[i]
        vis = k[k[:, 2] > 0.3]
        if len(vis) == 0:
            return None
        return np.array([vis[:, 0].min(), vis[:, 1].min(), vis[:, 0].max(), vis[:, 1].max()])

    def _fix_side_swaps(self, k):
        """Swap arm/leg labels back if they flipped relative to the previous frame."""
        p = self._prev_kpts
        if p is None or self._prev_gap > 3:
            return k
        sh = (p[5, :2] + p[6, :2]) / 2
        hp = (p[11, :2] + p[12, :2]) / 2
        torso = float(np.linalg.norm(sh - hp))
        if torso < 5 or min(p[5, 2], p[6, 2], p[11, 2], p[12, 2]) < self.conf_threshold:
            return k
        for pairs in (_ARM_PAIRS, _LEG_PAIRS):
            idx = [i for pr in pairs for i in pr]
            swp = [j for pr in pairs for j in (pr[1], pr[0])]
            ok = (k[idx, 2] > self.conf_threshold) & (p[idx, 2] > self.conf_threshold) & \
                 (k[swp, 2] > self.conf_threshold)
            if ok.sum() < 4:
                continue
            d_same = np.linalg.norm(k[idx, :2] - p[idx, :2], axis=1)[ok].mean() / torso
            d_swap = np.linalg.norm(k[swp, :2] - p[idx, :2], axis=1)[ok].mean() / torso
            if d_same > 0.18 and d_swap < 0.5 * d_same:
                k = k.copy()
                k[idx] = k[swp]
        return k

    # ------------------------------------------------------------------ main entry point
    def detect(self, frame, trace=False):
        """
        Keypoints of the main person: (17, 3) array [x_px, y_px, conf], or None.
        With trace=True returns (kpts, info) where info holds all intermediate results.
        """
        info = {"candidates": [], "chosen": None, "refine": None, "swap_fixed": False, "ms": {},
                "backend": self.backend} if trace else None
        self._full_all, full = None, None
        t0 = time.perf_counter()
        kpts_all, boxes = self._infer(frame)
        if trace:
            info["ms"]["first_pass"] = round((time.perf_counter() - t0) * 1000, 1)
        if kpts_all is None and self.backend == "mediapipe":
            kpts_all, boxes = self._search(frame, info)
        if kpts_all is None:
            self._prev_gap += 1
            return (None, info) if trace else None
        h, w = frame.shape[:2]
        best, best_score = None, -1e9
        for i, k in enumerate(kpts_all):
            bx = self._box(k, boxes, i)
            if bx is None:
                continue
            x1, y1, x2, y2 = bx
            area = max(1.0, (x2 - x1) * (y2 - y1)) / (w * h)
            mean_conf = float(k[:, 2].mean())
            score = area * 10 + mean_conf
            dist = 0.0
            if self._prev_center is not None:
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                dist = float(np.hypot(cx - self._prev_center[0], cy - self._prev_center[1]))
                score -= dist * 3
            if trace:
                info["candidates"].append({"box": [round(float(v), 1) for v in bx], "area": round(float(area), 4),
                                           "mean_conf": round(mean_conf, 3), "dist": round(dist, 3),
                                           "score": round(float(score), 3), "kpts": _r(k)})
            if score > best_score:
                best, best_score = (k, (x1, y1, x2, y2)), score
                full = self._full_all[i] if self._full_all is not None else None
                if trace:
                    info["chosen"] = len(info["candidates"]) - 1
        if best is None:
            self._prev_gap += 1
            return (None, info) if trace else None
        k, (x1, y1, x2, y2) = best
        # ---- a collapsed pose: all points squeezed into a fraction of the size the person had a
        # moment ago (MediaPipe on a small figure with the arms overhead, for a frame here and there).
        # The crop below then starts from where the person was, not from the collapsed box.
        collapsed = False
        pb = self._prev_box if self._prev_gap <= 3 else None
        if pb is not None and max(x2 - x1, y2 - y1) < COLLAPSED * max(pb[2] - pb[0], pb[3] - pb[1]):
            collapsed = True
            x1, y1, x2, y2 = pb
        self._prev_center = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h)

        # ---- small person in a high-resolution frame: crop around them and infer again
        if self.refine and (max(h, w) > self.imgsz * 1.25 or collapsed):
            side = max(x2 - x1, y2 - y1) * 1.6
            if 32 < side < max(h, w) * 0.8:
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                X1, Y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
                X2, Y2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
                t1 = time.perf_counter()
                k2_all, b2 = self._infer(frame[Y1:Y2, X1:X2])
                accepted = False
                conf_before = float(k[:, 2].mean())
                conf_after = None
                if k2_all is not None:
                    # in the crop, take the person closest to the first-pass subject
                    j_best, d_best = None, 1e9
                    for j, kk in enumerate(k2_all):
                        bb = self._box(kk, b2, j)
                        if bb is None:
                            continue
                        d = np.hypot((bb[0] + bb[2]) / 2 + X1 - cx, (bb[1] + bb[3]) / 2 + Y1 - cy)
                        if d < d_best:
                            j_best, d_best = j, d
                    if j_best is not None and d_best < side * 0.25:
                        conf_after = float(k2_all[j_best][:, 2].mean())
                        if conf_after >= conf_before - 0.05:
                            k = k2_all[j_best].copy()
                            k[:, 0] += X1
                            k[:, 1] += Y1
                            if self._full_all is not None:
                                full = self._full_all[j_best].copy()
                                full[:, :2] += (X1, Y1)
                            accepted = True
                if trace:
                    info["ms"]["refine_pass"] = round((time.perf_counter() - t1) * 1000, 1)
                    info["refine"] = {"crop": [X1, Y1, X2, Y2], "accepted": accepted, "collapsed": collapsed,
                                      "conf_before": round(conf_before, 3),
                                      "conf_after": None if conf_after is None else round(conf_after, 3)}

        k = k.astype(np.float32)
        fixed = self._fix_side_swaps(k)
        if trace:
            info["swap_fixed"] = fixed is not k
            info["ms"]["total"] = round((time.perf_counter() - t0) * 1000, 1)
        self._prev_kpts = fixed
        self._prev_gap = 0
        box = self._box(fixed, None, 0)
        # the size the person had: only a pose that is not itself collapsed sets it
        if box is not None and not (collapsed and max(box[2] - box[0], box[3] - box[1]) < COLLAPSED * max(x2 - x1, y2 - y1)):
            self._prev_box = box
        self.last_full = full
        return (fixed, info) if trace else fixed

    def _search(self, frame, info=None):
        """
        MediaPipe's person detector sees the whole frame at 224×224, so a small, distant person is
        often missed entirely (and then the crop refinement below has nothing to start from). When
        the first pass finds nobody, look again in square crops at a larger effective scale: first
        around where the person was a moment ago, otherwise left / centre / right of the frame.
        Returns (kpts_all, boxes) in full-frame coordinates, or (None, None).
        """
        h, w = frame.shape[:2]
        crops = []
        if self._prev_kpts is not None and self._prev_gap < 30:
            k = self._prev_kpts[self._prev_kpts[:, 2] > 0.1]
            if len(k) >= 4:
                x1, y1 = k[:, :2].min(axis=0)
                x2, y2 = k[:, :2].max(axis=0)
                side = max(x2 - x1, y2 - y1) * 2.2
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                crops.append((cx - side / 2, cy - side / 2, side))
        side = float(min(h, w))
        # the whole-frame grid costs 3–4 extra inferences: with nobody in view for a while (the person
        # walked out) try it only every 10th frame, so empty stretches stay cheap
        if not crops:
            if self._prev_gap % 10 != 0:
                return None, None
            if max(h, w) > side * 1.2:   # landscape or portrait: overlapping squares along the long side
                n = 3
                for t in range(n):
                    off = (max(h, w) - side) * t / (n - 1)
                    crops.append((off, 0.0, side) if w > h else (0.0, off, side))
            else:
                half = side * 0.6
                crops += [(0, 0, half), (w - half, 0, half), (0, h - half, half), (w - half, h - half, half)]
        best = None
        for (x, y, sd) in crops:
            X1, Y1 = int(max(0, x)), int(max(0, y))
            X2, Y2 = int(min(w, x + sd)), int(min(h, y + sd))
            if X2 - X1 < 32 or Y2 - Y1 < 32:
                continue
            ka, _ = self.model(frame[Y1:Y2, X1:X2])
            if ka is None:
                continue
            ka = ka.copy()
            ka[:, :, 0] += X1
            ka[:, :, 1] += Y1
            fa = self.model.last_full_all.copy() if getattr(self.model, "last_full_all", None) is not None else None
            if fa is not None:
                fa[:, :, 0] += X1
                fa[:, :, 1] += Y1
            conf = float(ka[:, :, 2].mean())
            if best is None or conf > best[2]:
                best = (ka, fa, conf, [X1, Y1, X2, Y2])
            if self._prev_kpts is not None:
                break   # the crop around the last position found them
        if best is None:
            return None, None
        self._full_all = best[1]
        if info is not None:
            info["search"] = {"crop": best[3], "mean_conf": round(best[2], 3)}
        return best[0], None

    def close(self):
        if hasattr(self.model, "close"):
            self.model.close()


def _r(k):
    return [[round(float(x), 1), round(float(y), 1), round(float(c), 3)] for x, y, c in k]


def letterbox(img, size=None, color=(114, 114, 114)):
    """The detector's network input: the long side scaled to `size` (default INPUT_SIZE), the rest padded.
    Exactly what YOLO does; MediaPipe's detector also letterboxes, to 224×224.
    Previously: the network input exactly as YOLO prepares it: scale the long side to `size`, pad the rest."""
    size = size or INPUT_SIZE
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    out = np.full((size, size, 3), color, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, {"scale": round(s, 4), "pad": [left, top], "resized": [nw, nh], "size": size}
