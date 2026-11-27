"""
"How it works": re-runs the image-processing chain on a single frame and returns every
intermediate result (network input, all person candidates, selection scores, crop refinement,
keypoints, joint angles). Nothing here is precomputed or illustrative: the numbers come from
the same code that produced the analysis.
"""
import threading
from collections import OrderedDict

import cv2

from core.features import FEATURES, MIN_CONF, compute_features, mirror_keypoints
from core.io_utils import open_video
from core.pose_detector import KP, PoseDetector, letterbox

_frame_cache = OrderedDict()
_cache_lock = threading.Lock()


def read_frame(path, i):
    key = (path, int(i))
    with _cache_lock:
        if key in _frame_cache:
            _frame_cache.move_to_end(key)
            return _frame_cache[key]
    cap = open_video(path)
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        i = max(0, min(int(i), max(0, n - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError("frame_unavailable")
    with _cache_lock:
        _frame_cache[key] = fr
        while len(_frame_cache) > 24:
            _frame_cache.popitem(last=False)
    return fr


class Inspector:
    def __init__(self):
        self._det = None
        self._lock = threading.Lock()

    def _detector(self):
        if self._det is None:
            self._det = PoseDetector()
        return self._det

    def inspect(self, path, i, mirrored=False):
        frame = read_frame(path, i)
        h, w = frame.shape[:2]
        with self._lock:
            det = self._detector()
            det.reset_tracking()
            if i > 0:  # give the tracker its previous-frame context, exactly as in the full run
                det.detect(read_frame(path, i - 1))
            k, info = det.detect(frame, trace=True)
        _, lb = letterbox(frame)
        kk = mirror_keypoints(k) if (k is not None and mirrored) else k
        vals = compute_features(kk)
        feats = []
        for n, f in enumerate(FEATURES):
            pts = [KP[p] for p in f["points"]]
            feats.append({"id": f["id"], "value": None if vals[n] != vals[n] else round(float(vals[n]), 1),
                          "points": pts, "kind": f["kind"]})
        return {"size": [w, h], "letterbox": lb, "trace": info, "min_conf": MIN_CONF,
                "kpts": None if k is None else [[round(float(x), 1), round(float(y), 1), round(float(c), 3)]
                                                for x, y, c in k],
                "features": feats, "mirrored": bool(mirrored)}

    @staticmethod
    def network_input(path, i):
        img, _ = letterbox(read_frame(path, i))
        return img
