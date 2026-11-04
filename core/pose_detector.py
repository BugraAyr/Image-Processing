import os

import cv2
import numpy as np
from ultralytics import YOLO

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


class PoseDetector:
    """
    YOLOv8-Pose tabanlı vücut duruşu tespiti.
    Karede birden fazla kişi varsa en büyük / bir önceki karedeki kişiye en yakın olanı seçer
    (arka plandaki seyirciler yerine hareketi yapan kişiyi takip etmek için).
    """

    def __init__(self, model_path="yolov8n-pose.pt", conf_threshold=0.35, device=None):
        # Uygulama başka bir klasörden çalıştırılsa da proje içindeki model dosyası kullanılsın
        if not os.path.isabs(model_path) and not os.path.exists(model_path):
            cand = os.path.join(_PROJECT_DIR, model_path)
            if os.path.exists(cand):
                model_path = cand
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.device = device
        self._prev_center = None

    def reset_tracking(self):
        self._prev_center = None

    def detect(self, frame):
        """
        Ana kişinin anahtar noktalarını döndürür.
        Dönüş: (17, 3) numpy dizisi [x_px, y_px, conf] veya kişi yoksa None.
        """
        kwargs = dict(verbose=False, conf=0.25)
        if self.device:
            kwargs["device"] = self.device
        results = self.model(frame, **kwargs)
        if not results or results[0].keypoints is None or len(results[0].keypoints) == 0:
            return None
        res = results[0]
        kpts_all = res.keypoints.data.cpu().numpy()  # (N,17,3)
        if kpts_all.ndim != 3 or kpts_all.shape[1] != 17:
            return None
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else None

        h, w = frame.shape[:2]
        best, best_score = None, -1e9
        for i, k in enumerate(kpts_all):
            if boxes is not None and i < len(boxes):
                x1, y1, x2, y2 = boxes[i]
            else:
                vis = k[k[:, 2] > 0.3]
                if len(vis) == 0:
                    continue
                x1, y1 = vis[:, 0].min(), vis[:, 1].min()
                x2, y2 = vis[:, 0].max(), vis[:, 1].max()
            area = max(1.0, (x2 - x1) * (y2 - y1)) / (w * h)
            score = area * 10 + float(k[:, 2].mean())
            if self._prev_center is not None:
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                dist = np.hypot(cx - self._prev_center[0], cy - self._prev_center[1])
                score -= dist * 3
            if score > best_score:
                best, best_score = (k, (x1, y1, x2, y2)), score

        if best is None:
            return None
        k, (x1, y1, x2, y2) = best
        self._prev_center = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h)
        return k.astype(np.float32)

    # --- Eski API ile uyumluluk (coach.py / evaluator.py) ---
    def find_pose(self, frame):
        h, w = frame.shape[:2]
        kpts = self.detect(frame)
        landmarks = {}
        if kpts is not None:
            for idx, name in enumerate(COCO_KEYPOINTS):
                x, y, c = kpts[idx]
                if c >= self.conf_threshold:
                    landmarks[name] = (float(x / w), float(y / h), 0.0, float(c))
        return landmarks, kpts

    def draw_skeleton(self, frame, raw_keypoints):
        if raw_keypoints is None:
            return frame
        for a, b in SKELETON_PAIRS:
            x1, y1, c1 = raw_keypoints[a]
            x2, y2, c2 = raw_keypoints[b]
            if c1 >= self.conf_threshold and c2 >= self.conf_threshold:
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (240, 240, 240), 2, cv2.LINE_AA)
        for x, y, c in raw_keypoints:
            if c >= self.conf_threshold:
                cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 255), -1)
        return frame

    def close(self):
        pass
