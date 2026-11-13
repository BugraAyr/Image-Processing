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


MODEL_FILES = {"fast": "yolov8n-pose.pt", "accurate": "yolov8s-pose.pt"}
_ARM_PAIRS = [(5, 6), (7, 8), (9, 10)]
_LEG_PAIRS = [(11, 12), (13, 14), (15, 16)]


def pick_device():
    """NVIDIA ekran kartı varsa onu kullanır. (Apple MPS, poz modellerinde hatalı sonuç
    verebildiği için bilinçli olarak kullanılmaz; Mac'te CPU ile çalışır.)"""
    try:
        import torch
        if torch.cuda.is_available():
            return 0
    except Exception:
        pass
    return "cpu"


class PoseDetector:
    """
    YOLOv8-Pose tabanlı vücut duruşu tespiti.

    - Karede birden fazla kişi varsa en büyük / bir önceki karedeki kişiye en yakın olanı seçer
      (arka plandaki seyirciler yerine hareketi yapan kişiyi takip etmek için).
    - Yüksek çözünürlüklü videoda kişi küçükse, kişinin etrafı kırpılıp ikinci kez analiz edilir
      (model görüntüyü 640 piksele küçülttüğü için ayrıntı kaybolur; ölçümde hata ~%40 azaldı).
    - Model bazen bir-iki karede sol/sağ uzvu karıştırır; önceki kareyle tutarlılığa bakılıp düzeltilir.
    """

    def __init__(self, model_path=None, conf_threshold=0.35, device=None, quality="fast", refine=True):
        self.quality = quality if quality in MODEL_FILES else "fast"
        model_path = model_path or MODEL_FILES[self.quality]
        # Uygulama başka bir klasörden çalıştırılsa da proje içindeki model dosyası kullanılsın
        if not os.path.isabs(model_path):
            cand = os.path.join(_PROJECT_DIR, model_path)
            if os.path.exists(cand) or not os.path.exists(model_path):
                model_path = cand  # yoksa Ultralytics bu yola indirir
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            if self.quality == "fast":
                raise
            print(f"[PoseDetector] '{os.path.basename(model_path)}' yüklenemedi ({e}); hızlı modele dönülüyor.")
            self.quality = "fast"
            self.model = YOLO(os.path.join(_PROJECT_DIR, MODEL_FILES["fast"]))
        self.conf_threshold = conf_threshold
        self.device = device if device is not None else pick_device()
        self.refine = refine
        self.imgsz = 640
        self._prev_center = None
        self._prev_kpts = None
        self._prev_gap = 0

    def reset_tracking(self):
        self._prev_center = None
        self._prev_kpts = None
        self._prev_gap = 0

    # ------------------------------------------------------------------ iç yardımcılar
    def _infer(self, img):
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
        """Kol ve bacak etiketleri önceki kareye göre aniden yer değiştirdiyse geri çevirir."""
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

    # ------------------------------------------------------------------ ana işlev
    def detect(self, frame):
        """
        Ana kişinin anahtar noktalarını döndürür.
        Dönüş: (17, 3) numpy dizisi [x_px, y_px, conf] veya kişi yoksa None.
        """
        kpts_all, boxes = self._infer(frame)
        if kpts_all is None:
            self._prev_gap += 1
            return None
        h, w = frame.shape[:2]
        best, best_score = None, -1e9
        for i, k in enumerate(kpts_all):
            bx = self._box(k, boxes, i)
            if bx is None:
                continue
            x1, y1, x2, y2 = bx
            area = max(1.0, (x2 - x1) * (y2 - y1)) / (w * h)
            score = area * 10 + float(k[:, 2].mean())
            if self._prev_center is not None:
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                score -= np.hypot(cx - self._prev_center[0], cy - self._prev_center[1]) * 3
            if score > best_score:
                best, best_score = (k, (x1, y1, x2, y2)), score
        if best is None:
            self._prev_gap += 1
            return None
        k, (x1, y1, x2, y2) = best
        self._prev_center = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h)

        # ---- yüksek çözünürlükte küçük görünen kişi: kırpıp yeniden analiz et
        if self.refine and max(h, w) > self.imgsz * 1.25:
            side = max(x2 - x1, y2 - y1) * 1.6
            if 32 < side < max(h, w) * 0.8:
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                X1, Y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
                X2, Y2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
                k2_all, b2 = self._infer(frame[Y1:Y2, X1:X2])
                if k2_all is not None:
                    # kırpılmış görüntüde, ilk geçişteki kişiye en yakın olanı al
                    j_best, d_best = None, 1e9
                    for j, kk in enumerate(k2_all):
                        bb = self._box(kk, b2, j)
                        if bb is None:
                            continue
                        d = np.hypot((bb[0] + bb[2]) / 2 + X1 - cx, (bb[1] + bb[3]) / 2 + Y1 - cy)
                        if d < d_best:
                            j_best, d_best = j, d
                    if j_best is not None and d_best < side * 0.25 and \
                            float(k2_all[j_best][:, 2].mean()) >= float(k[:, 2].mean()) - 0.05:
                        k = k2_all[j_best].copy()
                        k[:, 0] += X1
                        k[:, 1] += Y1

        k = self._fix_side_swaps(k.astype(np.float32))
        self._prev_kpts = k
        self._prev_gap = 0
        return k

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
