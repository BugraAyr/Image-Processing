import cv2
import numpy as np
from ultralytics import YOLO

COCO_KEYPOINTS = [
    "NOSE",            # 0
    "LEFT_EYE",       # 1
    "RIGHT_EYE",      # 2
    "LEFT_EAR",       # 3
    "RIGHT_EAR",      # 4
    "LEFT_SHOULDER",  # 5
    "RIGHT_SHOULDER", # 6
    "LEFT_ELBOW",     # 7
    "RIGHT_ELBOW",    # 8
    "LEFT_WRIST",     # 9
    "RIGHT_WRIST",    # 10
    "LEFT_HIP",       # 11
    "RIGHT_HIP",      # 12
    "LEFT_KNEE",      # 13
    "RIGHT_KNEE",     # 14
    "LEFT_ANKLE",     # 15
    "RIGHT_ANKLE"     # 16
]

SKELETON_PAIRS = [
    (5, 6),   # Omuzlar arası
    (5, 7), (7, 9),     # Sol Kol (Omuz -> Dirsek -> Bilek)
    (6, 8), (8, 10),    # Sağ Kol (Omuz -> Dirsek -> Bilek)
    (5, 11), (6, 12),   # Gövde (Omuzlar -> Kalçalar)
    (11, 12),           # Kalça arası
    (11, 13), (13, 15), # Sol Bacak (Kalça -> Diz -> Ayak bileği)
    (12, 14), (14, 16)  # Sağ Bacak (Kalça -> Diz -> Ayak bileği)
]

class PoseDetector:
    """
    YOLOv8-Pose tabanlı gerçek zamanlı vücut duruşu tespiti.
    MediaPipe'a göre çok daha dayanıklı ve modern spor analizi standardıdır.
    """
    def __init__(self, model_path="yolov8n-pose.pt", conf_threshold=0.35):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def find_pose(self, frame):
        """
        Kare üzerinde poz tespiti yapar.
        Döndürür:
            landmarks_dict: {"LEFT_SHOULDER": (x_norm, y_norm, 0, conf), ...}
            raw_keypoints: Tespit edilen ham koordinatlar dizisi (N x 17 x 3)
        """
        h, w, _ = frame.shape
        results = self.model(frame, verbose=False, conf=self.conf_threshold)

        landmarks_dict = {}
        raw_keypoints = None

        if len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints) > 0:
            # En belirgin/ilk kişiyi al
            kpts = results[0].keypoints.data[0].cpu().numpy() # shape: (17, 3) -> [x, y, conf]
            raw_keypoints = kpts

            for idx, name in enumerate(COCO_KEYPOINTS):
                x_px, y_px, conf = kpts[idx]
                if conf >= self.conf_threshold:
                    norm_x = float(x_px / w)
                    norm_y = float(y_px / h)
                    landmarks_dict[name] = (norm_x, norm_y, 0.0, float(conf))

        return landmarks_dict, raw_keypoints

    def draw_skeleton(self, frame, raw_keypoints):
        """
        Tespit edilen iskeleti kemik bağlantıları ve eklem noktaları ile çizer.
        """
        if raw_keypoints is None:
            return frame

        # Kemik çizgilerini çiz
        for p1_idx, p2_idx in SKELETON_PAIRS:
            x1, y1, conf1 = raw_keypoints[p1_idx]
            x2, y2, conf2 = raw_keypoints[p2_idx]

            if conf1 >= self.conf_threshold and conf2 >= self.conf_threshold:
                pt1 = (int(x1), int(y1))
                pt2 = (int(x2), int(y2))
                cv2.line(frame, pt1, pt2, (240, 240, 240), 2, cv2.LINE_AA)

        # Eklem noktalarını çiz
        for idx in range(17):
            x, y, conf = raw_keypoints[idx]
            if conf >= self.conf_threshold:
                cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 255), -1)

        return frame

    def close(self):
        pass
