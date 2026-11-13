"""
Bir videodaki hareketi (her karedeki iskelet + açı özellikleri) çıkarır ve önbelleğe alır.
Referans video bir kez analiz edilir; sonraki açılışlarda cache/ klasöründen anında yüklenir.
"""
import hashlib
import os

import cv2
import numpy as np

from core.features import sequence_features
from core.io_utils import atomic_save_npz, open_video
from core.pose_detector import PoseDetector

CACHE_VERSION = 5


class CameraTracker:
    """
    Kameranın kareden kareye kaymasını ölçer (arka plan noktalarının optik akışının medyanı).
    Kişinin kapladığı bölge hariç tutulur; böylece kamera elde tutulsa ya da kişiyi takip etse bile
    sıçrama gibi "yere göre" ölçümler kamera hareketinden arındırılabilir.
    update() dönüşü: (dx, dy, güvenilir mi) — sahnenin bir önceki kareye göre piksel kayması.
    """
    SIDE = 320

    def __init__(self):
        self.prev = None

    def update(self, frame, kpts):
        h, w = frame.shape[:2]
        sc = self.SIDE / max(h, w)
        gray = cv2.cvtColor(cv2.resize(frame, (max(8, int(w * sc)), max(8, int(h * sc))), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        if kpts is not None:
            v = kpts[kpts[:, 2] > 0.2]
            if len(v) >= 4:
                x1, y1, x2, y2 = v[:, 0].min() * sc, v[:, 1].min() * sc, v[:, 0].max() * sc, v[:, 1].max() * sc
                mx, my = 0.35 * (x2 - x1) + 6, 0.2 * (y2 - y1) + 6
                mask[max(0, int(y1 - my)):int(y2 + my) + 1, max(0, int(x1 - mx)):int(x2 + mx) + 1] = 0
        out = (0.0, 0.0, 0.0)
        if self.prev is not None:
            pg, pm = self.prev
            pts = cv2.goodFeaturesToTrack(pg, maxCorners=120, qualityLevel=0.01, minDistance=7, mask=pm)
            if pts is not None and len(pts) >= 10:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(pg, gray, pts, None, winSize=(21, 21), maxLevel=2)
                good = st.ravel() == 1
                if good.sum() >= 10:
                    d = (nxt - pts).reshape(-1, 2)[good]
                    med = np.median(d, axis=0)
                    spread = float(np.median(np.abs(d - med)))
                    out = (float(med[0] / sc), float(med[1] / sc), 1.0 if spread < 1.5 else 0.0)
        self.prev = (gray, mask)
        return out


class Motion:
    def __init__(self, video_path, kpts, fps, width, height, cam=None):
        self.video_path = video_path
        # cam: (T,3) [dx, dy, güvenilir] kare başına sahne kayması; yoksa kamera sabit varsayılmaz, "bilinmiyor"
        self.cam = cam if cam is not None and len(cam) == len(kpts) else None
        self.kpts = kpts                 # (T,17,3), kişi yoksa conf=0
        self.fps = float(fps) or 30.0
        self.width, self.height = int(width), int(height)
        self.detected = self.kpts[:, :, 2].max(axis=1) > 0
        self.features_raw, self.features, self.unreliable = sequence_features(self.kpts, self.detected, self.fps)
        self._mirrored = None

    def mirrored_features(self):
        """Ayna (sol-sağ çevrilmiş) kişi için özellikler ve güvenilmezlik maskesi."""
        if self._mirrored is None:
            _, f, m = sequence_features(self.kpts, self.detected, self.fps, mirror=True)
            self._mirrored = (f, m)
        return self._mirrored

    def __len__(self):
        return len(self.kpts)

    @property
    def duration(self):
        return len(self) / self.fps

    def kp(self, i):
        i = int(np.clip(i, 0, len(self) - 1))
        return self.kpts[i] if self.detected[i] else None

    def active_range(self):
        """Kişinin göründüğü ilk ve son kare."""
        idx = np.where(self.detected)[0]
        if len(idx) == 0:
            return 0, max(0, len(self) - 1)
        return int(idx[0]), int(idx[-1])


def _cache_path(video_path, cache_dir, quality="fast"):
    st = os.stat(video_path)
    key = f"{os.path.abspath(video_path)}|{st.st_size}|{int(st.st_mtime)}|v{CACHE_VERSION}|{quality}"
    h = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
    stem = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(cache_dir, f"{stem}_{h}.npz")


class Cancelled(Exception):
    """İşlem kullanıcı tarafından iptal edildi."""


def extract_motion(video_path, detector=None, cache_dir="cache", progress_cb=None, use_cache=True,
                   should_stop=None):
    """
    Videodaki her karenin iskeletini çıkarır.
    progress_cb(oran 0..1) ilerleme bildirimi için; should_stop() True dönerse işlem iptal edilir.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    os.makedirs(cache_dir, exist_ok=True)
    cpath = _cache_path(video_path, cache_dir, getattr(detector, "quality", "fast"))
    if use_cache and os.path.exists(cpath):
        try:
            with np.load(cpath) as d:
                m = Motion(video_path, d["kpts"], float(d["fps"]), int(d["w"]), int(d["h"]),
                           d["cam"] if "cam" in d.files else None)
            if progress_cb:
                progress_cb(1.0)
            return m
        except Exception:
            # bozuk / yarım kalmış önbellek: sil ve yeniden hesapla
            try:
                os.remove(cpath)
            except OSError:
                pass

    cap = open_video(video_path)
    if not cap.isOpened():
        raise ValueError(f"Video açılamadı: {os.path.basename(video_path)}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1.0 <= fps <= 240.0):
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    det = detector or PoseDetector()
    det.reset_tracking()
    kpts_list, cam_list, cam = [], [], CameraTracker()
    i = 0
    try:
        while True:
            if should_stop and should_stop():
                raise Cancelled()
            ok, frame = cap.read()
            if not ok:
                break
            if i == 0:  # bazı videolarda (döndürülmüş) gerçek boyut meta veriden farklı olabilir
                h, w = frame.shape[:2]
            k = det.detect(frame)
            kpts_list.append(k if k is not None else np.zeros((17, 3), np.float32))
            try:
                cam_list.append(cam.update(frame, k))
            except cv2.error:
                cam_list.append((0.0, 0.0, 0.0))
            i += 1
            if progress_cb and i % 3 == 0:
                progress_cb(min(0.999, i / max(total, i + 1)))
    finally:
        cap.release()

    if not kpts_list:
        raise ValueError(f"Videodan hiç kare okunamadı: {os.path.basename(video_path)}")
    kpts = np.stack(kpts_list)
    cam_arr = np.asarray(cam_list, np.float32)
    atomic_save_npz(cpath, kpts=kpts, fps=fps, w=w, h=h, cam=cam_arr)
    if progress_cb:
        progress_cb(1.0)
    return Motion(video_path, kpts, fps, w, h, cam_arr)
