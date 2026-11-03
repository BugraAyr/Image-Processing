"""
Canlı karşılaştırma oturumu.

Referans video kendi hızında (ayarlanabilir) oynatılır; aynı anda kameradan (veya bir videodan)
gelen kullanıcı görüntüsü analiz edilir. Kullanıcının pozu, referansın o anki pozuyla
(tepki gecikmesine izin veren küçük bir zaman penceresi içinde) karşılaştırılır ve anlık
skor + Türkçe uyarı üretilir.
"""
import os
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

from core.comparator import compare_frame, frame_score, get_tolerance
from core.filters import KeypointSmoother
from core.features import compute_features, mirror_keypoints
from core.motion import extract_motion
from core.pose_detector import PoseDetector
from ui import render as R

DISPLAY_H = 540


def _open_source(source):
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        idx = int(source)
        cap = None
        if os.name == "nt":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap, True
    return cv2.VideoCapture(source), False


class _EMA:
    def __init__(self, alpha):
        self.a, self.v = alpha, None

    def update(self, x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return self.v
        self.v = x if self.v is None else self.v + self.a * (x - self.v)
        return self.v


class LiveSession:
    def __init__(self, ref_path, source=0, speed=1.0, mirror="auto", loop=True, cache_dir="cache",
                 countdown=3.0, lag_sec=0.8, lead_sec=0.25, strictness="normal"):
        self.ref_path = ref_path
        self.source = source
        self.speed = float(speed)
        self.mirror_mode = mirror
        self.loop = loop
        self.cache_dir = cache_dir
        self.countdown = countdown
        self.lag_sec, self.lead_sec = lag_sec, lead_sec
        self.tol = get_tolerance(strictness)

        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.ref_jpg = None
        self.user_jpg = None
        self.frame_id = 0
        self.state = {
            "phase": "loading", "message": "Hazırlanıyor...", "progress": 0.0,
            "score": None, "feedback": None, "level": None, "joints": [],
            "ref_progress": 0.0, "rep": 0, "reps": [], "history": [],
            "mirrored": False, "fps": 0.0, "alert_id": 0, "alert_text": None,
            "countdown": None, "error": None, "summary": None, "person": False,
        }

    # ------------------------------------------------------------ public
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=3)

    def status(self):
        with self.lock:
            st = dict(self.state)
            st["history"] = list(self.state["history"])[-180:]
            st["reps"] = list(self.state["reps"])
            return st

    def frames(self):
        with self.lock:
            return self.frame_id, self.ref_jpg, self.user_jpg

    # ------------------------------------------------------------ internals
    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def _prepare_reference(self, detector):
        self._set(phase="loading", message="Referans video analiz ediliyor...")
        ref = extract_motion(self.ref_path, detector, self.cache_dir,
                             lambda p: self._set(progress=round(p * 0.9, 3)))
        from ui.video_composer import compute_crops
        crops = compute_crops(ref)  # kişiye otomatik yakınlaştırma
        cap = cv2.VideoCapture(self.ref_path)
        jpgs, kps = [], []
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            k = ref.kp(i)
            if i < len(crops):
                x, y, w, h = (int(v) for v in crops[i])
                fr = fr[y:y + h, x:x + w]
                if k is not None:
                    k = k.copy()
                    k[:, 0] -= x
                    k[:, 1] -= y
            s = DISPLAY_H / fr.shape[0]
            img = cv2.resize(fr, (int(fr.shape[1] * s) // 2 * 2, DISPLAY_H), interpolation=cv2.INTER_AREA)
            k = R.scale_kpts(k, s)
            R.draw_skeleton(img, k, None, base_color=R.C_REF, scale=0.9)
            jpgs.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
            i += 1
            if i % 10 == 0:
                self._set(progress=round(0.9 + 0.1 * i / max(1, len(ref)), 3))
        cap.release()
        return ref, jpgs

    def _run(self):
        try:
            self._run_inner()
        except Exception as e:  # pragma: no cover
            import traceback
            traceback.print_exc()
            self._set(phase="error", error=str(e), message=f"Hata: {e}")
        finally:
            self.running = False

    def _run_inner(self):
        detector = PoseDetector()
        ref, ref_jpgs = self._prepare_reference(detector)
        n_ref = min(len(ref), len(ref_jpgs))
        if n_ref == 0:
            raise ValueError("Referans video boş")

        cap, is_cam = _open_source(self.source)
        if not cap or not cap.isOpened():
            raise ValueError("Kamera / kaynak açılamadı. Kamera bağlı mı, başka uygulama kullanıyor mu?")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        detector.reset_tracking()

        lag = int(self.lag_sec * ref.fps)
        lead = int(self.lead_sec * ref.fps)
        score_ema = _EMA(0.25)
        ema_n, ema_m = _EMA(0.1), _EMA(0.1)
        mirrored = self.mirror_mode in ("on", True)
        history = deque(maxlen=600)
        rep_scores, rep_msgs, all_scores, all_msgs = [], Counter(), [], Counter()
        reps = []
        recent = deque()
        shown_msg, shown_level, shown_since = None, None, 0.0
        last_alert = 0.0
        alert_id = 0
        fps_ema = _EMA(0.1)
        smoother = KeypointSmoother()

        t_start = time.time() + self.countdown
        src_t0 = time.time()
        src_frame = 0
        rep = 1
        self._set(phase="countdown", message="Hazırlan!", progress=1.0)

        while self.running:
            loop_t = time.time()
            # ---------- kullanıcı karesi
            if is_cam:
                ok, frame = cap.read()
            else:
                # videoyu gerçek zamanlı oynat (işlem yavaşsa kare atla)
                target = int((loop_t - src_t0) * src_fps)
                while src_frame < target - 1:
                    if not cap.grab():
                        break
                    src_frame += 1
                ok, frame = cap.read()
                src_frame += 1
                if not ok:
                    if self.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        src_t0, src_frame = time.time(), 0
                        continue
                    break
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            if is_cam:
                frame = cv2.flip(frame, 1)

            # ---------- referans zamanı
            now = time.time()
            countdown_left = t_start - now
            if countdown_left > 0:
                ref_idx = 0
            else:
                ref_idx = int((now - t_start) * self.speed * ref.fps)
                if ref_idx >= n_ref:
                    # tekrar tamamlandı
                    if rep_scores:
                        reps.append({"rep": rep, "score": round(float(np.mean(rep_scores)), 1),
                                     "top_issue": rep_msgs.most_common(1)[0][0] if rep_msgs else None})
                    rep_scores, rep_msgs = [], Counter()
                    if not self.loop:
                        break
                    rep += 1
                    t_start = now + 1.5
                    ref_idx = 0
                    countdown_left = 1.5

            # ---------- poz tespiti ve karşılaştırma
            kpts = smoother(detector.detect(frame), time.time())
            result = {"score": None, "joints": [], "feedback": None, "level": None, "worst_id": None}
            best_j = ref_idx
            ref_has_person = True
            if kpts is not None:
                fn = compute_features(kpts)
                fm = compute_features(mirror_keypoints(kpts))
                lo, hi = max(0, ref_idx - lag), min(n_ref - 1, ref_idx + lead)
                if countdown_left > 0:
                    lo, hi = 0, min(n_ref - 1, lead)
                cands = [j for j in range(lo, hi + 1) if ref.detected[j]]
                ref_has_person = bool(cands)
                if cands:
                    sn = [frame_score(fn, ref.features[j], self.tol) for j in cands]
                    sm = [frame_score(fm, ref.features[j], self.tol) for j in cands]
                    bn = np.nanmax(sn) if not np.all(np.isnan(sn)) else np.nan
                    bm = np.nanmax(sm) if not np.all(np.isnan(sm)) else np.nan
                    ema_n.update(None if np.isnan(bn) else float(bn))
                    ema_m.update(None if np.isnan(bm) else float(bm))
                    if self.mirror_mode == "auto" and ema_n.v is not None and ema_m.v is not None:
                        if not mirrored and ema_m.v > ema_n.v + 6:
                            mirrored = True
                        elif mirrored and ema_n.v > ema_m.v + 6:
                            mirrored = False
                    arr = sm if mirrored else sn
                    if not np.all(np.isnan(arr)):
                        best_j = cands[int(np.nanargmax(arr))]
                        result = compare_frame(fm if mirrored else fn, ref.features[best_j], mirrored, self.tol)

            active = countdown_left <= 0
            sc = score_ema.update(result["score"]) if result["score"] is not None else score_ema.v
            if active and result["score"] is not None:
                rep_scores.append(result["score"])
                all_scores.append(result["score"])
                history.append(round(result["score"], 1))
            elif active and kpts is None and ref.detected[min(ref_idx, n_ref - 1)]:
                history.append(0.0)

            # ---------- geri bildirimi yumuşat (titremesin)
            msg = result["feedback"].split(" (~")[0] if result["feedback"] else None
            recent.append((now, msg, result["level"]))
            while recent and now - recent[0][0] > 0.9:
                recent.popleft()
            votes = Counter(m for _, m, _ in recent)
            want, cnt = votes.most_common(1)[0]
            if want is None or cnt / len(recent) < 0.4:
                # çoğunluk "hata yok" ise ya da tutarlı bir hata yoksa
                want = None if votes.get(None, 0) / len(recent) >= 0.5 else shown_msg
            want_level = next((lv for _, m, lv in reversed(recent) if m == want), None)
            if want != shown_msg and now - shown_since >= 1.0:
                shown_msg, shown_level, shown_since = want, want_level, now
                if active and shown_msg and now - last_alert >= 3.5 and (sc or 100) < 85:
                    alert_id += 1
                    last_alert = now
            if active and shown_msg:
                rep_msgs[shown_msg] += 1
                all_msgs[shown_msg] += 1

            if not ref_has_person:
                fb, level = "Referansta kişi görünmüyor — sonraki harekete hazırlan", "ok"
                shown_msg = None
            elif kpts is None:
                fb = "Kameraya geç ve tüm vücudunu göster"
                level = "bad"
            elif shown_msg:
                fb, level = shown_msg, shown_level
            elif result["score"] is not None:
                fb, level = "Harika, referansla uyumlu! Devam et.", "ok"
            else:
                fb, level = "Vücudunun tamamı görünmüyor", "warn"

            # ---------- görüntüler
            disp = frame.copy()
            s = DISPLAY_H / disp.shape[0]
            disp = cv2.resize(disp, (int(disp.shape[1] * s) // 2 * 2, DISPLAY_H), interpolation=cv2.INTER_AREA)
            uk = R.scale_kpts(kpts, s)
            if uk is not None and ref.detected[best_j]:
                rk = ref.kp(best_j)
                R.draw_ghost(disp, rk, uk, flip=mirrored, alpha=0.45)
            status_map = {j["id"]: j["status"] for j in result["joints"]}
            R.draw_skeleton(disp, uk, status_map, scale=0.9)
            if countdown_left > 0:
                n = int(np.ceil(countdown_left))
                R.blend_rect(disp, (0, 0), (disp.shape[1], disp.shape[0]), (20, 20, 20), 0.35)
                txt = str(n)
                R.draw_texts(disp, [(txt, (disp.shape[1] // 2 - R.text_width(txt, 120, True) / 2,
                                           disp.shape[0] // 2 - 80), 120, (255, 255, 255), True)])
            user_jpg = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes()

            dt = time.time() - loop_t
            fps_ema.update(1.0 / max(dt, 1e-3))
            with self.lock:
                self.ref_jpg = ref_jpgs[min(ref_idx, n_ref - 1)]
                self.user_jpg = user_jpg
                self.frame_id += 1
                self.state.update({
                    "phase": "countdown" if countdown_left > 0 else "running",
                    "countdown": int(np.ceil(countdown_left)) if countdown_left > 0 else None,
                    "message": None,
                    "score": round(sc, 1) if sc is not None else None,
                    "feedback": fb, "level": level,
                    "joints": result["joints"],
                    "ref_progress": round(min(ref_idx, n_ref - 1) / max(1, n_ref - 1), 3),
                    "rep": rep, "reps": reps[-20:], "mirrored": mirrored, "level": level,
                    "fps": round(fps_ema.v or 0, 1), "alert_id": alert_id,
                    "alert_text": shown_msg, "person": kpts is not None,
                })
                self.state["history"] = list(history)

            if is_cam:
                pass
            else:
                # dosya kaynağında çok hızlı dönmeyi engelle
                rest = 1.0 / src_fps - (time.time() - loop_t)
                if rest > 0:
                    time.sleep(rest)

        cap.release()
        if rep_scores:
            reps.append({"rep": rep, "score": round(float(np.mean(rep_scores)), 1),
                         "top_issue": rep_msgs.most_common(1)[0][0] if rep_msgs else None})
        summary = {
            "average": round(float(np.mean(all_scores)), 1) if all_scores else None,
            "reps": reps,
            "top_issues": [{"message": m, "count": c} for m, c in all_msgs.most_common(5)],
        }
        self._set(phase="finished", summary=summary, message="Oturum bitti")
