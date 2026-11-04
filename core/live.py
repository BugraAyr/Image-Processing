"""
Canlı karşılaştırma oturumu.

Referans video kendi hızında (ayarlanabilir) oynatılır; aynı anda kameradan (veya bir videodan)
gelen kullanıcı görüntüsü analiz edilir. Kullanıcının pozu, referansın o anki pozuyla
(tepki gecikmesine izin veren küçük bir zaman penceresi içinde) karşılaştırılır ve anlık
skor + Türkçe uyarı üretilir.

Ayrıntılar:
- Kamera ayrı bir iş parçacığında sürekli okunur (tampon gecikmesi olmaz) ve istenirse
  oturum videoya kaydedilir; kayıt daha sonra çevrimdışı analizde kullanılabilir.
- Poz tespiti AYNALANMAMIŞ görüntüde yapılır (sol/sağ etiketleri doğru kalsın); ekranda
  kullanıcıya ayna görüntüsü gösterilir.
- Tarayıcı bir süre durum sorgulamazsa (sekme kapandı) oturum kendiliğinden kapanır ve kamera bırakılır.
"""
import json
import os
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

from core.comparator import compare_frame, frame_score, get_tolerance, get_weights
from core.features import compute_features, mirror_keypoints
from core.filters import KeypointSmoother
from core.io_utils import atomic_write_text, open_video
from core.motion import Cancelled, extract_motion
from core.pose_detector import KP, PoseDetector
from ui import render as R

DISPLAY_H = 540
HEARTBEAT_TIMEOUT = 10.0   # sn: arayüz bu kadar süre durum sormazsa oturum kapanır
CAMERA_FAIL_TIMEOUT = 4.0  # sn: kameradan bu kadar süre kare gelmezse hata


def _open_camera(idx):
    cap = None
    if os.name == "nt":
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(idx)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def list_cameras(max_index=4):
    """Bağlı kameraları dener (0..max_index-1). Dönüş: [{index, width, height}]"""
    found = []
    for i in range(max_index):
        cap = _open_camera(i)
        try:
            if cap.isOpened():
                ok, fr = cap.read()
                if ok and fr is not None:
                    found.append({"index": i, "width": fr.shape[1], "height": fr.shape[0]})
        finally:
            cap.release()
    return found


class _CameraGrabber(threading.Thread):
    """Kameradan sürekli okur; en son kareyi tutar ve istenirse kayıt dosyasına yazar."""

    def __init__(self, cap, record_path=None):
        super().__init__(daemon=True)
        self.cap = cap
        self.record_path = record_path
        self.lock = threading.Lock()
        self.frame = None
        self.frame_t = 0.0
        self.seq = 0
        self.running = True
        self.last_ok = time.time()
        self.writer = None
        self.rec_frames = 0
        self.rec_t0 = None
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not (5 <= self.fps <= 120):
            self.fps = 30.0

    def run(self):
        try:
            while self.running:
                ok, fr = self.cap.read()
                now = time.time()
                if not ok or fr is None:
                    time.sleep(0.01)
                    continue
                self.last_ok = now
                with self.lock:
                    self.frame, self.frame_t = fr, now
                    self.seq += 1
                if self.record_path:
                    self._record(fr, now)
        finally:
            self._close_writer()

    def _record(self, fr, now):
        try:
            if self.writer is None:
                import imageio_ffmpeg
                h, w = fr.shape[:2]
                w2, h2 = w - w % 2, h - h % 2
                self._size = (w2, h2)
                self.writer = imageio_ffmpeg.write_frames(
                    self.record_path, (w2, h2), fps=self.fps, codec="libx264", pix_fmt_in="bgr24",
                    pix_fmt_out="yuv420p", quality=7, macro_block_size=2,
                    output_params=["-movflags", "+faststart"])
                self.writer.send(None)
                self.rec_t0 = now
            # Kamera gerçek hızı değişebilir: zaman damgasına göre kare çoğalt/atla (sabit fps)
            target = int((now - self.rec_t0) * self.fps) + 1
            w2, h2 = self._size
            img = np.ascontiguousarray(fr[:h2, :w2])
            while self.rec_frames < target:
                self.writer.send(img)
                self.rec_frames += 1
        except Exception as e:  # kayıt hatası canlı oturumu durdurmasın
            print(f"[live] Kayıt hatası: {e}")
            self.record_path = None
            self._close_writer()

    def _close_writer(self):
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception:
                pass
            self.writer = None

    def latest(self):
        with self.lock:
            return self.seq, self.frame, self.frame_t

    def stop(self):
        self.running = False
        self.join(timeout=5)


class _EMA:
    def __init__(self, alpha):
        self.a, self.v = alpha, None

    def update(self, x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return self.v
        self.v = x if self.v is None else self.v + self.a * (x - self.v)
        return self.v


def framing_hint(kpts, frame_h, frame_w):
    """Kamera yerleşimi için yönlendirme (Kemtai benzeri kurulum rehberi)."""
    if kpts is None:
        return "Kameranın karşısına geç ve tüm vücudunu göster"
    c = kpts[:, 2]
    ankles = c[KP["LEFT_ANKLE"]] > 0.35 or c[KP["RIGHT_ANKLE"]] > 0.35
    knees = c[KP["LEFT_KNEE"]] > 0.35 or c[KP["RIGHT_KNEE"]] > 0.35
    head = c[KP["NOSE"]] > 0.35 or c[KP["LEFT_EYE"]] > 0.35 or c[KP["RIGHT_EYE"]] > 0.35
    shoulders = c[KP["LEFT_SHOULDER"]] > 0.35 and c[KP["RIGHT_SHOULDER"]] > 0.35
    if not knees:
        return "Biraz geri çekil — bacakların görünmüyor"
    if not ankles:
        return "Biraz geri çekil — ayakların görünmüyor"
    if not head or not shoulders:
        return "Kamerayı biraz yukarı al — başın / omuzların görünmüyor"
    vis = kpts[c > 0.35]
    if len(vis) >= 4:
        hh = (vis[:, 1].max() - vis[:, 1].min()) / max(1, frame_h)
        if hh < 0.25:
            return "Kameraya biraz yaklaş — çok küçük görünüyorsun"
        cx = (vis[:, 0].min() + vis[:, 0].max()) / 2 / max(1, frame_w)
        if cx < 0.18 or cx > 0.82:
            return "Kadrajın ortasına geç"
    return None


class LiveSession:
    def __init__(self, ref_path, source=0, speed=1.0, mirror="auto", loop=True, cache_dir="cache",
                 countdown=3.0, lag_sec=0.8, lead_sec=0.25, strictness="normal", focus="full",
                 record_path=None, results_dir=None):
        self.ref_path = ref_path
        self.source = source
        self.speed = float(speed) if float(speed) > 0 else 1.0
        self.mirror_mode = mirror
        self.loop = loop
        self.cache_dir = cache_dir
        self.countdown = countdown
        self.lag_sec, self.lead_sec = lag_sec, lead_sec
        self.strictness = strictness
        self.tol = get_tolerance(strictness)
        self.focus = focus
        self.weights = get_weights(focus)
        self.record_path = record_path
        self.results_dir = results_dir

        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.ref_jpg = None
        self.user_jpg = None
        self.frame_id = 0
        self.last_poll = time.time()
        self.started_at = time.time()
        self.state = {
            "phase": "loading", "message": "Hazırlanıyor...", "progress": 0.0,
            "score": None, "feedback": None, "level": None, "joints": [],
            "ref_progress": 0.0, "rep": 0, "reps": [], "history": [],
            "mirrored": False, "fps": 0.0, "alert_id": 0, "alert_text": None,
            "countdown": None, "error": None, "summary": None, "person": False,
            "streak": 0.0, "best_streak": 0.0, "recording": bool(record_path), "hint": None,
        }

    # ------------------------------------------------------------ public
    def start(self):
        self.running = True
        self.last_poll = time.time()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self, wait=6.0):
        self.running = False
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=wait)

    def is_alive(self):
        return bool(self.thread and self.thread.is_alive())

    def status(self, touch=True):
        if touch:
            self.last_poll = time.time()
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

    def _should_stop(self):
        if self.running and time.time() - self.last_poll > HEARTBEAT_TIMEOUT:
            print("[live] Arayüz yanıt vermiyor, oturum kapatılıyor (kamera bırakıldı).")
            self.running = False
        return not self.running

    def _prepare_reference(self, detector):
        self._set(phase="loading", message="Referans video analiz ediliyor...")
        ref = extract_motion(self.ref_path, detector, self.cache_dir,
                             lambda p: self._set(progress=round(p * 0.9, 3)), should_stop=self._should_stop)
        from ui.video_composer import compute_crops
        crops = compute_crops(ref)  # kişiye otomatik yakınlaştırma
        cap = open_video(self.ref_path)
        jpgs = []
        i = 0
        try:
            while True:
                if self._should_stop():
                    raise Cancelled()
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
                R.draw_skeleton(img, R.scale_kpts(k, s), None, base_color=R.C_REF, scale=0.9)
                jpgs.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
                i += 1
                if i % 10 == 0:
                    self._set(progress=round(0.9 + 0.1 * i / max(1, len(ref)), 3))
        finally:
            cap.release()
        return ref, jpgs

    def _run(self):
        try:
            self._run_inner()
        except Cancelled:
            self._set(phase="finished", message="Oturum iptal edildi")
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
        if self._should_stop():
            raise Cancelled()

        is_cam = isinstance(self.source, int) or (isinstance(self.source, str) and self.source.isdigit())
        self._set(message="Kamera açılıyor..." if is_cam else "Video açılıyor...")
        grabber = None
        if is_cam:
            cap = _open_camera(int(self.source))
            if not cap.isOpened():
                cap.release()
                raise ValueError("Kamera açılamadı. Kamera bağlı mı? Başka bir uygulama (Zoom, Teams…) "
                                 "kullanıyor olabilir.")
            grabber = _CameraGrabber(cap, self.record_path)
            grabber.start()
            src_fps = grabber.fps
        else:
            cap = open_video(self.source)
            if not cap.isOpened():
                raise ValueError("Kaynak video açılamadı.")
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        try:
            result = self._loop(detector, ref, ref_jpgs, n_ref, cap, grabber, is_cam, src_fps)
        finally:
            if grabber:
                grabber.stop()  # kayıt dosyası burada kapanır
            cap.release()
        self._finish(*result)

    def _loop(self, detector, ref, ref_jpgs, n_ref, cap, grabber, is_cam, src_fps):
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
        streak_start, best_streak = None, 0.0
        last_seq = -1
        cam_wait_since = time.time()

        t_start = time.time() + self.countdown
        src_t0 = time.time()
        src_frame = 0
        rep = 1
        self._set(phase="countdown", message="Hazırlan!", progress=1.0)

        while not self._should_stop():
            loop_t = time.time()
            # ---------- kullanıcı karesi
            if is_cam:
                seq, frame, _ = grabber.latest()
                if frame is None or seq == last_seq:
                    if time.time() - grabber.last_ok > CAMERA_FAIL_TIMEOUT and \
                            time.time() - cam_wait_since > CAMERA_FAIL_TIMEOUT:
                        raise ValueError("Kameradan görüntü alınamıyor. Başka bir uygulama kamerayı kullanıyor "
                                         "olabilir veya kamera bağlantısı kesildi.")
                    time.sleep(0.005)
                    continue
                last_seq = seq
                cam_wait_since = time.time()
            else:
                # videoyu gerçek zamanlı oynat (işlem yavaşsa kare atla)
                target = int((loop_t - src_t0) * src_fps)
                while src_frame < target - 1:
                    if not cap.grab():
                        break
                    src_frame += 1
                ok, frame = cap.read()
                src_frame += 1
                if not ok or frame is None:
                    if self.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        src_t0, src_frame = time.time(), 0
                        continue
                    break

            # ---------- referans zamanı
            now = time.time()
            countdown_left = t_start - now
            if countdown_left > 0:
                ref_idx = 0
            else:
                ref_idx = int((now - t_start) * self.speed * ref.fps)
                if ref_idx >= n_ref:
                    if rep_scores:  # tekrar tamamlandı
                        reps.append({"rep": rep, "score": round(float(np.mean(rep_scores)), 1),
                                     "top_issue": rep_msgs.most_common(1)[0][0] if rep_msgs else None})
                    rep_scores, rep_msgs = [], Counter()
                    if not self.loop:
                        break
                    rep += 1
                    t_start = now + 1.5
                    ref_idx = 0
                    countdown_left = 1.5

            # ---------- poz tespiti (aynalanmamış görüntüde) ve karşılaştırma
            kpts = smoother(detector.detect(frame), now)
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
                    sn = [frame_score(fn, ref.features[j], self.tol, self.weights) for j in cands]
                    sm = [frame_score(fm, ref.features[j], self.tol, self.weights) for j in cands]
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
                        result = compare_frame(fm if mirrored else fn, ref.features[best_j], mirrored,
                                               self.tol, self.weights)

            active = countdown_left <= 0
            sc = score_ema.update(result["score"]) if result["score"] is not None else score_ema.v
            if active and result["score"] is not None:
                rep_scores.append(result["score"])
                all_scores.append(result["score"])
                history.append(round(result["score"], 1))
            elif active and kpts is None and ref.detected[min(ref_idx, n_ref - 1)]:
                history.append(0.0)

            # ---------- seri (streak): skor 75 ve üzerinde kesintisiz geçen süre
            good = active and result["score"] is not None and (sc or 0) >= 75
            if good:
                streak_start = streak_start or now
            else:
                streak_start = None
            streak = (now - streak_start) if streak_start else 0.0
            best_streak = max(best_streak, streak)

            # ---------- geri bildirimi yumuşat (titremesin)
            msg = result["feedback"].split(" (~")[0] if result["feedback"] else None
            recent.append((now, msg, result["level"]))
            while recent and now - recent[0][0] > 0.9:
                recent.popleft()
            votes = Counter(m for _, m, _ in recent)
            want, cnt = votes.most_common(1)[0]
            if want is None or cnt / len(recent) < 0.4:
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

            hint = framing_hint(kpts, frame.shape[0], frame.shape[1])
            if not ref_has_person:
                fb, level = "Referansta kişi görünmüyor — sonraki harekete hazırlan", "ok"
                shown_msg = None
            elif kpts is None:
                fb, level = hint, "bad"
            elif result["score"] is None and hint:
                fb, level = hint, "warn"
            elif shown_msg:
                fb, level = shown_msg, shown_level
            elif result["score"] is not None:
                fb, level = "Harika, referansla uyumlu! Devam et.", "ok"
            else:
                fb, level = "Vücudunun tamamı görünmüyor", "warn"
            if countdown_left > 0 and hint:
                fb, level = hint, "warn"

            # ---------- görüntüler (kamerada kullanıcıya ayna görüntüsü)
            s = DISPLAY_H / frame.shape[0]
            dw = int(frame.shape[1] * s) // 2 * 2
            disp = cv2.resize(frame, (dw, DISPLAY_H), interpolation=cv2.INTER_AREA)
            uk = R.scale_kpts(kpts, s)
            if is_cam:
                disp = cv2.flip(disp, 1)
                if uk is not None:
                    uk = uk.copy()
                    uk[:, 0] = (dw - 1) - uk[:, 0]
            if uk is not None and ref.detected[best_j]:
                # ekranda görüntü aynalandıysa hayalet iskelet de aynalanmalı
                R.draw_ghost(disp, ref.kp(best_j), uk, flip=(mirrored != is_cam), alpha=0.45)
            status_map = {j["id"]: j["status"] for j in result["joints"]}
            R.draw_skeleton(disp, uk, status_map, scale=0.9)
            if countdown_left > 0:
                n = int(np.ceil(countdown_left))
                R.blend_rect(disp, (0, 0), (disp.shape[1], disp.shape[0]), (20, 20, 20), 0.35)
                txt = str(n)
                R.draw_texts(disp, [(txt, (disp.shape[1] // 2 - R.text_width(txt, 120, True) / 2,
                                           disp.shape[0] // 2 - 80), 120, (255, 255, 255), True)])
            if grabber is not None and grabber.record_path:
                cv2.circle(disp, (dw - 22, DISPLAY_H - 22), 8, (40, 40, 230), -1, cv2.LINE_AA)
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
                    "feedback": fb, "level": level, "hint": hint,
                    "joints": result["joints"],
                    "ref_progress": round(min(ref_idx, n_ref - 1) / max(1, n_ref - 1), 3),
                    "rep": rep, "reps": reps[-20:], "mirrored": mirrored,
                    "fps": round(fps_ema.v or 0, 1), "alert_id": alert_id,
                    "alert_text": shown_msg, "person": kpts is not None,
                    "streak": round(streak, 1), "best_streak": round(best_streak, 1),
                })
                self.state["history"] = list(history)

            if not is_cam:  # dosya kaynağında çok hızlı dönmeyi engelle
                rest = 1.0 / src_fps - (time.time() - loop_t)
                if rest > 0:
                    time.sleep(rest)

        if rep_scores:
            reps.append({"rep": rep, "score": round(float(np.mean(rep_scores)), 1),
                         "top_issue": rep_msgs.most_common(1)[0][0] if rep_msgs else None})
        return all_scores, all_msgs, reps, best_streak

    def _finish(self, all_scores, all_msgs, reps, best_streak):
        rec_name = None
        if self.record_path:
            if os.path.exists(self.record_path) and os.path.getsize(self.record_path) > 1000:
                rec_name = os.path.basename(self.record_path)
        summary = {
            "type": "live",
            "reference": os.path.basename(self.ref_path),
            "source": "kamera" if isinstance(self.source, int) else os.path.basename(str(self.source)),
            "created": time.time(),
            "duration_sec": round(time.time() - self.started_at, 1),
            "average": round(float(np.mean(all_scores)), 1) if all_scores else None,
            "best_rep": max((r["score"] for r in reps), default=None),
            "reps": reps,
            "best_streak": round(best_streak, 1),
            "top_issues": [{"message": m, "count": c} for m, c in all_msgs.most_common(5)],
            "strictness": self.strictness, "focus": self.focus,
            "recording": rec_name,
        }
        if self.results_dir and all_scores:
            try:
                os.makedirs(self.results_dir, exist_ok=True)
                name = f"canli_{time.strftime('%Y%m%d_%H%M%S')}.json"
                atomic_write_text(os.path.join(self.results_dir, name), json.dumps(summary, ensure_ascii=False, indent=2))
                summary["report_file"] = name
            except OSError as e:
                print(f"[live] Özet kaydedilemedi: {e}")
        self._set(phase="finished", summary=summary, message="Oturum bitti")
