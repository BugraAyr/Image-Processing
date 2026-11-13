"""
HareketKoçu - Web Arayüzü

Referans (orijinal) videodaki hareketi, kullanıcının videosu veya canlı kamerasıyla karşılaştırır.
Çalıştırma:  python app.py   ->  http://127.0.0.1:5000

Ortam değişkenleri:
  PORT=5000          sunucu portu
  HOST=127.0.0.1     yalnızca bu bilgisayar (ağdaki diğer cihazlar için HOST=0.0.0.0)
  NO_BROWSER=1       tarayıcıyı otomatik açma
"""
import glob
import json
import os
import re
import subprocess
import threading
import time
import uuid
import webbrowser

import cv2
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

from core.io_utils import imwrite, open_video
from core.live import LiveSession, list_cameras
from core.motion import Cancelled
from core.offline import analyze_videos

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(BASE_DIR, "videos")
RESULT_DIR = os.path.join(BASE_DIR, "results")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
THUMB_DIR = os.path.join(CACHE_DIR, "thumbs")
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
for d in (VIDEO_DIR, RESULT_DIR, CACHE_DIR, THUMB_DIR):
    os.makedirs(d, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1 GB

jobs = {}
jobs_lock = threading.Lock()
analysis_slot = threading.Semaphore(1)  # aynı anda tek analiz (CPU'yu boğmamak için)
live = {"session": None}
live_lock = threading.Lock()
_info_cache = {}

_TR = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU")


# ------------------------------------------------------------------ yardımcılar
def list_videos():
    """Proje klasörü ve videos/ klasöründeki videolar: {ad: tam_yol}"""
    out = {}
    for folder in (BASE_DIR, VIDEO_DIR):
        for p in sorted(glob.glob(os.path.join(folder, "*"))):
            if p.lower().endswith(VIDEO_EXT) and os.path.isfile(p):
                out.setdefault(os.path.basename(p), p)
    return out


def resolve_video(name):
    path = list_videos().get(name or "")
    if not path:
        abort(404, f"Video bulunamadı: {name}")
    return path


def video_info(path):
    key = (path, os.path.getmtime(path), os.path.getsize(path))
    if key in _info_cache:
        return _info_cache[key]
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1 <= fps <= 240):
        fps = 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    info = {"duration": round(n / fps, 1) if n > 0 else 0, "width": w, "height": h, "fps": round(fps, 2)}
    _info_cache[key] = info
    return info


def safe_name(name, folder_names=None):
    """Dosya adını Windows/OpenCV için güvenli, ASCII ve benzersiz yapar."""
    name = os.path.basename(name or "video.mp4")
    stem, ext = os.path.splitext(name)
    stem = stem.translate(_TR)
    stem = re.sub(r"[^A-Za-z0-9\-_]+", "_", stem).strip("_")[:60] or "video"
    ext = ext.lower() if ext.lower() in VIDEO_EXT else ".mp4"
    existing = folder_names if folder_names is not None else set(list_videos())
    cand, i = stem + ext, 2
    while cand in existing:
        cand = f"{stem}_{i}{ext}"
        i += 1
    return cand


def _result_path(name):
    """results/ içindeki bir dosya; klasör dışına çıkmayı ve olmayan dosyaları engeller."""
    name = os.path.basename(name or "")
    p = os.path.join(RESULT_DIR, name)
    if not name or not os.path.isfile(p):
        abort(404)
    return p


def _load_report(p):
    with open(p, encoding="utf-8") as fh:
        r = json.load(fh)
    r["report_file"] = os.path.basename(p)
    r.setdefault("type", "video")
    r.setdefault("created", os.path.getmtime(p))
    return r


def _attach_previous(report):
    """Aynı referansla yapılan bir önceki video analizini bulur ve farkı rapora ekler."""
    try:
        prev = None
        for p in glob.glob(os.path.join(RESULT_DIR, "*.json")):
            if os.path.basename(p) == report.get("report_file"):
                continue
            try:
                with open(p, encoding="utf-8") as fh:
                    r = json.load(fh)
            except Exception:
                continue
            if r.get("type", "video") != "video" or r.get("reference") != report["reference"] \
                    or r.get("overall_score") is None:
                continue
            c = r.get("created") or os.path.getmtime(p)
            if c < report["created"] and (prev is None or c > prev[0]):
                prev = (c, r)
        if prev and report.get("overall_score") is not None:
            c, r = prev
            jprev = {j["id"]: j["score"] for j in r.get("joints", [])}
            report["previous"] = {
                "created": c, "user": r.get("user"), "score": r["overall_score"],
                "delta": round(report["overall_score"] - r["overall_score"], 1),
                "pose_delta": _delta(report.get("pose_score"), r.get("pose_score")),
                "timing_delta": _delta(report.get("timing_score"), r.get("timing_score")),
                "rom_delta": _delta(report.get("range_of_motion"), r.get("range_of_motion")),
                "joints": {j["id"]: round(j["score"] - jprev[j["id"]], 1) for j in report.get("joints", [])
                           if j["id"] in jprev},
            }
            path = os.path.join(RESULT_DIR, report["report_file"])
            with open(path, encoding="utf-8") as fh:
                full = json.load(fh)
            full["previous"] = report["previous"]
            from core.io_utils import atomic_write_text
            atomic_write_text(path, json.dumps(full, ensure_ascii=False, indent=2))
    except Exception as e:  # karşılaştırma bilgisi olmadan da rapor geçerlidir
        print(f"[app] Önceki analizle karşılaştırma eklenemedi: {e}")


def _delta(a, b):
    return round(a - b, 1) if a is not None and b is not None else None


@app.errorhandler(HTTPException)
def _http_error(e):
    if request.path.startswith("/api/"):
        msg = e.description
        if e.code == 413:
            msg = "Dosya çok büyük (en fazla 1 GB)."
        elif e.code == 404 and "requested URL was not found" in (msg or ""):
            msg = "Bulunamadı."
        return jsonify({"error": msg}), e.code
    return e


@app.errorhandler(Exception)
def _any_error(e):
    import traceback
    traceback.print_exc()
    if request.path.startswith("/api/"):
        return jsonify({"error": f"Sunucu hatası: {e}"}), 500
    return "Sunucu hatası", 500


# ------------------------------------------------------------------ sayfalar
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/media/<path:name>")
def media(name):
    path = resolve_video(name)
    return send_from_directory(os.path.dirname(path), os.path.basename(path), conditional=True)


@app.route("/results/<path:name>")
def results_file(name):
    p = _result_path(name)
    return send_from_directory(RESULT_DIR, os.path.basename(p), conditional=True,
                               as_attachment=request.args.get("dl") == "1")


# ------------------------------------------------------------------ video API
@app.route("/api/videos")
def api_videos():
    items = []
    for name, path in list_videos().items():
        try:
            info = video_info(path)
        except Exception:
            info = {"duration": 0, "width": 0, "height": 0, "fps": 0}
        items.append({"name": name, "size_mb": round(os.path.getsize(path) / 1e6, 1),
                      "deletable": os.path.dirname(path) == VIDEO_DIR,
                      "recording": name.startswith("kayit_"), "mtime": os.path.getmtime(path), **info})
    return jsonify(items)


@app.route("/api/thumb/<path:name>")
def api_thumb(name):
    path = resolve_video(name)
    key = re.sub(r"[^A-Za-z0-9\-_.]", "_", name.translate(_TR))
    tp = os.path.join(THUMB_DIR, f"{key}_{int(os.path.getmtime(path))}.jpg")
    if not os.path.exists(tp):
        cap = open_video(path)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.3))
        ok, fr = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, fr = cap.read()
        cap.release()
        if not ok:
            abort(404)
        s = 360 / max(fr.shape[:2])
        fr = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)))
        imwrite(tp, fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return send_from_directory(THUMB_DIR, os.path.basename(tp))


@app.route("/api/upload", methods=["POST"])
def api_upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "Dosya seçilmedi"}), 400
    if not f.filename.lower().endswith(VIDEO_EXT):
        return jsonify({"error": "Desteklenmeyen dosya türü. mp4, mov, avi, mkv, webm veya m4v yükleyin."}), 400
    name = safe_name(f.filename)
    path = os.path.join(VIDEO_DIR, name)
    f.save(path)
    cap = open_video(path)
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if not ok:
        os.remove(path)
        return jsonify({"error": "Video okunamadı (bozuk dosya veya desteklenmeyen codec)."}), 400
    return jsonify({"name": name})


@app.route("/api/videos/<path:name>", methods=["DELETE"])
def api_delete_video(name):
    path = resolve_video(name)
    if os.path.dirname(path) != VIDEO_DIR:
        return jsonify({"error": "Yalnızca yüklenen / kaydedilen videolar silinebilir."}), 400
    os.remove(path)
    return jsonify({"ok": True})


@app.route("/api/trim", methods=["POST"])
def api_trim():
    """Videonun bir bölümünü yeni bir video olarak kaydeder (uzun referanslardan tek hareketi ayırmak için)."""
    data = request.get_json(force=True)
    src = resolve_video(data.get("name"))
    start, end = float(data.get("start", 0)), float(data.get("end", 0))
    if end - start < 0.3:
        return jsonify({"error": "Seçilen bölüm çok kısa (en az 0,3 sn)."}), 400
    import imageio_ffmpeg
    stem = os.path.splitext(os.path.basename(src))[0]
    out_name = safe_name(f"{stem}_kesit_{start:.1f}-{end:.1f}".replace(".", "_") + ".mp4")
    out = os.path.join(VIDEO_DIR, out_name)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-ss", f"{start:.3f}", "-i", src, "-t", f"{end - start:.3f}",
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
           "-movflags", "+faststart", out]
    r = subprocess.run(cmd, capture_output=True, timeout=600,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0 or not os.path.exists(out):
        return jsonify({"error": "Kesme başarısız: " + r.stderr.decode("utf-8", "ignore")[-300:]}), 500
    return jsonify({"name": out_name})


APP_VERSION = "3.2"


@app.route("/api/system")
def api_system():
    """Arayüzdeki 'Sistem' bilgisi: donanım, model dosyaları, disk kullanımı."""
    from core.pose_detector import MODEL_FILES, pick_device
    dev = pick_device()
    name = "CPU"
    if dev != "cpu":
        try:
            import torch
            name = "GPU · " + torch.cuda.get_device_name(0)
        except Exception:
            name = "GPU"

    def folder_mb(d):
        total = 0
        for root, _, files in os.walk(d):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        return round(total / 1e6, 1)
    return jsonify({
        "version": APP_VERSION, "device": name,
        "models": {k: os.path.exists(os.path.join(BASE_DIR, v)) for k, v in MODEL_FILES.items()},
        "storage_mb": {"videos": folder_mb(VIDEO_DIR), "results": folder_mb(RESULT_DIR), "cache": folder_mb(CACHE_DIR)},
    })


@app.route("/api/cameras")
def api_cameras():
    s = live["session"]
    if s and s.is_alive():
        return jsonify({"error": "Canlı oturum açıkken kameralar taranamaz."}), 409
    return jsonify(list_cameras())


# ------------------------------------------------------------------ çevrimdışı analiz
def _run_job(job_id, ref_path, user_path, opts):
    def cb(stage, p):
        with jobs_lock:
            jobs[job_id].update(stage=stage, progress=round(p, 3))

    def cancelled():
        return jobs[job_id].get("cancel", False)
    try:
        with jobs_lock:
            jobs[job_id]["stage"] = "Sırada bekliyor (başka bir analiz sürüyor)"
        with analysis_slot:
            if cancelled():
                raise Cancelled()
            report = analyze_videos(ref_path, user_path, RESULT_DIR, CACHE_DIR, cb, should_stop=cancelled, **opts)
        _attach_previous(report)
        with jobs_lock:
            jobs[job_id].update(status="done", result=report, progress=1.0, stage="Tamamlandı")
    except Cancelled:
        with jobs_lock:
            jobs[job_id].update(status="cancelled", stage="İptal edildi")
    except Exception as e:
        import traceback
        traceback.print_exc()
        with jobs_lock:
            jobs[job_id].update(status="error", error=str(e))


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(force=True)
    ref_path = resolve_video(data.get("reference"))
    user_path = resolve_video(data.get("user"))
    opts = {
        "mirror": data.get("mirror", "auto") if data.get("mirror") in ("auto", "on", "off") else "auto",
        "strictness": data.get("strictness") if data.get("strictness") in ("easy", "normal", "hard") else "normal",
        "slow": min(1.0, max(0.1, float(data.get("slow", 0.5)))),
        "pause_on_errors": bool(data.get("pause", True)),
        "focus": data.get("focus") if data.get("focus") in ("full", "upper", "lower") else "full",
        "quality": data.get("quality") if data.get("quality") in ("fast", "accurate") else "fast",
    }
    job_id = uuid.uuid4().hex[:10]
    with jobs_lock:
        # eski işleri temizle
        for k in [k for k, v in jobs.items() if time.time() - v["created"] > 3600 and v["status"] != "running"]:
            jobs.pop(k, None)
        jobs[job_id] = {"status": "running", "stage": "Başlatılıyor", "progress": 0.0,
                        "result": None, "error": None, "created": time.time()}
    threading.Thread(target=_run_job, args=(job_id, ref_path, user_path, opts), daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/jobs/<job_id>")
def api_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify({"error": "İş bulunamadı (sunucu yeniden başlatılmış olabilir)."}), 404
        return jsonify(job)


@app.route("/api/jobs/<job_id>/cancel", methods=["POST"])
def api_job_cancel(job_id):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id]["cancel"] = True
    return jsonify({"ok": True})


@app.route("/api/history")
def api_history():
    items = []
    for p in sorted(glob.glob(os.path.join(RESULT_DIR, "*.json")), key=os.path.getmtime, reverse=True)[:200]:
        try:
            r = _load_report(p)
        except Exception:
            continue
        for k in ("timeline", "video_times", "joints", "phases", "series", "key_poses", "events"):
            r.pop(k, None)
        items.append(r)
    return jsonify(items)


@app.route("/api/history/<path:name>", methods=["DELETE"])
def api_delete_history(name):
    p = _result_path(name)
    if not p.endswith(".json"):
        abort(400)
    base = os.path.splitext(os.path.basename(p))[0]
    for f in glob.glob(os.path.join(RESULT_DIR, glob.escape(base) + "*")):
        try:
            os.remove(f)
        except OSError:
            pass
    return jsonify({"ok": True})


@app.route("/api/report/<path:name>")
def api_report(name):
    p = _result_path(name)
    if not p.endswith(".json"):
        abort(404)
    return jsonify(_load_report(p))


@app.route("/api/report_pdf/<path:name>")
def api_report_pdf(name):
    p = _result_path(name)
    if not p.endswith(".json"):
        abort(404)
    rep = _load_report(p)
    if rep.get("type") == "live":
        abort(400, "Canlı oturumlar için PDF rapor yok.")
    pdf = os.path.splitext(p)[0] + ".pdf"
    if not os.path.exists(pdf) or os.path.getmtime(pdf) < os.path.getmtime(p):
        try:
            from core.report_pdf import build_pdf
        except ImportError:
            abort(500, "PDF için 'reportlab' gerekli: pip install reportlab")
        build_pdf(rep, pdf, RESULT_DIR)
    return send_from_directory(RESULT_DIR, os.path.basename(pdf), as_attachment=True)


# ------------------------------------------------------------------ canlı mod
@app.route("/api/live/start", methods=["POST"])
def api_live_start():
    data = request.get_json(force=True)
    ref_path = resolve_video(data.get("reference"))
    src = str(data.get("source", "camera:0"))
    is_cam = src.startswith("camera:")
    source = int(src.split(":", 1)[1]) if is_cam else resolve_video(src)
    record_path = None
    if is_cam and data.get("record"):
        record_path = os.path.join(VIDEO_DIR, f"kayit_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
    with live_lock:
        old = live["session"]
        if old:
            old.stop()
        s = LiveSession(ref_path, source, speed=float(data.get("speed", 1.0)),
                        mirror=data.get("mirror", "auto"), loop=bool(data.get("loop", True)),
                        cache_dir=CACHE_DIR, strictness=data.get("strictness", "normal"),
                        focus=data.get("focus", "full"), record_path=record_path, results_dir=RESULT_DIR)
        s.start()
        live["session"] = s
    return jsonify({"ok": True, "recording": bool(record_path)})


@app.route("/api/live/stop", methods=["POST"])
def api_live_stop():
    with live_lock:
        s = live["session"]
        if s:
            s.stop()
            return jsonify({"ok": True, "summary": s.status(touch=False).get("summary")})
    return jsonify({"ok": True, "summary": None})


@app.route("/api/live/status")
def api_live_status():
    s = live["session"]
    if not s:
        return jsonify({"phase": "idle"})
    return jsonify(s.status())


def _mjpeg(which, session):
    last, idle_since = -1, time.time()
    while True:
        if live["session"] is not session:
            return  # yeni oturum başladı: bu yayın biter, tarayıcı yenisini açar
        fid, ref_jpg, user_jpg = session.frames()
        jpg = ref_jpg if which == "ref" else user_jpg
        if fid == last or jpg is None:
            if not session.is_alive() and time.time() - idle_since > 2.0:
                return
            time.sleep(0.02)
            continue
        last, idle_since = fid, time.time()
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"


@app.route("/live/<which>.mjpg")
def live_feed(which):
    if which not in ("ref", "user"):
        abort(404)
    s = live["session"]
    if not s:
        abort(404)
    return Response(_mjpeg(which, s), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "127.0.0.1")
    url = f"http://127.0.0.1:{port}"
    print("\n=======================================================")
    print("  HareketKoçu web arayüzü başlatıldı")
    print(f"  Tarayıcıda aç: {url}")
    if host != "127.0.0.1":
        print("  UYARI: Sunucu ağdaki diğer cihazlara açık (kamera görüntüsü dahil).")
    print("  Kapatmak için bu pencerede Ctrl+C")
    print("=======================================================\n")
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False, threaded=True)
