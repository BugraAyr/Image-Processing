"""
AI Hareket Koçu - Web Arayüzü

Referans (orijinal) videodaki hareketi, kullanıcının videosu veya canlı kamerasıyla karşılaştırır.
Çalıştırma:  python app.py   ->  http://127.0.0.1:5000
"""
import glob
import json
import os
import re
import threading
import time
import uuid
import webbrowser

import cv2
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory

from core.live import LiveSession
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
live = {"session": None}
live_lock = threading.Lock()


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
    path = list_videos().get(name)
    if not path:
        abort(404, f"Video bulunamadı: {name}")
    return path


def video_info(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"duration": round(n / fps, 1) if fps else 0, "width": w, "height": h}


def safe_name(name):
    name = os.path.basename(name or "video.mp4")
    stem, ext = os.path.splitext(name)
    stem = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_") or "video"
    ext = ext.lower() if ext.lower() in VIDEO_EXT else ".mp4"
    cand = stem + ext
    i = 2
    while cand in list_videos():
        cand = f"{stem}_{i}{ext}"
        i += 1
    return cand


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
    return send_from_directory(RESULT_DIR, name, conditional=True)


# ------------------------------------------------------------------ video API
@app.route("/api/videos")
def api_videos():
    items = []
    for name, path in list_videos().items():
        info = video_info(path)
        items.append({"name": name, "size_mb": round(os.path.getsize(path) / 1e6, 1),
                      "uploaded": os.path.dirname(path) == VIDEO_DIR, **info})
    return jsonify(items)


@app.route("/api/thumb/<path:name>")
def api_thumb(name):
    path = resolve_video(name)
    tp = os.path.join(THUMB_DIR, re.sub(r"[^\w\-.]", "_", name) + f"_{int(os.path.getmtime(path))}.jpg")
    if not os.path.exists(tp):
        cap = cv2.VideoCapture(path)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.3))
        ok, fr = cap.read()
        cap.release()
        if not ok:
            abort(404)
        s = 360 / max(fr.shape[:2])
        fr = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)))
        cv2.imwrite(tp, fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return send_from_directory(THUMB_DIR, os.path.basename(tp))


@app.route("/api/upload", methods=["POST"])
def api_upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "Dosya seçilmedi"}), 400
    if not f.filename.lower().endswith(VIDEO_EXT):
        return jsonify({"error": "Desteklenmeyen dosya türü"}), 400
    name = safe_name(f.filename)
    f.save(os.path.join(VIDEO_DIR, name))
    return jsonify({"name": name})


# ------------------------------------------------------------------ çevrimdışı analiz
def _run_job(job_id, ref_path, user_path, mirror, strictness="normal", slow=0.5, pause=True):
    def cb(stage, p):
        with jobs_lock:
            jobs[job_id].update(stage=stage, progress=round(p, 3))
    try:
        report = analyze_videos(ref_path, user_path, RESULT_DIR, CACHE_DIR, cb, mirror=mirror,
                                strictness=strictness, slow=slow, pause_on_errors=pause)
        with jobs_lock:
            jobs[job_id].update(status="done", result=report, progress=1.0, stage="Tamamlandı")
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
    job_id = uuid.uuid4().hex[:10]
    with jobs_lock:
        jobs[job_id] = {"status": "running", "stage": "Başlatılıyor", "progress": 0.0,
                        "result": None, "error": None, "created": time.time()}
    threading.Thread(target=_run_job, args=(job_id, ref_path, user_path, data.get("mirror", "auto"),
                                            data.get("strictness", "normal"), float(data.get("slow", 0.5)),
                                            bool(data.get("pause", True))), daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/jobs/<job_id>")
def api_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            abort(404)
        return jsonify(job)


@app.route("/api/history")
def api_history():
    items = []
    for p in sorted(glob.glob(os.path.join(RESULT_DIR, "*.json")), key=os.path.getmtime, reverse=True)[:20]:
        try:
            with open(p, encoding="utf-8") as fh:
                r = json.load(fh)
            r.pop("timeline", None)
            r["report_file"] = os.path.basename(p)
            r["created"] = os.path.getmtime(p)
            items.append(r)
        except Exception:
            pass
    return jsonify(items)


@app.route("/api/report/<path:name>")
def api_report(name):
    p = os.path.join(RESULT_DIR, os.path.basename(name))
    if not os.path.exists(p):
        abort(404)
    with open(p, encoding="utf-8") as fh:
        r = json.load(fh)
    r["report_file"] = os.path.basename(p)
    return jsonify(r)


# ------------------------------------------------------------------ canlı mod
@app.route("/api/live/start", methods=["POST"])
def api_live_start():
    data = request.get_json(force=True)
    ref_path = resolve_video(data.get("reference"))
    src = str(data.get("source", "camera:0"))
    source = int(src.split(":", 1)[1]) if src.startswith("camera:") else resolve_video(src)
    with live_lock:
        if live["session"]:
            live["session"].stop()
        s = LiveSession(ref_path, source, speed=float(data.get("speed", 1.0)),
                        mirror=data.get("mirror", "auto"), loop=bool(data.get("loop", True)),
                        cache_dir=CACHE_DIR, strictness=data.get("strictness", "normal"))
        s.start()
        live["session"] = s
    return jsonify({"ok": True})


@app.route("/api/live/stop", methods=["POST"])
def api_live_stop():
    with live_lock:
        s = live["session"]
        if s:
            s.stop()
            return jsonify({"ok": True, "summary": s.status().get("summary")})
    return jsonify({"ok": True, "summary": None})


@app.route("/api/live/status")
def api_live_status():
    s = live["session"]
    if not s:
        return jsonify({"phase": "idle"})
    return jsonify(s.status())


def _mjpeg(which):
    last = -1
    while True:
        s = live["session"]
        if not s:
            time.sleep(0.1)
            continue
        fid, ref_jpg, user_jpg = s.frames()
        jpg = ref_jpg if which == "ref" else user_jpg
        if fid == last or jpg is None:
            if not s.running and fid == last:
                time.sleep(0.2)
            time.sleep(0.015)
            continue
        last = fid
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"


@app.route("/live/<which>.mjpg")
def live_feed(which):
    if which not in ("ref", "user"):
        abort(404)
    return Response(_mjpeg(which), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    url = f"http://127.0.0.1:{port}"
    print("\n=======================================================")
    print("  AI Hareket Koçu web arayüzü başlatıldı")
    print(f"  Tarayıcıda aç: {url}")
    print("=======================================================\n")
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
