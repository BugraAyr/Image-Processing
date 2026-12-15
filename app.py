"""
HareketKoçu — web server.

    python app.py            -> http://127.0.0.1:5050

Environment variables
    PORT=5050           server port (5000 is taken by AirPlay on macOS)
    HOST=127.0.0.1      only this computer; HOST=0.0.0.0 exposes it to the network
    NO_BROWSER=1        do not open a browser tab on start
"""
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
import traceback
import uuid
import webbrowser

import cv2
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

from core.analysis import _json_safe, analyze, prune_results
from core.evidence import evidence
from core.comparator import TOLERANCES
from core.features import feature_meta
from core.io_utils import atomic_write_text
from core.live import LiveSession, reset_live_detector
from core.motion import Cancelled
from core.overlay import VARIANT_FILES
from core.moves import VIDEO_EXT, MoveLibrary
from core.pipeline import Inspector, read_frame
import core.pose_detector as posedet
from core.pose_detector import PoseDetector, pick_device

BASE = os.path.dirname(os.path.abspath(__file__))
MOVES = os.path.join(BASE, "moves")
UPLOADS = os.path.join(BASE, "uploads")
RECORDINGS = os.path.join(BASE, "recordings")
RESULTS = os.path.join(BASE, "results")
CACHE = os.path.join(BASE, "cache")
THUMBS = os.path.join(CACHE, "thumbs")
for d in (UPLOADS, RECORDINGS, RESULTS, CACHE, THUMBS):
    os.makedirs(d, exist_ok=True)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024
app.json.ensure_ascii = False


@app.after_request
def _security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Content-Security-Policy", "frame-ancestors 'none'")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    resp.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
    return resp

library = MoveLibrary(MOVES, CACHE)
inspector = Inspector()
jobs, jobs_lock = {}, threading.Lock()
analysis_slot = threading.Semaphore(1)       # one analysis at a time (CPU bound)
_analysis_det = None                         # lazily initialized, owned by analysis_slot
live_sessions, live_lock = {}, threading.Lock()
LIVE_TTL_SEC = 1800
LIVE_MAX_SESSIONS = 4
MAX_RESULTS = 20


def _get_analysis_detector():
    global _analysis_det
    if _analysis_det is None:
        _analysis_det = PoseDetector()
    return _analysis_det


class UserError(Exception):
    """An error with a stable key the browser can localize."""

    def __init__(self, key, status=400):
        super().__init__(key)
        self.key, self.status = key, status


@app.errorhandler(UserError)
def _user_error(e):
    return jsonify({"error": e.key}), e.status


@app.errorhandler(Exception)
def _any_error(e):
    if isinstance(e, HTTPException):
        return jsonify({"error": e.name.lower().replace(" ", "_")}), e.code
    traceback.print_exc()
    return jsonify({"error": "server_error", "detail": str(e)}), 500


def _json_body():
    data = request.get_json(silent=True)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise UserError("bad_request")
    return data


def _move(mid):
    try:
        return library.get(mid)
    except KeyError:
        raise UserError("unknown_move", 404)


def _safe(name):
    name = os.path.basename(name or "")
    if not name or name.startswith(".") or not re.fullmatch(r"[\w.\- ]+", name):
        raise UserError("bad_name")
    return name


def _result_dir(rid):
    if not re.fullmatch(r"[\w\-]+", rid or ""):
        raise UserError("bad_name")
    d = os.path.join(RESULTS, rid)
    if not os.path.isfile(os.path.join(d, "report.json")):
        raise UserError("unknown_result", 404)
    return d


def _report(rid):
    with open(os.path.join(_result_dir(rid), "report.json"), encoding="utf-8") as fh:
        return _json_safe(json.load(fh))   # older reports may contain NaN, which browsers cannot parse


# ====================================================================== pages & media
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/media/moves/<mid>/<path:name>")
def media_move(mid, name):
    _move(mid)
    return send_from_directory(os.path.join(MOVES, mid), name, conditional=True)


@app.route("/media/uploads/<mid>/<name>")
def media_upload(mid, name):
    return send_from_directory(os.path.join(UPLOADS, _safe(mid)), _safe(name), conditional=True)


@app.route("/media/results/<rid>/aligned.mp4")
def media_result(rid):
    return send_from_directory(_result_dir(rid), "aligned.mp4", conditional=True, max_age=0)


@app.route("/media/results/<rid>/<name>.mp4")
def media_result_overlay(rid, name):
    fname = f"{name}.mp4"
    if fname not in VARIANT_FILES.values():
        raise UserError("unknown_result", 404)
    d = _result_dir(rid)
    if not os.path.isfile(os.path.join(d, fname)):
        raise UserError("unknown_result", 404)
    return send_from_directory(d, fname, conditional=True, max_age=0)


@app.route("/media/docs/<name>")
def media_docs(name):
    """Figures and the output video committed under docs/media (shown on the evidence page)."""
    name = _safe(name)
    if os.path.splitext(name)[1].lower() not in (".png", ".jpg", ".mp4"):
        abort(404)
    return send_from_directory(os.path.join(BASE, "docs", "media"), name, conditional=True)


# ====================================================================== evidence (the brief's test cases)
def _eval_json(name):
    try:
        with open(os.path.join(BASE, "eval_report", name), encoding="utf-8") as fh:
            return _json_safe(json.load(fh))
    except (OSError, ValueError):
        return None


@app.route("/api/evidence")
def api_evidence():
    lang = request.args.get("lang") if request.args.get("lang") in ("tr", "en") else "en"
    return jsonify({"cases": _json_safe(evidence(RESULTS, lang, BASE, library)),
                    "alignment": _eval_json("alignment.json"), "spatial": _eval_json("spatial.json"),
                    "figure": _figures("spatial_transforms"), "reel": _figures("showreel", ".mp4", en="_en")})


def _figures(stem, ext=".png", en=""):
    """{lang: file name} of a file under docs/media made per language (<stem><en><ext> is English)."""
    out = {}
    for lang, name in (("en", f"{stem}{en}{ext}"), ("tr", f"{stem}_tr{ext}")):
        if os.path.isfile(os.path.join(BASE, "docs", "media", name)):
            out[lang] = name
    return out or None


# ====================================================================== config & moves
@app.route("/api/config")
def api_config():
    return jsonify({"features": feature_meta(),
                    "tolerances": {k: v._asdict() for k, v in TOLERANCES.items()},
                    "device": "GPU (CUDA)" if posedet.BACKEND == "yolo" and pick_device() != "cpu" else "CPU",
                    "backend": posedet.BACKEND, "backends": posedet.available_backends(),
                    "input_size": posedet.INPUT_SIZE,
                    "model": posedet.MODEL_NAMES["accurate"], "model_live": posedet.MODEL_NAMES["fast"]})


@app.route("/api/backend", methods=["POST"])
def api_backend():
    """Switch the pose model (settings dialog). Waits for a running analysis, then prepares the
    references again with the new model in the background."""
    global _analysis_det
    name = str(_json_body().get("backend", "")).lower()
    if name not in posedet.available_backends():
        raise UserError("bad_backend")
    with analysis_slot:
        if name != posedet.BACKEND:
            posedet.set_backend(name)
            if _analysis_det is not None:
                _analysis_det.close()
            _analysis_det = None
            inspector.reset()
            reset_live_detector()
            library.reset()
            library.warm(PoseDetector)
    return api_config()


@app.route("/api/moves")
def api_moves():
    return jsonify([library.summary(m, UPLOADS) for m in library.ids()])


@app.route("/api/moves/<mid>/prepare", methods=["POST"])
def api_move_prepare(mid):
    """The page shows a move whose reference is still waiting to be prepared: prepare it next."""
    _move(mid)
    return jsonify({"queued_first": library.prioritize(mid)})


@app.route("/api/moves/<mid>/motion")
def api_move_motion(mid):
    _move(mid)
    if not os.path.exists(library.reference_path(mid)):
        raise UserError("reference_missing", 404)
    return jsonify(library.motion_payload(mid))


def _video_thumb(video_path, sec=1.0, max_w=360):
    if not os.path.isfile(video_path):
        raise UserError("reference_missing", 404)
    st = os.stat(video_path)
    key = hashlib.sha1(f"{os.path.abspath(video_path)}|{st.st_mtime_ns}|{st.st_size}|{sec}|{max_w}".encode()).hexdigest()[:16] + ".jpg"
    out = os.path.join(THUMBS, key)
    if not os.path.isfile(out):
        cap = cv2.VideoCapture(video_path)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            idx = int(sec * fps)
            if n > 0 and idx >= n:
                idx = n // 3
            if idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, img = cap.read()
            if not ok or img is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, img = cap.read()
        finally:
            cap.release()
        if not ok or img is None:
            abort(404)
        h, w = img.shape[:2]
        if w > max_w:
            img = cv2.resize(img, (max_w, max(1, round(h * max_w / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            abort(500)
        tmp = f"{out}.{uuid.uuid4().hex[:6]}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(buf.tobytes())
        os.replace(tmp, out)
    return send_from_directory(THUMBS, key, conditional=True, max_age=86400)


@app.route("/api/moves/<mid>/thumb.jpg")
def api_move_thumb(mid):
    _move(mid)
    attempt = request.args.get("attempt")
    if attempt:
        path, _ = _attempt_path(mid, attempt)
        return _video_thumb(path, sec=1.2)
    return _video_thumb(library.reference_path(mid), sec=1.0)


@app.route("/api/moves/custom", methods=["POST"])
def api_custom_move():
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(VIDEO_EXT):
        raise UserError("bad_video")
    ext = os.path.splitext(f.filename)[1].lower()
    raw_name = (request.form.get("name") or os.path.splitext(f.filename)[0]).strip()[:48] or "Custom reference"
    slug = re.sub(r"[^\w\-]+", "-", raw_name.lower()).strip("-")[:24] or "move"
    mid = f"custom-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}-{slug}"
    mdir = os.path.join(MOVES, mid)
    os.makedirs(mdir, exist_ok=True)
    ref_file = f"reference{ext}"
    f.save(os.path.join(mdir, ref_file))
    manifest = {
        "order": 50,
        "custom": True,
        "name": {"tr": raw_name, "en": raw_name},
        "summary": {"tr": "Kullanıcı tarafından yüklenen özel referans video.", "en": "Custom reference video uploaded by the user."},
        "key_joints": ["right_elbow", "right_shoulder", "left_knee", "right_knee"],
        "focus": "full",
        "mirror": "auto",
        "reference": ref_file,
        "attempts": [],
    }
    atomic_write_text(os.path.join(mdir, "move.json"), json.dumps(manifest, ensure_ascii=False, indent=2))

    def _warm_custom():
        try:
            with analysis_slot:
                library.motion(mid, _get_analysis_detector())
        except Exception as e:  # pragma: no cover
            library.set_error(mid, e)
            print(f"[moves] custom {mid}: {e}")

    threading.Thread(target=_warm_custom, daemon=True).start()
    return jsonify(library.summary(mid, UPLOADS)), 201


@app.route("/api/moves/<mid>/upload", methods=["POST"])
def api_upload(mid):
    _move(mid)
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(VIDEO_EXT):
        raise UserError("bad_video")
    stem = re.sub(r"[^\w\-]+", "_", os.path.splitext(f.filename)[0]).strip("_")[:40] or "video"
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{stem}{os.path.splitext(f.filename)[1].lower()}"
    d = os.path.join(UPLOADS, mid)
    os.makedirs(d, exist_ok=True)
    f.save(os.path.join(d, name))
    return jsonify({"id": "upload:" + name, "name": name})


# ====================================================================== analysis jobs
def _attempt_path(mid, attempt):
    kind, _, name = (attempt or "").partition(":")
    if kind == "bundled":
        for a in library.attempts(mid):
            if a["id"] == attempt:
                return a["path"], "video"
    elif kind == "upload":
        p = os.path.join(UPLOADS, mid, _safe(name))
        if os.path.exists(p):
            return p, "upload"
    elif kind == "recording":
        p = os.path.join(RECORDINGS, _safe(name))
        if os.path.exists(p):
            return p, "live"
    raise UserError("unknown_attempt", 404)


def _run_job(job_id, mid, user_path, source, opts):
    def cancelled():
        with jobs_lock:
            return jobs.get(job_id, {}).get("cancel", False)

    def cb(stage, p, info):
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id].update(stage=stage, progress=round(p, 3), info=info)

    try:
        with jobs_lock:
            jobs[job_id]["stage"] = "queued"
        with analysis_slot:
            with jobs_lock:
                jobs[job_id]["info"] = {}
            if cancelled():
                raise Cancelled()
            ref_motion = library.motion(mid) if library.ready(mid) else None
            report = analyze(library.reference_path(mid), user_path, RESULTS, CACHE, cb, should_stop=cancelled,
                             move_id=mid, source=source, detector=_get_analysis_detector, ref_motion=ref_motion,
                             **opts)
            protected = {c["result"]["id"] for c in evidence(RESULTS, "en", BASE) if c.get("result")}
            protected |= {c["result"]["id"] for c in evidence(RESULTS, "tr", BASE) if c.get("result")}
            prune_results(RESULTS, keep=MAX_RESULTS, protected=protected)
        with jobs_lock:
            jobs[job_id].update(status="done", result=report["id"], stage="done", progress=1.0)
    except Cancelled:
        with jobs_lock:
            jobs[job_id].update(status="cancelled")
    except Exception as e:
        traceback.print_exc()
        with jobs_lock:
            jobs[job_id].update(status="error", error=str(e).split(":")[0] if ":" in str(e) else str(e))


def _start_job(mid, user_path, source, strictness, lang=None):
    move = _move(mid)
    opts = {"strictness": strictness if strictness in TOLERANCES else "normal",
            "overlay_lang": lang if lang in ("tr", "en") else "tr",
            "focus": move.get("focus", "full"), "mirror": move.get("mirror", "auto"),
            "track_ball": move.get("category") not in ("fitness", "yoga")}
    job_id = uuid.uuid4().hex[:10]
    with jobs_lock:
        for k in [k for k, v in jobs.items() if v["status"] != "running" and time.time() - v["created"] > 3600]:
            jobs.pop(k, None)
        # the same attempt already waiting or running (a second click): follow that job instead of
        # queueing the same analysis again behind it
        key = (mid, os.path.abspath(user_path), opts["strictness"], opts["overlay_lang"])
        for k, v in jobs.items():
            if v["status"] == "running" and v.get("key") == key and not v.get("cancel"):
                return k
        ahead = sum(1 for v in jobs.values() if v["status"] == "running")
        jobs[job_id] = {"status": "running", "stage": "queued", "progress": 0.0, "info": {"ahead": ahead},
                        "result": None, "error": None, "created": time.time(), "key": key}
    threading.Thread(target=_run_job, args=(job_id, mid, user_path, source, opts), daemon=True).start()
    return job_id


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = _json_body()
    mid = data.get("move")
    _move(mid)
    path, source = _attempt_path(mid, data.get("attempt"))
    return jsonify({"job": _start_job(mid, path, source, data.get("strictness"), data.get("lang"))})


@app.route("/api/jobs/<job_id>")
def api_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise UserError("unknown_job", 404)
        return jsonify({k: v for k, v in job.items() if k not in ("cancel", "key")})


@app.route("/api/jobs/<job_id>/cancel", methods=["POST"])
def api_job_cancel(job_id):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id]["cancel"] = True
    return jsonify({"ok": True})


# ====================================================================== results
@app.route("/api/results")
def api_results():
    move = request.args.get("move")
    out = []
    for rid in sorted(os.listdir(RESULTS), reverse=True):
        p = os.path.join(RESULTS, rid, "report.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as fh:
                r = json.load(fh)
        except (OSError, ValueError):
            continue
        if move and r.get("move") != move:
            continue
        out.append({"id": r["id"], "created": r["created"], "move": r.get("move"), "source": r.get("source"),
                    "scores": r["scores"], "reps": len(r.get("reps", [])),
                    "user": os.path.basename(r["user"]["path"])})
        if len(out) >= 40:
            break
    return jsonify(out)


@app.route("/api/results/<rid>")
def api_result(rid):
    return jsonify(_report(rid))


@app.route("/api/results/<rid>", methods=["DELETE"])
def api_result_delete(rid):
    d = _result_dir(rid)
    shutil.rmtree(d)
    return jsonify({"ok": True, "id": rid})


@app.route("/api/results/<rid>/frame/<who>/<int:i>.jpg")
def api_result_frame(rid, who, i):
    r = _report(rid)
    if who not in ("user", "reference"):
        abort(404)
    fr = read_frame(os.path.join(BASE, r[who]["path"]), i)
    return _jpeg(fr)


@app.route("/api/results/<rid>/still/<name>/<int:i>.jpg")
def api_result_still(rid, name, i):
    """Frame i of one of the result's overlay videos (a thumbnail for the evidence page)."""
    fname = VARIANT_FILES.get(name)
    path = fname and os.path.join(_result_dir(rid), fname)
    if not path or not os.path.isfile(path):
        abort(404)
    fr = read_frame(path, i)
    w = request.args.get("w", "480")
    w = int(w) if w.isdigit() else 480
    if 80 <= w < fr.shape[1]:
        fr = cv2.resize(fr, (w, int(round(fr.shape[0] * w / fr.shape[1]))), interpolation=cv2.INTER_AREA)
    return _jpeg(fr)


@app.route("/api/results/<rid>/inspect/<who>/<int:i>")
def api_inspect(rid, who, i):
    r = _report(rid)
    if who not in ("user", "reference"):
        abort(404)
    mirrored = (who == "user") and bool(r.get("mirrored"))
    return jsonify(inspector.inspect(os.path.join(BASE, r[who]["path"]), i, mirrored=mirrored))


@app.route("/api/results/<rid>/input/<who>/<int:i>.jpg")
def api_network_input(rid, who, i):
    r = _report(rid)
    if who not in ("user", "reference"):
        abort(404)
    return _jpeg(Inspector.network_input(os.path.join(BASE, r[who]["path"]), i))


@app.route("/api/results/<rid>/ball-mask/<kind>/<who>/<int:i>.jpg")
def api_ball_mask(rid, kind, who, i):
    r = _report(rid)
    if who not in ("user", "reference") or kind not in ("hsv", "morph"):
        abort(404)
    return _jpeg(Inspector.ball_mask(os.path.join(BASE, r[who]["path"]), i, kind=kind))


def _jpeg(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("encode_failed")
    resp = app.response_class(buf.tobytes(), mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "max-age=3600"
    return resp


# ====================================================================== live
@app.route("/api/live/start", methods=["POST"])
def api_live_start():
    data = _json_body()
    mid = data.get("move")
    move = _move(mid)
    ref = library.motion(mid)
    strict = data.get("strictness") if data.get("strictness") in TOLERANCES else "normal"
    session = LiveSession(ref, strictness=strict, focus=move.get("focus", "full"), mirror=move.get("mirror", "auto"))
    sid = uuid.uuid4().hex[:10]
    now = time.time()
    with live_lock:
        for k in [k for k, v in live_sessions.items() if now - v["touched"] > LIVE_TTL_SEC]:
            live_sessions.pop(k, None)
        while len(live_sessions) >= LIVE_MAX_SESSIONS:
            oldest = min(live_sessions, key=lambda k: live_sessions[k]["touched"])
            live_sessions.pop(oldest, None)
        live_sessions[sid] = {"session": session, "move": mid, "strictness": strict, "touched": now}
    return jsonify({"session": sid})


def _live(sid):
    with live_lock:
        entry = live_sessions.get(sid)
        if not entry:
            raise UserError("live_session_ended", 409)
        entry["touched"] = time.time()
        return entry["session"]


@app.route("/api/live/frame", methods=["POST"])
def api_live_frame():
    s = _live(request.args.get("sid"))
    try:
        t = float(request.args.get("t", 0))
        rep = int(request.args.get("rep", 1))
    except (TypeError, ValueError):
        raise UserError("bad_request")
    if not math.isfinite(t):
        raise UserError("bad_request")
    try:
        return jsonify(s.process(request.get_data(), t, request.args.get("active") == "1", rep))
    except ValueError as e:
        raise UserError(str(e))


@app.route("/api/live/stop", methods=["POST"])
def api_live_stop():
    data = _json_body()
    sid = data.get("session")
    with live_lock:
        entry = live_sessions.pop(sid, None)
    if not entry:
        raise UserError("live_session_ended", 409)
    s, mid, strict = entry["session"], entry["move"], entry["strictness"]
    out = {"summary": s.summary(), "job": None}
    if data.get("analyze") and out["summary"]["reps"]:
        name = f"live-{time.strftime('%Y%m%d-%H%M%S')}-{sid}.mp4"
        path = s.save_recording(os.path.join(RECORDINGS, name), CACHE)
        if path:
            out["recording"] = "recording:" + name
            out["job"] = _start_job(mid, path, "live", strict, data.get("lang"))
    return jsonify(out)


# ====================================================================== main
def main():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5050"))
    library.warm(PoseDetector)
    url = f"http://127.0.0.1:{port}"
    print(f"\n  HareketKoçu  ->  {url}\n")
    if not os.environ.get("NO_BROWSER") and not os.environ.get("WERKZEUG_RUN_MAIN"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
