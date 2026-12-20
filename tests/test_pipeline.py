"""
Integration tests on the real clips of the move library (skipped if `python tools/fetch_moves.py`
has not been run):  python -m pytest -q
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MOVE = os.path.join(ROOT, "moves", "set-shot")
REF = os.path.join(MOVE, "reference.mp4")
GOOD = os.path.join(MOVE, "attempts", "wide-camera.mp4")
BAD = os.path.join(MOVE, "attempts", "other-player.mp4")
CACHE = os.path.join(ROOT, "cache")
need = pytest.mark.skipif(not all(os.path.exists(p) for p in (REF, GOOD, BAD)), reason="run tools/fetch_moves.py")
pytestmark = pytest.mark.integration


@need
def test_self_comparison_is_perfect(tmp_path):
    from core.analysis import analyze
    r = analyze(REF, REF, str(tmp_path), CACHE, render_video=False)
    assert r["scores"]["overall"] >= 99 and r["events"] == []


@need
def test_scores_rank_attempts_and_report_is_complete(tmp_path):
    from core.analysis import analyze
    good = analyze(REF, GOOD, str(tmp_path), CACHE, render_video=True, move_id="set-shot")
    bad = analyze(REF, BAD, str(tmp_path), CACHE, render_video=False, move_id="set-shot")
    assert good["scores"]["overall"] > 90 > bad["scores"]["overall"]
    assert bad["scores"]["rom"] < 70                     # a different shooting style: range of motion is flagged
    n = good["user"]["frames"]
    assert len(good["frames"]["score"]) == len(good["frames"]["status"]) == n
    assert good["overlay"]["frames"] == n and len(good["overlay"]["ref"]) == n
    assert os.path.getsize(os.path.join(tmp_path, good["id"], "aligned.mp4")) > 10_000
    d = good["dtw"]
    assert len(d["cells"]) == d["rows"] * d["cols"] and d["paths"]
    assert all(len(s["user"]) == len(s["ref"]) == len(s["user_raw"]) == n for s in good["series"])
    assert not good["user"]["path"].startswith("/") and "\\" not in good["user"]["path"]
    json.dumps(good, allow_nan=False)                   # browsers reject NaN
    # the frame score the browser recomputes in the "Scoring" stage equals the server's
    tol, w = good["tolerance"], good["weights"]
    for i in range(0, n, 7):
        if good["frames"]["score"][i] is None:
            continue
        rows = [(abs(s["user"][i] - s["ref"][i]), w[s["id"]]) for s in good["series"]
                if s["user"][i] is not None and s["ref"][i] is not None]
        sims = [(min(1, max(0, 1 - (d - tol["ok"]) / (tol["zero"] - tol["ok"]))), wt) for d, wt in rows]
        mine = 100 * (1 - np.sqrt(sum(wt * (1 - s) ** 2 for s, wt in sims) / sum(wt for _, wt in sims)))
        assert mine == pytest.approx(good["frames"]["score"][i], abs=0.6)


@need
def test_live_session_records_and_caches(tmp_path):
    from core.live import LiveSession
    from core.motion import cache_path, extract_motion
    ref = extract_motion(REF, None, CACHE)
    s = LiveSession(ref)
    cap = cv2.VideoCapture(GOOD)
    fps = cap.get(cv2.CAP_PROP_FPS)
    i, out = 0, None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.resize(fr, (640, 360))
        out = s.process(cv2.imencode(".jpg", fr)[1].tobytes(), ref_t=min(i / fps, ref.duration), active=True, rep=1)
        i += 1
    cap.release()
    assert out["kpts"] and len(out["kpts"]) == 51 and out["size"] == [640, 360]
    summ = s.summary()
    assert summ["reps"] and summ["reps"][0]["score"] > 60
    path = s.save_recording(str(tmp_path / "rec.mp4"), str(tmp_path))
    assert path and os.path.exists(cache_path(path, str(tmp_path), "fast"))   # stored under the live model
    t0 = time.time()
    m = extract_motion(path, None, str(tmp_path))       # loads the live keypoints, no detection
    assert time.time() - t0 < 1.0 and len(m) == i


@need
def test_http_api(tmp_path, monkeypatch):
    import app as web
    monkeypatch.setattr(web, "RESULTS", str(tmp_path))
    thumbs_dir = tmp_path / "thumbs"
    thumbs_dir.mkdir()
    monkeypatch.setattr(web, "THUMBS", str(thumbs_dir))
    c = web.app.test_client()
    moves = c.get("/api/moves").get_json()
    assert {m["id"] for m in moves} >= {"set-shot"}
    ref_thumb = c.get("/api/moves/set-shot/thumb.jpg")
    assert ref_thumb.status_code == 200 and ref_thumb.mimetype == "image/jpeg" and len(ref_thumb.data) > 500
    att_thumb = c.get("/api/moves/set-shot/thumb.jpg?attempt=bundled:attempts/next-shot.mp4")
    assert att_thumb.status_code == 200 and att_thumb.mimetype == "image/jpeg" and len(att_thumb.data) > 500
    assert c.get("/api/moves/nope/thumb.jpg").status_code == 404
    assert c.get("/api/moves/set-shot/thumb.jpg?attempt=bundled:../../app.py").status_code == 404
    cfg = c.get("/api/config").get_json()
    assert len(cfg["features"]) == 9 and set(cfg["tolerances"]) == {"easy", "normal", "hard"}
    mo = c.get("/api/moves/set-shot/motion").get_json()
    assert len(mo["kpts"]) == mo["frames"] and mo["strobe"]
    assert c.get("/api/moves/nope/motion").status_code == 404
    assert c.post("/api/analyze", json={"move": "set-shot", "attempt": "bundled:../../app.py"}).status_code == 404
    job = c.post("/api/analyze", json={"move": "set-shot", "attempt": "bundled:attempts/next-shot.mp4"}).get_json()["job"]
    for _ in range(240):
        j = c.get(f"/api/jobs/{job}").get_json()
        if j["status"] != "running":
            break
        time.sleep(0.25)
    assert j["status"] == "done", j
    rid = j["result"]
    r = c.get(f"/api/results/{rid}").get_json()
    assert r["move"] == "set-shot"
    ins = c.get(f"/api/results/{rid}/inspect/user/10").get_json()
    from core.pose_detector import INPUT_SIZE
    assert ins["kpts"] and ins["trace"]["candidates"] and ins["letterbox"]["size"] == INPUT_SIZE
    assert c.get(f"/api/results/{rid}/frame/user/10.jpg").mimetype == "image/jpeg"
    assert c.get(f"/api/results/{rid}/input/reference/3.jpg").status_code == 200
    assert c.get("/api/results/..%2f..%2fapp/frame/user/1.jpg").status_code in (400, 404)
    # the evidence page: a still of the side-by-side video, the four cases, files of docs/media only
    still = c.get(f"/api/results/{rid}/still/compare/5.jpg?w=320")
    assert still.status_code == 200 and still.mimetype == "image/jpeg"
    assert c.get(f"/api/results/{rid}/still/nope/5.jpg").status_code == 404
    ev = c.get("/api/evidence?lang=en").get_json()
    assert [x["key"] for x in ev["cases"]] == ["speed", "space", "difference", "difficult"]
    assert c.get("/media/docs/app.py").status_code == 404


@need
def test_report_has_no_nan_when_the_reference_loses_the_player(tmp_path):
    # the jump-shot reference ends with frames where the player has left: no angles there
    from core.analysis import analyze
    ref = os.path.join(ROOT, "moves", "jump-shot", "reference.mp4")
    att = os.path.join(ROOT, "moves", "jump-shot", "attempts", "teammate-take.mp4")
    r = analyze(ref, att, str(tmp_path), CACHE, render_video=False, move_id="jump-shot")
    json.dumps(r, allow_nan=False)
    with open(os.path.join(tmp_path, r["id"], "report.json"), encoding="utf-8") as fh:
        assert "NaN" not in fh.read()


def test_dtw_keeps_a_take_filmed_in_sync_on_the_diagonal(tmp_path):
    # the side-bend attempt is the other person in the same class video, so the right answer is
    # user frame i = reference frame i; DTW must not stall early and skip the user's last frames
    from core.analysis import analyze
    ref = os.path.join(ROOT, "moves", "side-bend", "reference.mp4")
    att = os.path.join(ROOT, "moves", "side-bend", "attempts", "second-person.mp4")
    if not (os.path.exists(ref) and os.path.exists(att)):
        pytest.skip("run tools/fetch_moves.py")
    r = analyze(ref, att, str(tmp_path), CACHE, render_video=False, move_id="side-bend", track_ball=False)
    inside = np.flatnonzero(np.asarray(r["frames"]["rep"]) > 0)
    n = r["user"]["frames"]
    assert inside[0] <= 5 and inside[-1] >= n - 6
    u2r = np.asarray(r["frames"]["ref_i"])[inside]
    assert np.abs(u2r - inside).mean() < 3


@need
def test_live_recording_repetitions_are_redetected_with_the_accurate_model(tmp_path):
    from core.live import LiveSession
    from core.motion import REFINE_MARGIN_SEC, Cancelled, cache_path, extract_motion
    from core.pose_detector import PoseDetector
    ref = extract_motion(REF, None, CACHE)
    s = LiveSession(ref)
    cap = cv2.VideoCapture(GOOD)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while len(frames) < 90:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(fr, (640, 360)))
    cap.release()
    n = len(frames)
    for i, fr in enumerate(frames):                      # only the middle third is a repetition
        s.process(cv2.imencode(".jpg", fr)[1].tobytes(), ref_t=i / fps, active=n // 3 <= i < 2 * n // 3, rep=1)
    path = s.save_recording(str(tmp_path / "rec.mp4"), str(tmp_path))
    fast = np.load(cache_path(path, str(tmp_path), "fast"))
    # the recording starts with the repetition (first active frame) and keeps the idle frames after it
    assert list(fast["active"]) == [True] * (2 * n // 3 - n // 3) + [False] * (n - 2 * n // 3)

    # a cancel during the re-detection leaves the live keypoints in place
    with pytest.raises(Cancelled):
        extract_motion(path, PoseDetector(quality="accurate"), str(tmp_path), refine_live=True, should_stop=lambda: True)
    assert os.path.exists(cache_path(path, str(tmp_path), "fast"))

    seen = {}
    m = extract_motion(path, PoseDetector(quality="accurate"), str(tmp_path), refine_live=True,
                       progress_cb=lambda p, info: seen.update(info))
    rec_fps = float(fast["fps"])
    act = fast["active"]
    margin = int(round(REFINE_MARGIN_SEC * rec_fps))
    lo, hi = np.where(act)[0][[0, -1]]
    expect = min(len(act), hi + margin + 1) - max(0, lo - margin)
    assert seen["total"] == expect < len(act)              # only the repetition (+ margin) was re-detected
    assert len(m) == len(act)
    assert os.path.exists(cache_path(path, str(tmp_path), "accurate"))
    outside = np.zeros(len(act), bool)
    outside[hi + margin + 1:] = True                       # idle frames after the repetition: live keypoints kept
    assert np.array_equal(m.kpts_raw[outside], fast["kpts"][outside] * m.detected[outside][:, None, None])
