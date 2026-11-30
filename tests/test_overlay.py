"""
Overlay (semi-transparent) video: alignment maths, analysis report field, failure isolation, HTTP.
"""
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.overlay import ALIGN_ESTIMATE, ALIGN_NONE, ALIGN_OK, align_sequence, estimate_similarity, warp_points  # noqa: E402
from core.pose_detector import KP  # noqa: E402

REF = os.path.join(ROOT, "moves", "jump-shot", "reference.mp4")
ATT = os.path.join(ROOT, "moves", "jump-shot", "attempts", "teammate-take.mp4")
CACHE = os.path.join(ROOT, "cache")
need = pytest.mark.skipif(not (os.path.exists(REF) and os.path.exists(ATT)), reason="run tools/fetch_moves.py")


def _body(seed=0):
    rng = np.random.default_rng(seed)
    k = np.zeros((17, 3), np.float32)
    k[:, :2] = rng.uniform(50, 400, (17, 2))
    k[:, 2] = 0.9
    return k


def _sim(s, deg, tx, ty):
    th = np.deg2rad(deg)
    return np.array([[s * np.cos(th), -s * np.sin(th), tx], [s * np.sin(th), s * np.cos(th), ty]])


def test_similarity_recovers_known_transform_even_with_one_outlier():
    T = _sim(1.3, 20, 40, -25)
    user = _body()
    ref = user.copy()
    ref[:, :2] = user[:, :2] @ T[:, :2].T + T[:, 2]
    M = estimate_similarity(user, ref)
    assert M is not None and np.allclose(M, T, atol=1e-3)
    assert np.allclose(warp_points(user, M)[:, :2], ref[:, :2], atol=1e-2)
    ref2 = ref.copy()
    ref2[KP["LEFT_HIP"], :2] += 120                      # one anchor is wrong: LMEDS must ignore it
    M2 = estimate_similarity(user, ref2)
    assert M2 is not None and np.allclose(M2, T, atol=0.05)


def test_cue_message_is_turkish_with_joint_name():
    from core.overlay import cue_message
    assert cue_message({"id": "right_knee", "dir": "low"}) == "Sağ diz: Sağ dizini biraz düzleştir"


def test_similarity_needs_reliable_anchors():
    user, ref = _body(1), _body(2)
    assert estimate_similarity(None, ref) is None
    low = user.copy()
    low[:, 2] = 0.1
    assert estimate_similarity(low, ref) is None
    one = user.copy()
    one[[KP["LEFT_SHOULDER"], KP["RIGHT_SHOULDER"], KP["LEFT_HIP"]], 2] = 0.1   # only 1 anchor left
    assert estimate_similarity(one, ref) is None


def test_align_sequence_fills_gaps_with_last_valid_and_flags_them():
    T = _sim(1.0, 0, 10, 5)
    mats = [None, T, T, None, None, T]
    out, st = align_sequence(mats)
    assert list(st) == [ALIGN_ESTIMATE, ALIGN_OK, ALIGN_OK, ALIGN_ESTIMATE, ALIGN_ESTIMATE, ALIGN_OK]
    assert all(np.allclose(m, T, atol=1e-6) for m in out)
    out, st = align_sequence([None, None])
    assert out == [None, None] and list(st) == [ALIGN_NONE, ALIGN_NONE]


@pytest.fixture(scope="module")
def blend_result(tmp_path_factory):
    if not (os.path.exists(REF) and os.path.exists(ATT)):
        pytest.skip("run tools/fetch_moves.py")
    from core.analysis import analyze
    out = tmp_path_factory.mktemp("results")
    return analyze(REF, ATT, str(out), CACHE, render_video=True, move_id="jump-shot"), out


@need
def test_report_has_blend_field_and_video(blend_result):
    r, out = blend_result
    b = r["blend"]
    assert b["error"] is None and b["video"] == f"{r['id']}/overlay.mp4"
    path = os.path.join(out, r["id"], "overlay.mp4")
    assert os.path.getsize(path) > 10_000
    cap = cv2.VideoCapture(path)
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == b["frames"] == r["user"]["frames"]
    finally:
        cap.release()
    a = b["align"]
    assert a["measured"] + a["estimated"] + a["none"] == b["frames"]


@need
def test_delete_removes_overlay_and_http_smoke(blend_result, monkeypatch, tmp_path):
    import shutil
    import app as web
    r, out = blend_result
    work = tmp_path / "res"
    shutil.copytree(os.path.join(out, r["id"]), work / r["id"])
    monkeypatch.setattr(web, "RESULTS", str(work))
    c = web.app.test_client()
    assert c.get(f"/api/results/{r['id']}").get_json()["blend"]["video"] == r["blend"]["video"]
    m = c.get(f"/media/results/{r['id']}/overlay.mp4", headers={"Range": "bytes=0-99"})
    assert m.status_code in (200, 206) and m.mimetype == "video/mp4"
    m.close()                                            # Windows: the open file handle would block the delete
    assert (work / r["id"] / "overlay.mp4").exists()
    assert c.delete(f"/api/results/{r['id']}").status_code == 200
    assert not (work / r["id"]).exists()
    assert c.get(f"/media/results/{r['id']}/overlay.mp4").status_code == 404


@need
def test_overlay_failure_does_not_fail_analysis_and_removes_partial_file(tmp_path, monkeypatch):
    import core.analysis as an

    def boom(ref, user, frames, events, u2r, mirrored, path, **kw):
        open(path, "wb").write(b"half")
        raise RuntimeError("kaboom")
    monkeypatch.setattr(an, "render_overlay", boom)
    r = an.analyze(REF, ATT, str(tmp_path), CACHE, render_video=True, move_id="jump-shot")
    assert r["video"] and r["blend"]["video"] is None and "kaboom" in r["blend"]["error"]
    assert not os.path.exists(os.path.join(tmp_path, r["id"], "overlay.mp4"))
    assert os.path.exists(os.path.join(tmp_path, r["id"], "aligned.mp4"))


@need
def test_overlay_cancel_propagates(tmp_path, monkeypatch):
    import core.analysis as an
    from core.motion import Cancelled
    state = {"on": False}

    def fake_aligned(*a, **k):       # the side-by-side render is skipped; cancel arrives during the overlay render
        state["on"] = True
        return {}
    monkeypatch.setattr(an, "render_aligned", fake_aligned)
    with pytest.raises(Cancelled):
        an.analyze(REF, ATT, str(tmp_path), CACHE, render_video=True, should_stop=lambda: state["on"])
    assert not any(os.scandir(tmp_path))


def test_overlay_media_404_without_file_and_live_frame_rejects_bad_numbers(tmp_path, monkeypatch):
    import time
    import app as web
    monkeypatch.setattr(web, "RESULTS", str(tmp_path))
    (tmp_path / "20261128-123456-abcd").mkdir()
    c = web.app.test_client()
    assert c.get("/media/results/20261128-123456-abcd/overlay.mp4").status_code == 404
    monkeypatch.setitem(web.live_sessions, "s1", {"session": object(), "touched": time.time()})
    for q in ("t=abc", "t=nan", "t=inf", "rep=x", "rep=1.5"):
        r = c.post(f"/api/live/frame?sid=s1&{q}", data=b"")
        assert r.status_code == 400, q
