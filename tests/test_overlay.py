"""
Overlay video: alignment maths (reference -> user coordinates, temporal maps), analysis report
fields, failure isolation, HTTP.
"""
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.overlay import (ALIGN_ABSENT, ALIGN_ESTIMATE, ALIGN_NONE, ALIGN_OK, clip_scale, pelvis, pelvis_track,  # noqa: E402
                          ref_to_user, temporal_map, torso_length)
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


class _Motion:
    def __init__(self, kpts):
        self.kpts = np.asarray(kpts, np.float32)
        self.detected = self.kpts[:, :, 2].max(axis=1) > 0

    def __len__(self):
        return len(self.kpts)

    def kp(self, i):
        return self.kpts[i] if self.detected[i] else None


def test_ref_to_user_is_one_whole_body_scale_and_shift_without_rotation():
    ref = _body()
    pr, pu, s = pelvis(ref), np.array([300.0, 500.0]), 1.4
    out = ref_to_user(ref, pr, pu, s)
    assert np.allclose(pelvis(out), pu)                                  # pelvis lands on the user's pelvis
    assert np.allclose(out[:, :2] - pu, s * (ref[:, :2] - pr))           # every joint: same scale, no rotation
    assert np.allclose(out[:, 2], ref[:, 2])
    # a bent reference arm stays bent: the limb is not moved on its own
    bent = ref.copy()
    bent[KP["RIGHT_WRIST"], :2] += (40, -30)
    d = ref_to_user(bent, pr, pu, s)[KP["RIGHT_WRIST"], :2] - out[KP["RIGHT_WRIST"], :2]
    assert np.allclose(d, s * np.array([40, -30]))


def test_reflection_flips_x_about_the_pelvis_and_swaps_labels():
    ref = _body(3)
    pr = pelvis(ref)
    out = ref_to_user(ref, pr, pr, 1.0, reflect=True)
    lw, rw = KP["LEFT_WRIST"], KP["RIGHT_WRIST"]
    # the reference's right wrist, reflected, is now stored as the left wrist (it faces the user's left)
    assert np.isclose(out[lw, 0], 2 * pr[0] - ref[rw, 0]) and np.isclose(out[lw, 1], ref[rw, 1])
    assert np.allclose(pelvis(out), pr)


def test_clip_scale_is_the_ratio_of_median_torso_lengths():
    ref = _body(1)
    user = ref.copy()
    user[:, :2] *= 0.5
    R, U = _Motion([ref] * 5), _Motion([user] * 4 + [np.zeros((17, 3))])
    assert np.isclose(clip_scale(R, U), 0.5)
    assert np.isclose(torso_length(user), 0.5 * torso_length(ref))
    low = ref.copy()
    low[KP["LEFT_SHOULDER"], 2] = 0.1
    assert torso_length(low) is None and clip_scale(R, _Motion([low] * 3)) is None


def test_scale_over_matched_pairs_ignores_a_pause_in_a_leaning_pose():
    upright = _body(1)
    lean = upright.copy()                                   # leaning: the torso looks shorter in 2D
    lean[[KP["LEFT_SHOULDER"], KP["RIGHT_SHOULDER"]], 1] += 0.4 * (
        pelvis(upright)[1] - (upright[KP["LEFT_SHOULDER"], 1] + upright[KP["RIGHT_SHOULDER"], 1]) / 2)
    R = _Motion([upright, upright, lean])
    U = _Motion([upright, upright] + [lean] * 6)              # same person and size, holds the lean longer
    pairs = [0, 1] + [2] * 6
    assert np.isclose(clip_scale(R, U, pairs), 1.0)
    assert clip_scale(R, U) < 0.9                           # clip medians would shrink the reference


def test_pelvis_track_interpolates_gaps_and_flags_them():
    a, b = _body(1), _body(1)
    b[:, :2] += 30
    hidden = a.copy()
    hidden[KP["LEFT_HIP"], 2] = 0.1
    P, st = pelvis_track(_Motion([a, hidden, b]))
    assert list(st) == [ALIGN_OK, ALIGN_ESTIMATE, ALIGN_OK]
    assert np.allclose(P[1], (pelvis(a) + pelvis(b)) / 2)
    P, st = pelvis_track(_Motion([hidden, hidden]))
    assert list(st) == [ALIGN_NONE, ALIGN_NONE]


def test_pelvis_track_marks_long_absences_instead_of_guessing():
    a = _body(1)
    hidden = a.copy()
    hidden[KP["LEFT_HIP"], 2] = 0.1
    seq = [hidden] * 4 + [a] * 3 + [hidden] * 2 + [a] * 2 + [hidden] * 5 + [a] + [hidden] * 6
    _, st = pelvis_track(_Motion(seq), max_gap=3)
    E, O, X = ALIGN_ESTIMATE, ALIGN_OK, ALIGN_ABSENT
    assert list(st) == ([X] + [E] * 3 + [O] * 3 + [E] * 2 + [O] * 2 + [X] * 5 + [O]   # short gap filled, long not
                        + [E] * 3 + [X] * 3)                                         # edges: max_gap frames held


def test_temporal_maps():
    u2r = np.array([0, 0, 1, 3, 5, 6])
    assert list(temporal_map(u2r, 6, 7, "dtw")) == [0, 0, 1, 3, 5, 6]
    assert list(temporal_map(u2r, 6, 4, "index")) == [0, 1, 2, 3, 3, 3]


def test_cue_message_follows_language():
    from core.overlay import cue_message
    assert cue_message({"id": "right_knee", "dir": "low"}) == "Sağ diz: Sağ dizini biraz düzleştir"
    assert cue_message({"id": "right_knee", "dir": "low"}, "en") == "Right knee: Straighten your right knee a little"


@pytest.fixture(scope="module")
def blend_result(tmp_path_factory):
    if not (os.path.exists(REF) and os.path.exists(ATT)):
        pytest.skip("run tools/fetch_moves.py")
    from core.analysis import analyze
    out = tmp_path_factory.mktemp("results")
    return analyze(REF, ATT, str(out), CACHE, render_video=True, move_id="jump-shot", overlay_lang="en",
                   overlays=("aligned", "raw", "time_only", "space_only")), out


@need
def test_report_has_every_overlay_variant(blend_result):
    r, out = blend_result
    assert r["blend"] == r["blends"]["aligned"]
    blends = dict(r["blends"])
    cmp_ = blends.pop("compare")                         # unaligned | aligned, side by side
    modes = {k: (b["temporal"], b["spatial"]) for k, b in blends.items()}
    assert modes == {"aligned": ("dtw", "pelvis"), "raw": ("index", "none"),
                     "time_only": ("dtw", "none"), "space_only": ("index", "pelvis")}
    assert cmp_["error"] is None and (cmp_["left"], cmp_["right"]) == ("raw", "aligned")
    assert cmp_["size"] == [2 * blends["aligned"]["size"][0], blends["aligned"]["size"][1]]
    assert cmp_["frames"] == r["user"]["frames"]
    for name, b in blends.items():
        assert b["error"] is None and b["video"].startswith(r["id"] + "/"), name
        path = os.path.join(out, b["video"])
        assert os.path.getsize(path) > 10_000
        cap = cv2.VideoCapture(path)
        try:
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == b["frames"] == r["user"]["frames"]
        finally:
            cap.release()
        a = b["align"]
        assert a["measured"] + a["estimated"] + a["none"] + a["absent"] == b["frames"]
        assert b["rotation"] is None and b["lang"] == "en"
    al = r["blends"]["aligned"]
    assert 0.3 < al["scale"] < 3 and al["align"]["measured"] > al["frames"] // 2
    assert r["blends"]["raw"]["scale"] is None and r["blends"]["raw"]["align"]["none"] == al["frames"]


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
    m = c.get(f"/media/results/{r['id']}/overlay_raw.mp4", headers={"Range": "bytes=0-99"})
    assert m.status_code in (200, 206)
    m.close()
    assert c.get(f"/media/results/{r['id']}/report.mp4").status_code == 404
    assert (work / r["id"] / "overlay.mp4").exists()
    assert c.delete(f"/api/results/{r['id']}").status_code == 200
    assert not (work / r["id"]).exists()
    assert c.get(f"/media/results/{r['id']}/overlay.mp4").status_code == 404


@need
def test_overlay_failure_does_not_fail_analysis_and_removes_partial_file(tmp_path, monkeypatch):
    import core.analysis as an

    def boom(ref, user, frames, events, u2r, mirrored, path, **kw):
        open(path, "wb").write(b"half")
        if kw.get("spatial") == "pelvis":
            raise RuntimeError("kaboom")
        return {"frames": 0}
    monkeypatch.setattr(an, "render_overlay", boom)
    r = an.analyze(REF, ATT, str(tmp_path), CACHE, render_video=True, move_id="jump-shot")
    assert r["video"] and r["blend"]["video"] is None and "kaboom" in r["blend"]["error"]
    assert not os.path.exists(os.path.join(tmp_path, r["id"], "overlay.mp4"))
    assert r["blends"]["raw"]["video"] == f"{r['id']}/overlay_raw.mp4"   # one failed variant does not stop the next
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


@need
def test_no_reflection_is_reported_when_spatial_alignment_falls_back(tmp_path):
    from core.motion import extract_motion
    from core.overlay import render_overlay
    ref, user = extract_motion(REF, cache_dir=CACHE), extract_motion(ATT, cache_dir=CACHE)
    user.kpts = user.kpts.copy()
    user.kpts[:, [KP["LEFT_HIP"], KP["RIGHT_HIP"]], 2] = 0.0          # hips never visible
    n = len(user)
    frames = [{"i": i, "outside": True, "joints": []} for i in range(n)]
    meta = render_overlay(ref, user, frames, [], np.zeros(n, np.int32), True, str(tmp_path / "o.mp4"))
    assert meta["align"]["none"] == n and meta["reflected"] is False
