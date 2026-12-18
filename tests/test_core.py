"""
Unit tests of the engine (no model, no video):  python -m pytest -q
"""
import os
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.comparator import (compare_frame, dtw_align, frame_score, get_tolerance, get_weights,  # noqa: E402
                             timing_analysis, user_to_ref_map)
from core.features import FEATURES, N_FEATURES, compute_features, mirror_keypoints, smooth_features  # noqa: E402
from core.filters import OneEuroFilter  # noqa: E402
from core.pose_detector import KP  # noqa: E402


def _pose(elbow_deg=90.0):
    """Basit sentetik iskelet: sağ dirsek açısı ayarlanabilir."""
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    pts = {
        "NOSE": (100, 40), "LEFT_EYE": (95, 35), "RIGHT_EYE": (105, 35), "LEFT_EAR": (90, 38), "RIGHT_EAR": (110, 38),
        "LEFT_SHOULDER": (80, 80), "RIGHT_SHOULDER": (120, 80), "LEFT_ELBOW": (70, 120), "LEFT_WRIST": (65, 160),
        "LEFT_HIP": (88, 160), "RIGHT_HIP": (112, 160), "LEFT_KNEE": (86, 220), "RIGHT_KNEE": (114, 220),
        "LEFT_ANKLE": (85, 280), "RIGHT_ANKLE": (115, 280), "RIGHT_ELBOW": (120, 120),
    }
    for n, (x, y) in pts.items():
        k[KP[n], :2] = (x, y)
    # sağ bilek: dirsekte istenen açıyı oluştur (omuz yukarıda)
    a = np.radians(180 - elbow_deg)
    k[KP["RIGHT_WRIST"], :2] = (120 + 40 * np.sin(a), 120 + 40 * np.cos(a))
    return k


def test_angle_feature():
    f = compute_features(_pose(90))
    i = [x["id"] for x in FEATURES].index("right_elbow")
    assert abs(f[i] - 90) < 1.0
    f2 = compute_features(_pose(150))
    assert abs(f2[i] - 150) < 1.0


def test_missing_joint_is_nan():
    k = _pose()
    k[KP["RIGHT_WRIST"], 2] = 0.0
    f = compute_features(k)
    assert np.isnan(f[[x["id"] for x in FEATURES].index("right_elbow")])
    assert np.isnan(compute_features(None)).all()


def test_mirror_swaps_left_right():
    k = _pose(60)
    m = mirror_keypoints(k)
    assert np.allclose(m[KP["LEFT_WRIST"]], k[KP["RIGHT_WRIST"]])
    assert np.allclose(mirror_keypoints(m), k)


def test_identical_pose_scores_100():
    f = compute_features(_pose(90))
    assert frame_score(f, f) == pytest.approx(100.0)
    r = compare_frame(f, f)
    assert r["score"] == pytest.approx(100.0) and r["worst"] is None and r["level"] is None


def test_wrong_elbow_gives_feedback_and_direction():
    ref = compute_features(_pose(90))
    usr = compute_features(_pose(160))  # kol fazla açık -> "bük"
    r = compare_frame(usr, ref)
    assert r["score"] < 80
    assert r["worst"]["id"] == "right_elbow" and r["worst"]["dir"] == "high"   # -> "bend your right elbow more"
    assert r["level"] == "bad"
    usr2 = compute_features(_pose(40))  # arm too bent -> "straighten"
    assert compare_frame(usr2, ref)["worst"]["dir"] == "low"


def test_mirrored_comparison_reports_users_own_side():
    ref = compute_features(_pose(90))
    usr = compute_features(_pose(160))
    r = compare_frame(usr, ref, mirrored=True)
    assert r["worst"]["id"] == "left_elbow"


def test_strictness_order():
    ref = compute_features(_pose(90))
    usr = compute_features(_pose(115))
    s = [frame_score(usr, ref, get_tolerance(l)) for l in ("easy", "normal", "hard")]
    assert s[0] >= s[1] >= s[2]


def test_focus_weights():
    w = get_weights("lower")
    ids = [f["id"] for f in FEATURES]
    assert w[ids.index("right_elbow")] == 0 and w[ids.index("right_knee")] > 0
    ref = compute_features(_pose(90))
    usr = compute_features(_pose(170))  # yalnızca kol farklı
    assert frame_score(usr, ref, weights=w) == pytest.approx(100.0)


def test_dtw_identity_and_speed_change():
    t = np.linspace(0, 6, 120)
    U = np.stack([90 + 50 * np.sin(t + k) for k in range(N_FEATURES)], 1).astype(np.float32)
    path, cost = dtw_align(U, U)
    assert cost == pytest.approx(0.0) and all(a == b for a, b in path)
    R = U[::2]  # referans 2 kat hızlı
    path, _ = dtw_align(U, R)
    m = user_to_ref_map(path, len(U))
    assert abs(m[100] - 50) <= 2


def test_dtw_long_sequences_downsampled():
    t = np.linspace(0, 30, 2600)
    U = np.stack([90 + 50 * np.sin(t + k) for k in range(N_FEATURES)], 1).astype(np.float32)
    R = U[::2]
    path, _ = dtw_align(U, R)
    m = user_to_ref_map(path, len(U))
    assert abs(m[2000] - 1000) <= 6
    assert path[0] == (0, 0) and path[-1][1] == len(R) - 1


def test_timing_analysis_identity():
    path = [(i, i) for i in range(100)]
    sc, phases = timing_analysis(path, 100, 30, 30, np.linspace(0, 100, 5))
    assert sc == pytest.approx(100.0, abs=0.5)


def test_smooth_keeps_nan_and_length():
    x = np.random.rand(20, N_FEATURES).astype(np.float32)
    x[5, 0] = np.nan
    y = smooth_features(x, 5)
    assert y.shape == x.shape and np.isnan(y[5, 0])


def test_one_euro_reduces_jitter():
    f = OneEuroFilter()
    rng = np.random.default_rng(0)
    raw = 100 + rng.normal(0, 3, 200)
    out = [float(f(np.array([v]), i / 30)[0]) for i, v in enumerate(raw)]
    assert np.std(out[20:]) < np.std(raw[20:])


# ---------------------------------------------------------------- repetitions, gap filling, left/right repair
from core.comparator import find_repetitions, range_of_motion  # noqa: E402
from core.features import fill_gaps  # noqa: E402


def _synthetic_motion(n=90, seed=0):
    """Durağan başlayıp biten, ortada belirgin hareket içeren sentetik açı dizisi."""
    t = np.linspace(0, 1, n)
    bump = np.exp(-((t - 0.55) ** 2) / 0.02)
    cols = [150 - 70 * bump * (0.5 + 0.5 * np.cos(k)) + 5 * np.sin(6 * t + k) for k in range(N_FEATURES)]
    return np.stack(cols, 1).astype(np.float32)


def test_find_repetitions_single_with_idle():
    R = _synthetic_motion()
    idle = np.repeat(R[:1], 50, 0)
    U = np.concatenate([idle, R, idle])
    reps = find_repetitions(U, R)
    assert len(reps) == 1
    assert reps[0]["start"] <= 55 and reps[0]["end"] >= 130
    assert reps[0]["path"][0][1] == 0 and reps[0]["path"][-1][1] == len(R) - 1


def test_find_repetitions_multiple_and_speed():
    R = _synthetic_motion()
    idle = np.repeat(R[:1], 40, 0)
    U = np.concatenate([idle, R, idle, R[::2], idle, np.repeat(R, 2, 0), idle])
    reps = find_repetitions(U, R)
    assert len(reps) == 3
    assert all(a["end"] < b["start"] for a, b in zip(reps, reps[1:]))  # çakışma yok, zamana göre sıralı
    assert all(r["rom"] > 0.5 for r in reps)


def test_find_repetitions_ignores_still_user():
    R = _synthetic_motion()
    assert find_repetitions(np.repeat(R[:1], 200, 0), R) == []
    assert range_of_motion(np.repeat(R[:1], 50, 0), R) < 0.1
    assert range_of_motion(R, R) == pytest.approx(1.0)


def test_find_repetitions_long_sequence_downsampled():
    R = _synthetic_motion()
    idle = np.repeat(R[:1], 60, 0)
    U = np.concatenate([np.concatenate([idle, R]) for _ in range(60)] + [idle])  # 9060 kare
    reps = find_repetitions(U, R, max_reps=100)
    assert len(reps) >= 55
    assert all(0 <= u < len(U) and 0 <= r < len(R) for rp in reps for u, r in (rp["path"][0], rp["path"][-1]))


def test_find_repetitions_does_not_truncate_on_late_error():
    # İkinci yarıda belirgin form hatası olan kullanıcıda subsequence DTW, nötr bir karede
    # takılıp tekrarı yarım kesmemeli; tüm hareketi kapsamalı.
    R = _synthetic_motion(100)
    U = R.copy()
    U[55:85, :4] += 35.0
    reps = find_repetitions(U, R)
    assert len(reps) == 1
    assert reps[0]["start"] <= 10 and reps[0]["end"] >= 85
    assert reps[0]["rom"] >= 0.75


def test_fill_gaps_short_only():
    x = np.tile(np.arange(20, dtype=np.float32)[:, None], (1, N_FEATURES))
    x[5:7, 0] = np.nan      # kısa boşluk: doldurulur
    x[10:18, 1] = np.nan    # uzun boşluk: dokunulmaz
    x[0, 2] = np.nan        # baştaki boşluk: dokunulmaz (iki yanında değer yok)
    y = fill_gaps(x, max_gap=3)
    assert y[5, 0] == pytest.approx(5.0) and y[6, 0] == pytest.approx(6.0)
    assert np.isnan(y[10:18, 1]).all() and np.isnan(y[0, 2])


def test_side_swap_is_corrected():
    from core.pose_detector import PoseDetector
    det = PoseDetector.__new__(PoseDetector)  # model yüklemeden yalnızca düzeltme mantığını dene
    det.conf_threshold, det._prev_gap = 0.35, 0
    prev = _pose(90)
    prev[KP["LEFT_KNEE"], :2] = (70, 215)     # bacaklar birbirinden ayrık dursun
    prev[KP["LEFT_ANKLE"], :2] = (60, 280)
    det._prev_kpts = prev
    cur = prev.copy()
    for a, b in ((11, 12), (13, 14), (15, 16)):  # model bu karede bacak etiketlerini karıştırdı
        cur[[a, b]] = cur[[b, a]]
    fixed = det._fix_side_swaps(cur)
    assert np.allclose(fixed[13], prev[13]) and np.allclose(fixed[16], prev[16])
    assert np.allclose(det._fix_side_swaps(prev.copy()), prev)  # karışıklık yoksa dokunma


def test_mask_unreliable_flags_only_low_confidence_spikes():
    from core.features import mask_unreliable, N_FEATURES
    T, fps = 90, 30.0
    base = np.tile(np.linspace(60, 140, T, dtype=np.float32)[:, None], (1, N_FEATURES))
    conf = np.full((T, N_FEATURES), 0.95, np.float32)
    seq = base.copy()
    seq[40:45, 0] -= 70          # düşük güvenli git-gel sıçrama -> algılama hatası
    conf[40:45, 0] = 0.6
    seq[40:45, 1] -= 70          # aynı sıçrama ama yüksek güvenle -> dokunulmaz
    seq[60:, 2] += 60            # tek yönlü hızlı hareket (geri dönmüyor) -> dokunulmaz
    conf[58:64, 2] = 0.6
    out, mask = mask_unreliable(seq, conf, fps)
    assert mask[40:45, 0].all() and not mask[:40, 0].any() and not mask[45:, 0].any()
    assert np.isnan(out[40:45, 0]).all()
    assert not mask[:, 1].any() and not mask[:, 2].any()


def test_detect_events_reports_every_wrong_joint():
    from core.comparator import compare_frame, get_tolerance
    from core.features import N_FEATURES
    from core.analysis import _detect_events
    from core.comparator import get_weights
    tol, fps, T = get_tolerance("normal"), 30.0, 60
    ref = np.full(N_FEATURES, 90.0, np.float32)
    frames = []
    for i in range(T):
        u = ref.copy()
        if 10 <= i < 25:
            u[0] += 60               # sol dirsek: büyük hata
            u[7] += 40               # sağ diz: aynı anda daha küçük hata (eskiden gizleniyordu)
        if 35 <= i < 55:
            u[3] -= 20               # sağ omuz: küçük ama uzun süren sapma
        c = compare_frame(u, ref, False, tol)
        frames.append({"i": i, "rep": 1, "outside": False, "ref_i": i, **c})
    ev = _detect_events(frames, fps, tol, get_weights("full"))
    assert [e["severity"] for e in ev] == ["bad", "warn"]
    assert ev[0]["id"] == "left_elbow" and ev[0]["dir"] == "high"
    assert [x["id"] for x in ev[0]["also"]] == ["right_knee"]
    assert ev[1]["id"] == "right_shoulder" and ev[1]["dir"] == "low" and ev[1]["end_i"] - ev[1]["start_i"] >= 15


# ---------------------------------------------------------------- keypoint smoothing
def _track(T, fn, conf=0.9):
    k = np.zeros((T, 17, 3), np.float32)
    for t in range(T):
        k[t, :, 0], k[t, :, 1] = fn(t)
        k[t, :, 2] = conf
    k[:, 5, 1] -= 100; k[:, 6, 1] -= 100            # shoulders above hips: a torso for the scale
    return k


def test_smoothing_has_no_lag_on_smooth_motion():
    from core.features import smooth_keypoints
    k = _track(60, lambda t: (200 + 3 * t + 0.05 * t * t, 300 - 2 * t))
    s = smooth_keypoints(k, np.ones(60, bool), 30)
    assert np.abs(s[:, :, :2] - k[:, :, :2]).max() < 0.05     # a quadratic is reproduced exactly


def test_smoothing_reduces_jitter_and_ignores_a_glitch():
    from core.features import smooth_keypoints
    rng = np.random.default_rng(0)
    T = 90
    k = _track(T, lambda t: (300 + 80 * np.sin(t / 9), 300 + 40 * np.cos(t / 9)))
    clean = k.copy()
    k[:, :, :2] += rng.normal(0, 3, (T, 17, 2))
    k[45, 9, :2] += 120                                         # one wrong wrist detection
    s = smooth_keypoints(k, np.ones(T, bool), 30)
    err_raw = np.abs(k[:, :, :2] - clean[:, :, :2]).mean()
    err_s = np.abs(s[:, :, :2] - clean[:, :, :2]).mean()
    assert err_s < 0.6 * err_raw
    assert np.linalg.norm(s[45, 9, :2] - clean[45, 9, :2]) < 15


def test_smoothing_steadies_a_hidden_joint_that_hops_between_guesses():
    # the far ankle of a person filmed from the side: never seen, confidence about 0.1, and the
    # detector's guess hops between the floor and knee height every few frames. It is drawn dashed
    # and must not jump with the guesses; a seen joint at the same place keeps following them.
    from core.features import MIN_CONF, smooth_keypoints
    T = 60
    k = _track(T, lambda t: (300, 300))
    hop = np.where((np.arange(T) // 4) % 2 == 0, 0.0, -80.0)
    k[:, 15, 1] = 500 + hop                                     # far ankle: hops 80 px
    k[:, 15, 2] = 0.1
    k[:, 16, 1] = 500 + hop                                     # near ankle: same track, seen
    s = smooth_keypoints(k, np.ones(T, bool), 30)
    assert (s[:, 15, 2] < MIN_CONF).all() and (s[:, 16, 2] >= MIN_CONF).all()
    far = np.abs(np.diff(s[10:-10, 15, 1])).max()
    near = np.abs(np.diff(s[10:-10, 16, 1])).max()
    assert far < 8 and near > 2 * far


def test_smoothing_handles_a_clip_shorter_than_its_window():
    # ±0.3 s is 18 frames at 60 fps: a clip of a few frames is shorter than the smoothing window
    from core.features import smooth_keypoints
    for fps in (30, 60):
        for T in (3, 5, 10, 18):
            k = _track(T, lambda t: (200 + 2 * t, 300))
            s = smooth_keypoints(k, np.ones(T, bool), fps)
            assert s.shape == k.shape and np.isfinite(s).all()
            assert np.abs(s[:, :, :2] - k[:, :, :2]).max() < 0.05   # a straight line stays as it is


def test_smoothing_bridges_a_dropout_but_not_an_absence():
    from core.features import MIN_CONF, smooth_keypoints
    T = 40
    k = _track(T, lambda t: (100 + 2 * t, 200))
    k[20, 9, 2] = 0.05                                          # wrist lost for one frame
    det = np.ones(T, bool)
    det[30:] = False
    k[30:] = 0                                                  # nobody in frame
    s = smooth_keypoints(k, det, 30)
    assert s[20, 9, 2] >= MIN_CONF and abs(s[20, 9, 0] - 140) < 1
    assert (s[30:] == 0).all()


def test_subject_selection_drops_false_people_after_the_player_leaves():
    from core.features import select_subject
    T = 60
    k = _track(T, lambda t: (300 + 2 * t, 400))
    k[:, :, 1] += np.linspace(-150, 150, 17)[None, :]          # a 300 px tall person
    det = np.ones(T, bool)
    det[40:] = False
    k[40:] = 0                                                  # player leaves the frame
    for t in (44, 45, 46, 52):                                  # a small figure on the backboard
        k[t] = 0
        k[t, :, 0] = 80 + np.arange(17)
        k[t, :, 1] = 60 + 3 * np.arange(17)
        k[t, :, 2] = 0.8
        det[t] = True
    keep = select_subject(k, det, 30)
    assert keep[:40].all() and not keep[40:].any()



def test_subject_selection_keeps_a_person_whose_feet_dip_below_the_threshold():
    # a plank from the side: when the ankles' confidence drops to 0.3 the confident points span only
    # the upper body (half the size); it is still the same person and must not be dropped
    from core.features import select_subject
    T = 40
    k = _track(T, lambda t: (300, 300))
    k[:, :13, 0] += np.linspace(0, 300, 13)[None, :]            # head, arms and hips: 300 px
    k[:, 13:15, 0], k[:, 15:, 0] = 750, 900                     # knees and ankles further on: 600 px in all
    k[1::2, 13:, 2] = 0.3                                       # legs doubtful every other frame
    keep = select_subject(k, np.ones(T, bool), 30)
    assert keep.all()

# ---------------------------------------------------------------- mirrored raw, framing_hint, aligned, moves, API
def test_motion_mirrored_raw_differs_from_smoothed_on_jitter():
    from core.motion import Motion
    rng = np.random.default_rng(7)
    T = 40
    k = np.stack([_pose(90 + 20 * np.sin(t / 4)) for t in range(T)])
    k[:, :, :2] += rng.normal(0, 4, (T, 17, 2)).astype(np.float32)
    m = Motion("dummy.mp4", k, 30.0, 640, 480)
    f_mir, _ = m.mirrored_features()
    raw_mir = m.mirrored_raw_features()
    assert raw_mir.shape == f_mir.shape
    assert not np.allclose(raw_mir, f_mir, equal_nan=True)


def test_framing_hint_cases():
    from core.live import framing_hint
    assert framing_hint(None, 480, 640) == "step_in"
    k = _pose(90)
    k[:, 0] += 220  # centre around x=320
    k[:, 1] += 60   # height 240/480 = 0.5
    assert framing_hint(k, 480, 640) is None
    k_no_feet = k.copy()
    k_no_feet[[KP["LEFT_ANKLE"], KP["RIGHT_ANKLE"]], 2] = 0.0
    assert framing_hint(k_no_feet, 480, 640) == "show_feet"
    k_no_knees = k.copy()
    k_no_knees[[KP["LEFT_KNEE"], KP["RIGHT_KNEE"]], 2] = 0.0
    assert framing_hint(k_no_knees, 480, 640) == "step_back"
    k_edge = k.copy()
    k_edge[:, 0] -= 280
    assert framing_hint(k_edge, 480, 640) == "center"


def test_aligned_crops_and_panel_kpts():
    from core.aligned import compute_crops, panel_kpts
    from core.motion import Motion
    k = np.stack([_pose(90) for _ in range(20)])
    m = Motion("dummy.mp4", k, 30.0, 640, 480)
    crops = compute_crops(m)
    assert crops.shape == (20, 4)
    assert (crops[:, 2] > 0).all() and (crops[:, 3] > 0).all()
    flat = panel_kpts(m.kp(0), crops[0], 540)
    assert flat is not None and len(flat) == 51
    assert panel_kpts(None, crops[0], 540) is None


def test_move_library_get_rejects_traversal(tmp_path):
    from core.moves import MoveLibrary
    import json
    m1 = tmp_path / "demo"
    m1.mkdir()
    (m1 / "move.json").write_text(json.dumps({"name": {"en": "Demo"}}), encoding="utf-8")
    lib = MoveLibrary(str(tmp_path), str(tmp_path / "cache"))
    assert lib.get("demo")["id"] == "demo"
    with pytest.raises(KeyError):
        lib.get("../demo")
    with pytest.raises(KeyError):
        lib.get("missing")


def _fake_library(tmp_path, monkeypatch, names):
    """A library of empty reference files whose 'detection' blocks until the test releases it."""
    import json
    import threading
    import types
    import core.moves as moves_mod
    for k, name in enumerate(names):
        d = tmp_path / name
        d.mkdir()
        (d / "move.json").write_text(json.dumps({"order": k}), encoding="utf-8")
        (d / "reference.mp4").write_bytes(b"")
    started, release, order = threading.Semaphore(0), threading.Semaphore(0), []

    def fake_extract(path, detector, cache_dir, progress_cb=None):
        order.append(os.path.basename(os.path.dirname(path)))
        progress_cb(0.5, {})
        started.release()
        assert release.acquire(timeout=5)
        return types.SimpleNamespace(video_path=path)

    monkeypatch.setattr(moves_mod, "extract_motion", fake_extract)
    return moves_mod.MoveLibrary(str(tmp_path), str(tmp_path / "cache")), started, release, order


def test_warm_prepares_the_move_on_screen_next_and_reports_progress(tmp_path, monkeypatch):
    lib, started, release, order = _fake_library(tmp_path, monkeypatch, ["a", "b", "c"])
    lib.warm(lambda: object())
    assert started.acquire(timeout=5)                      # "a" is being prepared
    assert lib.progress("a") == 0.5 and lib.summary("a")["progress"] == 0.5
    assert lib.prioritize("c") and not lib.prioritize("a")  # "a" is no longer waiting
    release.release()
    assert started.acquire(timeout=5)
    release.release()
    assert started.acquire(timeout=5)
    release.release()
    for _ in range(100):
        if all(lib.ready(m) for m in "abc"):
            break
        time.sleep(0.02)
    assert order == ["a", "c", "b"]
    assert all(lib.ready(m) for m in "abc") and lib.progress("a") is None


def test_warm_drops_a_reference_prepared_with_the_pose_model_of_before_a_reset(tmp_path, monkeypatch):
    lib, started, release, order = _fake_library(tmp_path, monkeypatch, ["a", "b"])
    lib.warm(lambda: object())
    assert started.acquire(timeout=5)
    lib.reset()                                            # the pose model was switched meanwhile
    release.release()
    time.sleep(0.2)
    assert not lib.ready("a") and order == ["a"]           # not kept, and the old run stopped


def test_api_results_filters_by_move_before_limit(tmp_path, monkeypatch):
    import json
    import app as web
    monkeypatch.setattr(web, "RESULTS", str(tmp_path))
    for i in range(45):
        rid = f"20261128-0000{i:02d}-aaaa"
        d = tmp_path / rid
        d.mkdir()
        move = "older-move" if i == 0 else "other-move"
        (d / "report.json").write_text(json.dumps({
            "id": rid, "created": i, "move": move, "source": "video",
            "scores": {"overall": 80, "verdict": "good"}, "reps": [{}],
            "user": {"path": "x.mp4"},
        }), encoding="utf-8")
    c = web.app.test_client()
    older = c.get("/api/results?move=older-move").get_json()
    assert len(older) == 1 and older[0]["move"] == "older-move"
    assert len(c.get("/api/results").get_json()) == 40


def test_api_bad_requests_return_400():
    import app as web
    c = web.app.test_client()
    assert c.post("/api/analyze", data="[1, 2]", content_type="application/json").status_code == 400
    assert c.post("/api/live/start", data="[1, 2]", content_type="application/json").status_code == 400
    assert c.post("/api/live/stop", json={"session": "nonexistent"}).status_code == 409


def test_live_stop_recording_filenames_are_unique_within_same_second(tmp_path, monkeypatch):
    import app as web
    monkeypatch.setattr(web, "RECORDINGS", str(tmp_path))
    monkeypatch.setattr(web.time, "strftime", lambda fmt: "20261128-120000")
    monkeypatch.setattr(web, "_start_job", lambda *a, **kw: "job-1")

    class FakeSession:
        def summary(self):
            return {"reps": [{"index": 1, "score": 90.0}]}

        def save_recording(self, path, cache_dir):
            return path

    with web.live_lock:
        web.live_sessions["sess-aaaa"] = {"session": FakeSession(), "move": "set-shot", "strictness": "normal", "touched": 0}
        web.live_sessions["sess-bbbb"] = {"session": FakeSession(), "move": "set-shot", "strictness": "normal", "touched": 0}
    c = web.app.test_client()
    r1 = c.post("/api/live/stop", json={"session": "sess-aaaa", "analyze": True}).get_json()
    r2 = c.post("/api/live/stop", json={"session": "sess-bbbb", "analyze": True}).get_json()
    assert r1["recording"] != r2["recording"]
    assert "sess-aaaa" in r1["recording"] and "sess-bbbb" in r2["recording"]


def test_live_recording_window_starts_on_first_active_frame(monkeypatch):
    import cv2
    import core.live as live_mod
    from core.motion import Motion

    ref = Motion("ref.mp4", np.stack([_pose(90) for _ in range(15)]), 30.0, 640, 480)
    s = live_mod.LiveSession.__new__(live_mod.LiveSession)
    s.ref = ref
    s.tol = get_tolerance("normal")
    s.weights = get_weights("full")
    s.strictness, s.focus, s.mirror_mode = "normal", "full", "off"
    s.lag, s.lead = 5, 2
    s.smoother = live_mod.KeypointSmoother()
    s.score_ema, s.ema_n, s.ema_m = live_mod._EMA(0.25), live_mod._EMA(0.1), live_mod._EMA(0.1)
    s.mirrored = False
    s.recent = live_mod.deque()
    s.shown, s.shown_level, s.shown_since = None, None, 0.0
    s.cue_seq, s.last_cue = 0, 0.0
    s.rep_scores, s.rep_issues = {}, {}
    s.frames, s.t0, s.size = [], None, None
    s.ms, s.started = live_mod._EMA(0.2), 0.0
    s._lock = live_mod.threading.Lock()

    class StubDet:
        quality = "fast"

        def detect(self, fr):
            return _pose(90)

    s.detector = StubDet()
    jpeg = cv2.imencode(".jpg", np.zeros((360, 640, 3), np.uint8))[1].tobytes()
    now = [1000.0]
    monkeypatch.setattr(live_mod.time, "time", lambda: now[0])
    # Spend longer than MAX_RECORD_SEC on the setup screen (active=False)
    s.process(jpeg, 0.0, active=False, rep=1)
    now[0] += live_mod.MAX_RECORD_SEC + 30.0
    s.process(jpeg, 0.0, active=False, rep=1)
    assert s.t0 is None and s.frames == []
    # Now start the attempt (active=True): frames should be recorded starting at t0
    s.process(jpeg, 0.1, active=True, rep=1)
    now[0] += 0.1
    s.process(jpeg, 0.2, active=True, rep=1)
    assert s.t0 is not None and len(s.frames) == 2


def test_inspector_mirrored_points_match_angle(monkeypatch):
    import core.pipeline as pipe_mod

    k = _pose(90)
    # Asymmetric knees: right knee bent 90 deg, left knee straight 180 deg
    k[KP["LEFT_HIP"], :2] = (80, 160)
    k[KP["LEFT_KNEE"], :2] = (80, 220)
    k[KP["LEFT_ANKLE"], :2] = (80, 280)
    k[KP["RIGHT_HIP"], :2] = (120, 160)
    k[KP["RIGHT_KNEE"], :2] = (120, 220)
    k[KP["RIGHT_ANKLE"], :2] = (180, 220)

    class StubDet:
        def reset_tracking(self):
            pass

        def detect(self, fr, trace=False):
            return (k.copy(), {"candidates": [], "chosen": 0, "refine": None, "swap_fixed": False, "ms": {}}) if trace else k.copy()

    monkeypatch.setattr(pipe_mod, "read_frame", lambda p, i: np.zeros((360, 640, 3), np.uint8))
    ins = pipe_mod.Inspector()
    ins._det = StubDet()
    res = ins.inspect("dummy.mp4", 0, mirrored=True)
    by_pts = {tuple(f["points"]): f["value"] for f in res["features"] if f["kind"] == "angle"}
    assert by_pts[(KP["LEFT_HIP"], KP["LEFT_KNEE"], KP["LEFT_ANKLE"])] == pytest.approx(180.0, abs=1.0)
    assert by_pts[(KP["RIGHT_HIP"], KP["RIGHT_KNEE"], KP["RIGHT_ANKLE"])] == pytest.approx(90.0, abs=1.0)


def test_framing_hint_respects_focus():
    from core.live import framing_hint

    # Upper-body-only pose (centered in 200x320, knees and ankles hidden)
    k_upper = _pose(90)
    for name in ("LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE"):
        k_upper[KP[name], 2] = 0.0
    assert framing_hint(k_upper, 320, 200, focus="full") == "step_back"
    assert framing_hint(k_upper, 320, 200, focus="upper") is None

    # Lower-body-only pose (head and shoulders hidden, knees and ankles visible)
    k_lower = _pose(90)
    for name in ("NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR", "LEFT_SHOULDER", "RIGHT_SHOULDER"):
        k_lower[KP[name], 2] = 0.0
    assert framing_hint(k_lower, 320, 200, focus="full") == "show_head"
    assert framing_hint(k_lower, 320, 200, focus="lower") is None


def test_analyze_reuses_ref_motion_and_cleans_up_on_cancel(tmp_path, monkeypatch):
    import core.analysis as analysis_mod
    from core.motion import Cancelled, Motion

    kpts = np.stack([_pose(90 + 25 * np.sin(t / 5.0)) for t in range(30)])
    ref_m = Motion("ref.mp4", kpts, 30.0, 200, 320)
    user_m = Motion("user.mp4", kpts, 30.0, 200, 320)

    seen_paths = []

    def fake_extract(path, *a, **kw):
        seen_paths.append(path)
        return user_m

    monkeypatch.setattr(analysis_mod, "extract_motion", fake_extract)

    # Pre-loaded ref_motion avoids calling extract_motion for the reference
    rep = analysis_mod.analyze("ref.mp4", "user.mp4", str(tmp_path), str(tmp_path),
                               render_video=False, ref_motion=ref_m)
    assert seen_paths == ["user.mp4"]
    assert rep["scores"]["overall"] >= 99.0

    # Cancelling during render_aligned removes the partial result directory
    before = set(os.listdir(tmp_path))

    def fake_render(ref, user, u2r, out_path, **kw):
        with open(out_path, "wb") as fh:
            fh.write(b"partial")
        raise Cancelled()

    monkeypatch.setattr(analysis_mod, "render_aligned", fake_render)
    with pytest.raises(Cancelled):
        analysis_mod.analyze("ref.mp4", "user.mp4", str(tmp_path), str(tmp_path),
                             render_video=True, ref_motion=ref_m)
    assert set(os.listdir(tmp_path)) == before


def test_pose_detector_refine_trace_reports_confidence_gain():
    from core.pose_detector import PoseDetector

    det = PoseDetector.__new__(PoseDetector)
    det.conf_threshold = 0.35
    det.refine = True
    det.imgsz = 640
    det._prev_center = None
    det._prev_kpts = None
    det._prev_gap = 0

    k_first = _pose(90)
    k_first[:, 0] += 400
    k_first[:, 1] += 200
    k_first[:, 2] = 0.60

    k_second = _pose(90)
    k_second[:, 2] = 0.85

    calls = [0]

    def fake_infer(img):
        calls[0] += 1
        if calls[0] == 1:
            box = np.array([[460.0, 230.0, 560.0, 490.0]], dtype=np.float32)
            return k_first[None], box
        # second pass is on the cropped region around (510, 360)
        h, w = img.shape[:2]
        k2 = k_second.copy()
        k2[:, 0] = k2[:, 0] - k2[:, 0].mean() + w / 2
        k2[:, 1] = k2[:, 1] - k2[:, 1].mean() + h / 2
        box = np.array([[w / 2 - 50, h / 2 - 130, w / 2 + 50, h / 2 + 130]], dtype=np.float32)
        return k2[None], box

    det._infer = fake_infer
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    k_out, info = det.detect(frame, trace=True)
    assert k_out is not None
    assert info["refine"]["accepted"] is True
    assert info["refine"]["conf_before"] == pytest.approx(0.60, abs=0.01)
    assert info["refine"]["conf_after"] == pytest.approx(0.85, abs=0.01)


def test_evaluation_invariance_and_ablations():
    from core.evaluation import (eval_geometric_invariance, eval_noise_smoothing,
                                 eval_speed_warp, linear_align, mean_angle_jitter)
    from core.motion import Motion

    # Synthetic bending movement: knee & elbow sweep smoothly across 60 frames
    angles = np.concatenate([np.linspace(160, 75, 30), np.linspace(75, 160, 30)])
    k = np.stack([_pose(a) for a in angles])
    m = Motion("synth.mp4", k, 30.0, 1280, 720)

    # 1. Geometric invariance: joint angles stay ~100 while pixel score collapses
    geom = eval_geometric_invariance(m, scales=(0.5, 1.0, 2.0), shift=(200.0, -150.0))
    for r in geom:
        assert r["angle_score"] >= 99.5
        assert r["angle_err_deg"] <= 0.1
    assert geom[0]["pixel_score"] < 50.0 and geom[1]["pixel_score"] == 100.0

    # 2. Speed warp + idle padding: Subsequence DTW beats naive linear alignment
    spd = eval_speed_warp(m, speeds=(0.75, 1.5), pad_sec=0.5)
    for r in spd:
        assert r["subseq_dtw_score"] >= 95.0
        assert r["subseq_dtw_score"] > r["linear_score"]

    # 3. Noise + smoothing: zero-lag smoothing cuts jitter significantly
    ns = eval_noise_smoothing(m, sigmas=(0.0, 6.0), dropout_rates=(0.0,), seed=7)
    noisy = [r for r in ns if r["sigma_px"] == 6.0][0]
    assert noisy["jitter_smooth"] < noisy["jitter_raw"]
    assert noisy["jitter_reduction_pct"] > 30.0
    assert linear_align(10, 5)[0] == (0, 0) and linear_align(10, 5)[-1] == (9, 4)
    assert mean_angle_jitter(m.features) >= 0.0


def test_biomechanics_and_viewpoint_detector():
    from core.biomechanics import compare_biomechanics, shooting_metrics, viewpoint_check
    from core.motion import Motion

    # Build a synthetic jump shot: knees bend via ankle shift, wrists rise, hips lift by 60px
    frames = []
    for t in range(30):
        k = _pose(160.0 if t > 18 else 95.0)
        # bend knees in first half by pulling ankles back horizontally relative to knees
        bend = np.sin(np.pi * min(t, 14) / 14.0)
        k[15, 0] -= 90.0 * bend
        k[16, 0] -= 90.0 * bend
        # lift body in second half (jump)
        lift = 60.0 * np.sin(np.pi * max(0, t - 12) / 17.0)
        k[:, 1] -= lift
        # raise the right arm overhead around the peak (t=20): elbow and wrist above the shoulder, arm
        # nearly straight (a wrist above a lowered elbow would fold the elbow below 20°: not measured)
        if 15 <= t <= 25:
            k[8, :2] = (k[6, 0] + 4.0, k[6, 1] - 45.0)
            k[10, :2] = (k[6, 0] + 10.0, k[6, 1] - 90.0)
        frames.append(k)
    ref = Motion("ref.mp4", np.stack(frames), 30.0, 640, 480)
    m = shooting_metrics(ref)
    assert m["knee_load_deg"] is not None and m["knee_load_deg"] < 135.0
    assert m["release_height_ratio"] is not None and m["release_height_ratio"] > 0.5
    assert m["jump_lift_ratio"] is not None and m["jump_lift_ratio"] > 0.3

    # Same motion compared to itself -> all metrics "ok" and no viewpoint mismatch
    cmp = compare_biomechanics(ref, ref)
    assert len(cmp) == 4 and all(r["status"] == "ok" for r in cmp)
    assert viewpoint_check(ref, ref)["mismatch"] is False
    # Mirrored flag must not swap which arm's elbow is reported at release
    assert shooting_metrics(ref, mirrored=True) == shooting_metrics(ref, mirrored=False)

    # Back-facing version (swap left/right shoulder x): triggers facing_opposite
    back_frames = [f.copy() for f in frames]
    for f in back_frames:
        f[5, 0], f[6, 0] = f[6, 0], f[5, 0]
    back = Motion("back.mp4", np.stack(back_frames), 30.0, 640, 480)
    vp = viewpoint_check(ref, back)
    assert vp["mismatch"] is True and vp["reason"] == "facing_opposite"

    # A player who turns through the movement has no single facing: no false "opposite" alarm
    turn = [f.copy() for f in frames]
    for f in turn[:15]:                                  # faces one way for half the shot, then the other
        f[5, 0], f[6, 0] = f[6, 0], f[5, 0]
    turning = Motion("turn.mp4", np.stack(turn), 30.0, 640, 480)
    vp = viewpoint_check(turning, ref)
    assert vp["ref"]["facing"] == "turning" and vp["mismatch"] is False


def test_api_custom_reference_upload(tmp_path, monkeypatch):
    import io
    import app as web
    from core.moves import MoveLibrary

    lib = MoveLibrary(str(tmp_path / "moves"), str(tmp_path / "cache"))
    monkeypatch.setattr(web, "MOVES", str(tmp_path / "moves"))
    monkeypatch.setattr(web, "library", lib)
    monkeypatch.setattr(web, "_get_analysis_detector", lambda: None)

    c = web.app.test_client()
    r = c.post("/api/moves/custom", data={"name": "My Free Throw", "file": (io.BytesIO(b"fake-mp4"), "ft.mp4")},
               content_type="multipart/form-data")
    assert r.status_code == 201
    body = r.get_json()
    assert body["id"].startswith("custom-")
    assert body["custom"] is True
    assert body["name"]["en"] == "My Free Throw"
    assert body["id"] in lib.ids()

    bad = c.post("/api/moves/custom", data={"file": (io.BytesIO(b"nope"), "notes.txt")},
                 content_type="multipart/form-data")
    assert bad.status_code == 400


def test_api_delete_result(tmp_path, monkeypatch):
    import json
    import app as web
    monkeypatch.setattr(web, "RESULTS", str(tmp_path))
    rid = "20261128-123456-abcd"
    d = tmp_path / rid
    d.mkdir()
    (d / "report.json").write_text(json.dumps({"id": rid}), encoding="utf-8")
    c = web.app.test_client()
    r = c.delete(f"/api/results/{rid}")
    assert r.status_code == 200 and r.get_json()["ok"] is True
    assert not d.exists()
    assert c.delete(f"/api/results/{rid}").status_code == 404


def test_custom_upload_unique_ids_and_error_surface(tmp_path, monkeypatch):
    import io
    import app as web
    from core.moves import MoveLibrary

    lib = MoveLibrary(str(tmp_path / "moves"), str(tmp_path / "cache"))
    monkeypatch.setattr(web, "MOVES", str(tmp_path / "moves"))
    monkeypatch.setattr(web, "library", lib)
    monkeypatch.setattr(web, "_get_analysis_detector", lambda: None)
    monkeypatch.setattr(web.time, "strftime", lambda fmt: "20261128-210000")

    c = web.app.test_client()
    r1 = c.post("/api/moves/custom", data={"name": "Shot", "file": (io.BytesIO(b"a"), "shot.mov")},
                content_type="multipart/form-data")
    r2 = c.post("/api/moves/custom", data={"name": "Shot", "file": (io.BytesIO(b"b"), "shot.mov")},
                content_type="multipart/form-data")
    assert r1.status_code == 201 and r2.status_code == 201
    b1, b2 = r1.get_json(), r2.get_json()
    assert b1["id"] != b2["id"]
    assert b1["reference"] == "reference.mov"

    lib.set_error(b1["id"], "cannot_open_video")
    assert lib.summary(b1["id"])["error"] == "cannot_open_video"


def test_preflight_rejects_zero_byte_models_corrupt_cache_and_missing_moves(tmp_path):
    import json
    from core.motion import cache_path
    from scripts.preflight import run_preflight

    # Zero-byte models + only jump-shot (missing set-shot) + corrupt cache
    from core.pose_detector import MODEL_FILES
    for f in MODEL_FILES.values():     # whichever backend is active
        (tmp_path / f).write_bytes(b"")
    js = tmp_path / "moves" / "jump-shot"
    js.mkdir(parents=True)
    (js / "move.json").write_text(json.dumps({"name": {"en": "Jump shot"}, "reference": "reference.mp4"}), encoding="utf-8")
    ref = js / "reference.mp4"
    ref.write_bytes(b"fake-video-bytes")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cp = cache_path(str(ref), str(cache_dir), "accurate")
    open(cp, "wb").write(b"not-a-valid-npz")

    ok, lines = run_preflight(str(tmp_path))
    assert ok is False
    out = "\n".join(lines)
    assert "invalid (0 B)" in out
    assert "set-shot (required by DEMO.md)" in out
    assert "corrupt cache" in out or "unreadable video" in out

    # Second fixture: 1 MB of junk in models + non-empty junk videos -> must STILL fail
    for f in MODEL_FILES.values():
        (tmp_path / f).write_bytes(b"X" * 1_100_000)
    ss = tmp_path / "moves" / "set-shot"
    ss.mkdir(parents=True)
    (ss / "move.json").write_text(json.dumps({"name": {"en": "Set shot"}, "reference": "reference.mp4"}), encoding="utf-8")
    (ss / "reference.mp4").write_bytes(b"not-a-video" * 100)
    ok2, lines2 = run_preflight(str(tmp_path))
    assert ok2 is False
    out2 = "\n".join(lines2)
    assert "corrupt model" in out2
    assert "unreadable video" in out2 or "cannot decode frame" in out2


def test_diagonal_cost_matches_cost_matrix_and_eval_skips_custom(tmp_path):
    import json
    from core.comparator import _cost_matrix, diagonal_cost
    from core.evaluation import eval_library_clips

    rng = np.random.default_rng(123)
    U = rng.uniform(40, 170, size=(35, 9)).astype(np.float32)
    R = rng.uniform(40, 170, size=(22, 9)).astype(np.float32)
    U[0] = np.nan
    R[0] = np.nan
    U[5, :6] = np.nan  # missing_cost path
    C = _cost_matrix(U, R)
    n_diag = max(len(U), len(R))
    ui = np.round(np.linspace(0, len(U) - 1, n_diag)).astype(int)
    rj = np.round(np.linspace(0, len(R) - 1, n_diag)).astype(int)
    assert diagonal_cost(U, R) == pytest.approx(float(C[ui, rj].mean()), abs=1e-4)

    # Custom move with broken video must not break eval_library_clips
    bad = tmp_path / "moves" / "custom-bad"
    bad.mkdir(parents=True)
    (bad / "move.json").write_text(json.dumps({"custom": True, "reference": "reference.mov", "attempts": []}), encoding="utf-8")
    (bad / "reference.mov").write_bytes(b"broken")
    assert eval_library_clips(str(tmp_path / "moves"), str(tmp_path / "cache")) == []


def test_basketball_detector_and_parabolic_arc_fit():
    import cv2
    from core.ball import detect_ball_candidates, fit_release_arc

    # Synthetic BGR frame with an orange basketball at (240, 180), radius 22
    frame = np.full((480, 640, 3), 220, dtype=np.uint8)
    cv2.circle(frame, (240, 180), 22, (30, 120, 235), -1)  # BGR orange
    cands = detect_ball_candidates(frame, r_min=12, r_max=36)
    assert len(cands) == 1
    assert abs(cands[0]["x"] - 240) < 2.0 and abs(cands[0]["y"] - 180) < 2.0
    assert cands[0]["circularity"] > 0.75

    # Synthetic 50-degree parabolic launch under gravity (30 fps)
    fps = 30.0
    vx, vy0, g = 220.0, -262.0, 480.0  # atan2(262, 220) = 50.0 deg
    track = []
    for k in range(12):
        t = k / fps
        x = 200.0 + vx * t
        y = 320.0 + vy0 * t + 0.5 * g * t * t
        track.append((50 + k, x, y, 20.0))
    arc = fit_release_arc(track, fps, peak_frame=50, wrist_xy_by_frame={}, torso=100.0)
    assert arc is not None
    assert arc["release_angle_deg"] == pytest.approx(50.0, abs=1.5)
    assert arc["fit_r2"] > 0.99
    # launch tangent at release, px/s with image y down: rightward and upward
    assert arc["launch"][0] == pytest.approx(vx, rel=0.05)
    assert arc["launch"][1] == pytest.approx(vy0, rel=0.05)


def test_aligned_crops_ease_out_to_hold_ball_flight():
    from core.aligned import compute_crops, panel_xf
    from core.motion import Motion
    k = np.stack([_pose(90) for _ in range(80)])
    k[:, :, 0] += 300
    k[:, :, 1] += 250
    m = Motion("dummy.mp4", k, 30.0, 800, 600)
    base = compute_crops(m)
    # a flight up and to the left, well outside the person-following crop
    arc = [[30 + t, 300 - 9.0 * t, 120 - 6.0 * t + 0.4 * t * t] for t in range(12)]
    ball = {"arc": arc, "r": 8.0, "track": {f: [x, y, 8.0] for f, x, y in arc}}
    assert not all(base[35, 0] <= x <= base[35, 0] + base[35, 2] and base[35, 1] <= y <= base[35, 1] + base[35, 3]
                   for _, x, y in arc)
    crops = compute_crops(m, ball=ball)
    for t in range(30, 42):  # every flight frame shows the whole arc, through one still window
        x, y, w, h = crops[t]
        assert all(x <= px <= x + w and y <= py <= y + h for _, px, py in arc)
        assert (crops[t] == crops[30]).all()
        assert w / h == pytest.approx(0.75, abs=0.01)
    assert (crops[:10] == base[:10]).all() and (crops[-5:] == base[-5:]).all()
    # eased, not cut: neighbouring frames move by a fraction of the jump
    jump = np.abs(crops[30] - base[18]).max()
    assert np.abs(np.diff(crops[18:31], axis=0)).max() < 0.5 * jump
    x0, y0, s = panel_xf(crops[30], 540)
    assert s == pytest.approx(540 / crops[30][2], rel=1e-4)


def test_key_shot_moments_ordering():
    from core.biomechanics import key_shot_moments
    from core.motion import Motion

    frames = []
    for t in range(36):
        k = _pose(155.0 if t > 20 else 95.0)
        bend = np.sin(np.pi * min(t, 12) / 12.0)
        k[15, 0] -= 90.0 * bend
        k[16, 0] -= 90.0 * bend
        if 18 <= t <= 26:
            k[10, 1] = k[6, 1] - 95.0 * np.sin(np.pi * (t - 18) / 8.0)
        frames.append(k)
    m = Motion("shot.mp4", np.stack(frames), 30.0, 640, 480)
    u2r = np.arange(len(m), dtype=np.int32)
    kms = key_shot_moments(m, u2r, (0, len(m) - 1), [85.0] * len(m))
    assert [x["key"] for x in kms] == ["load", "set_point", "release", "follow_through"]
    idx = [x["user_i"] for x in kms]
    assert idx[0] <= idx[1] <= idx[2] <= idx[3]
    assert 3 <= idx[0] <= 10
    assert 20 <= idx[2] <= 24


# ---------------------------------------------------------------- v5
def test_segments_cover_every_frame_and_carry_event_numbers():
    from core.analysis import _segments
    reps = [{"index": 1, "start_i": 10, "end_i": 60}]
    ev = [{"index": 1, "severity": "bad", "start_i": 20, "end_i": 30},
          {"index": 2, "severity": "warn", "start_i": 28, "end_i": 40}]
    segs = _segments(70, reps, ev, 30.0)
    assert segs[0]["start_i"] == 0 and segs[-1]["end_i"] == 69
    assert all(a["end_i"] + 1 == b["start_i"] for a, b in zip(segs, segs[1:]))   # no gaps, no overlap
    kinds = [(s["kind"], s["event"]) for s in segs]
    assert ("bad", 1) in kinds and ("warn", 2) in kinds
    assert segs[0]["kind"] == "outside" and segs[-1]["kind"] == "outside"
    bad = next(s for s in segs if s["event"] == 1)
    assert bad["start_i"] == 20 and bad["end_i"] == 30          # bad wins where moments overlap


def test_match_check_flags_low_similarity_and_viewpoint():
    from core.analysis import _match_check
    assert _match_check(85.0, {"mismatch": False})["ok"] is True
    low = _match_check(30.0, {"mismatch": False})
    assert low["ok"] is False and low["reasons"] == ["low_similarity"]
    assert _match_check(85.0, {"mismatch": True})["reasons"] == ["viewpoint"]


def test_mediapipe_landmarks_map_onto_coco_order():
    from core.pose_detector import MP_TO_COCO
    assert len(MP_TO_COCO) == 17 and len(set(MP_TO_COCO)) == 17
    assert MP_TO_COCO[5:7] == [11, 12] and MP_TO_COCO[11:13] == [23, 24] and MP_TO_COCO[15:] == [27, 28]


def test_impossible_hinge_angle_is_dropped():
    from core.features import FEATURE_INDEX, compute_features
    k = _pose(100).astype(np.float64)
    k[:, 2] = 1.0
    k[KP["RIGHT_WRIST"], :2] = k[KP["RIGHT_SHOULDER"], :2] + 1.0     # wrist collapsed onto the shoulder
    f = compute_features(k)
    assert np.isnan(f[FEATURE_INDEX["right_elbow"]])


def test_panel_cut_pads_a_window_larger_than_the_frame():
    from core.aligned import _cut
    frame = np.full((100, 200, 3), 200, np.uint8)
    out = _cut(frame, (-50, -100, 300, 400), 60, 80)     # wider and taller than the frame
    assert out.shape == (80, 60, 3)
    assert out[0, 0].max() == 0 and out[30, 30].min() == 200   # black outside, picture inside


def test_form_measures_stance_and_hip_line():
    from core import form_checks as fc
    k = np.zeros((17, 3)); k[:, 2] = 1.0
    # front view standing: shoulders 100 px apart, torso 150 px, ankles 200 px apart
    k[KP["LEFT_SHOULDER"], :2], k[KP["RIGHT_SHOULDER"], :2] = (350, 100), (250, 100)
    k[KP["LEFT_HIP"], :2], k[KP["RIGHT_HIP"], :2] = (340, 250), (260, 250)
    k[KP["LEFT_KNEE"], :2], k[KP["RIGHT_KNEE"], :2] = (380, 350), (220, 350)
    k[KP["LEFT_ANKLE"], :2], k[KP["RIGHT_ANKLE"], :2] = (400, 450), (200, 450)
    m = fc.measures(k)
    assert abs(m["stance"] - 2.0) < 1e-6 and abs(m["knees_in"] - 0.8) < 1e-6 and np.isnan(m["hip_line"])
    # side view plank: shoulder (100,200) → ankle (500,220), hips sagging 40 px below the line
    p = np.zeros((17, 3)); p[:, 2] = 1.0
    for a, b in (("LEFT", 0), ("RIGHT", 2)):
        p[KP[a + "_SHOULDER"], :2] = (100 + b, 200)
        p[KP[a + "_HIP"], :2] = (300 + b, 250)
        p[KP[a + "_KNEE"], :2] = (400 + b, 235)
        p[KP[a + "_ANKLE"], :2] = (500 + b, 220)
    p[KP["NOSE"], :2] = (60, 205)
    m = fc.measures(p)
    assert m["hip_line"] > 0.15                       # positive = sagging below the shoulder–ankle line
    p[[KP["LEFT_KNEE"], KP["RIGHT_KNEE"]], 2] = 0.2   # knees hidden: the line needs no knee
    assert fc.measures(p)["hip_line"] == m["hip_line"]


def test_prune_results_keeps_newest_and_protected(tmp_path):
    from core.analysis import prune_results
    for i in range(6):
        d = tmp_path / f"2026120{i}-000000-abcd"
        d.mkdir()
        (d / "report.json").write_text("{}", encoding="utf-8")
    removed = prune_results(str(tmp_path), keep=2, protected={"20261200-000000-abcd"})
    assert removed == 3
    remaining = sorted(p.name for p in tmp_path.iterdir())
    assert remaining == ["20261200-000000-abcd", "20261204-000000-abcd", "20261205-000000-abcd"]


def test_inspector_reset_closes_detector():
    from core.pipeline import Inspector
    closed = []

    class DummyDet:
        def close(self):
            closed.append(True)

    ins = Inspector()
    ins._det = DummyDet()
    ins.reset()
    assert closed == [True] and ins._det is None
