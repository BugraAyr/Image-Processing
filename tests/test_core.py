"""
Temel birim testleri:  python -m pytest -q
(Uçtan uca test için proje klasöründe orijinal.mp4 ve test.mp4 bulunmalıdır; yoksa atlanır.)
"""
import os
import sys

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
    assert r["score"] == pytest.approx(100.0) and r["feedback"] is None


def test_wrong_elbow_gives_feedback_and_direction():
    ref = compute_features(_pose(90))
    usr = compute_features(_pose(160))  # kol fazla açık -> "bük"
    r = compare_frame(usr, ref)
    assert r["score"] < 80
    assert r["worst_id"] == "right_elbow"
    assert "bük" in r["feedback"]
    usr2 = compute_features(_pose(40))  # kol fazla bükük -> "aç"
    assert "aç" in compare_frame(usr2, ref)["feedback"]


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


@pytest.mark.skipif(not (os.path.exists(os.path.join(ROOT, "orijinal.mp4")) and os.path.exists(os.path.join(ROOT, "test.mp4"))),
                    reason="demo videolar yok")
def test_end_to_end_self_comparison(tmp_path):
    from core.offline import analyze_videos
    r = analyze_videos(os.path.join(ROOT, "orijinal.mp4"), os.path.join(ROOT, "orijinal.mp4"), str(tmp_path),
                       os.path.join(ROOT, "cache"), render_video=False)
    assert r["overall_score"] >= 99
    r2 = analyze_videos(os.path.join(ROOT, "orijinal.mp4"), os.path.join(ROOT, "test.mp4"), str(tmp_path),
                        os.path.join(ROOT, "cache"), render_video=False)
    assert 40 < r2["overall_score"] < 95


# ---------------------------------------------------------------- yeni: tekrar bulma, boşluk doldurma, sol/sağ düzeltme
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


@pytest.mark.skipif(not (os.path.exists(os.path.join(ROOT, "orijinal.mp4")) and os.path.exists(os.path.join(ROOT, "test.mp4"))),
                    reason="demo videolar yok")
def test_report_is_json_serializable_and_complete(tmp_path):
    import json
    from core.offline import analyze_videos
    r = analyze_videos(os.path.join(ROOT, "orijinal.mp4"), os.path.join(ROOT, "test.mp4"), str(tmp_path),
                       os.path.join(ROOT, "cache"), render_video=False, focus="upper")
    json.dumps(r)
    assert r["reps"] and r["reps"][0]["score"] is not None
    assert {j["id"] for j in r["series"]["joints"]} <= {"left_elbow", "right_elbow", "left_shoulder", "right_shoulder", "torso"}
    assert len(r["series"]["t"]) == len(r["series"]["joints"][0]["user"])
    assert all(0 <= k["user_i"] < len(r["timeline"]) for k in r["key_poses"])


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
    from core.offline import _detect_events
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
    ev = _detect_events(frames, fps, tol)
    assert [e["severity"] for e in ev] == ["bad", "warn"]
    assert ev[0]["joint_id"] == "left_elbow" and [x["joint_id"] for x in ev[0]["also"]] == ["right_knee"]
    assert ev[1]["joint_id"] == "right_shoulder" and ev[1]["end_i"] - ev[1]["start_i"] >= 15


def _kp(points):
    from core.pose_detector import KP
    k = np.zeros((17, 3), np.float32)
    for name, (x, y) in points.items():
        k[KP[name]] = (x, y, 0.95)
    return k


_STAND = {"NOSE": (100, 40), "LEFT_SHOULDER": (120, 80), "RIGHT_SHOULDER": (80, 80), "LEFT_ELBOW": (125, 120),
          "RIGHT_ELBOW": (75, 120), "LEFT_WRIST": (125, 160), "RIGHT_WRIST": (75, 160), "LEFT_HIP": (115, 180),
          "RIGHT_HIP": (85, 180), "LEFT_KNEE": (115, 250), "RIGHT_KNEE": (85, 250), "LEFT_ANKLE": (115, 320),
          "RIGHT_ANKLE": (85, 320)}


def test_details_measure_stance_hands_and_tilt():
    from core.details import DETAILS, compute_details
    ix = {d["id"]: i for i, d in enumerate(DETAILS)}
    base = compute_details(_kp(_STAND))
    assert abs(base[ix["stance"]] - 0.3) < 0.01 and abs(base[ix["shoulder_tilt"]]) < 0.5
    assert base[ix["hand_l"]] < 0                                  # el omuzun altında
    wide = dict(_STAND, LEFT_ANKLE=(165, 320), RIGHT_ANKLE=(35, 320))
    assert compute_details(_kp(wide))[ix["stance"]] > base[ix["stance"]] + 0.9
    up = dict(_STAND, LEFT_WRIST=(125, 20))
    assert compute_details(_kp(up))[ix["hand_l"]] > 0.5            # el omuzun üstünde
    tilt = dict(_STAND, RIGHT_SHOULDER=(80, 95))
    assert compute_details(_kp(tilt))[ix["shoulder_tilt"]] > 15    # sağ omuz düşük
    big = {k: (x * 3, y * 3) for k, (x, y) in _STAND.items()}      # ölçekten bağımsız
    assert np.allclose(compute_details(_kp(big)), base, atol=1e-3, equal_nan=True)


def test_compare_details_flags_wide_stance_only():
    from core.details import ND, DETAILS, compare_details, compute_details
    ix = {d["id"]: i for i, d in enumerate(DETAILS)}
    T, fps = 60, 30.0
    rd = np.tile(compute_details(_kp(_STAND)), (T, 1))
    ud = rd.copy()
    ud[20:45, ix["stance"]] += 0.8
    frames = [{"i": i, "ref_i": i, "rep": 1, "outside": False, "score": 90.0} for i in range(T)]
    stats, events, fs = compare_details(ud, rd, frames, fps)
    assert ud.shape[1] == ND and len(events) == 1
    assert events[0]["joint_id"] == "detail:stance" and events[0]["message"] == "Ayaklarını biraz kapat"
    assert 20 <= events[0]["peak_i"] < 45 and fs[5] == 100.0 and fs[30] < 90
    assert stats[0]["id"] == "stance" and all(s["score"] == 100.0 for s in stats[1:])


def test_jump_height_ignores_camera_motion():
    from core.details import jump_height
    from core.motion import Motion
    T = 60
    kp = np.stack([_kp(_STAND) for _ in range(T)])
    lift = np.zeros(T, np.float32)
    lift[25:35] = 40.0                                   # 10 kare boyunca 40 px sıçrama (gövde 100 px)
    kp[:, :, 1] -= lift[:, None]
    still = np.zeros((T, 3), np.float32)
    still[:, 2] = 1
    v, why = jump_height(Motion("x", kp, 30.0, 200, 400, still), 0, T - 1)
    assert why is None and 30 < v < 45
    pan = 30 * np.sin(np.arange(T) / 6.0)                # kamera yukarı-aşağı sallanıyor
    kp2 = kp.copy()
    kp2[:, :, 1] += pan[:, None].astype(np.float32)
    cam = still.copy()
    cam[1:, 1] = np.diff(pan)
    v2, _ = jump_height(Motion("x", kp2, 30.0, 200, 400, cam), 0, T - 1)
    assert abs(v2 - v) < 4
    bad = still.copy()
    bad[:, 2] = 0                                        # kamera izlenemedi -> ölçüm verilmez
    assert jump_height(Motion("x", kp2, 30.0, 200, 400, bad), 0, T - 1)[0] is None
    assert jump_height(Motion("x", kp2, 30.0, 200, 400, None), 0, T - 1)[0] is None
