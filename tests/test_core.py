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
