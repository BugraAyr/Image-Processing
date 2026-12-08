"""The evidence page's cases (core/evidence.py): frame pairs, false-warning causes, and the numbers of
the slowed copy of the jump shot, whose right answer is known."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.evidence import (CASES, case_facts, evidence, example_pair, false_warnings, hidden_at_release,  # noqa: E402
                           swapped_limbs)

CACHE = os.path.join(ROOT, "cache")
JS = os.path.join(ROOT, "moves", "jump-shot")
SLOW = os.path.join(JS, "attempts", "synthetic-slow-pause.mp4")
need = pytest.mark.skipif(not (os.path.exists(os.path.join(JS, "reference.mp4")) and os.path.exists(SLOW)),
                          reason="jump-shot clips missing")


def body():
    """A standing COCO-17 skeleton (x right, y down), all points confident."""
    k = np.zeros((17, 3))
    k[:, 2] = 1.0
    k[0] = [100, 20, 1]
    for side, x in ((0, 90), (1, 110)):           # left = even index from 5 on, at smaller x
        k[5 + side] = [x, 50, 1]
        k[7 + side] = [x - 5 + 10 * side, 80, 1]
        k[9 + side] = [x - 8 + 16 * side, 110, 1]
        k[11 + side] = [x + 2 - 4 * side, 120, 1]
        k[13 + side] = [x + 1 - 2 * side, 160, 1]
        k[15 + side] = [x, 200, 1]
    return k


def test_swapped_limbs_finds_the_pair_labelled_the_wrong_way_round():
    ref = body()
    assert swapped_limbs(ref.copy(), ref) is None
    legs = ref.copy()
    legs[[11, 13, 15, 12, 14, 16]] = ref[[12, 14, 16, 11, 13, 15]]
    assert swapped_limbs(legs, ref) == "legs"
    arms = ref.copy()
    arms[[5, 7, 9, 6, 8, 10]] = ref[[6, 8, 10, 5, 7, 9]]
    assert swapped_limbs(arms, ref) == "arms"
    hidden = legs.copy()
    hidden[13, 2] = 0.1                           # a low-confidence knee: not judged
    assert swapped_limbs(hidden, ref) is None
    assert swapped_limbs(None, ref) is None


def test_false_warning_cause_found_in_a_scaled_and_moved_copy():
    """The position/scale case: the copy is the reference at 0.6x, moved; its reference joints are
    placed the same way before the swap is judged (unplaced, the pair would be compared 100 px apart)."""
    class M:
        def __init__(self, k): self.k = k
        def __len__(self): return 1
        def kp(self, i): return self.k
    ref = body()
    sc, off = np.array([0.6, 0.6]), np.array([172.0, 306.0])
    copy = ref.copy()
    copy[:, :2] = ref[:, :2] * sc + off
    copy[[11, 13, 15, 12, 14, 16]] = copy[[12, 14, 16, 11, 13, 15]]
    r = {"events": [{"id": "left_knee", "severity": "bad", "peak_i": 0}]}
    place = lambda k: np.concatenate([k[:, :2] * sc + off, k[:, 2:]], axis=1)  # noqa: E731
    assert false_warnings(r, M(ref), M(copy), [0], place)[0]["cause"] == "legs"
    assert false_warnings(r, M(ref), M(copy), [0])[0]["cause"] is None


def test_hidden_at_release_names_the_angles_lost_there_and_their_frames():
    from core.features import FEATURE_IDS, MIN_CONF
    n = 20
    feats = np.full((n, len(FEATURE_IDS)), 90.0)
    el, sh = FEATURE_IDS.index("right_elbow"), FEATURE_IDS.index("right_shoulder")
    feats[8:13, el] = np.nan                       # the elbow hidden around the release (frame 10)
    feats[3:5, sh] = np.nan                        # hidden elsewhere: not part of the answer
    detected = np.ones(n, bool)
    detected[12:] = False                          # out of the picture from frame 12
    user = type("U", (), {"features": feats, "detected": detected, "__len__": lambda self: n})()
    r = {"key_moments": [{"key": "release", "user_i": 10}],
         "biomechanics": [{"key": "release_elbow", "user": None}]}
    h = hidden_at_release(r, user)
    assert h == {"hidden_joints": ["right_elbow"], "hidden_from": 8, "hidden_to": 11, "release": 10,
                 "hidden_conf": MIN_CONF, "release_elbow_na": True}
    feats[:, el] = 90.0                            # every angle measured at the release
    assert hidden_at_release(r, user) is None
    assert hidden_at_release({"key_moments": []}, user) is None


def test_example_pair_shows_dtw_right_where_equal_frame_numbers_are_far_off():
    truth = np.array([0, 1, 2, 2, 2, 2, 3, 4, 5, 6, 7, 8])        # a hold, then slower: the user is behind
    u2r = truth.copy()
    u2r[10] = 3                                                    # DTW wrong at frame 10: never chosen
    inside = np.ones(len(truth), bool)
    seen = np.ones(10, bool)
    i = example_pair(u2r, truth, inside, seen)
    assert abs(u2r[i] - truth[i]) <= 1 and i - truth[i] == 3 and i <= 9
    seen[8:] = False                                               # the reference left its own picture
    assert example_pair(u2r, truth, inside, seen) <= 7
    assert example_pair(u2r, truth, np.zeros(len(truth), bool), seen) is None


def test_evidence_lists_the_four_cases_even_without_results(tmp_path):
    rows = evidence(str(tmp_path), "en", ROOT)
    assert [r["key"] for r in rows] == [c["key"] for c in CASES] == ["speed", "space", "difference", "difficult"]
    assert all(r["result"] is None and r["facts"] is None for r in rows)
    assert all(r["attempt"].startswith("bundled:attempts/") for r in rows)


@need
def test_slowed_copy_numbers_against_its_known_answer(tmp_path):
    from core.analysis import analyze
    r = analyze(os.path.join(JS, "reference.mp4"), SLOW, str(tmp_path), CACHE, render_video=False, move_id="jump-shot")
    f = case_facts(CASES[0], r, ROOT, CACHE)
    assert f["dtw_err"] < 2 < 10 < f["equal_err"]                 # DTW within ~1 frame, equal frame numbers far off
    assert abs(f["pair_ref"] - f["pair_true"]) <= 1 and f["pair_equal"] - f["pair_true"] >= 10
    assert f["frame"] == f["pair_user"]
    # the copy is the reference itself: any warning is false. Stance width is no longer one of them
    # (it was compared on different frames for the two); a leg warning must be the leg-label swap.
    assert all(w["id"] != "stance" for w in f["warnings"])
    for w in f["warnings"]:
        if w["id"] in ("left_hip", "right_hip", "left_knee", "right_knee"):
            assert w["cause"] == "legs", w
    json.dumps(f, allow_nan=False)
    # no repetition found: the case still opens, without timing numbers
    r["frames"]["rep"] = [0] * len(r["frames"]["rep"])
    f = case_facts(CASES[0], r, ROOT, CACHE)
    assert "dtw_err" not in f and "error" not in f and "user_sec" in f
