"""
The four test cases of the course brief ("Evidence to show"), each tied to one recording of the
library, to the newest analysis of it, and to the frame that shows it best.

  speed       different movement speeds     jump shot, synthetic copy: slower, with a 0.6 s hold
  space       different position or scale   jump shot, synthetic copy: 0.6x, lower right
  difference  a visible movement difference biceps curl, wrong take: the upper arm swings forward
  difficult   a difficult sequence          jump shot, teammate: another camera angle, the far arm
                                            hidden, the player walks out of the picture

For the two synthetic copies the right answer is known (tools/make_cases.py writes it next to the
video), so the numbers are errors against the truth, not self-assessments. Everything is read from
the stored report and the cached keypoints: nothing is detected again here.
"""
import json
import os

import numpy as np

from core.features import FEATURES, MIN_CONF
from core.motion import cache_path, extract_motion
from core.overlay import ALIGN_ABSENT, ALIGN_ESTIMATE, median_torso, pelvis_track, raw_to_user, ref_to_user, temporal_map

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BODY = list(range(5, 17))   # shoulders to ankles: the drawn joints

CASES = [
    {"key": "speed", "move": "jump-shot", "file": "attempts/synthetic-slow-pause.mp4"},
    {"key": "space", "move": "jump-shot", "file": "attempts/synthetic-small-offcentre.mp4"},
    {"key": "difference", "move": "biceps-curl", "file": "attempts/test3_YANLIS_ust_kol_one_kalkiyor.mp4"},
    {"key": "difficult", "move": "jump-shot", "file": "attempts/teammate-take.mp4"},
]


def joint_error(ref, user, jmap, aligned, scale, rp, up, frames=None):
    """Mean distance between the drawn reference joints and the user's detected joints over `frames`
    (default: all), in user torso lengths; the reference placed with the spatial alignment or without."""
    torso = median_torso(user)
    if not torso:
        return None
    errs = []
    for i in (range(len(user)) if frames is None else frames):
        uk, rk = user.kp(i), ref.kp(int(jmap[i]))
        if uk is None or rk is None:
            continue
        d = (ref_to_user(rk, rp[jmap[i]], up[i], scale) if aligned
             else raw_to_user(rk, (ref.width, ref.height), (user.width, user.height)))
        m = (uk[BODY, 2] >= MIN_CONF) & (rk[BODY, 2] >= MIN_CONF)
        if m.any():
            errs.append(float(np.linalg.norm(d[BODY][m, :2] - uk[BODY][m, :2], axis=1).mean()))
    return round(float(np.mean(errs)) / torso, 3) if errs else None


def example_pair(u2r, truth, inside, ref_detected):
    """A frame pair for the demonstration: DTW within one frame of the truth, equal frame numbers as far
    off as possible, and the reference still in its own picture at the equal frame number (so the
    unaligned overlay has a skeleton to show). Returns the user frame or None."""
    n = len(u2r)
    idx = np.minimum(np.arange(n), len(ref_detected) - 1)
    good = inside & (np.abs(u2r - truth) <= 1) & ref_detected[idx]
    if not good.any():
        return None
    return int(np.argmax(np.where(good, np.abs(idx - truth), -1)))


def _cached_motion(path, cache_dir):
    """The motion of a video from the keypoint cache, or None (never runs the detector)."""
    if not os.path.isfile(path) or not os.path.isfile(cache_path(path, cache_dir)):
        return None
    return extract_motion(path, cache_dir=cache_dir)


def _latest(results_dir, move, file, lang):
    """Newest report of this attempt with the side-by-side video; the interface language preferred."""
    base = os.path.basename(file)
    best, best_other = None, None
    if not os.path.isdir(results_dir):
        return None
    for rid in sorted(os.listdir(results_dir), reverse=True):
        p = os.path.join(results_dir, rid, "report.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as fh:
                r = json.load(fh)
        except (OSError, ValueError):
            continue
        if r.get("move") != move or os.path.basename(r["user"]["path"]) != base:
            continue
        if not ((r.get("blends") or {}).get("compare") or {}).get("video"):
            continue
        if (r["blends"].get("aligned") or {}).get("lang") == lang:
            best = r
            break
        best_other = best_other or r
    return best or best_other


def _clean_frame(r, lo, hi):
    """A frame inside [lo, hi] away from unreliable detections, near the middle of the range."""
    bad = set()
    for u in r.get("unreliable") or []:
        bad.update(range(u["start_i"] - 3, u["end_i"] + 4))
    score = r["frames"]["score"]
    mid = (lo + hi) / 2
    cand = [i for i in range(lo, hi + 1) if i not in bad and score[i] is not None]
    return int(min(cand, key=lambda i: abs(i - mid))) if cand else int(mid)


LIMB_PAIRS = {"legs": ([11, 13, 15], [12, 14, 16]), "arms": ([5, 7, 9], [6, 8, 10])}


def swapped_limbs(uk, rk):
    """Which limb pair the detector labelled the other way round in `uk`, judged against `rk`, the
    same body in the same pose (a synthetic copy and its source frame): 'legs', 'arms' or None."""
    if uk is None or rk is None:
        return None
    for name, (L, R) in LIMB_PAIRS.items():
        ok = (uk[L + R, 2] >= MIN_CONF) & (rk[L + R, 2] >= MIN_CONF)
        if not ok.all():
            continue
        same = np.linalg.norm(uk[L, :2] - rk[L, :2], axis=1).sum() + np.linalg.norm(uk[R, :2] - rk[R, :2], axis=1).sum()
        cross = np.linalg.norm(uk[L, :2] - rk[R, :2], axis=1).sum() + np.linalg.norm(uk[R, :2] - rk[L, :2], axis=1).sum()
        if cross < 0.5 * same:
            return name
    return None


def false_warnings(r, ref, user, truth_frames, place=None):
    """The warnings of a synthetic copy (all of them false: the copy is the reference itself), each with
    the limb pair the detector swapped during it, if that is the cause: the pair found swapped in at
    least half of the warning's frames (at its very peak the labels may be mid-swap, e.g. both knees
    on one leg). `place` maps reference keypoints into the copy's image (scale and offset of the copy)."""
    out = []
    for e in r.get("events") or []:
        i = int(e["peak_i"])
        cause = None
        if ref is not None and user is not None:
            span = range(int(e.get("start_i", i)), int(e.get("end_i", i)) + 1)
            found = []
            for f in span:
                if f >= len(truth_frames):
                    break
                rk = ref.kp(int(min(truth_frames[f], len(ref) - 1)))
                if rk is not None and place is not None:
                    rk = place(rk)
                found.append(swapped_limbs(user.kp(f), rk))
            named = [c for c in found if c]
            if named:
                top = max(set(named), key=named.count)
                cause = top if 2 * named.count(top) >= len(span) else None
        out.append({"id": e["id"], "severity": e["severity"], "peak_i": i, "cause": cause})
    return out


def hidden_at_release(r, user):
    """The joint angles that cannot be measured at the release because a point of the limb is hidden
    (confidence below MIN_CONF, e.g. the arm in front of the ball), with the frames around the release
    where they stay unmeasured while the person is in the picture. None if all are measured."""
    rel = next((k for k in r.get("key_moments") or [] if k.get("key") == "release"), None)
    if rel is None or user is None:
        return None
    u = int(rel["user_i"])
    if not (0 <= u < len(user)) or not user.detected[u]:
        return None
    gone = lambda t, j: user.detected[t] and np.isnan(user.features[t, j])
    a = b = u
    joints = []
    for j, f in enumerate(FEATURES):
        if f["kind"] != "angle" or not gone(u, j):
            continue
        s = e = u
        while s > 0 and gone(s - 1, j):
            s -= 1
        while e < len(user) - 1 and gone(e + 1, j):
            e += 1
        joints.append(f["id"])
        a, b = min(a, s), max(b, e)
    if not joints:
        return None
    bio = {x["key"]: x for x in r.get("biomechanics") or []}
    return {"hidden_joints": joints, "hidden_from": int(a), "hidden_to": int(b), "release": u,
            "hidden_conf": MIN_CONF,
            "release_elbow_na": "release_elbow" in bio and bio["release_elbow"].get("user") is None}


def case_facts(case, r, root=ROOT, cache_dir=None):
    """Numbers and the key frame of one case, from its report (and the cached keypoints)."""
    cache_dir = cache_dir or os.path.join(root, "cache")
    key = case["key"]
    ref_path, user_path = os.path.join(root, r["reference"]["path"]), os.path.join(root, r["user"]["path"])
    u2r = np.asarray(r["frames"]["ref_i"])
    n = len(u2r)
    inside = np.asarray(r["frames"]["rep"]) > 0
    aligned = (r.get("blends") or {}).get("aligned") or {}
    out = {"scale": aligned.get("scale"), "align": aligned.get("align"), "frames": n, "score": r["scores"]["overall"]}
    reps = r.get("reps") or [{"start_i": 0, "end_i": n - 1}]
    frame = _clean_frame(r, reps[0]["start_i"], reps[0]["end_i"])
    truth_path = user_path[:-4] + ".json"
    truth = None
    if os.path.isfile(truth_path):
        with open(truth_path, encoding="utf-8") as fh:
            truth = json.load(fh)
    ref = user = None
    if key in ("speed", "space", "difficult"):
        ref, user = _cached_motion(ref_path, cache_dir), _cached_motion(user_path, cache_dir)

    # a truth file that does not cover every frame belongs to another version of the video: not used
    if truth and len(truth.get("ref_frame") or []) < n:
        truth = None
    if key == "speed" and truth:
        tj = np.asarray(truth["ref_frame"][:n])
        idx = np.minimum(np.arange(n), r["reference"]["frames"] - 1)
        out.update(user_sec=truth.get("case_seconds"), ref_sec=truth.get("ref_seconds"))
        if inside.any():   # no repetition found: no frames to measure the timing on
            e_dtw, e_eq = np.abs(u2r - tj)[inside], np.abs(idx - tj)[inside]
            out.update(dtw_err=round(float(e_dtw.mean()), 2), dtw_max=int(e_dtw.max()),
                       equal_err=round(float(e_eq.mean()), 2), equal_max=int(e_eq.max()))
        out["warnings"] = false_warnings(r, ref, user, tj)
        det = ref.detected if ref is not None else np.ones(r["reference"]["frames"], bool)
        i = example_pair(u2r, tj, inside, det)
        if i is not None:
            frame = i
            out.update(pair_user=i, pair_ref=int(u2r[i]), pair_true=int(tj[i]), pair_equal=int(idx[i]))
    elif key == "space" and truth:
        out["scale_true"] = round(float(np.mean(truth["scale"])), 3)
        # the copy is the reference drawn at `scale` and moved by `offset`: p_copy = scale * p_ref + offset
        sc, off = np.asarray(truth["scale"], np.float32), np.asarray(truth["offset"], np.float32)
        place = lambda k: np.concatenate([k[:, :2] * sc + off, k[:, 2:]], axis=1)  # noqa: E731
        out["warnings"] = false_warnings(r, ref, user, truth["ref_frame"][:n], place)
        if ref is not None and user is not None:
            dmap, imap = temporal_map(u2r, n, len(ref), "dtw"), temporal_map(u2r, n, len(ref), "index")
            rp, _ = pelvis_track(ref)
            up, _ = pelvis_track(user)
            s = aligned.get("scale")
            if s:
                out["err_aligned"] = joint_error(ref, user, dmap, True, s, rp, up)
                out["err_none"] = joint_error(ref, user, imap, False, s, rp, up)
    elif key == "difference":
        bad = [e for e in r.get("events") or [] if e["severity"] == "bad"]
        if bad:
            e = bad[0]
            frame = int(e["peak_i"])
            out.update(joint=e["id"], dir=e["dir"], user=e["user"], ref=e["ref"], unit=e.get("unit") or "°",
                       pair_user=frame, pair_ref=int(e["ref_i"]))
    elif key == "difficult":
        unrel = r.get("unreliable") or []
        if unrel:
            u = unrel[0]
            out.update(unreliable_from=u["start_i"], unreliable_to=u["end_i"], unreliable_joints=u["joints"])
            frame = int(u["start_i"] + (u["end_i"] - u["start_i"]) // 2)
        else:
            hid = hidden_at_release(r, user)
            if hid:
                out.update(hid)
                frame = hid["release"]
        out["facing"] = (r.get("viewpoint") or {}).get("user", {}).get("facing")
        if user is not None:
            _, st = pelvis_track(user)
            est, absent = np.flatnonzero(st == ALIGN_ESTIMATE), np.flatnonzero(st == ALIGN_ABSENT)
            last = int(np.flatnonzero(user.detected)[-1]) if user.detected.any() else None
            if last is not None and last < n - 1:
                out["leaves_after"] = last
            if len(absent):
                out["absent_from"] = int(absent[absent > n // 2][0]) if (absent > n // 2).any() else int(absent[0])
            out["estimated_frames"] = int(len(est))
    out["frame"] = int(max(0, min(n - 1, frame)))
    return out


def evidence(results_dir, lang="en", root=ROOT, library=None):
    """Every case with its newest result (None if not analysed yet) and the facts shown for it."""
    rows = []
    for c in CASES:
        row = {"key": c["key"], "move": c["move"], "attempt": "bundled:" + c["file"], "result": None, "facts": None}
        if library is not None:
            try:
                mv = library.get(c["move"])
                att = next((a for a in mv.get("attempts", []) if a["file"] == c["file"]), None)
                row["label"] = att and att.get("label")
                row["move_name"] = mv.get("name")
            except Exception:  # noqa: BLE001  (a move missing from the library: the case shows as unavailable)
                row["label"] = None
        row["available"] = os.path.isfile(os.path.join(root, "moves", c["move"], c["file"]))
        r = _latest(results_dir, c["move"], c["file"], lang)
        if r is not None:
            row["result"] = {"id": r["id"], "created": r["created"],
                             "lang": ((r.get("blends") or {}).get("aligned") or {}).get("lang")}
            try:
                row["facts"] = case_facts(c, r, root)
            except Exception as e:  # noqa: BLE001  (an old or partial report: the case still opens)
                row["facts"] = {"frame": 0, "error": f"{type(e).__name__}: {e}"[:160]}
        rows.append(row)
    return rows
