"""
Form checks that joint angles alone miss.

The frame-by-frame comparison (core/comparator.py) looks at eight joint angles and the torso lean.
Several common faults barely change any of those angles, or change one that names the wrong cause:
feet too wide or too narrow, knees caving in (front view), the hips sagging or piking in a plank,
the front knee travelling past the toes (side view), and a repetition that stops short of the
reference's turning point (a curl that does not come up far enough). This module measures them
from the keypoints of each repetition, on the DTW-matched reference frames, and returns extra
moments of difference in the same shape as core/analysis._detect_events, so the list, the segment
strip, the overlay video and the spoken feedback treat them like every other correction.

Position measures are ratios of body lengths, so distance to the camera and body size cancel:
  stance      ankle distance / shoulder width                  (front view)
  knees_in    knee distance / ankle distance, at the deepest bend (front view)
  hip_line    hip offset from the shoulder–ankle line / torso, + = sagging (side view, body horizontal)
  knee_toe    front knee ahead of its ankle / shin length       (side view)
Range: for every scored joint, the user's extreme angle in the repetition against the reference's.
"""
import numpy as np

from core.features import FEATURES, MIN_CONF
from core.pose_detector import KP

LS, RS, LH, RH = KP["LEFT_SHOULDER"], KP["RIGHT_SHOULDER"], KP["LEFT_HIP"], KP["RIGHT_HIP"]
LK, RK, LA, RA, NOSE = KP["LEFT_KNEE"], KP["RIGHT_KNEE"], KP["LEFT_ANKLE"], KP["RIGHT_ANKLE"], KP["NOSE"]

# relative difference of a position measure that counts as a fault (warn) / a clear fault (bad)
POS_WARN, POS_BAD = {"stance": 0.25, "knees_in": 0.15, "hip_line": 0.08, "knee_toe": 0.15}, \
                    {"stance": 0.40, "knees_in": 0.25, "hip_line": 0.15, "knee_toe": 0.30}


def _ok(k, *idx):
    return k is not None and all(k[i, 2] >= MIN_CONF for i in idx)


def _view(k):
    """'front', 'side' or None, from shoulder width relative to torso length."""
    if not _ok(k, LS, RS, LH, RH):
        return None
    torso = np.linalg.norm((k[LS, :2] + k[RS, :2]) / 2 - (k[LH, :2] + k[RH, :2]) / 2)
    if torso < 5:
        return None
    r = abs(k[LS, 0] - k[RS, 0]) / torso
    return "front" if r >= 0.45 else "side" if r <= 0.30 else None


def measures(k):
    """Position measures of one frame (NaN where not measurable or not meaningful for the view)."""
    out = {m: np.nan for m in POS_WARN}
    if k is None:
        return out
    view = _view(k)
    if view == "front":
        if _ok(k, LS, RS, LA, RA):
            sw = abs(k[LS, 0] - k[RS, 0])
            if sw > 5:
                out["stance"] = abs(k[LA, 0] - k[RA, 0]) / sw
        if _ok(k, LK, RK, LA, RA):
            ad = abs(k[LA, 0] - k[RA, 0])
            if ad > 5:
                out["knees_in"] = abs(k[LK, 0] - k[RK, 0]) / ad
    elif view == "side":
        side = [(LS, LH, LK, LA), (RS, RH, RK, RA)]
        vis = [s for s in side if _ok(k, *s)]
        if vis:
            s, h, kn, a = max(vis, key=lambda s: sum(k[i, 2] for i in s))
            S, H, A = k[s, :2], k[h, :2], k[a, :2]
            torso = np.linalg.norm(S - H)
            d = A - S
            if torso > 5 and np.linalg.norm(d) > 5 and abs(d[0]) > abs(d[1]):   # body more horizontal than vertical
                n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
                if n[1] < 0:
                    n = -n                                  # normal pointing down in the image
                out["hip_line"] = float(np.dot(H - S, n) / torso)
            # the front leg: its ankle is further in the direction the person faces (a lunge bends the
            # back knee too, so "the more bent leg" picks the wrong one); measured only while that
            # knee is clearly bent, so standing exercises never raise it
            legs = [(h2, k2, a2) for h2, k2, a2 in ((LH, LK, LA), (RH, RK, RA)) if _ok(k, h2, k2, a2)]
            if legs and _ok(k, NOSE, LH, RH):
                facing = np.sign(k[NOSE, 0] - (k[LH, 0] + k[RH, 0]) / 2) or 1.0
                h2, k2, a2 = max(legs, key=lambda l: k[l[2], 0] * facing)
                u, v = k[h2, :2] - k[k2, :2], k[a2, :2] - k[k2, :2]
                ang = np.degrees(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6), -1, 1)))
                shin = np.linalg.norm(v)
                if shin > 5 and ang < 140:
                    out["knee_toe"] = float((k[k2, 0] - k[a2, 0]) * facing / shin)
    return out


def _series(motion, idx):
    rows = [measures(motion.kp(int(i))) for i in idx]
    return {m: np.array([r[m] for r in rows], dtype=np.float64) for m in POS_WARN}


def _event(rep, i, frames, kind, mid, direction, user_v, ref_v, err, severity, unit, span):
    fr = frames[i]
    return {"start_i": int(span[0]), "end_i": int(span[1]), "peak_i": int(i), "ref_i": fr["ref_i"],
            "severity": severity, "score": fr.get("score"), "rep": rep, "id": mid, "dir": direction,
            "user": round(float(user_v), 1), "ref": round(float(ref_v), 1), "err": round(float(err), 1),
            "also": [], "kind": kind, "unit": unit}


def _covered(events, jid, direction, i, fps):
    return any(e["id"] == jid and e["dir"] == direction and e["start_i"] - 0.3 * fps <= i <= e["end_i"] + 0.3 * fps
               for e in events)


def form_events(*args, **kw):
    """Extra moments of difference (see the module docstring), not duplicating `existing` events."""
    import warnings
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return _form_events(*args, **kw)


def _form_events(ref, user, reps, u2r, uf, frames, weights, tol, mirrored, own_id, existing):
    fps = user.fps
    half = max(2, int(round(0.25 * fps)))
    out = []
    for r in reps:
        s, e, rep = r["start_i"], r["end_i"], r["index"]
        ui = np.arange(s, e + 1)
        if len(ui) < 3:
            continue
        rj = u2r[s:e + 1]
        um, rm = _series(user, ui), _series(ref, rj)

        def span(i):
            return max(s, i - half), min(e, i + half)

        # stance width: steady over the repetition, compared by its median
        u, rr = np.nanmedian(um["stance"]) if np.isfinite(um["stance"]).sum() >= 3 else np.nan, \
            np.nanmedian(rm["stance"]) if np.isfinite(rm["stance"]).sum() >= 3 else np.nan
        if np.isfinite(u) and np.isfinite(rr) and rr > 0.2:
            rel = (u - rr) / rr
            if abs(rel) > POS_WARN["stance"]:
                i = int(ui[np.nanargmax(np.abs(um["stance"] - rr))])
                out.append(_event(rep, i, frames, "position", "stance", "high" if rel > 0 else "low",
                                  u * 100, rr * 100, abs(rel) * 100,
                                  "bad" if abs(rel) > POS_BAD["stance"] else "warn", "%", (s, e)))

        # knees caving in: at the user's deepest frames (both knees bent). A wider stance lowers the
        # knee/ankle ratio by itself, so it is not judged when the stance was already flagged as wide.
        kin = um["knees_in"]
        wide = any(x["id"] == "stance" and x["dir"] == "high" and x["rep"] == rep for x in out)
        if not wide and np.isfinite(kin).sum() >= 3 and np.isfinite(rm["knees_in"]).sum() >= 3:
            bent = [k for k, f in enumerate(FEATURES) if f["id"] in ("left_knee", "right_knee")]
            depth = np.nanmean(uf[s:e + 1][:, bent], axis=1) if bent else np.full(len(ui), np.nan)
            if np.isfinite(depth).any():
                deep = depth <= np.nanpercentile(depth, 25)
                u, rr = np.nanmedian(kin[deep]), np.nanmedian(rm["knees_in"][deep])
                if np.isfinite(u) and np.isfinite(rr) and rr - u > POS_WARN["knees_in"]:
                    i = int(ui[np.where(deep)[0][np.nanargmin(kin[deep])]])
                    out.append(_event(rep, i, frames, "position", "knees_in", "low", u * 100, rr * 100,
                                      (rr - u) * 100, "bad" if rr - u > POS_BAD["knees_in"] else "warn", "%",
                                      span(i)))

        # hips sagging / piking (horizontal body): the mean offset over the repetition
        d = um["hip_line"] - rm["hip_line"]
        if np.isfinite(d).sum() >= 3:
            md = float(np.nanmean(d))
            if abs(md) > POS_WARN["hip_line"]:
                i = int(ui[np.nanargmax(np.abs(d))])
                out.append(_event(rep, i, frames, "position", "hip_line", "low" if md > 0 else "high",
                                  np.nanmean(um["hip_line"]) * 100, np.nanmean(rm["hip_line"]) * 100, abs(md) * 100,
                                  "bad" if abs(md) > POS_BAD["hip_line"] else "warn", "%", (s, e)))

        # front knee past the toes: the furthest the knee goes, against the reference's
        kt = um["knee_toe"]
        if np.isfinite(kt).sum() >= 3 and np.isfinite(rm["knee_toe"]).sum() >= 3:
            u, rr = np.nanmax(kt), np.nanmax(rm["knee_toe"])
            if u - rr > POS_WARN["knee_toe"] and u > 0.1:
                i = int(ui[np.nanargmax(kt)])
                out.append(_event(rep, i, frames, "position", "knee_toe", "high", u * 100, rr * 100, (u - rr) * 100,
                                  "bad" if u - rr > POS_BAD["knee_toe"] else "warn", "%", span(i)))

        # range: the turning points of every scored joint (a curl that stops short, a squat too shallow)
        R = ref.features
        for k, f in enumerate(FEATURES):
            if weights[k] <= 0 or f["kind"] != "angle":
                continue
            ux, rx = uf[s:e + 1, k], R[rj, k]
            if np.isfinite(ux).sum() < 3 or np.isfinite(rx).sum() < 3:
                continue
            jid = own_id(k, mirrored)
            for pick, arg in ((np.nanmin, np.nanargmin), (np.nanmax, np.nanargmax)):
                diff = float(pick(ux) - pick(rx))
                if abs(diff) <= tol.ok + 3:
                    continue
                direction = "high" if diff > 0 else "low"
                i = int(ui[arg(ux)])
                if _covered(existing + out, jid, direction, i, fps):
                    continue
                out.append(_event(rep, i, frames, "range", jid, direction, pick(ux), pick(rx), abs(diff),
                                  "bad" if abs(diff) > tol.warn else "warn", "°", span(i)))
    return out
