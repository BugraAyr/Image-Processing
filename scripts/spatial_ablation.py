#!/usr/bin/env python3
"""
Which spatial transform should bring the reference pose into the user's image?

    python scripts/spatial_ablation.py   # -> eval_report/spatial.md, spatial.json, docs/media/spatial_transforms.png

The brief asks for "a consistent whole body transformation" and warns that moving limbs one by one
"would hide the differences being compared". Four ways of placing the reference skeleton on the
user are compared:

  ours        pelvis onto pelvis, one torso-length scale for the clip, no rotation (core/overlay.py)
  procrustes  per frame, the similarity transform (scale, rotation, translation) that best fits all
              twelve body joints: orthogonal Procrustes with reflection excluded (Umeyama 1991)
  per_limb    every limb (each arm, each leg, the torso) fitted on its own with Procrustes: the
              approach the brief rules out
  none        the reference at its own image position, resized to the frame

Test A and B have a known answer. The "user" is the reference's own keypoints, moved to another
place and drawn at 0.7x (a person filmed from further away), with one change of known size:
  A  the right arm raised 35 degrees at the shoulder (a limb difference)
  B  the upper body leaning 15 degrees further forward (a posture difference)
A good transform shows the whole change (visible = 100 %) and creates no difference on the joints
that were not changed (false = 0).

Test C is real video: the biceps curl take in which the upper arm swings forward, against the
reference, on the DTW-matched frames of the repetition. Its figure shows one frame per transform.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.analysis import analyze  # noqa: E402
from core.features import MIN_CONF  # noqa: E402
from core.io_utils import open_video  # noqa: E402
from core.motion import extract_motion  # noqa: E402
from core.overlay import (C_BAD, C_USER, clip_scale, draw_offsets, draw_reference, draw_skeleton,  # noqa: E402
                          draw_texts, pelvis_track, raw_to_user, ref_to_user, temporal_map)

BODY = list(range(5, 17))
LIMBS = {"left_arm": [5, 7, 9], "right_arm": [6, 8, 10], "left_leg": [11, 13, 15], "right_leg": [12, 14, 16],
         "torso": [5, 6, 11, 12]}
OWNS = {"left_arm": [7, 9], "right_arm": [8, 10], "left_leg": [13, 15], "right_leg": [14, 16], "torso": [5, 6, 11, 12]}
METHODS = ("ours", "procrustes", "per_limb", "none")
NAMES = {"ours": "Ours: pelvis + torso scale, no rotation", "procrustes": "Procrustes per frame (with rotation)",
         "per_limb": "Each limb fitted on its own", "none": "No spatial alignment"}
# the figure's own text, per language (the evidence page shows the one of the interface language)
FIG_TEXT = {
    "en": {"names": NAMES, "sub": "arm offset shown {a}, legs {l} torso lengths", "dec": "."},
    "tr": {"names": {"ours": "Bizim: pelvis + gövde ölçeği, döndürme yok", "procrustes": "Her karede Procrustes (döndürmeli)",
                     "per_limb": "Her uzuv ayrı oturtuldu", "none": "Konum hizalaması yok"},
           "sub": "görünen kol farkı {a}, bacaklar {l} gövde boyu", "dec": ","},
}


def similarity_fit(src, dst):
    """Least-squares s, R, t with dst ~ s R src + t; R a rotation (no reflection). Umeyama (1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    var = (a ** 2).sum() / len(a)
    if var < 1e-9:
        return 1.0, np.eye(2), mu_d - mu_s
    U, S, Vt = np.linalg.svd(b.T @ a / len(a))
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / var)
    return s, R, mu_d - s * R @ mu_s


def place(method, rk, uk, ctx):
    """Reference keypoints rk (17,3) drawn in user coordinates by `method`; uk = the user's keypoints."""
    if method == "ours":
        return ref_to_user(rk, ctx["rp"], ctx["up"], ctx["scale"])
    if method == "none":
        return raw_to_user(rk, ctx["ref_size"], ctx["user_size"])
    out = np.array(rk, np.float64, copy=True)
    ok = (rk[:, 2] >= MIN_CONF) & (uk[:, 2] >= MIN_CONF)
    if method == "per_limb":       # the head goes with the whole-body transform; every limb then on its own
        out = ref_to_user(rk, ctx["rp"], ctx["up"], ctx["scale"])
    if method == "procrustes":
        m = [i for i in BODY if ok[i]]
        s, R, t = similarity_fit(rk[m, :2], uk[m, :2])
        out[:, :2] = (s * (R @ rk[:, :2].T)).T + t
        ctx.setdefault("rot", []).append(abs(np.degrees(np.arctan2(R[1, 0], R[0, 0]))))
        return out
    for limb, pts in LIMBS.items():                                   # per_limb
        m = [i for i in pts if ok[i]]
        if len(m) < 2:
            continue
        s, R, t = similarity_fit(rk[m, :2], uk[m, :2])
        for i in OWNS[limb]:
            out[i, :2] = s * R @ rk[i, :2] + t
    return out


# ------------------------------------------------------------------ tests A and B (known answer)
def _rotate(p, centre, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (p - centre) @ R.T + centre


def synthetic(ref, change):
    """User keypoints made from the reference: `change` applied, then the whole body moved and scaled."""
    S, OFF = 0.7, np.array([150.0, 60.0])
    frames, users, changed = [], [], []
    for j in range(len(ref)):
        k = ref.kp(j)
        if k is None or (k[BODY, 2] < MIN_CONF).any():
            continue
        u = np.array(k, np.float64, copy=True)
        if change == "arm":                                            # right arm up 35 deg at the shoulder
            sh = u[6, :2].copy()
            sign = -1.0 if u[8, 0] >= sh[0] else 1.0                   # raise the arm, whichever side it points to
            u[[8, 10], :2] = _rotate(u[[8, 10], :2], sh, 35 * sign)
            idx = [8, 10]
        else:                                                          # upper body 15 deg further forward
            pel = (u[11, :2] + u[12, :2]) / 2
            face = 1.0 if u[0, 0] >= pel[0] else -1.0                  # lean towards where the nose points
            u[:11, :2] = _rotate(u[:11, :2], pel, 15 * face)            # head, shoulders, arms
            idx = [5, 6, 7, 8, 9, 10]                                    # the drawn joints that moved
        u[:, :2] = S * u[:, :2] + OFF
        frames.append(j)
        users.append(u)
        changed.append(idx)
    return frames, users, changed[0], S


class _Seq:
    """Minimal motion for clip_scale / pelvis_track."""

    def __init__(self, kpts, fps, w, h):
        self.kpts, self.fps, self.width, self.height = np.asarray(kpts), fps, w, h
        self.detected = np.ones(len(kpts), bool)

    def __len__(self):
        return len(self.kpts)

    def kp(self, i):
        return self.kpts[int(i)]


def known_answer(ref, change):
    frames, users, idx, S = synthetic(ref, change)
    refs = _Seq([ref.kp(j) for j in frames], ref.fps, ref.width, ref.height)
    user = _Seq(users, ref.fps, ref.width, ref.height)
    pairs = np.arange(len(frames))
    scale = clip_scale(refs, user, pairs)
    rp, _ = pelvis_track(refs)
    up, _ = pelvis_track(user)
    torso = float(np.median([np.linalg.norm((u[5, :2] + u[6, :2]) / 2 - (u[11, :2] + u[12, :2]) / 2) for u in users]))
    same = [i for i in BODY if i not in idx]
    out = {}
    for meth in METHODS:
        ctx = {"scale": scale, "ref_size": (ref.width, ref.height), "user_size": (ref.width, ref.height)}
        vis, false = [], []
        for n, (j, u) in enumerate(zip(frames, users)):
            ctx["rp"], ctx["up"] = rp[n], up[n]
            rk = ref.kp(j)
            d = place(meth, rk, u, ctx)
            # the true change in user coordinates: changed joints minus where they would be unchanged
            # (both changes keep the pelvis, so 'unchanged' = S (p - pelvis_ref) + pelvis_user)
            same_pose = S * (rk[idx, :2] - (rk[11, :2] + rk[12, :2]) / 2) + (u[11, :2] + u[12, :2]) / 2
            true_off = np.linalg.norm(u[idx, :2] - same_pose, axis=1)
            shown = np.linalg.norm(d[idx, :2] - u[idx, :2], axis=1)
            m = true_off > 1e-6
            vis.append(float(np.mean(shown[m] / true_off[m])) if m.any() else np.nan)
            false.append(float(np.linalg.norm(d[same, :2] - np.asarray(u)[same, :2], axis=1).mean()) / torso)
        out[meth] = {"visible_pct": round(100 * float(np.nanmean(vis)), 1), "false_torso": round(float(np.mean(false)), 3)}
        if ctx.get("rot"):
            out[meth]["rotation_deg"] = round(float(np.mean(ctx["rot"])), 1)
    out["frames"] = len(frames)
    out["scale_found"] = round(float(scale), 3)
    out["scale_true"] = S
    return out


# ------------------------------------------------------------------ test C (real video)
ARM_POINTS = [7, 8, 9, 10]          # elbows and wrists: the limb that differs in this take
LEG_POINTS = [13, 14, 15, 16]       # knees and ankles: unchanged in this take


def real_take(move, attempt, out_dir, cache):
    mdir = os.path.join(ROOT, "moves", move)
    ref_path, user_path = os.path.join(mdir, "reference.mp4"), os.path.join(mdir, attempt)
    spec = json.load(open(os.path.join(mdir, "move.json"), encoding="utf-8"))
    r = analyze(ref_path, user_path, out_dir, cache, move_id=move, focus=spec.get("focus", "full"),
                mirror=spec.get("mirror", "auto"), render_video=False)
    ref, user = extract_motion(ref_path, cache_dir=cache), extract_motion(user_path, cache_dir=cache)
    u2r = temporal_map(r["frames"]["ref_i"], len(user), len(ref), "dtw")
    scale = clip_scale(ref, user, u2r)
    rp, _ = pelvis_track(ref)
    up, _ = pelvis_track(user)
    torso = float(np.median([t for t in (np.linalg.norm((k[5, :2] + k[6, :2]) / 2 - (k[11, :2] + k[12, :2]) / 2)
                                         for k in (user.kp(i) for i in range(len(user))) if k is not None) if t > 1]))
    inside = [i for i in range(len(user)) if r["frames"]["rep"][i] > 0 and user.kp(i) is not None
              and ref.kp(int(u2r[i])) is not None]
    bad = [e for e in r["events"] if e["severity"] == "bad"]
    peak = bad[0]["peak_i"] if bad else inside[len(inside) // 2]
    stats, drawn = {}, {}
    for meth in METHODS:
        ctx = {"scale": scale, "ref_size": (ref.width, ref.height), "user_size": (user.width, user.height)}
        arm, leg = [], []
        for i in inside:
            j = int(u2r[i])
            ctx["rp"], ctx["up"] = rp[j], up[i]
            rk, uk = ref.kp(j), user.kp(i)
            d = place(meth, rk, uk, ctx)
            ok = (rk[:, 2] >= MIN_CONF) & (uk[:, 2] >= MIN_CONF)
            a = [p for p in ARM_POINTS if ok[p]]
            g = [p for p in LEG_POINTS if ok[p]]
            if a:
                arm.append(float(np.linalg.norm(d[a, :2] - uk[a, :2], axis=1).mean()) / torso)
            if g:
                leg.append(float(np.linalg.norm(d[g, :2] - uk[g, :2], axis=1).mean()) / torso)
            if i == peak:
                drawn[meth] = d
        stats[meth] = {"arm_offset_torso": round(float(np.mean(arm)), 3), "leg_offset_torso": round(float(np.mean(leg)), 3)}
        if ctx.get("rot"):
            stats[meth]["rotation_deg"] = round(float(np.mean(ctx["rot"])), 1)
    ev = bad[0] if bad else None
    return {"move": move, "attempt": attempt, "frames": len(inside), "peak_user_frame": int(peak),
            "peak_ref_frame": int(u2r[peak]), "event": ev and {"id": ev["id"], "user": ev["user"], "ref": ev["ref"]},
            "methods": stats}, (user, int(peak), drawn, bad[0]["id"] if bad else None)


def figure(user, i, drawn, bad_id, path, stats, methods=("ours", "procrustes", "per_limb"), lang="en"):
    """One user frame, the reference placed by each transform: blue reference, orange user, red offsets."""
    cap = open_video(user.video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    uk = user.kp(i)
    pts = np.vstack([uk[BODY, :2]] + [drawn[m][BODY, :2] for m in methods])
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    h = (y1 - y0) * 1.25
    w = h * 0.75
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0, Y0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
    X1, Y1 = int(min(user.width, cx + w / 2)), int(min(user.height, cy + h / 2))
    PH = 520
    sc = PH / (Y1 - Y0)
    PW = int(round((X1 - X0) * sc))
    panels = []
    ids = {bad_id} if bad_id else set()
    for m in methods:
        img = cv2.resize(frame[Y0:Y1, X0:X1], (PW, PH), interpolation=cv2.INTER_AREA)
        img = cv2.convertScaleAbs(img, alpha=0.8)

        def to_px(k):
            k = np.array(k, np.float64, copy=True)
            k[:, 0] = (k[:, 0] - X0) * sc
            k[:, 1] = (k[:, 1] - Y0) * sc
            return k
        rk, u = to_px(drawn[m]), to_px(uk)
        draw_reference(img, rk, 12)
        for p in ARM_POINTS:
            if rk[p, 2] >= MIN_CONF and u[p, 2] >= MIN_CONF and np.linalg.norm(rk[p, :2] - u[p, :2]) > 6:
                cv2.line(img, (int(rk[p, 0]), int(rk[p, 1])), (int(u[p, 0]), int(u[p, 1])), C_BAD, 2, cv2.LINE_AA)
        draw_offsets(img, rk, u, ids)
        draw_skeleton(img, u, C_USER, thickness=3)
        bar = np.full((64, PW, 3), 255, np.uint8)
        v = stats[m]
        T = FIG_TEXT[lang]
        f2 = lambda x: f"{x:.2f}".replace(".", T["dec"])  # noqa: E731
        sub = T["sub"].format(a=f2(v["arm_offset_torso"]), l=f2(v["leg_offset_torso"]))
        draw_texts(bar, [(T["names"][m], (10, 8), 17, (30, 30, 30)), (sub, (10, 36), 14, (90, 90, 90))])
        panels.append(np.vstack([bar, img]))
        panels.append(np.full((PH + 64, 8, 3), 255, np.uint8))
    out = np.hstack(panels[:-1])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, out, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return path


def write_md(res, path):
    L = ["# Spatial transform: whole body, no rotation (and why)", "",
         "`scripts/spatial_ablation.py`. Four ways to bring the reference pose into the user's image.", "",
         "## Known answer (keypoint level)", "",
         "The user is the reference's own skeleton, moved and drawn at 0.7x, with one change of known size. "
         "*Visible*: share of the true change the overlay shows at the changed joints. *False*: mean offset "
         "drawn on the joints that were not changed, in torso lengths.", ""]
    for key, title in (("arm", "A. Right arm raised 35° at the shoulder"),
                       ("lean", "B. Upper body leaning 15° further forward")):
        t = res[key]
        L += [f"### {title}", "", f"{t['frames']} frames; torso scale found {t['scale_found']} (true {t['scale_true']}).", "",
              "| Transform | change visible | false difference (torso lengths) | mean rotation applied |", "|---|---|---|---|"]
        for m in METHODS:
            v = t[m]
            vis = "— (whole body offset)" if m == "none" else f"{v['visible_pct']}%"
            L.append(f"| {NAMES[m]} | {vis} | {v['false_torso']} | "
                     f"{str(v['rotation_deg']) + '°' if 'rotation_deg' in v else '—'} |")
        L.append("")
    c = res["real"]
    L += ["## Real video", "", f"`moves/{c['move']}/{c['attempt']}` against the reference, {c['frames']} DTW-matched "
          "frames of the repetition. Mean distance between drawn reference and user, in torso lengths.", "",
          "| Transform | elbows + wrists (the arm that differs) | knees + ankles (unchanged) | mean rotation applied |",
          "|---|---|---|---|"]
    for m in METHODS:
        v = c["methods"][m]
        L.append(f"| {NAMES[m]} | {v['arm_offset_torso']} | {v['leg_offset_torso']} | "
                 f"{str(v['rotation_deg']) + '°' if 'rotation_deg' in v else '—'} |")
    L += ["", f"Figure: `docs/media/spatial_transforms.png`, user frame {c['peak_user_frame']} "
          f"(reference frame {c['peak_ref_frame']}).", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "eval_report"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "docs", "media", "spatial_transforms.png"))
    args = ap.parse_args()
    cache = os.path.join(ROOT, "cache")
    os.makedirs(args.out, exist_ok=True)
    ref = extract_motion(os.path.join(ROOT, "moves", "jump-shot", "reference.mp4"), cache_dir=cache)
    res = {"arm": known_answer(ref, "arm"), "lean": known_answer(ref, "lean")}
    runs = os.path.join(args.out, "spatial_runs")
    res["real"], fig = real_take("biceps-curl", "attempts/test3_YANLIS_ust_kol_one_kalkiyor.mp4", runs, cache)
    res["figure"] = figure(*fig, path=args.fig, stats=res["real"]["methods"]) and os.path.relpath(args.fig, ROOT)
    figure(*fig, path=args.fig[:-4] + "_tr.png", stats=res["real"]["methods"], lang="tr")
    with open(os.path.join(args.out, "spatial.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    write_md(res, os.path.join(args.out, "spatial.md"))
    print(open(os.path.join(args.out, "spatial.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
