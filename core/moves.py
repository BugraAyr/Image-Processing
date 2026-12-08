"""
Move library.

    moves/<id>/move.json        name, summary, credit, scoring options, where to fetch the clips
    moves/<id>/reference.mp4    one clean repetition of the movement
    moves/<id>/attempts/*.mp4   recorded attempts to compare (backup for the live demo)

Clips that come from a stock library are not stored in git; `python tools/fetch_moves.py`
downloads and trims them as described in each move.json.
"""
import json
import os
import re
import threading
import time

import numpy as np

from core.aligned import PANEL_ASPECT
from core.motion import extract_motion

VIDEO_EXT = (".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv")


class MoveLibrary:
    def __init__(self, root, cache_dir):
        self.root, self.cache_dir = root, cache_dir
        self._motion, self._error, self._lock = {}, {}, threading.Lock()
        self._progress = {}        # mid -> share of the reference's frames detected so far, while it is prepared
        self._queue = []           # references still to prepare in the background, next first
        self._gen = 0              # bumped by warm() and reset(): a background run of an older one stops

    # ------------------------------------------------------------------ manifests
    def _load(self, mid):
        p = os.path.join(self.root, mid, "move.json")
        with open(p, encoding="utf-8") as fh:
            m = json.load(fh)
        m["id"] = mid
        return m

    def ids(self):
        if not os.path.isdir(self.root):
            return []
        out = [d for d in os.listdir(self.root) if os.path.isfile(os.path.join(self.root, d, "move.json"))]
        return sorted(out, key=lambda d: (self._load(d).get("order", 99), d))

    def get(self, mid):
        if not mid or not re.fullmatch(r"[\w\-]+", mid) or not os.path.isfile(os.path.join(self.root, mid, "move.json")):
            raise KeyError(mid)
        return self._load(mid)

    def reference_path(self, mid, move=None):
        m = move if move is not None else self.get(mid)
        return os.path.join(self.root, mid, m.get("reference", "reference.mp4"))

    def attempts(self, mid, uploads_dir=None, move=None):
        m = move if move is not None else self.get(mid)
        out = []
        for a in m.get("attempts", []):
            p = os.path.join(self.root, mid, a["file"])
            if os.path.exists(p):
                out.append({"id": "bundled:" + a["file"], "label": a.get("label"), "note": a.get("note"),
                            "kind": "bundled", "path": p})
        if uploads_dir:
            d = os.path.join(uploads_dir, mid)
            if os.path.isdir(d):
                for f in sorted(os.listdir(d), reverse=True):
                    if f.lower().endswith(VIDEO_EXT):
                        out.append({"id": "upload:" + f, "label": None, "name": f, "kind": "upload",
                                    "path": os.path.join(d, f)})
        return out

    # ------------------------------------------------------------------ motion
    def motion(self, mid, detector=None, _gen=None):
        path = self.reference_path(mid)
        with self._lock:
            m = self._motion.get(mid)
            if m is not None and m.video_path == path:
                return m

        def progress(f, _info):
            with self._lock:
                self._progress[mid] = float(f)

        try:
            m = extract_motion(path, detector, self.cache_dir, progress_cb=progress)
        finally:
            with self._lock:
                self._progress.pop(mid, None)
        with self._lock:
            # a reference prepared with the pose model of before a reset() is not kept (warm() passes _gen)
            if _gen is None or _gen == self._gen:
                self._motion[mid] = m
                self._error.pop(mid, None)
        return m

    def progress(self, mid):
        """Share of the reference's frames detected so far while it is being prepared, else None."""
        with self._lock:
            return self._progress.get(mid)

    def reset(self):
        """Forget every prepared reference (after the pose backend changed)."""
        with self._lock:
            self._gen += 1
            self._queue = []
            self._motion.clear()
            self._error.clear()

    def set_error(self, mid, msg):
        with self._lock:
            self._error[mid] = str(msg)

    def error(self, mid):
        with self._lock:
            return self._error.get(mid)

    def ready(self, mid):
        with self._lock:
            return mid in self._motion

    def warm(self, detector_factory):
        """Pre-extract every reference in the background so the first demo click is instant. They are
        prepared one at a time, in list order, except that prioritize() moves one to the front (the
        move on screen). With the keypoint cache each takes a moment; without it (first start, or the
        cache version or the pose model changed) each takes several seconds."""
        with self._lock:
            self._gen += 1
            gen = self._gen
            self._queue = [mid for mid in self.ids() if os.path.exists(self.reference_path(mid))]

        def run():
            det, t_all, slow = None, time.perf_counter(), 0
            while True:
                with self._lock:
                    if gen != self._gen or not self._queue:
                        break
                    mid = self._queue.pop(0)
                    if mid in self._motion:
                        continue
                t0 = time.perf_counter()
                try:
                    det = det or detector_factory()
                    self.motion(mid, det, _gen=gen)
                except Exception as e:  # pragma: no cover
                    self.set_error(mid, e)
                    print(f"[moves] {mid}: {e}")
                    continue
                dt = time.perf_counter() - t0
                if dt > 1:   # not from the cache: say so, the first start can take a few minutes
                    slow += 1
                    print(f"[moves] {mid}: reference prepared in {dt:.0f} s", flush=True)
            if slow and gen == self._gen:
                print(f"[moves] all references ready ({time.perf_counter() - t_all:.0f} s)", flush=True)
        threading.Thread(target=run, daemon=True).start()

    def prioritize(self, mid):
        """Prepare this reference next (the one the user is looking at). True if it is waiting."""
        with self._lock:
            if mid not in self._queue:
                return False
            self._queue.remove(mid)
            self._queue.insert(0, mid)
            return True

    def summary(self, mid, uploads_dir=None):
        m = self.get(mid)
        have_ref = os.path.exists(self.reference_path(mid, move=m))
        out = {"id": mid, "name": m.get("name"), "summary": m.get("summary"), "key_joints": m.get("key_joints", []),
               "credit": m.get("credit"), "focus": m.get("focus", "full"), "custom": bool(m.get("custom")),
               "reference": m.get("reference", "reference.mp4"), "available": have_ref,
               "ready": have_ref and self.ready(mid), "error": self.error(mid), "progress": self.progress(mid),
               "attempts": [{k: v for k, v in a.items() if k != "path"} for a in self.attempts(mid, uploads_dir, move=m)]}
        if out["ready"]:
            mo = self.motion(mid)
            a, b = mo.active_range()
            out.update({"fps": mo.fps, "frames": len(mo), "duration": round((b - a + 1) / mo.fps, 2),
                        "size": [mo.width, mo.height]})
        return out

    def motion_payload(self, mid, strobe=9):
        """Everything the browser needs to overlay the reference skeleton on the playing video."""
        mo = self.motion(mid)
        a, b = mo.active_range()
        k = mo.kpts
        vis = k[a:b + 1][k[a:b + 1, :, 2] > 0.3]
        if len(vis):
            x1, y1, x2, y2 = vis[:, 0].min(), vis[:, 1].min(), vis[:, 0].max(), vis[:, 1].max()
        else:
            x1, y1, x2, y2 = 0, 0, mo.width, mo.height
        # one fixed crop for the whole clip: the union of the person's extent, padded, 3:4
        ch = (y2 - y1) * 1.25
        cw = max((x2 - x1) * 1.2, ch * PANEL_ASPECT)
        ch = cw / PANEL_ASPECT
        if ch > mo.height:
            ch = mo.height
            cw = ch * PANEL_ASPECT
        cw = min(cw, mo.width)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        crop = [float(np.clip(cx - cw / 2, 0, mo.width - cw)), float(np.clip(cy - ch / 2, 0, mo.height - ch)),
                float(cw), float(ch)]
        # chronophotograph: poses at evenly spaced moments of the movement
        idx = [int(i) for i in np.linspace(a, b, strobe).round() if mo.detected[int(i)]]
        flat = [None if not mo.detected[i] else [int(round(v)) for x, y, c in k[i] for v in (x, y, c * 100)]
                for i in range(len(mo))]
        return {"fps": mo.fps, "frames": len(mo), "size": [mo.width, mo.height], "active": [a, b],
                "crop": crop, "kpts": flat, "strobe": idx}
