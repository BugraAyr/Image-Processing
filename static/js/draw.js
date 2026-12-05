// Vector overlays: skeletons, joint status, angle arcs, correction targets, ghost poses.
// Keypoints arrive flat from the server: [x, y, conf×100, x, y, conf×100, ...] (17 points).
export const PAIRS = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
export const MIN_CONF = 0.35;
// Hidden limbs: MediaPipe still places a limb that is behind the body (e.g. the far arm raised behind
// the near one), only with a low visibility. Such bones are drawn dashed and thin, so the limb does
// not vanish; they are not compared. Off for YOLO, whose low-confidence points are mostly guesses.
export const DRAW = { hidden: false };
const HIDDEN_MIN = 0.03;
export const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
export const C = {
  ref: '#5B8CF0', you: '#E07B30', ok: '#3FB57A', warn: '#E0B23A', bad: '#F0564A',
  ink: '#ECF1EF', ink2: '#A3AEAB', plate: '#101417', halo: 'rgba(8,10,12,.75)',
};
// feature id -> keypoint index where its status is shown
export const ANCHOR = {
  left_elbow: 7, right_elbow: 8, left_shoulder: 5, right_shoulder: 6,
  left_hip: 11, right_hip: 12, left_knee: 13, right_knee: 14, torso: 'mid',
};

export function pts(flat) {
  if (!flat) return null;
  const out = [];
  for (let i = 0; i < 17; i++) out.push([flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2] / 100]);
  return out;
}
export const seen = (p, thr = MIN_CONF) => p && p[2] >= thr;

export function map(points, fn) { return points && points.map(([x, y, c]) => [...fn(x, y), c]); }

export function anchorPoint(points, id) {
  const a = ANCHOR[id];
  if (a === 'mid') {
    const l = points[5], r = points[6];
    return seen(l) && seen(r) ? [(l[0] + r[0]) / 2, (l[1] + r[1]) / 2] : null;
  }
  return seen(points[a]) ? points[a] : null;
}

export function skeleton(g, points, { color = C.ink, width = 3, joints = true, alpha = 1, dash = null, status = null, scale = 1 } = {}) {
  if (!points) return;
  g.save();
  g.globalAlpha = alpha;
  g.lineCap = 'round'; g.lineJoin = 'round';
  if (dash) g.setLineDash(dash.map((d) => d * scale));
  for (const pass of [0, 1]) { // dark halo first, so lines read on any background
    g.strokeStyle = pass ? color : C.halo;
    g.lineWidth = (pass ? width : width + 3) * scale;
    g.beginPath();
    for (const [a, b] of PAIRS) {
      if (!seen(points[a]) || !seen(points[b])) continue;
      g.moveTo(points[a][0], points[a][1]); g.lineTo(points[b][0], points[b][1]);
    }
    g.stroke();
  }
  g.setLineDash([]);
  if (DRAW.hidden) {
    const shown = (p) => p && p[2] >= HIDDEN_MIN;
    g.setLineDash([5 * scale, 5 * scale]);
    g.globalAlpha = alpha * 0.7;
    for (const pass of [0, 1]) {
      g.strokeStyle = pass ? color : C.halo;
      g.lineWidth = (pass ? width * 0.6 : width * 0.6 + 2) * scale;
      g.beginPath();
      for (const [a, b] of PAIRS) {
        if (!shown(points[a]) || !shown(points[b]) || (seen(points[a]) && seen(points[b]))) continue;
        g.moveTo(points[a][0], points[a][1]); g.lineTo(points[b][0], points[b][1]);
      }
      g.stroke();
    }
    g.setLineDash([]);
    g.globalAlpha = alpha;
  }
  if (joints) {
    for (let i = 5; i < 17; i++) {
      const p = points[i];
      if (!seen(p)) continue;
      g.fillStyle = C.halo; g.beginPath(); g.arc(p[0], p[1], 4.2 * scale, 0, 7); g.fill();
      g.fillStyle = color; g.beginPath(); g.arc(p[0], p[1], 2.8 * scale, 0, 7); g.fill();
    }
    const n = points[0];
    if (seen(n)) { g.strokeStyle = color; g.lineWidth = 2 * scale; g.beginPath(); g.arc(n[0], n[1], 7 * scale, 0, 7); g.stroke(); }
  }
  if (status) {
    for (const [id, st] of Object.entries(status)) {
      if (st === 'o') continue;
      const p = anchorPoint(points, id);
      if (!p) continue;
      ring(g, p, st === 'b' ? C.bad : C.warn, st === 'b' ? 11 : 9, scale, st === 'b');
    }
  }
  g.restore();
}

export function ring(g, p, color, r = 11, scale = 1, filled = false) {
  g.save();
  g.lineWidth = 6 * scale; g.strokeStyle = C.halo;
  g.beginPath(); g.arc(p[0], p[1], r * scale, 0, 7); g.stroke();
  g.lineWidth = 3 * scale; g.strokeStyle = color;
  g.beginPath(); g.arc(p[0], p[1], r * scale, 0, 7); g.stroke();
  if (filled) { g.fillStyle = color; g.beginPath(); g.arc(p[0], p[1], 3.5 * scale, 0, 7); g.fill(); }
  g.restore();
}

export function label(g, text, x, y, { color = C.ink, bg = 'rgba(16,20,23,.86)', size = 13, scale = 1, align = 'center', weight = 600 } = {}) {
  g.save();
  g.font = `${weight} ${size * scale}px ${FONT}`;
  const w = g.measureText(text).width, h = size * scale * 1.35, pad = 5 * scale;
  let x0 = align === 'center' ? x - w / 2 - pad : align === 'right' ? x - w - 2 * pad : x;
  g.fillStyle = bg;
  g.fillRect(x0, y - h / 2, w + 2 * pad, h);
  g.fillStyle = color; g.textBaseline = 'middle';
  g.fillText(text, x0 + pad, y + 0.5);
  g.restore();
}

const ang = (a, b, c) => {
  const v1 = [a[0] - b[0], a[1] - b[1]], v2 = [c[0] - b[0], c[1] - b[1]];
  const n = Math.hypot(...v1) * Math.hypot(...v2);
  if (n < 1e-6) return 0;
  return Math.acos(Math.max(-1, Math.min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / n))) * 180 / Math.PI;
};
const rot = (v, deg) => { const r = deg * Math.PI / 180, c = Math.cos(r), s = Math.sin(r); return [c * v[0] - s * v[1], s * v[0] + c * v[1]]; };

// Angle arc at B between BA and BC with a value label on the bisector.
export function angleArc(g, A, B, Cp, text, { color = C.ink, scale = 1 } = {}) {
  const a1 = Math.atan2(A[1] - B[1], A[0] - B[0]);
  const a2 = Math.atan2(Cp[1] - B[1], Cp[0] - B[0]);
  let d = a2 - a1;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  const r = Math.max(12, Math.min(34, 0.38 * Math.min(Math.hypot(A[0] - B[0], A[1] - B[1]), Math.hypot(Cp[0] - B[0], Cp[1] - B[1])))) * scale;
  g.save();
  g.strokeStyle = color; g.lineWidth = 2 * scale;
  g.beginPath(); g.arc(B[0], B[1], r, a1, a1 + d, d < 0); g.stroke();
  g.restore();
  const mid = a1 + d / 2;
  if (text) label(g, text, B[0] + Math.cos(mid + Math.PI) * (r + 18 * scale), B[1] + Math.sin(mid + Math.PI) * (r + 18 * scale), { scale, size: 12, color });
}

// Torso lean: deviation of the hip→shoulder vector from vertical.
export function leanMark(g, points, text, { color = C.ink, scale = 1 } = {}) {
  const ls = points[5], rs = points[6], lh = points[11], rh = points[12];
  if (![ls, rs, lh, rh].every((p) => seen(p))) return;
  const sh = [(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2], hp = [(lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2];
  const L = Math.hypot(sh[0] - hp[0], sh[1] - hp[1]);
  g.save();
  g.setLineDash([4 * scale, 4 * scale]); g.strokeStyle = color; g.lineWidth = 1.5 * scale; g.globalAlpha = 0.8;
  g.beginPath(); g.moveTo(hp[0], hp[1]); g.lineTo(hp[0], hp[1] - L); g.stroke();
  g.restore();
  angleArc(g, [hp[0], hp[1] - L], hp, sh, text, { color, scale });
}

// Where the limb would be if the joint had the target angle (same idea as the original
// correction arrows): rotate the distal segment around the joint.
export function correctionTarget(points, feature, target) {
  if (feature.kind === 'angle') {
    const [ia, ib, ic] = feature.points;
    const A = points[ia], B = points[ib], Cp = points[ic];
    if (![A, B, Cp].every((p) => seen(p))) return null;
    const cur = ang(A, B, Cp), v = [Cp[0] - B[0], Cp[1] - B[1]];
    let best = null;
    for (const sgn of [1, -1]) {
      const r = rot(v, sgn * (target - cur));
      const c2 = [B[0] + r[0], B[1] + r[1]];
      const e = Math.abs(ang(A, B, c2) - target);
      if (!best || e < best[0]) best = [e, c2];
    }
    return { pivot: B, from: Cp, to: best[1] };
  }
  const ls = points[5], rs = points[6], lh = points[11], rh = points[12];
  if (![ls, rs, lh, rh].every((p) => seen(p))) return null;
  const sh = [(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2], hp = [(lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2];
  const v = [sh[0] - hp[0], sh[1] - hp[1]], L = Math.hypot(...v);
  const side = v[0] >= 0 ? 1 : -1, r = target * Math.PI / 180;
  return { pivot: hp, from: sh, to: [hp[0] + side * Math.sin(r) * L, hp[1] - Math.cos(r) * L] };
}

export function correction(g, points, feature, target, { scale = 1 } = {}) {
  const c = correctionTarget(points, feature, target);
  if (!c) return;
  const { pivot: B, from, to } = c;
  g.save();
  g.lineCap = 'round';
  g.strokeStyle = C.halo; g.lineWidth = 7 * scale;
  g.beginPath(); g.moveTo(B[0], B[1]); g.lineTo(from[0], from[1]); g.stroke();
  g.strokeStyle = C.bad; g.lineWidth = 4 * scale;
  g.beginPath(); g.moveTo(B[0], B[1]); g.lineTo(from[0], from[1]); g.stroke();
  g.setLineDash([10 * scale, 7 * scale]);
  g.strokeStyle = C.halo; g.lineWidth = 6 * scale;
  g.beginPath(); g.moveTo(B[0], B[1]); g.lineTo(to[0], to[1]); g.stroke();
  g.strokeStyle = C.ref; g.lineWidth = 3 * scale;
  g.beginPath(); g.moveTo(B[0], B[1]); g.lineTo(to[0], to[1]); g.stroke();
  g.setLineDash([]);
  g.fillStyle = C.ref; g.strokeStyle = '#fff'; g.lineWidth = 2 * scale;
  g.beginPath(); g.arc(to[0], to[1], 7 * scale, 0, 7); g.fill(); g.stroke();
  // arrow along the arc from the current to the target end point
  const r = Math.hypot(from[0] - B[0], from[1] - B[1]) * 0.72;
  const a1 = Math.atan2(from[1] - B[1], from[0] - B[0]);
  let d = Math.atan2(to[1] - B[1], to[0] - B[0]) - a1;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  if (Math.abs(d) > 0.07) {
    g.strokeStyle = '#fff'; g.lineWidth = 2.5 * scale;
    g.beginPath(); g.arc(B[0], B[1], r, a1, a1 + d, d < 0); g.stroke();
    const ta = a1 + d, tip = [B[0] + Math.cos(ta) * r, B[1] + Math.sin(ta) * r];
    const dir = d > 0 ? ta + Math.PI / 2 : ta - Math.PI / 2, s = 9 * scale;
    g.fillStyle = '#fff'; g.beginPath();
    g.moveTo(tip[0] + Math.cos(dir) * s, tip[1] + Math.sin(dir) * s);
    g.lineTo(tip[0] + Math.cos(dir + 2.5) * s, tip[1] + Math.sin(dir + 2.5) * s);
    g.lineTo(tip[0] + Math.cos(dir - 2.5) * s, tip[1] + Math.sin(dir - 2.5) * s);
    g.fill();
  }
  ring(g, B, C.bad, 13, scale);
  g.restore();
}

// Reference pose re-placed onto the user's body: same hip centre, scaled by torso length.
export function ghost(refPts, userPts, flip = false) {
  const frame = (p) => {
    if (![5, 6, 11, 12].every((i) => seen(p[i]))) return null;
    const sh = [(p[5][0] + p[6][0]) / 2, (p[5][1] + p[6][1]) / 2], hp = [(p[11][0] + p[12][0]) / 2, (p[11][1] + p[12][1]) / 2];
    const s = Math.hypot(sh[0] - hp[0], sh[1] - hp[1]);
    return s > 4 ? { hp, s } : null;
  };
  if (!refPts || !userPts) return null;
  const r = frame(refPts), u = frame(userPts);
  if (!r || !u) return null;
  return refPts.map(([x, y, c]) => {
    let dx = (x - r.hp[0]) * (u.s / r.s);
    if (flip) dx = -dx;
    return [u.hp[0] + dx, u.hp[1] + (y - r.hp[1]) * (u.s / r.s), c];
  });
}

export function angleOf(points, feature) {
  if (feature.kind === 'angle') {
    const [a, b, c] = feature.points.map((i) => points[i]);
    return [a, b, c].every((p) => seen(p)) ? ang(a, b, c) : null;
  }
  const [ls, rs, lh, rh] = [points[5], points[6], points[11], points[12]];
  if (![ls, rs, lh, rh].every((p) => seen(p))) return null;
  const v = [(ls[0] + rs[0]) / 2 - (lh[0] + rh[0]) / 2, (ls[1] + rs[1]) / 2 - (lh[1] + rh[1]) / 2];
  return Math.acos(Math.max(-1, Math.min(1, -v[1] / Math.hypot(...v)))) * 180 / Math.PI;
}

// Draws a video/image region into a canvas region with "contain" fit; returns the mapping.
export function fit(g, src, sx, sy, sw, sh, dx, dy, dw, dh) {
  const s = Math.min(dw / sw, dh / sh);
  const w = sw * s, h = sh * s, x = dx + (dw - w) / 2, y = dy + (dh - h) / 2;
  if (src) g.drawImage(src, sx, sy, sw, sh, x, y, w, h);
  return { s, x, y, w, h, map: (px, py) => [x + (px - sx) * s, y + (py - sy) * s] };
}

export function sizeCanvas(canvas) {
  const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  return { g: canvas.getContext('2d'), w, h, dpr };
}

// Index of the video frame that is actually on screen. requestVideoFrameCallback reports the
// presentation time of the displayed frame; video.currentTime can run ahead of it (notably in
// Safari), which made skeletons trail the body during fast movements. Frame i is shown at
// i / fps, so the index is rounded, not floored (floor lands one frame early on 23.976 fps).
export function frameClock(video, fps) {
  const st = { media: null, ct: -1 };
  if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
    const cb = (_, meta) => { st.media = meta.mediaTime; st.ct = video.currentTime; video.requestVideoFrameCallback(cb); };
    video.requestVideoFrameCallback(cb);
  }
  return () => {
    const t = video.currentTime;
    // right after a seek the callback has not fired yet: fall back to currentTime until it does
    const fresh = st.media != null && Math.abs(t - st.ct) < (video.paused ? 0.5 : 6) / fps;
    return fresh ? Math.round(st.media * fps) : Math.floor(t * fps + 1e-3);
  };
}
