// Step 4: how it works. Eight stages of the image-processing chain, each shown on a real frame of
// the current analysis. Stages 1–5 re-run detection on that frame now (server /inspect);
// stages 6–8 visualize the stored signals, the DTW cost matrix and the scoring.
import { t, tIn, fx, num, int, joint, errorText, LANGS } from '../i18n.js';
import { get, getConfig } from '../api.js';
import { store, set } from '../store.js';
import { go, toast } from '../main.js';
import { C, FONT, PAIRS, angleArc, fit, leanMark, sizeCanvas, skeleton, label } from '../draw.js';
import { Plot, legend } from '../chart.js';

const STAGES = 9;

export async function mount(root, [rid, stageArg, frameArg], signal) {
  rid = rid || store.result;
  const el = document.createElement('section');
  el.className = 'view view-pipeline';
  root.appendChild(el);
  const stale = () => signal?.aborted || !el.isConnected;
  if (!rid) { el.innerHTML = `<div class="empty" style="grid-column:1/-1">${t('results.empty')}</div>`; return {}; }
  let R;
  try { R = await get(`/api/results/${rid}`); } catch (e) { if (!stale()) toast(errorText(e)); return {}; }
  if (stale()) return {};
  set({ result: rid });
  const cfg = await getConfig();
  if (stale()) return {};
  const fps = R.user.fps, N = R.user.frames;
  const worst = R.events.length ? R.events.toSorted((a, b) => b.err - a.err)[0].peak_i : R.reps[0]?.start_i ?? 0;
  let stage = Math.min(STAGES, Math.max(1, +stageArg || 1));
  let fi = Number.isFinite(+frameArg) && frameArg !== undefined ? Math.max(0, Math.min(N - 1, +frameArg)) : worst;
  let who = 'user', selJoint = R.events[0]?.id || R.joints[0]?.id || 'right_knee';
  const cache = new Map(), imgs = new Map();
  let insp = null, loadingFor = null, dtwHeatmap = null, showLinear = true, dtwBox = null;
  let smoothWin = 0.1, simStrict = R.strictness || 'normal', ballView = 'grid';

  el.innerHTML = `
    <nav class="panel steps-nav" id="nav"></nav>
    <figure class="figure" style="margin:0">
      <div class="canvas-wrap" id="figWrap"><canvas class="fig" id="fig"></canvas><div class="loading" id="loading" hidden></div></div>
    </figure>
    <aside class="panel notes"><div class="panel-body" id="notes"></div></aside>
    <div class="panel frame-bar">
      <span class="lbl" id="flabel"></span>
      <div class="seg who" id="who"><button data-v="user"></button><button data-v="reference"></button></div>
      <div class="scrub"><canvas id="scrub"></canvas></div>
      <div class="grp">
        <button type="button" class="icon-btn" data-d="-1" title="←" aria-label="${t('key.arrows')} (←)">‹</button>
        <button type="button" class="icon-btn" data-d="1" title="→" aria-label="${t('key.arrows')} (→)">›</button>
        <button type="button" class="btn" id="worstBtn"></button>
        <button type="button" class="btn" id="savePngBtn"></button>
      </div>
    </div>`;
  const $ = (s) => el.querySelector(s);

  const frameIdx = () => (who === 'user' ? fi : R.frames.ref_i[fi]);
  const srcFps = () => (who === 'user' ? fps : R.reference.fps);
  const srcSize = () => (who === 'user' ? R.user.size : R.reference.size);

  function image(kind, i) {
    const key = `${kind}/${who}/${i}`;
    if (!imgs.has(key)) {
      const im = new Image();
      im.src = `/api/results/${rid}/${kind}/${who}/${i}.jpg`;
      im.onload = () => paintFigure();
      imgs.set(key, im);
      if (imgs.size > 40) imgs.delete(imgs.keys().next().value);
    }
    const im = imgs.get(key);
    return im.complete && im.naturalWidth ? im : null;
  }
  async function inspect() {
    const key = `${who}/${frameIdx()}`;
    if (cache.has(key)) { insp = cache.get(key); return; }
    insp = null;
    loadingFor = key;
    $('#loading').hidden = false; $('#loading').textContent = t('pipe.loading');
    try {
      const r = await get(`/api/results/${rid}/inspect/${who}/${frameIdx()}`);
      if (stale()) return;
      cache.set(key, r);
      if (loadingFor === key) insp = r;
    } catch (e) { if (!stale()) toast(errorText(e)); }
    if (stale()) return;
    if (loadingFor === key) $('#loading').hidden = true;
    paintAll();
  }

  function setFrame(i) {
    fi = Math.max(0, Math.min(N - 1, i));
    history.replaceState(null, '', `#/pipeline/${rid}/${stage}/${fi}`);
    inspect();
    paintAll();
  }
  function setStage(s) {
    stage = s;
    history.replaceState(null, '', `#/pipeline/${rid}/${stage}/${fi}`);
    paintAll();
  }

  // ------------------------------------------------------------ chrome
  // The chain reads left to right across the top: what happens to one image, to the signal over time,
  // then the comparison. Group labels sit over their stages; the line fills up to the current stage.
  const GROUPS = [['image', [1, 2, 3, 4]], ['signal', [5, 6]], ['compare', [7, 8]], ['classical', [9]]];
  function paintChrome() {
    $('#nav').setAttribute('aria-label', t('pipe.title'));
    el.querySelectorAll('#who button').forEach((b) => {
      b.innerHTML = `<span class="swatch ${b.dataset.v === 'user' ? 'you' : 'ref'}"></span>${fx('pipe.who.' + b.dataset.v)}`;
      b.setAttribute('aria-pressed', String(b.dataset.v === who));
    });
    $('#nav').innerHTML = `<ol class="stepper">${GROUPS.map(([g, ids]) => `<li class="grp-h" aria-hidden="true" style="grid-column:${ids[0]} / span ${ids.length}">${fx('pipe.group.' + g)}</li>`).join('')}${GROUPS.flatMap(([, ids]) => ids).map((k) => `
      <li class="st ${k < stage ? 'done' : ''} ${k === STAGES ? 'end' : ''}" style="grid-column:${k}"><button data-s="${k}" ${stage === k ? 'aria-current="step"' : ''}><span class="n">${k}</span><span class="nm">${t('pipe.s' + k)}</span></button></li>`).join('')}${
      // an invisible row holding every language's label in bold: columns keep one width in all languages,
      // the visible label sits flush with its line
      Array.from({ length: STAGES }, (_, idx) => idx + 1).map((k) => `<li class="sizer" aria-hidden="true" style="grid-column:${k}"><span class="n">${k}</span><span class="nm">${LANGS.map((l) => `<span>${tIn(l, 'pipe.s' + k)}</span>`).join('')}</span></li>`).join('')}</ol>`;
    el.querySelectorAll('#nav button').forEach((b) => b.addEventListener('click', () => setStage(+b.dataset.s)));
    $('#flabel').textContent = `${t('pipe.frame')} ${int(frameIdx())}, ${num(frameIdx() / srcFps(), 2)} s`;
    $('#worstBtn').innerHTML = fx('pipe.worst');
    $('#savePngBtn').innerHTML = fx('pipe.save_png');
  }

  const kv = (rows) => `<dl class="kv">${rows.filter(Boolean).map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>`;
  function meanJitter(arr) {
    if (!arr || arr.length < 2) return null;
    let sum = 0, n = 0;
    for (let k = 1; k < arr.length; k++) {
      if (arr[k] != null && arr[k - 1] != null) { sum += Math.abs(arr[k] - arr[k - 1]); n++; }
    }
    return n ? sum / n : null;
  }

  function paintNotes() {
    const n = $('#notes');
    const [w, h] = srcSize();
    const tr = insp?.trace;
    const desc = {
      1: t('pipe.d1', { w, h }), 2: t('pipe.d2', { size: cfg.input_size || 640 }), 3: t('pipe.d3'), 4: t('pipe.d4', { thr: num(0.35, 2) }),
      5: t('pipe.d5'), 6: t('pipe.d6'), 7: t('pipe.d7'), 8: t('pipe.d8'), 9: t('pipe.d9'),
    }[stage];
    let body = '';
    if (stage === 1) {
      body = kv([[t('pipe.k.resolution'), `${w} × ${h}`], [t('pipe.k.frame'), `${int(frameIdx())} / ${int(who === 'user' ? N : R.reference.frames)}`],
        [t('pipe.k.time'), `${num(frameIdx() / srcFps(), 3)} s`], [t('pipe.k.fps'), num(srcFps(), 2)],
        [t('pipe.k.source'), (who === 'user' ? R.user.path : R.reference.path).split('/').pop()]]);
    } else if (stage === 2 && insp) {
      const lb = insp.letterbox;
      body = kv([[t('pipe.k.input'), `${lb.size} × ${lb.size}`], [t('pipe.k.scale'), num(lb.scale, 4)],
        [t('pipe.k.pad'), `${lb.pad[0]} px, ${lb.pad[1]} px`], [t('pipe.k.tensor'), cfg.backend === 'mediapipe' ? '1 × 224 × 224 × 3 → 1 × 256 × 256 × 3' : '1 × 3 × 640 × 640'],
        [t('pipe.k.model'), cfg.model], [t('pipe.k.model_live'), cfg.model_live], [t('pipe.k.device'), cfg.device],
        [t('pipe.k.first_pass'), tr ? `${num(tr.ms.first_pass, 1)} ms` : '–']]) + `<p class="note">${t('pipe.measured')}</p>`;
    } else if (stage === 3 && insp) {
      body = `<div class="math">s = 10 · area + conf̄ − 3 · d</div>` + (tr?.candidates?.length ? `
        <table class="data"><thead><tr><th scope="col">#</th><th scope="col" class="n">${t('pipe.col.area')}</th><th scope="col" class="n">${t('pipe.col.conf')}</th><th scope="col" class="n">${t('pipe.col.dist')}</th><th scope="col" class="n">${t('pipe.col.score')}</th></tr></thead>
        <tbody>${tr.candidates.map((c, k) => `<tr${k === tr.chosen ? ' class="sel"' : ''}><td>${k + 1}${k === tr.chosen ? ` (${t('pipe.chosen')})` : ''}</td>
          <td class="n">${num(c.area, 3)}</td><td class="n">${num(c.mean_conf, 2)}</td><td class="n">${num(c.dist, 3)}</td><td class="n">${num(c.score, 3)}</td></tr>`).join('')}</tbody></table>` : `<p class="note">${t('pipe.no_person')}</p>`)
        + kv([[t('pipe.k.candidates'), tr?.candidates?.length ?? 0], [t('pipe.k.first_pass'), tr ? `${num(tr.ms.first_pass, 1)} ms` : '–']]);
    } else if (stage === 4 && insp) {
      const vis = insp.kpts ? insp.kpts.filter((p) => p[2] >= insp.min_conf).length : 0;
      const ref = tr?.refine;
      const confDelta = ref && ref.conf_before != null && ref.conf_after != null
        ? `${num(ref.conf_before, 2)} → ${num(ref.conf_after, 2)} (${ref.conf_after >= ref.conf_before ? '+' : ''}${num(ref.conf_after - ref.conf_before, 2)})`
        : null;
      body = kv([[t('pipe.k.threshold'), num(insp.min_conf, 2)], [t('pipe.k.visible'), `${vis} / 17`],
        [t('pipe.k.refine'), ref ? (ref.accepted ? t('pipe.applied') : t('pipe.rejected')) : t('pipe.not_needed')],
        confDelta && [t('pipe.k.refine_conf'), confDelta],
        ref && [t('pipe.k.refine_pass'), `${num(tr.ms.refine_pass, 1)} ms`],
        [t('pipe.k.swap'), tr?.swap_fixed ? t('pipe.applied') : t('pipe.not_needed')], [t('pipe.k.total'), tr ? `${num(tr.ms.total, 1)} ms` : '–']]);
    } else if (stage === 5 && insp) {
      body = `<div class="math">θ = arccos( BA · BC / |BA| |BC| )</div>
        <table class="data"><thead><tr><th scope="col">${t('pipe.k.joint')}</th><th scope="col" class="n">θ</th></tr></thead>
        <tbody>${insp.features.map((f) => `<tr><td>${joint(f.id)}</td><td class="n">${f.value == null ? '–' : num(f.value, 1) + '°'}</td></tr>`).join('')}</tbody></table>`;
    } else if (stage === 6) {
      const s = R.series.find((x) => x.id === selJoint);
      const masked = (R.unreliable || []).filter((u) => u.joints.includes(selJoint)).reduce((a, u) => a + u.end_i - u.start_i + 1, 0);
      const cleaned = smoothedSeries(s);
      const jRaw = meanJitter(s?.user_raw), jClean = meanJitter(cleaned);
      const jDrop = jRaw && jClean != null ? Math.max(0, (1 - jClean / jRaw) * 100) : null;
      body = `<div><h3 style="margin-bottom:.4rem">${t('pipe.k.selected')}</h3><div class="joint-pick">${R.series.map((x) => `<button data-j="${x.id}" aria-pressed="${x.id === selJoint}">${joint(x.id)}</button>`).join('')}</div></div>`
        + `<div class="pipe-ctrl"><label for="winSlider">${t('pipe.k.window')}: <b>±${num(smoothWin, 2)} s</b></label><input id="winSlider" type="range" min="0" max="0.25" step="0.02" value="${smoothWin}"></div>`
        + kv([[t('pipe.raw'), s?.user_raw[fi] == null ? '–' : `${num(s.user_raw[fi], 1)}°`], [t('pipe.clean'), cleaned?.[fi] == null ? '–' : `${num(cleaned[fi], 1)}°`],
          [t('legend.ref'), s?.ref[fi] == null ? '–' : `${num(s.ref[fi], 1)}°`],
          jRaw != null && jClean != null && [t('pipe.k.jitter'), `${num(jRaw, 1)}° → ${num(jClean, 1)}°`],
          jDrop != null && [t('pipe.k.jitter_drop'), `${num(jDrop, 0)}%`],
          [t('pipe.k.masked'), int(masked)]]);
    } else if (stage === 7) {
      const d = R.dtw;
      // Show exact linear-diagonal cost & DTW reduction only when stored (omitted on legacy reports)
      const storedLin = R.reps.map((r) => r.linear_cost).filter((v) => v != null);
      const linCost = storedLin.length === R.reps.length && storedLin.length
        ? storedLin.reduce((a, v) => a + v, 0) / storedLin.length : null;
      const dtwCost = R.reps.length ? R.reps.reduce((a, r) => a + r.dtw_cost, 0) / R.reps.length : null;
      const saved = linCost != null && dtwCost != null && linCost > 0.1 ? ((linCost - dtwCost) / linCost) * 100 : null;
      body = `<div class="math">D(i, j) = c(i, j) + min{ D(i−1, j−1), D(i−1, j), D(i, j−1) }</div>`
        + `<div style="margin:.45rem 0"><button class="btn small" data-lin-toggle aria-pressed="${showLinear}">${t('pipe.dtw_linear')}</button></div>`
        + kv([[t('pipe.k.matrix'), `${int(d.rows)} × ${int(d.cols)}`], [t('pipe.k.reps'), R.reps.length],
          ...R.reps.map((r) => [`${t('pipe.k.dtw_cost')}, ${t('results.rep', { n: r.index })}`, `${num(r.dtw_cost, 1)}°`]),
          linCost != null && [t('pipe.k.linear_cost'), `${num(linCost, 1)}°`],
          saved != null && [t('pipe.k.dtw_gain'), `${saved >= 0 ? '−' : '+'}${num(Math.abs(saved), 0)}%`],
          [t('pipe.k.matched'), `${int(fi)} → ${int(R.frames.ref_i[fi])}`]]);
    } else if (stage === 8) {
      const tol = activeTol();
      const sc = scoreRows(tol);
      body = `<div class="pipe-ctrl"><span class="k">${t('settings.strictness')}</span><div class="seg">${['easy', 'normal', 'hard'].map((lvl) => `<button type="button" data-strict="${lvl}" aria-pressed="${lvl === simStrict}">${t('strict.' + lvl)}</button>`).join('')}</div></div>`
        + `<div class="math">s<sub>j</sub> = clip( 1 − (|Δ<sub>j</sub>| − ${tol.ok}) / (${tol.zero} − ${tol.ok}), 0, 1 )<br>
        S = 100 · ( 1 − √( Σ w<sub>j</sub>(1 − s<sub>j</sub>)² / Σ w<sub>j</sub> ) )</div>
        <table class="data"><thead><tr><th scope="col">${t('pipe.k.joint')}</th><th scope="col" class="n you">${t('pipe.col.user')}</th><th scope="col" class="n ref">${t('pipe.col.ref')}</th><th scope="col" class="n">${t('pipe.col.delta')}</th><th scope="col" class="n">s</th><th scope="col" class="n">w</th></tr></thead>
        <tbody>${sc.rows.map((r) => `<tr><td>${joint(r.id)}</td><td class="n you">${num(r.u, 0)}°</td><td class="n ref">${num(r.r, 0)}°</td><td class="n">${num(r.d, 1)}</td><td class="n">${num(r.s, 2)}</td><td class="n">${num(r.w, 1)}</td></tr>`).join('')}</tbody></table>`
        + kv([[t('pipe.k.frame_score'), sc.score == null ? '–' : num(sc.score, 1)], [t('pipe.k.overall'), num(R.scores.overall, 1)]]);
    } else if (stage === 9) {
      const bm = insp?.ball;
      const meta = who === 'user' ? R.ball?.user : R.ball?.ref;
      const cands = bm?.candidates || [];
      const drop = bm && bm.hsv_pixels > 0 ? Math.round((1 - bm.morph_pixels / bm.hsv_pixels) * 100) : null;
      body = `<div class="pipe-ctrl"><div class="seg">${['grid', 'hsv', 'morph', 'contours'].map((v) =>
        `<button type="button" data-bview="${v}" aria-pressed="${v === ballView}">${t('pipe.ball.' + v)}</button>`).join('')}</div></div>`
        + (meta?.release_frame != null ? `<div><button type="button" class="btn small" id="jumpReleaseBtn">${t('pipe.ball.jump_release')} (#${int(meta.release_frame)})</button></div>` : '')
        + `<div class="math">C = 4πA / P² ≥ 0.36 · Fill = A / πr² ≥ 0.40<br>y(t) = a·t² + b·t + c · θ = atan2(−b, |v<sub>x</sub>|)</div>`
        + kv([
          bm && [t('pipe.k.hsv_px'), `${int(bm.hsv_pixels)} → ${int(bm.morph_pixels)}${drop != null ? ` (${drop >= 0 ? '−' : '+'}${Math.abs(drop)}%)` : ''}`],
          bm && [t('pipe.k.r_band'), `${num(bm.r_min, 0)}–${num(bm.r_max, 0)} px`],
          meta?.release_angle_deg != null && [t('pipe.k.release_angle'), `${num(meta.release_angle_deg, 1)}°`],
          meta?.fit_r2 != null && [t('pipe.k.fit_r2'), num(meta.fit_r2, 3)],
          meta?.n_tracked != null && [t('pipe.k.ball_tracked'), int(meta.n_tracked)],
        ])
        + (cands.length ? `<table class="data"><thead><tr><th scope="col">#</th><th scope="col" class="n">${t('pipe.col.radius')}</th><th scope="col" class="n">${t('pipe.col.circ')}</th><th scope="col" class="n">${t('pipe.col.fill')}</th><th scope="col" class="n">${t('pipe.col.score')}</th></tr></thead>
          <tbody>${cands.map((c, k) => `<tr${k === 0 ? ' class="sel"' : ''}><td>${k + 1}</td><td class="n">${num(c.r, 1)}</td><td class="n">${num(c.circularity, 2)}</td><td class="n">${num(c.fill, 2)}</td><td class="n">${num(c.score, 2)}</td></tr>`).join('')}</tbody></table>`
          : `<p class="note">${t('pipe.ball.no_cands')}</p>`);
    }
    n.innerHTML = `<h2>${stage}. ${t('pipe.s' + stage)}</h2><div class="method-tag">${t('pipe.m' + stage, { model: cfg.model, size: cfg.input_size || 640, points: cfg.backend === 'mediapipe' ? '33 → 17' : '17' })}</div><p>${desc}</p>${body}`;
    n.querySelectorAll('[data-j]').forEach((b) => b.addEventListener('click', () => { selJoint = b.dataset.j; paintAll(); }));
    n.querySelector('[data-lin-toggle]')?.addEventListener('click', () => { showLinear = !showLinear; paintAll(); });
    n.querySelector('#winSlider')?.addEventListener('input', (e) => { smoothWin = +e.target.value; paintAll(); });
    n.querySelectorAll('[data-strict]').forEach((b) => b.addEventListener('click', () => { simStrict = b.dataset.strict; paintAll(); }));
    n.querySelectorAll('[data-bview]').forEach((b) => b.addEventListener('click', () => { ballView = b.dataset.bview; paintAll(); }));
    n.querySelector('#jumpReleaseBtn')?.addEventListener('click', () => {
      const meta = who === 'user' ? R.ball?.user : R.ball?.ref;
      if (meta?.release_frame == null) return;
      if (who === 'user') return setFrame(meta.release_frame);
      // For reference, jump to the user frame matched closest to the reference release frame
      let bestI = 0, bestD = 1e9;
      R.frames.ref_i.forEach((ri, idx) => { const d = Math.abs(ri - meta.release_frame); if (d < bestD) { bestD = d; bestI = idx; } });
      setFrame(bestI);
    });
  }

  function smoothedSeries(s) {
    if (!s) return null;
    if (Math.abs(smoothWin - 0.1) < 0.005) return s.user;
    if (smoothWin <= 0.005) return s.user_raw;
    const raw = s.user_raw || [];
    const half = Math.max(1, Math.round(smoothWin * fps));
    return raw.map((v, i) => {
      if (v == null) return null;
      let numS = 0, denS = 0;
      for (let j = Math.max(0, i - half); j <= Math.min(raw.length - 1, i + half); j++) {
        if (raw[j] == null) continue;
        const w = 1 - Math.abs(j - i) / (half + 1);
        numS += raw[j] * w; denS += w;
      }
      return denS ? numS / denS : v;
    });
  }

  const activeTol = () => cfg.tolerances?.[simStrict] || R.tolerance;

  function scoreRows(tol = activeTol()) {
    const rows = [];
    for (const s of R.series) {
      const u = s.user[fi], r = s.ref[fi];
      if (u == null || r == null) continue;
      const d = Math.abs(u - r);
      rows.push({ id: s.id, u, r, d, s: Math.max(0, Math.min(1, 1 - (d - tol.ok) / (tol.zero - tol.ok))), w: R.weights[s.id] ?? 1 });
    }
    const W = rows.reduce((a, x) => a + x.w, 0);
    const score = rows.length >= 3 ? 100 * (1 - Math.sqrt(rows.reduce((a, x) => a + x.w * (1 - x.s) ** 2, 0) / W)) : null;
    return { rows, score };
  }

  // ------------------------------------------------------------ figures
  function paintFigure() {
    const canvas = $('#fig');
    const light = stage >= 6 && stage <= 8;
    $('#figWrap').className = `canvas-wrap ${light ? 'light' : 'dark'}`;
    canvas.style.cursor = stage === 7 ? 'crosshair' : '';
    const { g, w, h, dpr } = sizeCanvas(canvas);
    g.fillStyle = light ? '#FFFFFF' : C.plate; g.fillRect(0, 0, w, h);
    const i = frameIdx();
    const [sw, sh] = srcSize();
    const pad = 24 * dpr;
    // stages 4–5 zoom onto the subject (a small person in a wide shot is otherwise unreadable)
    const subject = (extra) => {
      if (!insp?.kpts) return null;
      const v = insp.kpts.filter((q) => q[2] > 0.2);
      if (v.length < 4) return null;
      let x0 = Math.min(...v.map((q) => q[0])), x1 = Math.max(...v.map((q) => q[0]));
      let y0 = Math.min(...v.map((q) => q[1])), y1 = Math.max(...v.map((q) => q[1]));
      if (extra) { x0 = Math.min(x0, extra[0]); y0 = Math.min(y0, extra[1]); x1 = Math.max(x1, extra[2]); y1 = Math.max(y1, extra[3]); }
      const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      let rw = (x1 - x0) * 1.5 + 40, rh = (y1 - y0) * 1.3 + 40;
      const aspect = (w - 2 * pad) / (h - 2 * pad);
      if (rw / rh < aspect) rw = rh * aspect; else rh = rw / aspect;
      rw = Math.min(rw, sw); rh = Math.min(rh, sh);
      return [Math.max(0, Math.min(sw - rw, cx - rw / 2)), Math.max(0, Math.min(sh - rh, cy - rh / 2)), rw, rh];
    };
    const photo = (dim = 1, region = null) => {
      const im = image('frame', i);
      const [rx, ry, rw, rh] = region || [0, 0, sw, sh];
      const f = fit(g, im, rx, ry, rw, rh, pad, pad, w - 2 * pad, h - 2 * pad);
      if (dim < 1) { g.fillStyle = `rgba(16,20,23,${1 - dim})`; g.fillRect(f.x, f.y, f.w, f.h); }
      return f;
    };
    const P = (f, p) => [...f.map(p[0], p[1]), p[2]];
    if (stage === 1) {
      const f = photo();
      dimension(g, f, `${sw} px`, `${sh} px`, dpr);
    } else if (stage === 2) {
      const im = image('input', i);
      const f = fit(g, im, 0, 0, 640, 640, pad, pad, w - 2 * pad, h - 2 * pad);
      if (insp) {
        const lb = insp.letterbox;
        g.save(); g.setLineDash([6 * dpr, 4 * dpr]); g.strokeStyle = C.ink; g.lineWidth = 1.5 * dpr;
        const [x0, y0] = f.map(lb.pad[0], lb.pad[1]), [x1, y1] = f.map(lb.pad[0] + lb.resized[0], lb.pad[1] + lb.resized[1]);
        g.strokeRect(x0, y0, x1 - x0, y1 - y0); g.restore();
        dimension(g, f, `${cfg.input_size || 640} px`, `${cfg.input_size || 640} px`, dpr);
        label(g, `${lb.resized[0]} × ${lb.resized[1]}`, (x0 + x1) / 2, y1 - 14 * dpr, { scale: dpr });
      }
    } else if (stage === 3) {
      const f = photo(0.85);
      (insp?.trace?.candidates || []).forEach((c, k) => {
        const chosen = k === insp.trace.chosen;
        const [x0, y0] = f.map(c.box[0], c.box[1]), [x1, y1] = f.map(c.box[2], c.box[3]);
        g.save(); g.lineWidth = (chosen ? 3 : 1.5) * dpr; g.strokeStyle = chosen ? C.you : C.ink2;
        if (!chosen) g.setLineDash([5 * dpr, 4 * dpr]);
        g.strokeRect(x0, y0, x1 - x0, y1 - y0); g.restore();
        label(g, `#${k + 1}  conf ${num(c.mean_conf, 2)}  s ${num(c.score, 2)}`, x0, y0 - 12 * dpr, { scale: dpr, align: 'left', color: chosen ? C.you : C.ink });
      });
      if (insp && !insp.trace?.candidates?.length) label(g, t('pipe.no_person'), w / 2, h / 2, { scale: dpr, size: 15 });
    } else if (stage === 4) {
      const ref = insp?.trace?.refine;
      const f = photo(0.45, subject(ref?.crop));
      if (ref) {
        const [x0, y0] = f.map(ref.crop[0], ref.crop[1]), [x1, y1] = f.map(ref.crop[2], ref.crop[3]);
        g.save(); g.setLineDash([8 * dpr, 5 * dpr]); g.strokeStyle = ref.accepted ? C.ok : C.ink2; g.lineWidth = 1.5 * dpr;
        g.strokeRect(x0, y0, x1 - x0, y1 - y0); g.restore();
        label(g, t('pipe.k.refine'), x0, y0 - 12 * dpr, { scale: dpr, align: 'left', color: ref.accepted ? C.ok : C.ink2 });
      }
      if (insp?.kpts) {
        const q = insp.kpts.map((p) => P(f, p));
        g.save(); g.strokeStyle = 'rgba(236,241,239,.55)'; g.lineWidth = 1.5 * dpr;
        PAIRS.forEach(([a, b]) => { g.beginPath(); g.moveTo(q[a][0], q[a][1]); g.lineTo(q[b][0], q[b][1]); g.stroke(); });
        q.forEach(([x, y, c], k) => {
          const r = (3 + 9 * c) * dpr;
          g.beginPath(); g.arc(x, y, r, 0, 7);
          if (c >= insp.min_conf) { g.fillStyle = C.you; g.fill(); g.strokeStyle = C.halo; g.lineWidth = 1.5 * dpr; g.stroke(); }
          else { g.strokeStyle = C.you; g.lineWidth = 2 * dpr; g.stroke(); }
          g.font = `600 ${10 * dpr}px ${FONT}`; g.fillStyle = C.ink; g.textAlign = 'left'; g.textBaseline = 'middle';
          g.fillText(String(k), x + r + 3 * dpr, y);
        });
        g.restore();
      }
    } else if (stage === 5) {
      const f = photo(0.4, subject());
      if (insp?.kpts) {
        const q = insp.kpts.map((p) => P(f, p));
        skeleton(g, q, { color: who === 'user' ? C.you : C.ref, width: 2.5, scale: dpr });
        insp.features.forEach((ft) => {
          if (ft.value == null) return;
          if (ft.kind === 'lean') leanMark(g, q, `${num(ft.value, 0)}°`, { scale: dpr });
          else { const [a, b, c] = ft.points.map((ix) => q[ix]); angleArc(g, a, b, c, `${num(ft.value, 0)}°`, { scale: dpr }); }
        });
      }
    } else if (stage === 6) {
      signalFigure(canvas);
    } else if (stage === 7) {
      dtwFigure(g, w, h, dpr);
    } else if (stage === 8) {
      similarityFigure(canvas);
    } else if (stage === 9) {
      ballFigure(g, w, h, dpr, i, sw, sh);
    }
  }

  function ballFigure(g, w, h, dpr, i, sw, sh) {
    const orig = image('frame', i);
    const hsvIm = image('ball-mask/hsv', i);
    const morphIm = image('ball-mask/morph', i);
    const cands = insp?.ball?.candidates || [];
    const meta = who === 'user' ? R.ball?.user : R.ball?.ref;
    const drawContours = (f) => {
      cands.forEach((c, k) => {
        const [cx, cy] = f.map(c.x, c.y);
        const cr = Math.max(6 * dpr, c.r * f.s);
        g.save();
        g.strokeStyle = k === 0 ? C.ok : C.warn;
        g.lineWidth = (k === 0 ? 3 : 1.8) * dpr;
        g.beginPath(); g.arc(cx, cy, cr, 0, Math.PI * 2); g.stroke();
        g.restore();
        label(g, `#${k + 1} C=${num(c.circularity, 2)}`, cx, cy - cr - 10 * dpr, {
          scale: dpr, size: 10.5, color: k === 0 ? C.ok : C.warn,
        });
      });
      if (meta?.release_angle_deg != null) {
        label(g, `${meta.launch?.[0] < 0 ? '↖' : '↗'} ${num(meta.release_angle_deg, 1)}°  (R²=${num(meta.fit_r2, 2)})`,
          f.x + f.w - 8 * dpr, f.y + f.h - 14 * dpr, { scale: dpr, size: 11, align: 'right', color: C.ok });
      }
    };
    const pad = 16 * dpr;
    if (ballView !== 'grid') {
      const src = ballView === 'hsv' ? hsvIm : ballView === 'morph' ? morphIm : orig;
      const f = fit(g, src, 0, 0, sw, sh, pad, pad, w - 2 * pad, h - 2 * pad);
      if (ballView === 'contours') {
        g.fillStyle = 'rgba(16,20,23,.45)'; g.fillRect(f.x, f.y, f.w, f.h);
        drawContours(f);
      }
      const capKey = ballView === 'hsv' ? 'pipe.ball.p2' : ballView === 'morph' ? 'pipe.ball.p3' : 'pipe.ball.p4';
      label(g, t(capKey), f.x + 8 * dpr, f.y + 14 * dpr, { scale: dpr, size: 11.5, align: 'left' });
      return;
    }
    const gap = 10 * dpr;
    const cw = (w - 2 * pad - gap) / 2, ch = (h - 2 * pad - gap) / 2;
    const cells = [
      [pad, pad, orig, t('pipe.ball.p1'), 'orig'],
      [pad + cw + gap, pad, hsvIm, t('pipe.ball.p2'), 'hsv'],
      [pad, pad + ch + gap, morphIm, t('pipe.ball.p3'), 'morph'],
      [pad + cw + gap, pad + ch + gap, orig, t('pipe.ball.p4'), 'contours'],
    ];
    for (const [cx, cy, src, title, kind] of cells) {
      g.fillStyle = '#0B0E11'; g.fillRect(cx, cy, cw, ch);
      const f = fit(g, src, 0, 0, sw, sh, cx, cy, cw, ch);
      if (kind === 'contours') {
        g.fillStyle = 'rgba(16,20,23,.48)'; g.fillRect(f.x, f.y, f.w, f.h);
        drawContours(f);
      } else if (kind === 'orig' && insp?.kpts) {
        const q = insp.kpts.map((p) => [...f.map(p[0], p[1]), p[2]]);
        skeleton(g, q, { color: who === 'user' ? C.you : C.ref, width: 2, joints: false, alpha: 0.7, scale: dpr * 0.85 });
      }
      g.strokeStyle = 'rgba(255,255,255,.12)'; g.lineWidth = dpr; g.strokeRect(cx + 0.5, cy + 0.5, cw - 1, ch - 1);
      label(g, title, cx + 8 * dpr, cy + 14 * dpr, { scale: dpr, size: 10.5, align: 'left' });
    }
  }

  function dimension(g, f, wl, hl, dpr) {
    g.save(); g.strokeStyle = 'rgba(236,241,239,.6)'; g.lineWidth = dpr;
    const y = f.y + f.h + 12 * dpr, x = f.x - 12 * dpr;
    g.beginPath(); g.moveTo(f.x, y); g.lineTo(f.x + f.w, y); g.moveTo(f.x, y - 4 * dpr); g.lineTo(f.x, y + 4 * dpr); g.moveTo(f.x + f.w, y - 4 * dpr); g.lineTo(f.x + f.w, y + 4 * dpr);
    g.moveTo(x, f.y); g.lineTo(x, f.y + f.h); g.moveTo(x - 4 * dpr, f.y); g.lineTo(x + 4 * dpr, f.y); g.moveTo(x - 4 * dpr, f.y + f.h); g.lineTo(x + 4 * dpr, f.y + f.h);
    g.stroke(); g.restore();
    label(g, wl, f.x + f.w / 2, y, { scale: dpr, size: 11 });
    g.save(); g.translate(x, f.y + f.h / 2); g.rotate(-Math.PI / 2); label(g, hl, 0, 0, { scale: dpr, size: 11 }); g.restore();
  }

  function signalFigure(canvas) {
    const s = R.series.find((x) => x.id === selJoint);
    if (!s) return;
    const cleaned = smoothedSeries(s);
    const p = new Plot(canvas, { theme: 'paper', pad: [34, 22, 34, 52] });
    const xs = s.user.map((_, k) => k / fps);
    const vals = [...cleaned, ...s.user_raw, ...s.ref].filter((v) => v != null);
    const lo = vals.length ? Math.max(0, Math.floor((Math.min(...vals) - 10) / 10) * 10) : 0;
    const hi = vals.length ? Math.min(185, Math.ceil((Math.max(...vals) + 10) / 10) * 10) : 180;
    p.frame([0, N / fps], [lo, hi]);
    R.reps.forEach((r) => p.band(r.start_i / fps, (r.end_i + 1) / fps, p.t.band));
    (R.unreliable || []).filter((u) => u.joints.includes(selJoint)).forEach((u) => p.hatch(u.start_i / fps, (u.end_i + 1) / fps, 'rgba(194,50,43,.35)'));
    p.axes({ xfmt: (v) => `${num(v, v % 1 ? 1 : 0)}`, yfmt: (v) => `${v}°`, xlabel: t('pipe.axis.time'), ylabel: `${joint(selJoint)}, ${t('pipe.axis.angle')}` });
    p.dots(xs, s.user_raw, { color: p.t.you, r: 1.7, alpha: 0.55 });
    p.line(xs, s.ref, { color: p.t.ref, width: 2, dash: [6, 4] });
    p.line(xs, cleaned, { color: p.t.you, width: 2.2 });
    p.vline(fi / fps, p.t.ink, 1.2, [3, 3]);
    legend(p, [{ label: t('pipe.raw'), color: p.t.you, dash: [1, 4] }, { label: t('pipe.clean'), color: p.t.you }, { label: t('legend.ref'), color: p.t.ref, dash: [6, 4] }]);
  }

  function dtwFigure(g, w, h, dpr) {
    const d = R.dtw;
    const pad = { l: 64 * dpr, r: 24 * dpr, t: 30 * dpr, b: 48 * dpr };
    const cell = Math.min((w - pad.l - pad.r) / d.cols, (h - pad.t - pad.b) / d.rows);
    const W = cell * d.cols, H = cell * d.rows, x0 = pad.l + (w - pad.l - pad.r - W) / 2, y0 = pad.t;
    dtwBox = { x0, y0, W, H, cell, d, dpr };
    if (!dtwHeatmap) {
      const off = document.createElement('canvas'); off.width = d.cols; off.height = d.rows;
      const og = off.getContext('2d'), img = og.createImageData(d.cols, d.rows);
      // sequential, one hue: near-white (low cost) -> dark blue (high cost)
      const lo = [246, 248, 251], hiC = [24, 52, 98];
      d.cells.forEach((v, k) => {
        const a = Math.pow(v / 255, 0.8);
        img.data.set([lo[0] + (hiC[0] - lo[0]) * a, lo[1] + (hiC[1] - lo[1]) * a, lo[2] + (hiC[2] - lo[2]) * a, 255], k * 4);
      });
      og.putImageData(img, 0, 0);
      dtwHeatmap = off;
    }
    g.imageSmoothingEnabled = false;
    g.drawImage(dtwHeatmap, x0, y0, W, H);
    g.imageSmoothingEnabled = true;
    const X = (r) => x0 + ((r - d.ref_start) / d.ref_step + 0.5) * cell;
    const Y = (u) => y0 + ((u - d.user_start) / d.user_step + 0.5) * cell;
    g.save(); g.beginPath(); g.rect(x0, y0, W, H); g.clip();
    if (showLinear) {
      g.save(); g.strokeStyle = 'rgba(194,50,43,.8)'; g.lineWidth = 2 * dpr; g.setLineDash([6 * dpr, 5 * dpr]);
      d.paths.forEach((path) => {
        const [u0, r0] = path[0], [u1, r1] = path[path.length - 1];
        g.beginPath(); g.moveTo(X(r0), Y(u0)); g.lineTo(X(r1), Y(u1)); g.stroke();
      });
      g.restore();
    }
    d.paths.forEach((path, k) => {
      g.strokeStyle = '#FFFFFF'; g.lineWidth = 5 * dpr; g.beginPath();
      path.forEach(([u, r], m) => (m ? g.lineTo(X(r), Y(u)) : g.moveTo(X(r), Y(u)))); g.stroke();
      g.strokeStyle = C.you; g.lineWidth = 2.5 * dpr; g.beginPath();
      path.forEach(([u, r], m) => (m ? g.lineTo(X(r), Y(u)) : g.moveTo(X(r), Y(u)))); g.stroke();
      const [u0, r0] = path[0];
      label(g, t('results.rep', { n: k + 1 }), X(r0) + 16 * dpr, Y(u0) + 12 * dpr, { scale: dpr, color: '#FFFFFF', bg: 'rgba(217,102,26,.92)' });
    });
    const cy = Y(fi), cx = X(R.frames.ref_i[fi]);
    g.strokeStyle = 'rgba(27,31,36,.55)'; g.lineWidth = dpr; g.setLineDash([3 * dpr, 3 * dpr]);
    g.beginPath(); g.moveTo(x0, cy); g.lineTo(x0 + W, cy); g.moveTo(cx, y0); g.lineTo(cx, y0 + H); g.stroke(); g.setLineDash([]);
    g.restore();
    g.strokeStyle = '#C9CED4'; g.strokeRect(x0, y0, W, H);
    g.font = `500 ${11 * dpr}px ${FONT}`; g.fillStyle = '#5D6570';
    g.textAlign = 'center'; g.textBaseline = 'top';
    g.fillText(`${t('pipe.axis.ref')} (${int(d.ref_start)}–${int(d.ref_start + d.cols * d.ref_step)})`, x0 + W / 2, y0 + H + 10 * dpr);
    g.save(); g.translate(x0 - 14 * dpr, y0 + H / 2); g.rotate(-Math.PI / 2); g.textBaseline = 'bottom';
    g.fillText(`${t('pipe.axis.user')} (${int(d.user_start)}–${int(d.user_start + d.rows * d.user_step)})`, 0, 0); g.restore();
    // colour key
    const kx = x0 + W - 160 * dpr, ky = y0 + H + 30 * dpr;
    const grad = g.createLinearGradient(kx, 0, kx + 100 * dpr, 0); grad.addColorStop(0, 'rgb(246,248,251)'); grad.addColorStop(1, 'rgb(24,52,98)');
    g.fillStyle = grad; g.fillRect(kx, ky, 100 * dpr, 8 * dpr); g.strokeStyle = '#C9CED4'; g.strokeRect(kx, ky, 100 * dpr, 8 * dpr);
    g.fillStyle = '#5D6570'; g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillText('0°', kx - 6 * dpr, ky + 4 * dpr);
    g.textAlign = 'left'; g.fillText(`≥${d.max_cost}°`, kx + 106 * dpr, ky + 4 * dpr);
  }

  function similarityFigure(canvas) {
    const tol = activeTol();
    const p = new Plot(canvas, { theme: 'paper', pad: [34, 30, 40, 52] });
    const xmax = tol.zero + 15;
    p.frame([0, xmax], [0, 1.05]);
    p.band(0, tol.ok + 3, 'rgba(30,127,70,.08)');
    p.band(tol.warn, xmax, 'rgba(194,50,43,.06)');
    p.axes({ yticks: [0, 0.5, 1], yfmt: (v) => num(v, 1), xfmt: (v) => `${v}°`, xlabel: t('pipe.axis.delta'), ylabel: t('pipe.axis.sim') });
    p.line([0, tol.ok, tol.zero, xmax], [1, 1, 0, 0], { color: p.t.ink, width: 2 });
    [[tol.ok, `${tol.ok}°`], [tol.warn, `${tol.warn}°`], [tol.zero, `${tol.zero}°`]].forEach(([x, s]) => { p.vline(x, 'rgba(27,31,36,.25)', 1, [2, 3]); p.text(s, x, 1.05, { align: 'center', base: 'bottom', dy: -4, size: 10 }); });
    const all = scoreRows(tol).rows.sort((a, b) => a.d - b.d);
    const inside = all.filter((r) => r.s >= 1);
    inside.forEach((r) => p.dots([r.d], [1], { color: p.t.ok, r: 5 }));
    if (inside.length) p.text(t('pipe.inside', { n: inside.length, ok: tol.ok }), 0, 1, { dx: 6, dy: 22, size: 11.5, weight: 600, color: p.t.ok });
    const rows = all.filter((r) => r.s < 1);
    let lastX = -1e9, stack = 0;
    rows.forEach((r) => {
      const x = Math.min(r.d, xmax), col = r.d > tol.warn ? p.t.bad : r.d > tol.ok + 3 ? p.t.warn : p.t.ok;
      p.dots([x], [r.s], { color: col, r: 5 });
      const px = p.x(x);
      stack = px - lastX < 70 * p.dpr ? stack + 1 : 0; lastX = px;
      // near the right edge or the floor the name goes up and to the left, clear of the axis label
      const edge = x > xmax * 0.8;
      p.text(joint(r.id), x, r.s, { dx: edge ? -8 : 8, dy: (r.s < 0.1 ? -24 : -10) - stack * 13, size: 10.5, weight: 560, color: p.t.ink, align: edge ? 'right' : 'left' });
    });
  }

  function paintScrub() {
    const p = new Plot($('#scrub'), { theme: 'paper', pad: [4, 4, 4, 4] });
    p.frame([0, N - 1], [0, 100]);
    R.reps.forEach((r) => p.band(r.start_i, r.end_i, p.t.band));
    p.line(R.frames.score.map((_, k) => k), R.frames.score, { color: p.t.ink, width: 1.2 });
    R.events.forEach((e) => p.vline(e.peak_i, e.severity === 'bad' ? p.t.bad : p.t.warn, 1, [2, 2]));
    p.vline(fi, '#1F5FBF', 2.5);
    paintScrub.inv = (x) => Math.round(p.inv(x));
  }

  function paintAll() { paintChrome(); paintNotes(); paintFigure(); paintScrub(); }

  // ------------------------------------------------------------ events
  const scrub = $('#scrub');
  let activePointerId = null;
  const scrubAt = (e) => { fi = Math.max(0, Math.min(N - 1, paintScrub.inv(e.offsetX))); paintAll(); };
  const endScrub = (e, commit) => {
    if (activePointerId !== e.pointerId) return;
    if (scrub.hasPointerCapture(e.pointerId)) scrub.releasePointerCapture(e.pointerId);
    activePointerId = null;
    if (commit) setFrame(fi);
  };
  scrub.addEventListener('pointerdown', (e) => {
    if (!e.isPrimary || e.button > 0 || activePointerId !== null) return;
    activePointerId = e.pointerId;
    scrub.setPointerCapture(e.pointerId);
    scrubAt(e);
  });
  scrub.addEventListener('pointermove', (e) => { if (activePointerId === e.pointerId) scrubAt(e); });
  scrub.addEventListener('pointerup', (e) => endScrub(e, true));
  scrub.addEventListener('pointercancel', (e) => endScrub(e, false));
  scrub.addEventListener('lostpointercapture', (e) => endScrub(e, true));
  el.querySelectorAll('[data-d]').forEach((b) => b.addEventListener('click', () => setFrame(fi + +b.dataset.d)));
  $('#worstBtn').addEventListener('click', () => setFrame(worst));
  $('#savePngBtn').addEventListener('click', () => {
    const a = document.createElement('a');
    a.download = `hareketkocu-s${stage}-f${frameIdx()}.png`;
    a.href = $('#fig').toDataURL('image/png');
    a.click();
  });
  el.querySelectorAll('#who button').forEach((b) => b.addEventListener('click', () => { who = b.dataset.v; inspect(); paintAll(); }));
  $('#fig').addEventListener('click', (e) => {
    if (stage !== 7 || !dtwBox) return;
    const { x0, y0, W, H, cell, d, dpr } = dtwBox;
    const px = e.offsetX * dpr, py = e.offsetY * dpr;
    if (px < x0 || px > x0 + W || py < y0 || py > y0 + H) return;
    const u = Math.round(d.user_start + ((py - y0) / cell - 0.5) * d.user_step);
    setFrame(Math.max(0, Math.min(N - 1, u)));
  });
  const onResize = () => paintAll();
  window.addEventListener('resize', onResize);

  paintAll();
  inspect();

  return {
    unmount() { window.removeEventListener('resize', onResize); },
    onLang() { paintAll(); },
    onKey(e) {
      if (e.key === 'ArrowRight') { e.preventDefault(); setFrame(fi + (e.shiftKey ? 10 : 1)); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); setFrame(fi - (e.shiftKey ? 10 : 1)); }
      else if (e.key === 'ArrowDown') { e.preventDefault(); setStage(Math.min(STAGES, stage + 1)); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); setStage(Math.max(1, stage - 1)); }
      else if (e.key === 'Escape') go('results', rid);
    },
  };
}
