// Step 3: results. An aligned side-by-side video (raw pixels) with every overlay drawn here
// from the keypoints in the report: skeletons, joint status, angle arcs, corrections, ghost.
import { t, tIn, fx, stack, LANGS, num, int, pct, joint, cue as cueText, errorText, i18n } from '../i18n.js';
import { get, getConfig } from '../api.js';
import { set, store } from '../store.js';
import { go, toast } from '../main.js';
import { earcon, say, stopSpeech } from '../audio.js';
import { C, angleArc, angleOf, correction, frameClock, ghost, leanMark, pts, sizeCanvas, skeleton } from '../draw.js';
import { Plot } from '../chart.js';
import { verdictClass } from './moves.js';

const GUIDE_MAX = 12; // moments visited by the guided replay (every moment unless there are very many)
const swap = (id) => id.replace('left', '#').replace('right', 'left').replace('#', 'right');
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const ICON = {
  play: '<svg aria-hidden="true" viewBox="0 0 20 20" fill="currentColor"><path d="M6 4l10 6-10 6z"/></svg>',
  pause: '<svg aria-hidden="true" viewBox="0 0 20 20" fill="currentColor"><path d="M5 4h3.5v12H5zM11.5 4H15v12h-3.5z"/></svg>',
  back: '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 5l-5 5 5 5"/></svg>',
  fwd: '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M8 5l5 5-5 5"/></svg>',
  prev: '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M5 4v12M15 5l-6 5 6 5"/></svg>',
  eye: '<svg aria-hidden="true" class="lead" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M1.5 10S4.5 4.5 10 4.5 18.5 10 18.5 10 15.5 15.5 10 15.5 1.5 10 1.5 10z"/><circle cx="10" cy="10" r="2.5"/></svg>',
  next: '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M15 4v12M5 5l6 5-6 5"/></svg>',
};

// Route: #/results/<id>[/s<segment> | /f<frame>[/<view>]]: a frame and a video view open the result
// at that moment (the evidence page links its cases this way).
export async function mount(root, [rid, segArg, viewArg], signal) {
  rid = rid || store.result;
  const el = document.createElement('section');
  el.className = 'view view-results';
  root.appendChild(el);
  const stale = () => signal?.aborted || !el.isConnected;
  if (!rid) { el.innerHTML = `<div class="empty" style="grid-column:1/-1">${t('results.empty')}</div>`; return {}; }
  let R;
  try { R = await get(`/api/results/${rid}`); }
  catch (e) { if (!stale()) { toast(errorText(e)); el.innerHTML = `<div class="empty" style="grid-column:1/-1">${errorText(e)}</div>`; } return {}; }
  if (stale()) return {};
  set({ result: rid, move: R.move || store.move });
  const cfg = await getConfig();
  if (stale()) return {};
  const feats = Object.fromEntries(cfg.features.map((f) => [f.id, f]));
  const moves = await get('/api/moves').catch(() => []);
  if (stale()) return {};
  const move = moves.find((m) => m.id === R.move);
  const siblings = R.move ? (await get(`/api/results?move=${encodeURIComponent(R.move)}`).catch(() => [])).filter((x) => x.id !== rid) : [];
  if (stale()) return {};
  const fps = R.user.fps, N = R.user.frames;
  const ov = R.overlay;
  let raf = 0, cur = -1, guide = null, eventIdx = -1, sideTab = 'details', cmpId = '', cmpReport = null, cmpSeq = 0;
  // segment loop: { k, a, b } (frames) while a segment of the strip plays on repeat; spokenEv: last event read aloud
  let loop = null, spokenEv = -1;
  // while a correction is being read aloud during playback the video waits (speechHold), then goes on
  let speechHold = null, lastTick = -1;
  const spokenSet = new Set();   // moments already read aloud in this pass of the video
  const releaseHold = () => { if (speechHold) { speechHold.stop = true; speechHold = null; } };
  const SEGS = R.segments || [];
  const hasBall = Boolean(R.ball?.ref?.arc || R.ball?.user?.arc);
  const hasBreakdown = hasBall || (R.phases || []).length > 0 || (R.reps || []).length > 1 || (R.biomechanics || []).length > 0 || (R.key_moments || []).length > 0 || siblings.length > 0;

  const scoreCls = (v) => (v == null ? '' : v >= 70 ? 'ok' : v >= 50 ? 'warn' : 'bad');
  const sourceLabel = (src, filePath) => {
    const base = String(filePath || '').split('/').pop();
    const att = move?.attempts.find((a) => (a.kind === 'upload' ? a.name : a.id.split('/').pop()) === base);
    return src === 'live' || !att ? t('results.source.' + (src || 'video')) : (att.label?.[i18n.lang] || att.label?.en || att.name);
  };
  const lastSibId = siblings[0]?.id || '';
  const bestSibId = siblings.length > 1
    ? siblings.reduce((best, h) => ((h.scores?.overall ?? -1) > (best.scores?.overall ?? -1) ? h : best), siblings[0]).id
    : '';
  function formatDelta(d, { decimals = 1, unit = '', invert = false, flatThr = 0.05, colorThr = 0.5 } = {}) {
    if (d == null) return null;
    if (Math.abs(d) < flatThr) return { text: '—', cls: 'flat' };
    const good = invert ? d < 0 : d > 0;
    const cls = Math.abs(d) >= colorThr ? (good ? 'ok' : 'bad') : 'flat';
    return { text: `${d > 0 ? '+' : '−'}${num(Math.abs(d), decimals)}${unit}`, cls };
  }
  function paintCompare() {
    const active = Boolean(cmpReport);
    const openBtn = el.querySelector('[data-act=open-cmp]');
    if (openBtn) openBtn.hidden = !active;
    const metrics = [
      ['overall', R.scores.overall, cmpReport?.scores?.overall],
      ['pose', R.scores.pose, cmpReport?.scores?.pose],
      ['rom', R.scores.rom, cmpReport?.scores?.rom],
      ['timing', R.scores.timing, cmpReport?.scores?.timing],
    ];
    for (const [k, now, prev] of metrics) {
      const slot = el.querySelector(`[data-cmp="${k}"]`);
      const mk = el.querySelector(`[data-cmp-mk="${k}"]`);
      if (slot) {
        const f = active && now != null && prev != null ? formatDelta(now - prev) : null;
        if (f) {
          slot.hidden = false;
          slot.className = `delta ${f.cls}`;
          slot.textContent = f.text;
          slot.title = t('results.compare_prev', { v: num(prev, 1) });
        } else {
          slot.hidden = true;
          slot.textContent = '';
          slot.removeAttribute('title');
        }
      }
      if (mk) {
        if (active && prev != null) {
          mk.hidden = false;
          mk.style.left = `${Math.max(0, Math.min(100, prev))}%`;
          mk.title = t('results.compare_prev', { v: num(prev, 1) });
        } else {
          mk.hidden = true;
        }
      }
    }
    const jbars = el.querySelector('#jbars');
    const jkey = el.querySelector('#cmpJointKey');
    const jnote = el.querySelector('#cmpJointNote');
    if (jbars) {
      jbars.classList.toggle('comparing', active);
      const prevByJoint = active ? Object.fromEntries((cmpReport.joints || []).map((j) => [j.id, j.mean_error])) : {};
      const tolZero = R.tolerance.zero;
      for (const li of jbars.querySelectorAll('li[data-joint]')) {
        const id = li.dataset.joint;
        const now = Number(li.dataset.err);
        const prev = prevByJoint[id];
        const prevm = li.querySelector('.prevm');
        const jd = li.querySelector('.jd');
        if (active && prev != null) {
          if (prevm) {
            prevm.hidden = false;
            prevm.style.left = `${Math.min(100, (prev / tolZero) * 100)}%`;
            prevm.title = t('results.compare_prev', { v: `${num(prev, 0)}°` });
          }
          if (jd) {
            const f = formatDelta(now - prev, { decimals: 0, unit: '°', invert: true, flatThr: 0.5, colorThr: 1 });
            jd.hidden = false;
            jd.className = `jd ${f.cls}`;
            jd.textContent = f.text;
            jd.title = t('results.compare_prev', { v: `${num(prev, 0)}°` });
          }
        } else {
          if (prevm) prevm.hidden = true;
          if (jd) { jd.hidden = true; jd.textContent = ''; jd.removeAttribute('title'); }
        }
      }
      if (jkey) jkey.hidden = !active;
      if (jnote) {
        if (!active) {
          jnote.hidden = true;
          jnote.textContent = '';
        } else {
          let bestGain = null, worstDrop = null;
          for (const j of R.joints || []) {
            if (prevByJoint[j.id] == null) continue;
            const gain = prevByJoint[j.id] - j.mean_error; // positive = error reduced
            const item = { id: j.id, prev: prevByJoint[j.id], now: j.mean_error, gain };
            if (gain > 0 && (!bestGain || gain > bestGain.gain)) bestGain = item;
            if (gain < 0 && (!worstDrop || gain < worstDrop.gain)) worstDrop = item;
          }
          const pick = bestGain && bestGain.gain >= 1
            ? { key: 'results.compare_improved', ...bestGain }
            : (worstDrop && Math.abs(worstDrop.gain) >= 1 ? { key: 'results.compare_regressed', ...worstDrop } : null);
          jnote.hidden = false;
          jnote.textContent = pick
            ? t(pick.key, { joint: joint(pick.id), prev: num(pick.prev, 0), now: num(pick.now, 0) })
            : t('results.compare_same');
        }
      }
    }
  }
  async function loadCompare(id) {
    const seq = ++cmpSeq;
    cmpId = id || '';
    if (!cmpId) { cmpReport = null; paintCompare(); return; }
    try {
      const r = await get(`/api/results/${cmpId}`);
      if (stale() || seq !== cmpSeq || cmpId !== id) return;
      cmpReport = r;
      paintCompare();
    } catch (e) { if (seq === cmpSeq) toast(errorText(e)); }
  }
  function exportReport() {
    const moveName = move ? (move.name[i18n.lang] || move.name.en) : (R.move || '');
    // Capture composite snapshot of video + skeleton overlay
    let snapUrl = '';
    try {
      const c = document.createElement('canvas');
      const ovC = $('#ov');
      c.width = ovC.width || 1280; c.height = ovC.height || 720;
      const g = c.getContext('2d');
      g.fillStyle = '#101417'; g.fillRect(0, 0, c.width, c.height);
      if (vid && vid.videoWidth) {
        const k = Math.min(c.width / vid.videoWidth, c.height / vid.videoHeight);
        const w = vid.videoWidth * k, h = vid.videoHeight * k;
        g.drawImage(vid, (c.width - w) / 2, (c.height - h) / 2, w, h);
      }
      g.drawImage(ovC, 0, 0, c.width, c.height);
      snapUrl = c.toDataURL('image/png');
    } catch { /* ignore tainted canvas */ }
    const html = `<!doctype html><html lang="${i18n.lang}"><head><meta charset="utf-8"><title>${esc(moveName)} — HareketKoçu</title>
      <style>body{font-family:system-ui,-apple-system,sans-serif;max-width:900px;margin:24px auto;padding:0 20px;color:#1b1f24;line-height:1.45}
      header{display:flex;justify-content:space-between;align-items:baseline;border-bottom:2px solid #e4e7ec;padding-bottom:10px;margin-bottom:16px}
      .big{font-size:2.4rem;font-weight:700}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0}
      .card{border:1px solid #e4e7ec;border-radius:8px;padding:10px}.card small{color:#5d6570;display:block}.card b{font-size:1.25rem}
      img{width:100%;border-radius:8px;border:1px solid #e4e7ec;margin:10px 0}
      table{width:100%;border-collapse:collapse;margin:10px 0 18px;font-size:.9rem}th,td{padding:6px 8px;border-bottom:1px solid #e4e7ec;text-align:left}
      th.n,td.n{text-align:right}@media print{.noprint{display:none}}</style></head><body>
      <header><div><h1 style="margin:0">${esc(moveName)}</h1><small>HareketKoçu · ${new Date(R.created * 1000).toLocaleString(i18n.lang)}</small></div>
      <div><span class="big">${num(R.scores.overall, 1)}</span>/100 <button class="noprint" onclick="window.print()" style="margin-left:12px;padding:6px 12px;cursor:pointer">${t('results.export_print')}</button></div></header>
      <div class="grid">
        <div class="card"><small>${t('results.pose')}</small><b>${num(R.scores.pose, 1)}</b></div>
        <div class="card"><small>${t('results.rom')}</small><b>${num(R.scores.rom, 1)}</b></div>
        <div class="card"><small>${t('results.timing')}</small><b>${num(R.scores.timing, 1)}</b></div>
        <div class="card"><small>${t('results.coverage')}</small><b>${pct(R.scores.coverage)}</b></div>
      </div>
      ${snapUrl ? `<img src="${snapUrl}" alt="${esc(moveName)}">` : ''}
      ${(R.key_moments || []).length ? `<h2>${t('results.key_moments')}</h2><div class="grid">${R.key_moments.map((km) => `<div class="card"><img style="margin:0 0 6px;aspect-ratio:3/4;object-fit:cover" src="${location.origin}/api/results/${rid}/frame/user/${km.user_i}.jpg"><small>${t('km.' + km.key)} (${num(km.user_i / fps, 1)} s)</small><b>${km.score == null ? '–' : num(km.score, 0)}</b></div>`).join('')}</div>` : ''}
      ${(R.biomechanics || []).length ? `<h2>${t('results.biomechanics')}</h2><table><thead><tr><th scope="col">${t('results.export_metric')}</th><th scope="col" class="n">${t('legend.you')}</th><th scope="col" class="n">${t('legend.ref')}</th></tr></thead><tbody>
        ${R.biomechanics.map((b) => `<tr><td>${t('bio.' + b.key)}</td><td class="n">${b.user == null ? '–' : b.user + b.unit}</td><td class="n">${b.ref == null ? '–' : b.ref + b.unit}</td></tr>`).join('')}</tbody></table>` : ''}
      <h2>${t('results.joints')}</h2><table><thead><tr><th scope="col">${t('results.col_joint')}</th><th scope="col" class="n">${t('results.col_mean')}</th><th scope="col" class="n">${t('results.col_score')}</th></tr></thead><tbody>
        ${R.joints.map((j) => `<tr><td>${joint(j.id)}</td><td class="n">${num(j.mean_error, 1)}°</td><td class="n">${num(j.score, 1)}</td></tr>`).join('')}</tbody></table>
      ${R.events.length ? `<h2>${t('results.events')}</h2><ol>${R.events.map((e) => `<li><b>${cueText(e.id, e.dir)}</b> (${num(e.peak_i / fps, 1)} s — ${joint(e.id)}: ${int(e.user)}${e.unit || '°'} / ${int(e.ref)}${e.unit || '°'})</li>`).join('')}</ol>` : ''}
      </body></html>`;
    const url = URL.createObjectURL(new Blob([html], { type: 'text/html;charset=utf-8' }));
    // no 'noopener' feature: with it window.open always returns null, so the file was downloaded too
    const w = window.open(url, '_blank');
    if (w) w.opener = null;
    else {
      const a = document.createElement('a');
      a.href = url;
      a.download = `hareketkocu-${rid}.html`;
      a.click();
    }
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
  }
  const tempoMeta = (ratio) => {
    if (ratio == null) return null;
    if (ratio < 0.85) return { cls: 'warn', label: t('results.tempo_fast') };
    if (ratio > 1.15) return { cls: 'warn', label: t('results.tempo_slow') };
    return { cls: 'ok', label: t('results.tempo_ok') };
  };

  // ------------------------------------------------------------ layout
  // you / reference values as coloured numbers: the colours carry the words
  // angles in degrees; position checks (core/form_checks.py) in percent of a body length
  const pair = (u, r, unit = '°') => `<span class="pair"><b class="you">${int(u)}${unit}</b><span class="vs">/</span><b class="ref">${int(r)}${unit}</b></span>`;
  // Static ball-flight figure: the full source frame at release, framed on the whole flight
  // (b.view), with every detected centre, the fitted parabola and the release angle as SVG.
  function flightFigure(who, b) {
    const name = t(who === 'ref' ? 'legend.ref' : 'legend.you');
    const sw = `<span class="swatch ${who === 'ref' ? 'ref' : 'you'}"></span>`;
    if (!b?.arc?.length) return `<figure class="bf"><div class="bf-img bf-none">${t('results.ball_none')}</div><figcaption>${sw}<b>${name}</b></figcaption></figure>`;
    const color = who === 'ref' ? C.ref : C.you;
    const [W, H] = (who === 'ref' ? R.reference : R.user).size;
    const [, , vw] = b.view, u = vw / 100;
    const f = (v) => Math.round(v * 10) / 10;
    const fit = b.arc.map(([, x, y], m) => `${m ? 'L' : 'M'}${f(x)} ${f(y)}`).join(' ');
    const [bx, by] = [b.arc[0][1], b.arc[0][2]];
    const [vx, vy] = b.launch, n = Math.hypot(vx, vy) || 1, dir = vx < 0 ? -1 : 1, L = 16 * u, ra = 7 * u;
    const a1 = dir < 0 ? Math.PI : 0, a2 = Math.atan2(vy, vx);
    let d = a2 - a1;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    const at = (a, r) => `${f(bx + Math.cos(a) * r)} ${f(by + Math.sin(a) * r)}`;
    const mid = a1 + d / 2;
    const [lx, ly] = [bx + Math.cos(mid) * (ra + 6 * u), by + Math.sin(mid) * (ra + 6 * u)];
    // a user frame to jump to: the release itself, or for the reference the user frame matched to it
    const seek = who === 'user' ? b.release_frame
      : R.frames.ref_i.reduce((best, ri, k) => (Math.abs(ri - b.release_frame) < Math.abs(R.frames.ref_i[best] - b.release_frame) ? k : best), 0);
    const line = (dd, w, extra = '') => `<path d="${dd}" fill="none" vector-effect="non-scaling-stroke" stroke-linecap="round" stroke-linejoin="round" stroke-width="${w}" ${extra}/>`;
    return `<figure class="bf">
      <button type="button" class="bf-img" data-seek="${seek}" title="${t('pipe.ball.jump_release')}">
        <svg viewBox="${b.view.join(' ')}" role="img" aria-label="${esc(`${name}: ${num(b.release_angle_deg, 1)}°`)}">
          <image href="/api/results/${rid}/frame/${who === 'ref' ? 'reference' : 'user'}/${b.release_frame}.jpg" x="0" y="0" width="${W}" height="${H}" preserveAspectRatio="none"/>
          ${line(fit, 4, 'stroke="rgba(8,10,12,.7)"')}${line(fit, 1.75, `stroke="${color}"`)}
          ${b.track.map(([, x, y]) => `<circle cx="${f(x)}" cy="${f(y)}" r="${f(1.15 * u)}" fill="${color}" stroke="rgba(8,10,12,.75)" stroke-width="${f(0.4 * u)}"/>`).join('')}
          ${line(`M${f(bx)} ${f(by)} L${at(a1, L)}`, 1.5, `stroke="${color}" stroke-dasharray="4 4"`)}
          ${line(`M${f(bx)} ${f(by)} L${f(bx + vx / n * L)} ${f(by + vy / n * L)}`, 1.75, `stroke="${color}"`)}
          ${line(`M${at(a1, ra)} A${f(ra)} ${f(ra)} 0 0 ${d > 0 ? 1 : 0} ${at(a2, ra)}`, 1.75, `stroke="${color}"`)}
          <text x="${f(lx)}" y="${f(ly)}" font-size="${f(4.6 * u)}" font-weight="650" text-anchor="middle" dominant-baseline="middle" fill="${color}" stroke="rgba(8,10,12,.85)" stroke-width="${f(0.9 * u)}" paint-order="stroke">${int(b.release_angle_deg)}°</text>
        </svg>
      </button>
      <figcaption>${sw}<b>${name}</b><span class="bf-v">${num(b.release_angle_deg, 1)}°</span><span class="muted">R² ${num(b.fit_r2, 2)} · ${t('results.ball_points', { n: int(b.track.length) })}</span></figcaption>
    </figure>`;
  }
  function render() {
    const s = R.scores;
    const moveName = move ? (move.name[i18n.lang] || move.name.en) : '';
    const source = sourceLabel(R.source, R.user.path);
    const tolOk = R.tolerance.ok, tolZero = R.tolerance.zero;
    const jrows = R.joints.toSorted((x, y) => y.mean_error - x.mean_error);
    const meter = (key, v, txt, cmpKey) => `<div class="sub"><span class="k" title="${t(key)}">${t(key)}</span><div class="val"><b>${txt}</b>${cmpKey ? `<span class="delta" data-cmp="${cmpKey}" hidden></span>` : ''}</div><span class="meter"><i style="width:${Math.max(0, Math.min(100, v))}%"></i>${cmpKey ? `<span class="prev-mk" data-cmp-mk="${cmpKey}" hidden></span>` : ''}</span></div>`;
    const cmpOpts = siblings.slice(0, 15).map((h) => {
      const when = new Date(h.created * 1000).toLocaleString(i18n.lang, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
      const tags = [];
      if (h.id === lastSibId) tags.push(t('results.compare_last'));
      if (h.id === bestSibId) tags.push(t('results.compare_best'));
      const prefix = tags.length ? `${tags.join(' · ')} · ` : '';
      const src = sourceLabel(h.source, h.user);
      return `<option value="${h.id}" ${h.id === cmpId ? 'selected' : ''}>${esc(`${prefix}${num(h.scores.overall, 0)} · ${when} · ${src}`)}</option>`;
    }).join('');
    const keep = vid;   // the video element survives a re-render (language switch): no reload, no flash
    const wasPlaying = keep ? !keep.paused && !keep.ended : false;
    const html = `
      <section class="panel summary">
        <div class="overall">
          <div class="top"><div class="big">${num(s.overall, 1)}<small>/ 100</small></div><span class="badge ${verdictClass(s.verdict)}">${fx('verdict.short.' + s.verdict)}</span><span class="delta" data-cmp="overall" hidden></span></div>
          <div class="what" title="${esc(moveName)}, ${esc(source)}"><b>${esc(moveName)}</b><span>${esc(source)}</span></div>
          ${siblings.length ? `
          <div class="cmp-bar">
            <label for="cmpSelect" class="cmp-lbl">${t('results.compare_label')}</label>
            <select id="cmpSelect" name="compare" class="cmp-select">
              <option value="">${t('results.compare_off')}</option>
              ${cmpOpts}
            </select>
            <button type="button" class="cmp-open" data-act="open-cmp" hidden title="${t('results.compare_open')}" aria-label="${t('results.compare_open')}">↗</button>
          </div>` : ''}
        </div>
        <div class="subscores">
          ${meter('results.pose', s.pose, num(s.pose, 1), 'pose')}
          ${meter('results.rom', s.rom, num(s.rom, 1), 'rom')}
          ${meter('results.timing', s.timing, num(s.timing, 1), 'timing')}
          ${meter('results.coverage', s.coverage, pct(s.coverage))}
        </div>
        <div class="acts">
          <button class="btn" data-act="again">${fx('results.again')}</button>
          <button class="btn" data-act="export">${fx('results.export')}</button>
          <button class="btn primary" data-act="pipe">${fx('results.pipeline')}<kbd>4</kbd></button>
        </div>
      </section>
      <div class="player">
        <div class="stage-box"><div class="video stage${blendOn ? ' blend' : ''}" id="stage">
          ${keep ? '<span id="vid"></span>' : `<video id="vid" muted playsinline preload="auto" src="/media/results/${VIEW_SRC[view]()}"></video>`}
          <canvas id="ov"></canvas>
          <div class="divider"></div>
          <span class="tag"><span class="swatch ref"></span>${t('legend.ref')}</span>
          <span class="tag right"><span class="swatch you"></span>${t('legend.you')}</span>
          <div class="callout" id="callout" hidden></div>
        </div></div>
        <!-- playback toolbar, right under the video it drives -->
        <div class="panel transport" role="toolbar" aria-label="${t('results.play')}">
          ${SEGS.length ? `<div class="segstrip" role="group" aria-label="${t('seg.title')}">${SEGS.map((sg) => `<button type="button" class="sg ${sg.kind}" data-sg="${sg.index}" style="flex-grow:${sg.end_i - sg.start_i + 1}" title="${esc(segTitle(sg))}" aria-label="${esc(segTitle(sg))}">${sg.event ? `<span>${sg.event}</span>` : ''}</button>`).join('')}</div>
          <div class="segnow" id="segnow" hidden><span class="txt"></span><button type="button" class="btn small" data-act="seg-link">${t('seg.copy')}</button><button type="button" class="icon-btn small" data-act="seg-stop" title="${t('seg.stop')}" aria-label="${t('seg.stop')}">✕</button></div>` : ''}
          <button type="button" class="icon-btn play" data-act="play" title="${t('results.play')} (Space)" aria-label="${t('results.play')}">${ICON.play}</button>
          <div class="bgroup">
            <button type="button" class="icon-btn" data-act="back" title="${t('key.arrows')} (←)" aria-label="${t('key.arrows')} (←)">${ICON.back}</button>
            <button type="button" class="icon-btn" data-act="fwd" title="${t('key.arrows')} (→)" aria-label="${t('key.arrows')} (→)">${ICON.fwd}</button>
          </div>
          <div class="bgroup">
            <button type="button" class="icon-btn" data-act="prev" title="${t('results.prev')} (P)" aria-label="${t('results.prev')}">${ICON.prev}</button>
            <button type="button" class="icon-btn" data-act="next" title="${t('results.next')} (N)" aria-label="${t('results.next')}">${ICON.next}</button>
          </div>
          <div class="seg" id="speed" title="${t('results.speed')}">${[0.25, 0.5, 1].map((v) => `<button type="button" data-v="${v}">${num(v, v === 1 ? 0 : 2)}×</button>`).join('')}</div>
          <span class="spacer"></span>
          ${views().length > 1 ? `<div class="seg" id="vmode" role="group" aria-label="${t('results.view')}" title="${t('results.view')} (V)">${views().map((m) => `<button type="button" data-view="${m}" aria-pressed="${m === view}">${fx('results.view_' + m)}</button>`).join('')}</div>` : ''}
          <div class="seg layers" role="group" aria-label="${t('results.layers')}" title="${t('results.layers')}">${ICON.eye}${['skeleton', 'angles', 'ghost', ...(hasBall ? ['ball'] : [])].map((l) => `<button type="button" data-layer="${l}" aria-pressed="${!!store.layers[l]}">${fx('layer.' + l)}</button>`).join('')}</div>
        </div>
        ${R.blend && !R.blend.video ? `<p class="blend-err" role="alert">${t('results.blend_failed')}${R.blend.error ? ` (${esc(R.blend.error)})` : ''}</p>` : ''}
        ${R.blend?.video && R.blend.align && R.blend.align.none ? `<p class="blend-err" role="status">${t('results.blend_noalign')}</p>` : ''}
      </div>
      <aside class="result-side">
        ${R.match && (R.match.reasons || []).includes('low_similarity') ? `
        <div class="vp-warn" role="status">
          <strong>${t('match.title')}</strong>
          <span>${t('match.low_similarity', { v: num(R.match.pose ?? 0, 0) })}</span>
        </div>` : ''}
        ${R.viewpoint?.mismatch ? `
        <div class="vp-warn" role="status">
          <strong>${t('results.vp_title')}</strong>
          <span>${t('results.vp_' + R.viewpoint.reason)}</span>
        </div>` : ''}
        <section class="panel chart-panel">
          <div class="panel-h"><h2>${t('results.timeline')}</h2>
          <span class="legend tl-key"><span><i class="k-rep"></i>${t('results.key_rep')}</span><span><i class="k-ev"></i>${t('results.events')}</span>${(R.unreliable || []).length ? `<span title="${t('results.unreliable')}"><i class="k-unrel"></i>${t('results.key_unreliable')}</span>` : ''}</span>
          <span class="readout" id="cap"></span></div>
          <div class="chart-wrap"><canvas id="tl"></canvas><div class="tip" id="tip" hidden></div></div>
        </section>
        ${hasBreakdown ? `
        <div class="seg fill side-tabs" role="tablist" focusgroup="tablist nomemory" aria-label="${t('steps.results')}">
          <button type="button" role="tab" id="tab-details" data-stab="details" aria-selected="${sideTab === 'details'}" tabindex="${sideTab === 'details' ? 0 : -1}" ${sideTab === 'details' ? 'focusgroupstart' : ''}>${fx('results.tab_details')}</button>
          <button type="button" role="tab" id="tab-breakdown" data-stab="breakdown" aria-selected="${sideTab === 'breakdown'}" tabindex="${sideTab === 'breakdown' ? 0 : -1}" ${sideTab === 'breakdown' ? 'focusgroupstart' : ''}>${fx('results.tab_breakdown')}</button>
        </div>` : ''}
        <section class="panel" data-tab="details" ${hasBreakdown ? 'role="tabpanel" aria-labelledby="tab-details"' : ''} ${hasBreakdown && sideTab !== 'details' ? 'hidden' : ''}>
          <div class="panel-h"><h2>${t('results.events')}</h2>
            <button class="btn small" data-act="guide" ${R.events.length ? '' : 'disabled'}></button></div>
          ${R.events.length ? `<ol class="events">${R.events.map((e, k) => `
            <li data-k="${k}"><button title="${t('results.severity.' + e.severity)}">
              <span class="mk ${e.severity}">${k + 1}</span>
              <span class="msg">${cueText(e.id, e.dir)}</span>
              <span class="t">${num(e.peak_i / fps, 1)} s</span>
              <span class="vals">${joint(e.id)} ${pair(e.user, e.ref, e.unit)}${e.also.length ? `<span class="also">+ ${e.also.map((x) => joint(x.id)).join(', ')}</span>` : ''}</span>
            </button>${segOfEvent(k + 1) ? `<button type="button" class="ev-loop" data-evloop="${k + 1}" title="${t('seg.play_event')}" aria-label="${t('seg.play_event')}">↻</button>` : ''}</li>`).join('')}</ol>` : `<p class="panel-body muted">${t('results.no_events')}</p>`}
        </section>
        <section class="panel" data-tab="details" ${hasBreakdown && sideTab !== 'details' ? 'hidden' : ''}>
          <div class="panel-h"><h2>${t('results.joints')}</h2>
            <span class="cmp-jkey" id="cmpJointKey" hidden><i class="prev-dot"></i>${t('results.compare_prev_short')}</span>
          </div>
          <ul class="jbars" id="jbars">
            <li class="axis" aria-hidden="true"><span></span><span class="track"><span class="tick" style="left:0">0°</span><span class="tick tol" style="left:${(tolOk + 3) / tolZero * 100}%">±${int(tolOk + 3)}°</span><span class="tick" style="left:100%">${int(tolZero)}°</span></span><span></span><span class="jd"></span></li>
            ${jrows.map((j) => {
              const cls = j.mean_error <= tolOk + 3 ? 'ok' : j.mean_error <= R.tolerance.warn ? 'warn' : 'bad';
              return `<li data-joint="${j.id}" data-err="${j.mean_error}"><span>${joint(j.id)}</span>
              <span class="track"><span class="fill ${cls}" style="width:${Math.min(100, j.mean_error / tolZero * 100)}%"></span><span class="tolm" style="left:${(tolOk + 3) / tolZero * 100}%"></span><span class="prevm" hidden></span></span>
              <span class="v">${num(j.mean_error, 0)}°</span>
              <span class="jd" hidden></span></li>`;
            }).join('')}</ul>
          <p class="cmp-jnote" id="cmpJointNote" hidden></p>
        </section>
        ${(R.phases || []).length ? `
        <section class="panel" data-tab="breakdown" ${sideTab !== 'breakdown' ? 'hidden' : ''}>
          <div class="panel-h"><h2>${t('results.phases')}</h2>
            ${R.tempo ? `<span class="muted">${num(R.tempo.user_sec, 1)} s / ${num(R.tempo.ref_sec, 1)} s (${num(R.tempo.ratio, 2)}×)</span>` : ''}
          </div>
          <ul class="phase-list">${R.phases.map((p, k) => {
            const cls = scoreCls(p.score);
            const tm = tempoMeta(p.tempo_ratio);
            return `<li><button data-phase="${k}">
              <span class="nm">${t('phase.' + p.key)}</span>
              <span class="track"><span class="fill ${cls}" style="width:${p.score == null ? 0 : Math.max(0, Math.min(100, p.score))}%"></span></span>
              <span class="v">${p.score == null ? '–' : num(p.score, 0)}</span>
              <span class="tempo ${tm ? tm.cls : ''}" title="${tm ? tm.label : ''}">${p.tempo_ratio == null ? '–' : `${num(p.tempo_ratio, 2)}×`}</span>
            </button></li>`;
          }).join('')}</ul>
        </section>` : ''}
        ${(R.key_moments || []).length ? `
        <section class="panel" data-tab="breakdown" ${sideTab !== 'breakdown' ? 'hidden' : ''}>
          <div class="panel-h"><h2>${t('results.key_moments')}</h2><span class="muted">${t('results.key_moments_hint')}</span></div>
          <div class="km-strip">${R.key_moments.map((km) => `
            <button type="button" class="km-card" data-seek="${km.user_i}">
              <span class="km-img"><img loading="lazy" src="/api/results/${rid}/frame/user/${km.user_i}.jpg" alt="${t('km.' + km.key)}">
                ${km.score != null ? `<span class="km-sc ${scoreCls(km.score)}">${num(km.score, 0)}</span>` : ''}</span>
              <span class="km-lbl">${t('km.' + km.key)}</span>
              <span class="km-t">${num(km.user_i / fps, 1)} s</span>
            </button>`).join('')}
          </div>
        </section>` : ''}
        ${hasBall ? `
        <section class="panel" data-tab="breakdown" ${sideTab !== 'breakdown' ? 'hidden' : ''}>
          <div class="panel-h"><h2>${t('results.ball_flight')}</h2><span class="muted">${t('results.ball_flight_hint')}</span></div>
          <div class="bf-row">${flightFigure('ref', R.ball.ref)}${flightFigure('user', R.ball.user)}</div>
        </section>` : ''}
        ${(R.biomechanics || []).length ? `
        <section class="panel" data-tab="breakdown" ${sideTab !== 'breakdown' ? 'hidden' : ''}>
          <div class="panel-h"><h2>${t('results.biomechanics')}</h2><span class="muted">${t('legend.you')} / ${t('legend.ref')}</span></div>
          <ul class="bio-list">${R.biomechanics.map((b) => {
            const fmt = (v) => (v == null ? '–' : b.unit === '°' ? `${int(v)}°` : `${num(v, 2)}${b.unit}`);
            return `<li>
              <span class="bio-nm">${t('bio.' + b.key)}</span>
              <span class="pair"><b class="you">${fmt(b.user)}</b><span class="vs">/</span><b class="ref">${fmt(b.ref)}</b></span>
              <span class="bio-dot ${b.status}" title="${b.status}"></span>
            </li>`;
          }).join('')}</ul>
        </section>` : ''}
        ${(R.reps || []).length > 1 ? `
        <section class="panel" data-tab="breakdown" ${sideTab !== 'breakdown' ? 'hidden' : ''}>
          <div class="panel-h"><h2>${t('results.reps')}</h2><span class="muted">${int(R.reps.length)}</span></div>
          <ul class="rep-list">${R.reps.map((r) => {
            const best = r.index === R.scores.best_rep;
            const issue = r.top_issue ? cueText(...r.top_issue.split('.')) : '';
            return `<li data-rep-row="${r.index}"><button data-rep="${r.index}">
              <span class="rep-id">${t('results.rep', { n: r.index })}${best ? ` <span class="best-tag">${t('results.best_rep')}</span>` : ''}</span>
              <span class="rep-sc ${scoreCls(r.score)}">${r.score == null ? '–' : num(r.score, 1)}</span>
              <span class="rep-meta">${t('results.pose')} ${num(r.pose, 0)} · ${t('results.rom')} ${num(r.rom, 0)} · ${t('results.timing')} ${num(r.timing, 0)}${issue ? ` · ${esc(issue)}` : ''}</span>
            </button></li>`;
          }).join('')}</ul>
        </section>` : ''}
      </aside>`;
    if (keep && 'moveBefore' in Element.prototype && keep.isConnected) {
      const oldNodes = [...el.childNodes];
      const tmp = document.createElement('div');
      tmp.innerHTML = html;
      const slot = tmp.querySelector('#vid');
      el.append(...tmp.childNodes);
      if (slot) {
        slot.parentNode.moveBefore(keep, slot);
        slot.remove();
      }
      oldNodes.forEach((n) => n.remove());
    } else {
      el.innerHTML = html;
      if (keep) {
        $('#vid').replaceWith(keep);
        if (wasPlaying) keep.play().catch(() => {});
      }
    }
    cur = -1;
    tlCache.key = '';
    fit.disconnect(); fit.observe($('.stage-box'));
    bind(!keep);
    paintCompare();
  }
  // the video column is exactly as wide as the 3:2 video at the height its row gets, so the video
  // has no side gutters and the lists beside it get every remaining pixel
  const fit = new ResizeObserver(([e]) => {
    const w = Math.round(e.contentRect.height * 1.5);
    if (w > 0) el.style.setProperty('--stage-w', `${w}px`);
  });

  const $ = (s) => el.querySelector(s);
  // video view: side-by-side panels, or the overlay video with both alignments ('blend') or none ('raw'),
  // or both overlays next to each other, frame for frame ('compare': what the alignment contributes)
  let vid, clock, view = 'side', blendOn = false;
  const VIEW_SRC = {
    side: () => R.video, blend: () => R.blend?.video, raw: () => R.blends?.raw?.video, compare: () => R.blends?.compare?.video,
  };
  // a link may open the result in another view (#/results/<id>/f104/compare): start in it, one video load
  if (viewArg && VIEW_SRC[viewArg]?.()) { view = viewArg; blendOn = view !== 'side'; }
  const views = () => Object.keys(VIEW_SRC).filter((m) => VIEW_SRC[m]());
  function bind(first) {
    if (first) {
      vid = $('#vid');
      clock = frameClock(vid, fps);
      vid.playbackRate = speed;
      vid.addEventListener('play', paintPlay); vid.addEventListener('pause', paintPlay);
    }
    el.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => setView(b.dataset.view)));
    el.querySelector('[data-act=play]').addEventListener('click', toggle);
    el.querySelector('[data-act=back]').addEventListener('click', () => step(-1));
    el.querySelector('[data-act=fwd]').addEventListener('click', () => step(1));
    el.querySelector('[data-act=prev]').addEventListener('click', () => jumpEvent(-1));
    el.querySelector('[data-act=next]').addEventListener('click', () => jumpEvent(1));
    el.querySelector('[data-act=guide]').addEventListener('click', () => (guide ? stopGuide() : startGuide()));
    el.querySelector('[data-act=pipe]').addEventListener('click', () => go('pipeline', rid, 1, Math.max(0, cur)));
    el.querySelector('[data-act=again]').addEventListener('click', () => go('perform', R.move));
    el.querySelector('[data-act=export]')?.addEventListener('click', exportReport);
    el.querySelector('#cmpSelect')?.addEventListener('change', (e) => loadCompare(e.target.value));
    el.querySelector('[data-act=open-cmp]')?.addEventListener('click', () => cmpId && go('results', cmpId));
    el.querySelectorAll('#speed button').forEach((b) => b.addEventListener('click', () => setSpeed(+b.dataset.v)));
    el.querySelectorAll('[data-layer]').forEach((b) => b.addEventListener('click', () => {
      const on = !store.layers[b.dataset.layer];
      b.setAttribute('aria-pressed', String(on));
      set({ layers: { ...store.layers, [b.dataset.layer]: on } });
      cur = -1;
    }));
    el.querySelectorAll('[data-stab]').forEach((b) => b.addEventListener('click', () => setSideTab(b.dataset.stab)));
    el.querySelector('.side-tabs')?.addEventListener('keydown', (e) => {
      const tabs = [...el.querySelectorAll('.side-tabs [role="tab"]')];
      const idx = tabs.indexOf(e.target);
      if (idx < 0) return;
      let next = -1;
      if (e.key === 'ArrowRight') next = (idx + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') next = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = tabs.length - 1;
      if (next >= 0) {
        e.preventDefault();
        tabs[next].focus();
        setSideTab(tabs[next].dataset.stab);
      }
    });
    el.querySelectorAll('.events li').forEach((li) => li.querySelector('button').addEventListener('click', () => { stopGuide(); showEvent(+li.dataset.k); }));
    el.querySelectorAll('[data-sg]').forEach((b) => b.addEventListener('click', () => { stopGuide(); playSegment(+b.dataset.sg); }));
    el.querySelectorAll('[data-evloop]').forEach((b) => b.addEventListener('click', () => { stopGuide(); const sg = segOfEvent(+b.dataset.evloop); if (sg) playSegment(sg.index); }));
    el.querySelector('[data-act=seg-stop]')?.addEventListener('click', () => stopLoop());
    el.querySelector('[data-act=seg-link]')?.addEventListener('click', () => copySegLink());
    paintSegs();
    el.querySelectorAll('[data-rep]').forEach((b) => b.addEventListener('click', () => {
      stopGuide();
      const r = R.reps.find((x) => x.index === +b.dataset.rep);
      if (r) seekFrame(r.start_i);
    }));
    el.querySelectorAll('[data-phase]').forEach((b) => b.addEventListener('click', () => {
      stopGuide();
      jumpPhase(+b.dataset.phase);
    }));
    el.querySelectorAll('[data-seek]').forEach((b) => b.addEventListener('click', () => {
      stopGuide();
      seekFrame(+b.dataset.seek);
    }));
    if (eventIdx >= 0) el.querySelectorAll('.events li').forEach((li) => li.setAttribute('aria-current', String(+li.dataset.k === eventIdx)));
    paintGuide();
    const tl = $('#tl');
    tl.addEventListener('click', (e) => { stopGuide(); seekFrame(Math.round(tlPlot.inv(e.offsetX) * fps)); });
    tl.addEventListener('mousemove', (e) => {
      const i = Math.max(0, Math.min(N - 1, Math.round(tlPlot.inv(e.offsetX) * fps)));
      const tip = $('#tip'); tip.hidden = false;
      tip.style.transform = `translate3d(${e.offsetX}px, ${e.offsetY}px, 0) translate(-50%, calc(-100% - 10px))`;
      const sc = R.frames.score[i];
      tip.textContent = `${num(i / fps, 2)} s, ${sc == null ? '–' : num(sc, 1)}`;
    });
    tl.addEventListener('mouseleave', () => { $('#tip').hidden = true; });
    paintSpeed(); paintPlay();
  }

  // ------------------------------------------------------------ segments
  // The user video as consecutive segments (report.segments): not judged / correct / an error moment.
  // Clicking one plays it on repeat; its address (#/results/<id>/s<k>) opens the result right there.
  function segTitle(sg) {
    const span = `${num(sg.t0, 1)}–${num(sg.t1, 1)} s`;
    if (sg.event) { const e = R.events[sg.event - 1]; return `${sg.event}. ${cueText(e.id, e.dir)} (${span})`; }
    return `${t('seg.' + sg.kind)} (${span})`;
  }
  function segOfEvent(n) { return SEGS.find((sg) => sg.event === n) || null; }
  function segAt(i) { return SEGS.find((sg) => i >= sg.start_i && i <= sg.end_i) || null; }
  function playSegment(k, autoplay = true) {
    const sg = SEGS[k - 1];
    if (!sg) return;
    const pad = Math.round(0.3 * fps);
    loop = { k, a: Math.max(0, sg.start_i - pad), b: Math.min(N - 1, sg.end_i + pad) };
    if (sg.event) {
      eventIdx = sg.event - 1;
      setSideTab('details');
      el.querySelectorAll('.events li').forEach((li) => li.setAttribute('aria-current', String(+li.dataset.k === eventIdx)));
      el.querySelector(`.events li[data-k="${eventIdx}"]`)?.scrollIntoView({ block: 'nearest' });
    }
    try { history.replaceState(null, '', `#/results/${rid}/s${k}`); } catch { /* */ }
    vid.currentTime = (loop.a + 0.5) / fps;
    vid.playbackRate = speed;
    spokenEv = -1;
    if (autoplay) vid.play().catch(() => {});
    paintSegs();
    spokenSet.clear();
    if (sg.event) { const e = R.events[sg.event - 1]; earcon.event(e.severity); speakEvent(e); spokenEv = sg.event; spokenSet.add(sg.event); }
  }
  function stopLoop() {
    if (!loop) return;
    loop = null;
    try { history.replaceState(null, '', `#/results/${rid}`); } catch { /* */ }
    paintSegs();
  }
  function paintSegs() {
    el.querySelectorAll('[data-sg]').forEach((b) => b.setAttribute('aria-pressed', String(!!loop && +b.dataset.sg === loop.k)));
    const box = el.querySelector('#segnow');
    if (!box) return;
    box.hidden = !loop;
    if (loop) box.querySelector('.txt').textContent = `${t('seg.looping')}: ${segTitle(SEGS[loop.k - 1])}`;
  }
  async function copySegLink() {
    if (!loop) return;
    const url = `${location.origin}${location.pathname}#/results/${rid}/s${loop.k}`;
    try { await navigator.clipboard.writeText(url); toast(t('seg.copied')); } catch { toast(url); }
  }

  // ------------------------------------------------------------ transport
  let speed = 0.5;
  const frameOf = () => Math.max(0, Math.min(N - 1, clock()));
  // side-by-side <-> overlay (aligned / unaligned): same <video> element, new source, same playback position
  function setView(mode) {
    if (mode === view || !VIEW_SRC[mode]?.()) return;
    const pos = vid.currentTime, resume = !vid.paused && !vid.ended;
    vid.pause();
    view = mode;
    blendOn = view !== 'side';
    vid.src = `/media/results/${VIEW_SRC[view]()}`;
    vid.addEventListener('loadedmetadata', () => { vid.currentTime = pos; if (resume) vid.play().catch(() => {}); cur = -1; }, { once: true });
    vid.addEventListener('error', () => { toast(t('results.blend_failed')); }, { once: true });
    $('#stage').classList.toggle('blend', blendOn);
    el.querySelectorAll('[data-view]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === view)));
    cur = -1;
  }
  function seekFrame(i) {
    if (speechHold) { releaseHold(); stopSpeech(); }
    if (loop && (i < loop.a || i > loop.b)) stopLoop();
    vid.pause(); vid.currentTime = (Math.max(0, Math.min(N - 1, i)) + 0.5) / fps;
    spokenEv = -1;
    spokenSet.clear();
  }
  function step(d) { stopGuide(); seekFrame(frameOf() + d); }
  function toggle() {
    stopGuide();
    if (speechHold) { releaseHold(); stopSpeech(); vid.play(); return; }   // skip the sentence, play on
    if (vid.paused) { if (vid.ended || frameOf() >= N - 1) vid.currentTime = 0; vid.play(); } else vid.pause(); }
  function setSpeed(v) { speed = v; vid.playbackRate = v; paintSpeed(); }
  function paintSpeed() { el.querySelectorAll('#speed button').forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset.v === speed))); }
  function paintPlay() { const b = el.querySelector('[data-act=play]'); if (b) b.innerHTML = vid.paused ? ICON.play : ICON.pause; }
  function setSideTab(tab) {
    if (!hasBreakdown || sideTab === tab) return;
    sideTab = tab;
    el.querySelectorAll('[data-stab]').forEach((b) => {
      const sel = b.dataset.stab === tab;
      b.setAttribute('aria-selected', String(sel));
      b.tabIndex = sel ? 0 : -1;
      b.toggleAttribute('focusgroupstart', sel);
    });
    el.querySelectorAll('.result-side [data-tab]').forEach((p) => { p.hidden = p.dataset.tab !== tab; });
  }
  function showEvent(k) {
    const e = R.events[k];
    if (!e) return;
    setSideTab('details');
    eventIdx = k;
    seekFrame(e.peak_i);
    el.querySelectorAll('.events li').forEach((li) => li.setAttribute('aria-current', String(+li.dataset.k === k)));
    el.querySelector(`.events li[data-k="${k}"]`)?.scrollIntoView({ block: 'nearest' });
  }
  function jumpEvent(d) {
    stopGuide();
    if (!R.events.length) return;
    const f = frameOf();
    const k = d > 0 ? R.events.findIndex((e) => e.peak_i > f + 1) : R.events.findLastIndex((e) => e.peak_i < f - 1);
    showEvent(k >= 0 ? k : (d > 0 ? 0 : R.events.length - 1));
  }
  function jumpPhase(k) {
    const p = (R.phases || [])[k];
    if (!p) return;
    const curRep = R.frames.rep[Math.max(0, cur)] || R.scores.best_rep || R.reps[0]?.index || 1;
    const rep = R.reps.find((r) => r.index === curRep) || R.reps[0];
    const lo = rep ? rep.start_i : 0, hi = rep ? rep.end_i : N - 1;
    for (let i = lo; i <= hi; i++) {
      const ri = R.frames.ref_i[i];
      if (ri >= p.ref_start_i && ri <= p.ref_end_i) { seekFrame(i); return; }
    }
    seekFrame(lo);
  }

  // Guided replay: approach each moment slowly, stop on it, say the correction. Only the
  // Every moment is visited in time order (at most GUIDE_MAX, the largest first, when there are very
  // many); each one reads its correction and those of the joints that differ at the same moment.
  async function startGuide() {
    if (!R.events.length) return;
    releaseHold();
    setSideTab('details');
    const token = (guide = { stop: false });
    paintGuide();
    const tour = guideTour();
    await say('replay.start');
    for (const k of tour) {
      if (token.stop) break;
      const e = R.events[k];
      eventIdx = k;
      el.querySelectorAll('.events li').forEach((li) => li.setAttribute('aria-current', String(+li.dataset.k === k)));
      vid.currentTime = Math.max(0, e.peak_i - Math.round(0.7 * fps)) / fps;
      vid.playbackRate = 0.5;
      await vid.play().catch(() => {});
      await new Promise((r) => { const chk = () => (token.stop || vid.ended || vid.paused || frameOf() >= e.peak_i ? r() : requestAnimationFrame(chk)); chk(); });
      vid.pause();
      if (token.stop) break;
      seekFrame(e.peak_i);
      earcon.event(e.severity);
      await speakEvent(e, token);
      await new Promise((r) => setTimeout(r, store.sound === 'voice' ? 900 : 2200));
    }
    // "that's all of them" would be untrue when the tour skipped smaller moments
    if (!token.stop && tour.length === R.events.length) say('replay.end');
    vid.playbackRate = speed;
    if (guide === token) stopGuide(true);
  }
  // The correction of a moment, then those of the joints that differ at the same moment ("also"),
  // which used to be shown in the list but never spoken. At most three, so playback is not drowned.
  async function speakEvent(e, token = null, interrupt = true) {
    await say(`cue.${e.id}.${e.dir}`, { interrupt });
    for (const a of (e.also || []).slice(0, 2)) {
      if (token?.stop) return;
      await say(`cue.${a.id}.${a.dir}`, { interrupt: false });
    }
  }
  function guideTour() {
    const rank = R.events.map((e, k) => ({ k, bad: e.severity === 'bad' ? 1 : 0, err: e.err || 0 }))
      .sort((a, b) => b.bad - a.bad || b.err - a.err);
    return rank.slice(0, GUIDE_MAX).map((r) => r.k).sort((a, b) => a - b);
  }
  function stopGuide(done = false) {
    if (!guide) return;
    guide.stop = true; guide = null;
    if (!done) stopSpeech();
    vid.playbackRate = speed;
    paintGuide();
  }
  // both labels in both languages share one width: the button never resizes
  function paintGuide() {
    const b = el.querySelector('[data-act=guide]');
    if (!b) return;
    const keys = guide ? ['results.guided_stop', 'results.guided'] : ['results.guided', 'results.guided_stop'];
    const all = [t(keys[0]), ...LANGS.flatMap((l) => keys.map((k) => tIn(l, k)))];
    b.innerHTML = stack(all);
    b.title = `${t(keys[0])} (G)`;
  }

  // ------------------------------------------------------------ drawing
  const tlPlot = { inv: () => 0 };
  const tlXs = R.frames.score.map((_, k) => k / fps);
  let tlCache = { canvas: null, key: '', x0: 0, x1: 1, plot: null };
  // Similarity over time: repetitions as light bands, moments of difference as tinted spans
  // numbered like the list, the playhead in the accent colour.
  function drawTimeline(i) {
    const canvas = $('#tl');
    const { g, w, h, dpr } = sizeCanvas(canvas);
    const key = `${w}x${h}@${dpr}:${i18n.lang}:${eventIdx}`;
    if (tlCache.key !== key) {
      const off = tlCache.canvas || document.createElement('canvas');
      off.width = w; off.height = h;
      const p = new Plot(off, { theme: 'paper', pad: [14, 10, 22, 34] });
      const [pt, pr, pb, pl] = p.padCss.map((v) => v * dpr);
      p.g = off.getContext('2d'); p.dpr = dpr; p.w = w; p.h = h;
      p.box = { x: pl, y: pt, w: Math.max(1, w - pl - pr), h: Math.max(1, h - pt - pb) };
      // the axis covers what was judged (the repetitions, a little margin each side), not the idle
      // lead-in and tail of the clip; the playhead pins to the edge while the video is outside it
      const T = N / fps, pad = 0.25;
      const [x0, x1] = R.reps.length
        ? [Math.max(0, R.reps[0].start_i / fps - pad), Math.min(T, (R.reps.at(-1).end_i + 1) / fps + pad)]
        : [0, T];
      p.xd = [x0, x1]; p.yd = [0, 100];
      p.g.clearRect(0, 0, w, h);
      R.reps.forEach((r) => p.band(r.start_i / fps, (r.end_i + 1) / fps, p.t.band));
      (R.unreliable || []).forEach((u) => p.hatch(u.start_i / fps, (u.end_i + 1) / fps, 'rgba(27,31,36,.12)'));
      R.events.forEach((e, k) => {
        const bad = e.severity === 'bad';
        p.band(e.start_i / fps, (e.end_i + 1) / fps, bad ? (k === eventIdx ? 'rgba(194,50,43,.26)' : 'rgba(194,50,43,.13)') : (k === eventIdx ? 'rgba(181,122,6,.28)' : 'rgba(181,122,6,.14)'));
        p.text(String(k + 1), (e.start_i + e.end_i + 1) / 2 / fps, 100, { align: 'center', base: 'bottom', dy: -1, size: 10, weight: 650, color: bad ? p.t.bad : p.t.warn });
      });
      p.axes({ yticks: [0, 50, 100], xfmt: (v) => `${num(v, v % 1 ? 1 : 0)} s` });
      p.line(tlXs, R.frames.score, { color: p.t.ink, width: 1.6 });
      tlCache = { canvas: off, key, x0, x1, plot: p };
      Object.assign(tlPlot, { inv: (x) => p.inv(x) });
    }
    g.clearRect(0, 0, w, h);
    g.drawImage(tlCache.canvas, 0, 0);
    const p = tlCache.plot;
    const xv = Math.max(tlCache.x0, Math.min(tlCache.x1, i / fps));
    const px = Math.round(p.x(xv)) + 0.5;
    g.save(); g.strokeStyle = '#1F5FBF'; g.lineWidth = 2 * dpr;
    g.beginPath(); g.moveTo(px, p.box.y); g.lineTo(px, p.box.y + p.box.h); g.stroke(); g.restore();
  }

  function drawOverlay(i) {
    const canvas = $('#ov');
    const { g, w, h, dpr } = sizeCanvas(canvas);
    g.clearRect(0, 0, w, h);
    if (blendOn) { $('#callout').hidden = true; return; }   // the overlay video has skeletons and the cue burned in
    if (!ov) return;
    const [pw, ph] = ov.panel;
    // the <video> is letterboxed inside the box (object-fit: contain); map onto the same rectangle
    const k = Math.min(w / (2 * pw), h / ph), ox = (w - 2 * pw * k) / 2, oy = (h - ph * k) / 2;
    const rp = pts(ov.ref[i]), up = pts(ov.user[i]);
    const toL = (q) => q && q.map(([x, y, c]) => [ox + x * k, oy + y * k, c]);
    const toR = (q) => q && q.map(([x, y, c]) => [ox + (pw + x) * k, oy + y * k, c]);
    const L = toL(rp), Rr = toR(up);
    const status = R.frames.status[i] || {};
    const sc = dpr * Math.max(0.8, w / dpr / 1100);
    if (store.layers.ghost && rp && up) {
      const gp = ghost(rp, up, R.mirrored);
      if (gp) skeleton(g, toR(gp), { color: C.ref, width: 5, alpha: 0.45, joints: false, scale: sc });
    }
    if (store.layers.skeleton) {
      skeleton(g, L, { color: C.ref, width: 3, scale: sc });
      skeleton(g, Rr, { color: C.you, width: 3, scale: sc, status });
    }
    // Basketball flight (classical IP + pose fusion). Geometry is in source pixels and drawn through
    // this frame's crop (xf), so the trail stays put while the crop moves; clipped to each panel.
    if (store.layers.ball && (ov.xf_ref || ov.xf_user)) {
      const ri = R.frames.ref_i;
      let held = 0;  // DTW holds the reference on one frame: a still ball there would hang in mid-air
      while (i - held > 0 && ri[i - held - 1] === ri[i]) held++;
      drawFlight(g, R.ball?.ref, ov.xf_ref?.[i], ri[i], held <= Math.round(0.15 * fps), ox, C.ref);
      drawFlight(g, R.ball?.user, ov.xf_user?.[i], i, true, ox + pw * k, C.you);
    }
    function drawFlight(g, b, xf, curIdx, live, panelX, color) {
      if (!b?.arc?.length || !xf || curIdx < b.release_frame) return;
      const [cx, cy, s] = xf;
      const P = (x, y) => [panelX + (x - cx) * s * k, oy + (y - cy) * s * k];
      g.save();
      g.beginPath(); g.rect(panelX, oy, pw * k, ph * k); g.clip();
      g.lineCap = 'round'; g.lineJoin = 'round';
      // fitted parabola up to now: thin line over a dark halo
      const fit = b.arc.filter(([f]) => f <= curIdx).map(([, x, y]) => P(x, y));
      if (fit.length >= 2) {
        for (const [st, lw] of [[C.halo, 4], [color, 1.75]]) {
          g.strokeStyle = st; g.lineWidth = lw * sc;
          g.beginPath(); fit.forEach(([x, y], m) => (m ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke();
        }
      }
      // measured ball centres
      for (const [f, x, y] of b.track) {
        if (f > curIdx) break;
        const [px, py] = P(x, y);
        g.fillStyle = C.halo; g.beginPath(); g.arc(px, py, 4.5 * sc, 0, 7); g.fill();
        g.fillStyle = color; g.beginPath(); g.arc(px, py, 3 * sc, 0, 7); g.fill();
      }
      // the ball now: one radius for the whole flight, so the ring does not pulse
      const now = live && curIdx <= b.end_frame && b.track.find(([f]) => f === curIdx);
      if (now) {
        const [px, py] = P(now[1], now[2]), rr = Math.max(5 * sc, b.r * s * k);
        g.strokeStyle = C.halo; g.lineWidth = 5 * sc; g.beginPath(); g.arc(px, py, rr, 0, 7); g.stroke();
        g.strokeStyle = color; g.lineWidth = 2.5 * sc; g.beginPath(); g.arc(px, py, rr, 0, 7); g.stroke();
      }
      // release angle at the release point: horizontal guide (in the throw direction) and launch tangent
      const B = P(b.arc[0][1], b.arc[0][2]);
      const [vx, vy] = b.launch, n = Math.hypot(vx, vy) || 1, dir = vx < 0 ? -1 : 1, L = 46 * sc;
      const A = [B[0] + dir * L, B[1]], T = [B[0] + vx / n * L, B[1] + vy / n * L];
      g.strokeStyle = C.halo; g.lineWidth = 4 * sc;
      g.beginPath(); g.moveTo(...A); g.lineTo(...B); g.lineTo(...T); g.stroke();
      g.strokeStyle = color; g.lineWidth = 1.75 * sc;
      g.setLineDash([4 * sc, 4 * sc]); g.beginPath(); g.moveTo(...B); g.lineTo(...A); g.stroke();
      g.setLineDash([]); g.beginPath(); g.moveTo(...B); g.lineTo(...T); g.stroke();
      g.restore();
      angleArc(g, A, B, T, `${int(b.release_angle_deg)}°`, { color, scale: sc });
    }
    // the current moment of difference, if the playhead is inside one; where moments overlap, the one
    // whose peak is nearest (the one just jumped to from the list)
    const ev = R.events.filter((e) => i >= e.start_i && i <= e.end_i)
      .reduce((a, e) => (!a || Math.abs(e.peak_i - i) < Math.abs(a.peak_i - i) ? e : a), null);
    const off = Object.entries(status).filter(([, s]) => s !== 'o').map(([id]) => id);
    if (store.layers.angles && up) {
      const ids = new Set(ev ? [ev.id, ...ev.also.map((a) => a.id)] : off);
      for (const id of ids) {
        const f = feats[id];
        if (!f) continue;
        const refId = R.mirrored ? swap(id) : id;
        const uVal = angleOf(Rr, f), rVal = L ? angleOf(L, feats[refId]) : null;
        const col = status[id] === 'b' ? C.bad : status[id] === 'w' ? C.warn : C.ink;
        if (uVal != null) arcFor(g, Rr, f, `${int(uVal)}°`, col, sc);
        if (rVal != null) arcFor(g, L, feats[refId], `${int(rVal)}°`, C.ref, sc);
      }
    }
    const co = $('#callout');
    if (ev && up) {
      const f = feats[ev.id];
      // form checks (stance width, ...) have no joint angle to rotate: only angle moments get the arrow
      if (f && (i === ev.peak_i || vid.paused)) correction(g, Rr, f, ev.ref, { scale: sc });
      co.hidden = false;
      co.className = `callout ${ev.severity}`;
      co.innerHTML = `<span class="mk ${ev.severity}">${R.events.indexOf(ev) + 1}</span><span class="txt"><b>${cueText(ev.id, ev.dir)}</b>${pair(ev.user, ev.ref, ev.unit)}</span>`;
    } else co.hidden = true;
  }
  function arcFor(g, P, f, text, color, sc) {
    if (f.kind === 'lean') return leanMark(g, P, text, { color, scale: sc });
    const [a, b, c] = f.points.map((ix) => P[ix]);
    angleArc(g, a, b, c, text, { color, scale: sc });
  }

  function tick() {
    raf = requestAnimationFrame(tick);
    if (!vid || vid.readyState < 1) return;
    const i = frameOf();
    if (i === cur && vid.paused) return;
    if (loop && !vid.paused && (i >= loop.b || i < loop.a)) {   // segment on repeat
      vid.currentTime = (loop.a + 0.5) / fps;   // the correction was read once when the loop started
      return;
    }
    // spoken warning: during ordinary playback, read each error moment's correction once as the
    // playhead enters it (the guided replay speaks for itself)
    // With speech on, the video pauses on the moment's peak frame until the correction (and those of
    // the joints differing at the same moment) has been read, then plays on: a short clip used to end
    // before half the sentences were spoken. Play / Space during the pause skips the sentence.
    if (!vid.paused && !guide && !speechHold) {
      // every moment once, even where a long one (a lasting fault) overlaps the next ones
      if (i < lastTick && !loop) spokenSet.clear();   // a new pass (not a segment on repeat)
      const ev = R.events.find((e) => i >= e.start_i && i <= e.end_i && !spokenSet.has(e.index));
      if (ev) {
        spokenSet.add(ev.index);
        spokenEv = ev.index;
        earcon.event(ev.severity);
        if (store.sound === 'voice') {
          const hold = (speechHold = { stop: false });
          vid.pause();
          vid.currentTime = (ev.peak_i + 0.5) / fps;
          speakEvent(ev, hold).then(() => new Promise((r) => setTimeout(r, 250))).then(() => {
            if (speechHold !== hold || hold.stop) return;
            speechHold = null;
            vid.play().catch(() => {});
          });
        }
      }
    }
    lastTick = i;
    cur = i;
    drawOverlay(i);
    drawTimeline(i);
    const sc = R.frames.score[i];
    const repNow = R.frames.rep[i];
    $('#cap').innerHTML = `<span>${num(i / fps, 2)} s</span><b>${repNow && sc != null ? num(sc, 1) : '–'}</b>`;
    el.querySelectorAll('[data-rep-row]').forEach((li) => li.setAttribute('aria-current', String(+li.dataset.repRow === repNow)));
  }

  render();
  // open on the first moment of difference: the most informative still for an audience
  const segOpen = /^s(\d+)$/.exec(segArg || ''), frameOpen = /^f(\d+)$/.exec(segArg || '');
  const jumpFirst = () => {
    if (segOpen && SEGS[+segOpen[1] - 1]) playSegment(+segOpen[1]);
    else if (frameOpen) seekFrame(+frameOpen[1]);
    else if (R.events.length) showEvent(0); else seekFrame(0);
  };
  if (vid.readyState >= 2) jumpFirst(); else vid.addEventListener('loadeddata', jumpFirst, { once: true });
  window.addEventListener('resize', onResize);
  function onResize() { cur = -1; }
  raf = requestAnimationFrame(tick);
  const sayTimer = (R.scores.verdict && R.scores.verdict !== 'none')
    ? setTimeout(() => say('score.' + Math.round(R.scores.overall)).then(() => say('verdict.' + R.scores.verdict, { interrupt: false }))
      .then(() => (R.match && !R.match.ok && R.match.reasons.includes('low_similarity') ? say('match.low', { interrupt: false }) : null)), 400)
    : null;

  return {
    unmount() { clearTimeout(sayTimer); cancelAnimationFrame(raf); fit.disconnect(); stopGuide(); vid?.pause(); window.removeEventListener('resize', onResize); },
    onLang() { render(); cur = -1; },
    onKey(e) {
      const k = e.key;
      if (k === ' ') { e.preventDefault(); toggle(); }
      else if (k === 'ArrowLeft') { e.preventDefault(); step(e.shiftKey ? -10 : -1); }
      else if (k === 'ArrowRight') { e.preventDefault(); step(e.shiftKey ? 10 : 1); }
      else if (k.toLowerCase() === 'n') jumpEvent(1);
      else if (k.toLowerCase() === 'p') jumpEvent(-1);
      else if (k.toLowerCase() === 'g') (guide ? stopGuide() : startGuide());
      else if (k.toLowerCase() === 'r') { if (loop) stopLoop(); else { const sg = segAt(frameOf()); if (sg) playSegment(sg.index); } }
      else if (k.toLowerCase() === 'v') { const vs = views(); if (vs.length > 1) setView(vs[(vs.indexOf(view) + 1) % vs.length]); }
    },
  };
}
