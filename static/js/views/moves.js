// Step 1: choose a movement. The reference clip loops with its detected skeleton drawn on top;
// from here the movement is tried live or a recorded attempt is analyzed.
import { t, fx, num, int, joint, errorText, i18n } from '../i18n.js';
import { get, post, del, upload } from '../api.js';
import { set, store } from '../store.js';
import { go, toast } from '../main.js';
import { runJob } from './analyzing.js';
import { C, anchorPoint, fit, frameClock, pts, ring, sizeCanvas, skeleton } from '../draw.js';

const local = (o) => (o && typeof o === 'object' ? o[i18n.lang] || o.en : o);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

export async function mount(root, [mid], signal) {
  const el = document.createElement('section');
  el.className = 'view view-moves';
  root.appendChild(el);
  let moves = [], motion = null, motionFor = null, video = null, clock = null, raf = 0, history = [], readyTimer = 0;
  const stale = () => signal?.aborted || !el.isConnected;
  const cleanup = () => { clearTimeout(readyTimer); cancelAnimationFrame(raf); video?.pause(); video = null; };
  signal?.addEventListener('abort', cleanup, { once: true });

  const isPending = (m) => m.available && !m.ready && !m.error;
  async function load() {
    moves = await get('/api/moves');
    if (stale()) return;
    if (!moves.length) { el.innerHTML = `<div class="empty">${t('moves.missing')}</div>`; return; }
    const pick = moves.find((m) => m.id === (mid || store.move)) || moves[0];
    await select(pick.id);
    if (!stale() && moves.some(isPending)) readyTimer = setTimeout(refreshReady, 1500);
  }
  async function refreshReady() {
    if (stale()) return;
    moves = await get('/api/moves');
    if (stale()) return;
    const curM = current();
    if (curM?.ready && motionFor !== curM.id) await select(curM.id);
    else render();
    if (!stale() && moves.some(isPending)) readyTimer = setTimeout(refreshReady, 1500);
  }

  async function select(id) {
    if (stale()) return;
    set({ move: id });
    history = [];
    render();
    const m = current();
    if (m?.ready && motionFor !== id) {
      const mo = await get(`/api/moves/${id}/motion`);
      if (stale() || store.move !== id) return;
      motion = mo;
      motionFor = id;
      video?.pause();
      video = Object.assign(document.createElement('video'), { muted: true, loop: true, playsInline: true, src: `/media/moves/${id}/${encodeURIComponent(m.reference || 'reference.mp4')}` });
      clock = frameClock(video, motion.fps);
      video.play().catch(() => {});
      render();
    }
    const hist = await get(`/api/results?move=${encodeURIComponent(id)}`).catch(() => []);
    if (stale() || store.move !== id) return;
    history = hist;
    render();
  }
  const current = () => moves.find((m) => m.id === store.move);

  const ICON = {
    dist: '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M2 10h16M5 7l-3 3 3 3M15 7l3 3-3 3"/></svg>',
    body: '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="10" cy="3.6" r="1.8"/><path d="M10 6.5v6M10 8l-4 2.5M10 8l4 2.5M10 12.5l-3 5.5M10 12.5l3 5.5"/><path d="M1.5 1.5v3M1.5 1.5h3M18.5 1.5v3M18.5 1.5h-3M1.5 18.5v-3M1.5 18.5h3M18.5 18.5v-3M18.5 18.5h-3"/></svg>',
    reps: '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2.5l2.5 2.5L14 7.5"/><path d="M3.5 9.5V8a3 3 0 013-3h10"/><path d="M6 17.5L3.5 15 6 12.5"/><path d="M16.5 10.5V12a3 3 0 01-3 3h-10"/></svg>',
    plus: '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M10 4v12M4 10h12"/></svg>',
  };
  const media = (mid, a) => (a.kind === 'upload' ? `/media/uploads/${mid}/${encodeURIComponent(a.name)}` : `/media/moves/${mid}/${a.id.slice('bundled:'.length)}`);
  // the reference box takes the shape of the clip's subject crop: no letterbox bars
  const aspect = (x) => (motion && motionFor === x.id ? `aspect-ratio:${motion.crop[2]} / ${motion.crop[3]}` : '');
  const attemptName = (a) => esc(local(a.label) || a.name);
  // a result points at its attempt video by file name: show the attempt's own label
  function resultName(m, h) {
    if (h.source === 'live') return t('results.source.live');
    const a = m.attempts.find((x) => (x.kind === 'upload' ? x.name : x.id.split('/').pop()) === h.user);
    return a ? attemptName(a) : t('results.source.' + (h.source || 'video'));
  }

  function render() {
    const m = current();
    if (!m) return;
    const status = (x) => (x.error ? t('moves.failed') : x.available ? t('moves.preparing') : t('moves.missing_short'));
    const time = (s) => new Date(s * 1000).toLocaleString(i18n.lang, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
    const off = m.ready ? '' : 'disabled';
    el.innerHTML = `
      <nav class="panel move-nav" aria-label="${t('moves.title')}">
        <div class="panel-h"><h2>${t('moves.title')}</h2>
          <label class="btn small up" title="${t('moves.add_ref_hint')}">${ICON.plus}<span id="newRefState">${fx('moves.add_ref')}</span><input type="file" accept="video/*" id="newRefInput"></label>
        </div>
        <ul>${moves.map((x) => `
          <li><button data-id="${x.id}" aria-pressed="${x.id === m.id}">
            <span class="th">${x.ready ? `<video muted playsinline preload="metadata" src="/media/moves/${x.id}/${encodeURIComponent(x.reference || 'reference.mp4')}#t=1"></video>` : ''}</span>
            <span class="tx"><span class="nm">${esc(local(x.name))}</span>
              <span class="mt">${x.ready ? `${num(x.duration, 1)} s, ${t(x.attempts.length === 1 ? 'moves.n_attempts_one' : 'moves.n_attempts', { n: x.attempts.length })}` : status(x)}</span></span>
          </button></li>`).join('')}
        </ul>
      </nav>
      <div class="move-main">
        <figure class="move-figure">
          <div class="video move-video" style="${aspect(m)}"><canvas></canvas><span class="tag"><span class="swatch ref"></span>${t('legend.ref')}</span>
            <div class="msg">${m.ready ? '' : status(m)}</div>
            <div class="move-video-foot">
              ${m.ready ? `<span>${t('moves.meta', { dur: num(m.duration, 1), frames: int(m.frames), fps: num(m.fps, 0) })}</span>` : ''}
              ${m.credit?.text ? `<span class="credit">${esc(local(m.credit.text))}${m.credit.url ? `, <a href="${m.credit.url}" target="_blank" rel="noopener">${t('moves.license')}</a>` : ''}</span>` : ''}
            </div></div>
        </figure>
        <div class="move-side">
          <header class="move-head">
            <h1>${esc(local(m.name))}</h1>
            ${m.key_joints?.length ? `<p class="key-joints"><i class="ring-mark" aria-hidden="true"></i><span class="k">${t('moves.key_joints')}</span>
              <span>${m.key_joints.map((j) => esc(joint(j))).join(', ')}</span></p>` : ''}
          </header>
          <section class="start-box">
            <button class="btn primary large" data-act="live" ${off}>${fx('moves.live')}<kbd>Space</kbd></button>
            <ul class="setup">
              <li>${ICON.dist}<span>${num(2.5, 1)}–3 m</span></li>
              <li>${ICON.body}<span>${t('moves.body')}</span></li>
              <li>${ICON.reps}<span>${t('moves.reps', { n: store.reps })}</span></li>
            </ul>
          </section>
          <section>
            <div class="sec-row"><h2 class="sec-h">${t('moves.attempts')}</h2>
              <label class="btn small up ${m.ready ? '' : 'off'}">${ICON.plus}<span id="upState">${fx('moves.upload')}</span><input type="file" accept="video/*" id="upInput" ${off}></label></div>
            <ul class="attempts">${m.attempts.map((a) => `
              <li><button class="att" data-analyze="${a.id}" ${off} title="${esc(local(a.note) || '')}">
                <span class="thumb"><video muted loop playsinline preload="metadata" src="${media(m.id, a)}#t=1.2"></video><span class="go">${fx('moves.analyze')}</span></span>
                <span class="cap"><span>${attemptName(a)}</span></span>
              </button></li>`).join('')}
            </ul>
          </section>
          ${history.length ? `
          <section class="hist">
            <h2 class="sec-h">${t('moves.history')}</h2>
            <ul class="history">${history.slice(0, 30).map((h) => `
              <li><button class="hist-open" data-result="${h.id}">
                <span class="score">${num(h.scores.overall, 0)}</span>
                <span class="badge ${verdictClass(h.scores.verdict)}">${fx('verdict.short.' + h.scores.verdict)}</span>
                <span class="nm">${resultName(m, h)}</span>
                <span class="when">${time(h.created)}</span>
              </button><button class="hist-del" data-del-result="${h.id}" title="${t('moves.delete_result')}" aria-label="${t('moves.delete_result')}">×</button></li>`).join('')}
            </ul>
          </section>` : ''}
        </div>
      </div>`;

    el.querySelectorAll('[data-id]').forEach((b) => b.addEventListener('click', () => select(b.dataset.id)));
    el.querySelector('[data-act=live]')?.addEventListener('click', () => go('perform', m.id));
    el.querySelectorAll('[data-analyze]').forEach((b) => {
      b.addEventListener('click', () => analyze(m.id, b.dataset.analyze));
      const v = b.querySelector('video');   // the clip plays while pointed at: the footage tells what differs
      b.addEventListener('pointerenter', () => v.play().catch(() => {}));
      b.addEventListener('pointerleave', () => { v.pause(); v.currentTime = 1.2; });
    });
    el.querySelectorAll('[data-result]').forEach((b) => b.addEventListener('click', () => { set({ result: b.dataset.result }); go('results', b.dataset.result); }));
    el.querySelectorAll('[data-del-result]').forEach((b) => b.addEventListener('click', async () => {
      const id = b.dataset.delResult;
      try {
        await del(`/api/results/${id}`);
        if (stale()) return;
        history = history.filter((x) => x.id !== id);
        if (store.result === id) set({ result: null });
        render();
      } catch (e) { toast(errorText(e)); }
    }));
    el.querySelector('#upInput')?.addEventListener('change', (e) => doUpload(m.id, e.target.files[0]));
    el.querySelector('#newRefInput')?.addEventListener('change', (e) => doAddRef(e.target.files[0]));
  }

  async function doAddRef(file) {
    if (!file) return;
    const st = el.querySelector('#newRefState');
    try {
      const created = await upload('/api/moves/custom', file, (p) => { if (st) st.textContent = `${Math.round(p * 100)} %`; });
      if (stale()) return;
      moves = await get('/api/moves');
      if (stale()) return;
      await select(created.id);
      clearTimeout(readyTimer);
      readyTimer = setTimeout(refreshReady, 1200);
    } catch (e) { toast(errorText(e)); render(); }
  }

  async function doUpload(id, file) {
    if (!file) return;
    const st = el.querySelector('#upState');
    try {
      const r = await upload(`/api/moves/${id}/upload`, file, (p) => { st.textContent = `${Math.round(p * 100)} %`; });
      moves = await get('/api/moves');
      await analyze(id, r.id);
    } catch (e) { toast(errorText(e)); render(); }
  }

  async function analyze(id, attempt) {
    try {
      const { job } = await post('/api/analyze', { move: id, attempt, strictness: store.strictness });
      const rid = await runJob(el, job);
      if (rid) { set({ result: rid }); go('results', rid); }
    } catch (e) { toast(errorText(e)); }
  }

  // The reference loops inside its 3:4 subject crop with the detected skeleton on top.
  function frame() {
    raf = requestAnimationFrame(frame);
    const canvas = el.querySelector('.move-video canvas');
    if (!canvas || !motion || motionFor !== store.move || !video || video.readyState < 2) return;
    const { g, w, h, dpr } = sizeCanvas(canvas);
    g.fillStyle = C.plate; g.fillRect(0, 0, w, h);
    const [cx, cy, cw, ch] = motion.crop;
    const f = fit(g, video, cx, cy, cw, ch, 0, 0, w, h);
    const fi = Math.min(motion.frames - 1, clock());
    const p = pts(motion.kpts[fi]);
    if (!p) return;
    const q = p.map(([x, y, c]) => [...f.map(x, y), c]);
    skeleton(g, q, { color: C.ref, width: 2.5, scale: dpr });
    // the deciding joints wear a ring, the same mark as in the list next to the video
    for (const id of current()?.key_joints || []) {
      const a = anchorPoint(q, id);
      if (a) ring(g, a, '#fff', 9, dpr);
    }
  }

  raf = requestAnimationFrame(frame);
  await load();

  return {
    unmount() { signal?.removeEventListener('abort', cleanup); cleanup(); },
    onLang() { render(); },
    onKey(e) {
      if (e.key === ' ') { e.preventDefault(); const m = current(); if (m?.ready) go('perform', m.id); }
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        const k = moves.findIndex((m) => m.id === store.move) + (e.key === 'ArrowDown' ? 1 : -1);
        if (moves[k]) select(moves[k].id);
      }
    },
  };
}

export const verdictClass = (v) => ({ excellent: 'ok', good: 'ok', fair: 'warn', poor: 'bad' }[v] || 'warn');
