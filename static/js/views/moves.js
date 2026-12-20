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
const safeUrl = (u) => {
  if (!u) return null;  // no URL (our own recordings): String(null) would make a link to /null
  try {
    const parsed = new URL(String(u), location.origin);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.href : null;
  } catch { return null; }
};

export async function mount(root, [mid], signal) {
  const el = document.createElement('section');
  el.className = 'view view-moves';
  root.appendChild(el);
  // the reference video plays as soon as a move is chosen; its skeleton (motions[id]) is drawn on top
  // once the server has prepared it, which on a first start can take a while
  const motions = {};
  let moves = [], video = null, videoFor = null, nextVideo = null, clock = null, clockFor = null, raf = 0, history = [], readyTimer = 0;
  const stale = () => signal?.aborted || !el.isConnected;
  const cleanup = () => { clearTimeout(readyTimer); cancelAnimationFrame(raf); video?.pause(); nextVideo?.pause(); video = null; nextVideo = null; };
  signal?.addEventListener('abort', cleanup, { once: true });

  const isPending = (m) => m.available && !m.ready && !m.error;
  const status = (x) => (x.error ? t('moves.failed') : !x.available ? t('moves.missing_short')
    : t('moves.preparing') + (x.progress != null ? ` ${Math.round(x.progress * 100)} %` : ''));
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
    const sig = (list) => JSON.stringify(list.map((x) => [x.id, x.ready, x.available, x.error, x.attempts.length]));
    const before = sig(moves);
    moves = await get('/api/moves');
    if (stale()) return;
    const curM = current();
    if (curM?.ready && !motions[curM.id]) await select(curM.id);
    else if (sig(moves) !== before) render();   // redraw only when a reference became ready or failed
    else {   // only the progress changed: update its text, nothing else
      el.querySelectorAll('[data-status]').forEach((s) => {
        const x = moves.find((y) => y.id === s.dataset.status);
        if (x && !x.ready) s.textContent = status(x);
      });
    }
    if (!stale() && moves.some(isPending)) readyTimer = setTimeout(refreshReady, 1500);
  }

  function showAspect() {   // the box takes the shape of the subject crop once the skeleton is known
    const box = el.querySelector('.move-video');
    const mo = motions[videoFor];
    if (box && mo) box.style.aspectRatio = `${mo.crop[2]} / ${mo.crop[3]}`;
  }
  function loadVideo(m) {
    const id = m.id;
    nextVideo?.pause();
    const cand = Object.assign(document.createElement('video'), {
      muted: true, loop: true, playsInline: true, preload: 'auto',
      src: `/media/moves/${id}/${encodeURIComponent(m.reference || 'reference.mp4')}`,
    });
    cand.dataset.move = id;
    nextVideo = cand;
    const activate = () => {
      if (stale() || nextVideo !== cand || store.move !== id) { cand.pause(); return; }
      video?.pause();
      video = cand;
      videoFor = id;
      nextVideo = null;
      showAspect();
    };
    if (cand.readyState >= 2) activate();
    else cand.addEventListener('loadeddata', activate, { once: true });
    cand.play().catch(() => {});
  }

  async function select(id) {
    if (stale()) return;
    set({ move: id });
    history = [];
    render();
    const m = current();
    if (m?.available && !m.error && videoFor !== id && nextVideo?.dataset.move !== id) loadVideo(m);
    if (m && isPending(m)) post(`/api/moves/${id}/prepare`).catch(() => {});   // the move on screen goes first
    if (m?.ready && !motions[id]) {
      const mo = await get(`/api/moves/${id}/motion`);
      if (stale()) return;
      motions[id] = mo;
      if (store.move !== id) return;
      showAspect();
      render();
    }
    const hist = await get(`/api/results?move=${encodeURIComponent(id)}`).catch(() => []);
    if (stale() || store.move !== id) return;
    history = hist;
    render();
  }
  const current = () => moves.find((m) => m.id === store.move);

  const ICON = {
    dist: '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M2 10h16M5 7l-3 3 3 3M15 7l3 3-3 3"/></svg>',
    body: '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="10" cy="3.6" r="1.8"/><path d="M10 6.5v6M10 8l-4 2.5M10 8l4 2.5M10 12.5l-3 5.5M10 12.5l3 5.5"/><path d="M1.5 1.5v3M1.5 1.5h3M18.5 1.5v3M18.5 1.5h-3M1.5 18.5v-3M1.5 18.5h3M18.5 18.5v-3M18.5 18.5h-3"/></svg>',
    reps: '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2.5l2.5 2.5L14 7.5"/><path d="M3.5 9.5V8a3 3 0 013-3h10"/><path d="M6 17.5L3.5 15 6 12.5"/><path d="M16.5 10.5V12a3 3 0 01-3 3h-10"/></svg>',
    plus: '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M10 4v12M4 10h12"/></svg>',
  };
  const media = (mid, a) => (a.kind === 'upload' ? `/media/uploads/${mid}/${encodeURIComponent(a.name)}` : `/media/moves/${mid}/${a.id.slice('bundled:'.length)}`);
  // the reference box takes the shape of the clip's subject crop: no letterbox bars
  const aspect = (x) => (motions[x.id] && videoFor === x.id ? `aspect-ratio:${motions[x.id].crop[2]} / ${motions[x.id].crop[3]}` : '');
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
    const keepCanvas = el.querySelector('.move-video canvas');
    // scroll positions survive a redraw (same move): the list, the side column, the attempt row, results
    const SCROLLERS = ['.move-nav', '.move-side', 'ul.attempts', 'ul.history'];
    const sameMove = el.dataset.move === m.id;
    const kept = sameMove ? SCROLLERS.map((q) => { const x = el.querySelector(q); return x ? [x.scrollTop, x.scrollLeft] : null; }) : [];
    el.dataset.move = m.id;
    const time =(s) => new Date(s * 1000).toLocaleString(i18n.lang, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
    const off = m.ready ? '' : 'disabled';
    el.innerHTML = `
      <nav class="panel move-nav" aria-label="${t('moves.title')}">
        <div class="panel-h"><h2>${t('moves.title')}</h2>
          <label class="btn small up" title="${t('moves.add_ref_hint')}">${ICON.plus}<span id="newRefState">${fx('moves.add_ref')}</span><input type="file" accept="video/*" id="newRefInput"></label>
        </div>
        <ul>${moves.map((x) => `
          <li><button data-id="${x.id}" aria-pressed="${x.id === m.id}">
            <span class="th">${x.available && !x.error ? `<img loading="lazy" alt="" src="/api/moves/${x.id}/thumb.jpg">` : ''}</span>
            <span class="tx"><span class="nm">${esc(local(x.name))}</span>
              ${x.ready ? `<span class="mt">${num(x.duration, 1)} s, ${t(x.attempts.length === 1 ? 'moves.n_attempts_one' : 'moves.n_attempts', { n: x.attempts.length })}</span>`
                : `<span class="mt" data-status="${x.id}">${status(x)}</span>`}</span>
          </button></li>`).join('')}
        </ul>
      </nav>
      <div class="move-main">
        <figure class="move-figure">
          <div class="video move-video" style="${aspect(m)}"><canvas></canvas><span class="tag"><span class="swatch ref"></span>${t('legend.ref')}</span>
            <div class="msg">${m.available && !m.error ? '' : status(m)}</div>
            <div class="move-video-foot">
              ${m.ready ? `<span>${t('moves.meta', { dur: num(m.duration, 1), frames: int(m.frames), fps: num(m.fps, 0) })}</span>`
                : isPending(m) ? `<span data-status="${m.id}">${status(m)}</span>` : ''}
              ${m.credit?.text ? `<span class="credit">${esc(local(m.credit.text))}${safeUrl(m.credit.url) ? `, <a href="${esc(safeUrl(m.credit.url))}" target="_blank" rel="noopener">${t('moves.license')}</a>` : ''}</span>` : ''}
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
              <li>${ICON.reps}<span>${t(+store.reps === 1 ? 'moves.reps_one' : 'moves.reps', { n: store.reps })}</span></li>
            </ul>
          </section>
          <section>
            <div class="sec-row"><h2 class="sec-h">${t('moves.attempts')}</h2>
              <label class="btn small up ${m.ready ? '' : 'off'}">${ICON.plus}<span id="upState">${fx('moves.upload')}</span><input type="file" accept="video/*" id="upInput" ${off}></label></div>
            <ul class="attempts">${m.attempts.map((a) => `
              <li><button class="att" data-analyze="${a.id}" data-src="${esc(media(m.id, a))}" ${off} title="${esc(local(a.note) || '')}">
                <span class="thumb"><img loading="lazy" alt="" src="/api/moves/${m.id}/thumb.jpg?attempt=${encodeURIComponent(a.id)}"><span class="go">${fx('moves.analyze')}</span></span>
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
    if (keepCanvas) el.querySelector('.move-video canvas')?.replaceWith(keepCanvas);
    SCROLLERS.forEach((q, k) => { const x = el.querySelector(q); if (x && kept[k]) [x.scrollTop, x.scrollLeft] = kept[k]; });
    // the attempt row scrolls sideways: let the mouse wheel do that while pointing at it
    const row = el.querySelector('ul.attempts');
    row?.addEventListener('wheel', (e) => {
      if (e.ctrlKey || Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
      const max = row.scrollWidth - row.clientWidth;
      const next = Math.max(0, Math.min(max, row.scrollLeft + e.deltaY));
      if (max <= 0 || next === row.scrollLeft) return;   // nothing to scroll: the column scrolls instead
      e.preventDefault();
      row.scrollLeft = next;
    }, { passive: false });

    el.querySelectorAll('[data-id]').forEach((b) => b.addEventListener('click', () => select(b.dataset.id)));
    el.querySelector('[data-act=live]')?.addEventListener('click', () => go('perform', m.id));
    el.querySelectorAll('[data-analyze]').forEach((b) => {
      b.addEventListener('click', () => analyze(m.id, b.dataset.analyze));
      let preview = null;
      // lazily mount a hover preview <video> over the cached <img> thumbnail so idle cards use zero decoders
      b.addEventListener('pointerenter', (e) => {
        if (e.pointerType !== 'mouse' || preview) return;
        const thumb = b.querySelector('.thumb');
        const v = Object.assign(document.createElement('video'), { muted: true, loop: true, playsInline: true, src: b.dataset.src });
        v.style.opacity = '0';
        v.addEventListener('loadeddata', () => { v.style.opacity = '1'; }, { once: true });
        thumb.insertBefore(v, thumb.querySelector('.go'));
        preview = v;
        v.play().catch(() => {});
      });
      b.addEventListener('pointerleave', () => {
        if (!preview) return;
        preview.pause();
        preview.removeAttribute('src');
        preview.load();
        preview.remove();
        preview = null;
      });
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
      const { job } = await post('/api/analyze', { move: id, attempt, strictness: store.strictness, lang: store.lang });
      const rid = await runJob(el, job);
      if (rid) { set({ result: rid }); go('results', rid); }
    } catch (e) { toast(errorText(e)); }
  }

  // The reference loops inside its 3:4 subject crop with the detected skeleton on top.
  function frame() {
    raf = requestAnimationFrame(frame);
    const canvas = el.querySelector('.move-video canvas');
    if (!canvas || !video || video.readyState < 2) return;
    const { g, w, h, dpr } = sizeCanvas(canvas);
    g.fillStyle = C.plate; g.fillRect(0, 0, w, h);
    const mo = motions[videoFor];
    if (!mo) {   // skeleton still being prepared: the whole clip, without it
      fit(g, video, 0, 0, video.videoWidth, video.videoHeight, 0, 0, w, h);
      return;
    }
    if (clockFor !== video) { clock = frameClock(video, mo.fps); clockFor = video; }
    const [cx, cy, cw, ch] = mo.crop;
    const f = fit(g, video, cx, cy, cw, ch, 0, 0, w, h);
    const fi = Math.min(mo.frames - 1, clock());
    const p = pts(mo.kpts[fi]);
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
