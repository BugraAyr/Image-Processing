// Step 2: try it live. The browser owns the camera and plays the reference; each camera frame
// goes to the server, which returns keypoints, per-joint comparison and debounced cues.
import { t, fx, num, int, joint, cue as cueText, errorText } from '../i18n.js';
import { get, post, postBlob, getConfig } from '../api.js';
import { onChange, set, store } from '../store.js';
import { go, toast } from '../main.js';
import { runJob } from './analyzing.js';
import { earcon, preload, say, toneStart, toneStop, toneUpdate, unlock } from '../audio.js';
import { C, correction, fit, frameClock, ghost, pts, sizeCanvas, skeleton } from '../draw.js';

const SEND_W = 640;
const GAP_SEC = 1.6;

export async function mount(root, [mid], signal) {
  mid = mid || store.move;
  const el = document.createElement('section');
  el.className = 'view view-perform';
  root.appendChild(el);
  el.innerHTML = `
    <div class="video" id="refPlate">
      <canvas></canvas><span class="tag"><span class="swatch ref"></span><span data-k="perform.ref"></span></span>
      <span class="meta" id="refMeta"></span>
    </div>
    <div class="video" id="camPlate">
      <canvas></canvas><span class="tag"><span class="swatch you"></span><span data-k="perform.you"></span></span>
      <span class="phase-pill" id="phasePill" hidden></span>
      <button class="cam-toggle" id="ghostBtn" type="button" aria-pressed="false"></button>
      <div class="msg" id="camMsg"></div>
      <div class="countdown" id="countdown" hidden></div>
      <span class="meta" id="camMeta"></span>
    </div>
    <div class="cue-bar" id="cueBar"><span class="dot"></span><div class="cue" id="cue"></div></div>
    <aside class="live-side">
      <section class="panel live-score">
        <h3 data-k="perform.score"></h3>
        <div class="big"><span id="score">–</span><small>/ 100</small></div>
      </section>
      <section class="panel">
        <div class="panel-h"><h2 data-k="perform.joints"></h2><span class="muted" id="tolLabel"></span></div>
        <ul class="bars" id="gauges"></ul>
        <div class="bars-axis" aria-hidden="true"><span>−60°</span><span>0°</span><span>+60°</span></div>
      </section>
      <section class="panel">
        <div class="panel-h"><h2 data-k="perform.reps"></h2><span class="muted" id="repMeta"></span></div>
        <ul class="reps" id="reps"></ul>
      </section>
      <div class="live-actions">
        <button class="btn primary large" id="startBtn"></button>
        <button class="btn" id="stopBtn"></button>
        <button class="btn link" id="cancelBtn"></button>
      </div>
    </aside>`;
  const $ = (s) => el.querySelector(s);
  const paintStatic = () => {
    el.querySelectorAll('[data-k]').forEach((x) => { x.textContent = t(x.dataset.k); });
    $('#ghostBtn').innerHTML = `<span class="swatch ref"></span>${fx('layer.ghost')}`;
    $('#ghostBtn').setAttribute('aria-pressed', String(!!store.layers.ghost));
    $('#startBtn').innerHTML = `${fx('perform.start')}<kbd>Space</kbd>`;
    $('#stopBtn').innerHTML = `${fx('perform.stop')}<kbd>Enter</kbd>`;
    $('#cancelBtn').innerHTML = `${fx('perform.cancel')}<kbd>Esc</kbd>`;
  };
  paintStatic();

  // ------------------------------------------------------------ state & lifecycle
  const S = {
    phase: 'setup', rep: 1, sid: null, res: null, inflight: false, alive: true,
    sendTimes: [], lastCueSeq: 0, lastHintAt: 0, lastHint: null, countdownEnd: 0, lastCount: null, gapEnd: 0,
    repScores: {}, reps: [],
  };
  let stream = null, raf = 0, sessionSeq = 0, camSeq = 0, offStore = null, refVideo = null, gaugesReady = false;
  const stale = () => !S.alive || signal?.aborted || !el.isConnected;
  function cleanup() {
    S.alive = false;
    offStore?.(); offStore = null;
    cancelAnimationFrame(raf);
    toneStop();
    refVideo?.pause();
    if (stream) { stream.getTracks().forEach((tr) => tr.stop()); stream = null; }
    if (S.sid) { const sid = S.sid; S.sid = null; post('/api/live/stop', { session: sid, analyze: false }).catch(() => {}); }
  }
  signal?.addEventListener('abort', cleanup, { once: true });

  const cfg = await getConfig();
  if (stale()) return {};
  const feats = Object.fromEntries(cfg.features.map((f) => [f.id, f]));
  let tol = cfg.tolerances[store.strictness];
  let motion;
  try { motion = await get(`/api/moves/${mid}/motion`); }
  catch (e) { if (!stale()) { toast(errorText(e)); go('moves'); } return {}; }
  if (stale()) return {};
  // the reference column takes the clip's own shape, the camera gets the rest of the width
  el.style.setProperty('--ref-aspect', motion.crop[2] / motion.crop[3]);
  const moveInfo = (await get('/api/moves')).find((m) => m.id === mid);
  if (stale()) return {};

  refVideo = Object.assign(document.createElement('video'), { muted: true, playsInline: true, preload: 'auto', src: `/media/moves/${mid}/${encodeURIComponent(moveInfo?.reference || 'reference.mp4')}` });
  const refClock = frameClock(refVideo, motion.fps);
  const cam = Object.assign(document.createElement('video'), { muted: true, playsInline: true, autoplay: true });
  const grab = document.createElement('canvas');
  preload(['count.3', 'count.2', 'count.1', 'count.go', 'live.ready', 'live.done',
    ...Object.keys(feats).flatMap((id) => [`cue.${id}.low`, `cue.${id}.high`]),
    ...['step_in', 'step_back', 'show_feet', 'show_head', 'step_closer', 'center'].map((h) => 'hint.' + h)]);

  // ------------------------------------------------------------ camera + session
  async function openCamera() {
    const seq = ++camSeq;
    $('#camMsg').textContent = t('perform.camera_request');
    if (stream) { stream.getTracks().forEach((tr) => tr.stop()); stream = null; }
    cam.srcObject = null;
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { deviceId: store.camera ? { ideal: store.camera } : undefined, width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      if (stale() || seq !== camSeq) { s.getTracks().forEach((tr) => tr.stop()); return; }
      stream = s;
      cam.srcObject = stream;
      await cam.play();
      if (stale() || seq !== camSeq) {
        if (stream === s) { stream.getTracks().forEach((tr) => tr.stop()); stream = null; }
        return;
      }
      $('#camMsg').textContent = '';
    } catch (e) {
      if (stale() || seq !== camSeq) return;
      $('#camMsg').textContent = t('perform.camera_denied');
    }
  }
  await openCamera();
  if (stale()) { cleanup(); return {}; }
  async function startSession() {
    const seq = ++sessionSeq;
    const strictness = store.strictness;
    const oldSid = S.sid;
    S.sid = null;
    if (oldSid) post('/api/live/stop', { session: oldSid, analyze: false }).catch(() => {});
    const { session } = await post('/api/live/start', { move: mid, strictness });
    if (stale() || seq !== sessionSeq) {
      post('/api/live/stop', { session, analyze: false }).catch(() => {});
      return;
    }
    S.sid = session;
    tol = cfg.tolerances[strictness];
    if (gaugesReady) paintGaugeStatic();
  }
  // Subscribe before the first session starts so strictness/camera changes during setup are never missed.
  // While countdown/running/gap is active, gauges stay tied to the active session; the new
  // strictness takes effect when the next session starts.
  offStore = onChange((patch) => {
    if (patch.reps != null && gaugesReady) paintReps();
    if (patch.speed != null && S.phase === 'running') refVideo.playbackRate = store.speed;
    if (patch.camera !== undefined) openCamera();
    if (patch.layers != null) $('#ghostBtn')?.setAttribute('aria-pressed', String(!!store.layers.ghost));
    if (patch.strictness != null && S.phase === 'setup') {
      startSession().catch((e) => { if (!stale()) toast(errorText(e)); });
    }
  });
  await startSession().catch((e) => { if (!stale()) toast(errorText(e)); });
  if (stale()) { cleanup(); return {}; }

  // ------------------------------------------------------------ frame loop (network)
  function refTime() {
    if (S.phase === 'running') return refVideo.currentTime;
    return 0;
  }
  async function pump() {
    if (!S.alive) return;
    if (S.inflight || !S.sid || !stream || cam.readyState < 2) { setTimeout(pump, 30); return; }
    S.inflight = true;
    const w = cam.videoWidth, h = cam.videoHeight, sw = Math.min(SEND_W, w), sh = Math.round(h * sw / w);
    grab.width = sw; grab.height = sh;
    grab.getContext('2d').drawImage(cam, 0, 0, sw, sh);
    const blob = await new Promise((r) => grab.toBlob(r, 'image/jpeg', 0.82));
    const active = S.phase === 'running';
    const sentRep = S.rep;
    const sentSid = S.sid;
    try {
      const q = `sid=${sentSid}&t=${refTime().toFixed(3)}&active=${active ? 1 : 0}&rep=${sentRep}`;
      const res = await postBlob(`/api/live/frame?${q}`, blob);
      if (sentSid !== S.sid || stale()) { S.inflight = false; if (S.alive) pump(); return; }
      S.res = res;
      const now = performance.now();
      S.sendTimes.push(now);
      while (S.sendTimes.length && now - S.sendTimes[0] > 2000) S.sendTimes.shift();
      onResult(res, active, sentRep);
    } catch (e) {
      if (e.key === 'live_session_ended' && sentSid === S.sid && !stale() && S.phase !== 'finishing') await startSession().catch(() => {});
    }
    S.inflight = false;
    if (S.alive) pump();
  }

  function onResult(res, active, rep) {
    const now = performance.now();
    if (active && res.frame_score != null) {
      const hadAny = Object.keys(S.repScores).length > 0;
      (S.repScores[rep] ??= []).push(res.frame_score);
      if (!hadAny) paintButtons();
    }
    if (S.phase === 'running') toneUpdate(res.score);

    // spoken / sonified cues
    if (S.phase === 'running' && res.cue.seq !== S.lastCueSeq && res.cue.key) {
      S.lastCueSeq = res.cue.seq;
      const [id] = res.cue.key.split('.');
      const f = feats[id];
      earcon.cue(f?.side, f?.region, res.cue.level);
      say('cue.' + res.cue.key);
    }
    if ((S.phase === 'setup' || S.phase === 'countdown') && res.hint && (res.hint !== S.lastHint || now - S.lastHintAt > 7000) && now - S.lastHintAt > 3500) {
      S.lastHint = res.hint; S.lastHintAt = now;
      say('hint.' + res.hint, { interrupt: false });
    }
    paintInstruments(res);
  }

  // ------------------------------------------------------------ phases
  function start() {
    if (S.phase !== 'setup' || !S.sid) return;
    unlock();
    S.phase = 'countdown';
    S.rep = 1; S.reps = []; S.repScores = {};
    S.countdownEnd = performance.now() + 3000;
    S.lastCount = null;
    refVideo.pause(); refVideo.currentTime = 0;
    say('live.ready');
    paintButtons();
  }
  function beginRep() {
    S.phase = 'running';
    refVideo.playbackRate = store.speed;
    refVideo.currentTime = 0;
    refVideo.play().catch(() => {});
    toneStart();
    paintButtons();
  }
  refVideo.addEventListener('ended', () => {
    if (S.phase !== 'running') return;
    const v = S.repScores[S.rep] || [];
    const sc = v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    S.reps.push({ index: S.rep, score: sc });
    earcon.rep(sc);
    if (sc != null) say('score.' + Math.round(sc), { interrupt: false });
    toneStop();
    if (S.rep >= store.reps) { finish(); return; }
    S.rep += 1;
    S.phase = 'gap';
    S.gapEnd = performance.now() + GAP_SEC * 1000;
    paintReps();
  });

  async function finish() {
    if (S.phase === 'finishing') return;
    const left = () => signal?.aborted || !el.isConnected;
    S.phase = 'finishing';
    toneStop(); refVideo.pause();
    paintButtons();
    try {
      const sid = S.sid;
      S.sid = null;
      const out = await post('/api/live/stop', { session: sid, analyze: true, lang: store.lang });
      if (left()) return;
      if (!out.job) {
        toast(t('perform.too_short'));
        S.phase = 'setup'; await startSession(); paintButtons();
        return;
      }
      say('live.done');
      S.alive = false;
      const rid = await runJob(el, out.job);
      if (left()) return;
      if (rid) { set({ result: rid }); go('results', rid); } else { S.alive = true; S.phase = 'setup'; await startSession(); pump(); paintButtons(); }
    } catch (e) {
      if (left()) return;
      toast(errorText(e));
      S.phase = 'setup';
      await startSession().catch(() => {});
      paintButtons();
    }
  }
  async function cancel() {
    S.alive = false;
    if (S.sid) await post('/api/live/stop', { session: S.sid, analyze: false }).catch(() => {});
    go('moves', mid);
  }

  // ------------------------------------------------------------ painting
  function paintButtons() {
    $('#startBtn').disabled = S.phase !== 'setup';
    $('#stopBtn').disabled = !(S.phase === 'running' || S.phase === 'gap') || !Object.keys(S.repScores).length;
    paintReps();
  }
  function paintReps() {
    const total = store.reps;
    $('#reps').innerHTML = Array.from({ length: total }, (_, k) => {
      const r = S.reps[k];
      const now = !r && k + 1 === S.rep && (S.phase === 'running' || S.phase === 'gap');
      return `<li class="${now ? 'now' : ''}"><span>${t('perform.rep_n', { n: k + 1 })}</span><b>${r ? num(r.score, 0) : '–'}</b></li>`;
    }).join('');
    $('#repMeta').textContent = (S.phase === 'running' || S.phase === 'gap') ? t('perform.rep_of', { n: S.rep, total }) : '';
  }
  // only the joints that decide this movement, so the panel stays readable from a distance
  const keyIds = (moveInfo?.key_joints || []).filter((id) => feats[id]);
  const gaugeRows = keyIds.length ? keyIds.map((id) => feats[id]) : Object.values(feats).filter((f) => f.weight > 0);
  const RANGE = 60;
  $('#gauges').innerHTML = gaugeRows.map((f) => `
    <li data-id="${f.id}" class="off"><span class="nm"></span><span class="v">–</span>
      <span class="track"><span class="tol"></span><span class="mid"></span><span class="dot" style="left:50%"></span></span></li>`).join('');
  function paintGaugeStatic() {
    const okw = (tol.ok + 3) / RANGE * 50;
    el.querySelectorAll('.bars .tol').forEach((b) => { b.style.left = `${50 - okw}%`; b.style.right = `${50 - okw}%`; });
    $('#tolLabel').innerHTML = `<span class="tolkey"><i></i>±${tol.ok + 3}°</span>`;
    el.querySelectorAll('.bars li').forEach((li) => { li.querySelector('.nm').textContent = joint(li.dataset.id); });
  }
  paintGaugeStatic();
  gaugesReady = true;

  function paintInstruments(res) {
    $('#score').textContent = res.score == null ? '–' : num(res.score, 0);
    const byId = Object.fromEntries((res.joints || []).map((j) => [j.id, j]));
    el.querySelectorAll('.bars li').forEach((li) => {
      const j = byId[li.dataset.id];
      li.classList.toggle('off', !j);
      li.dataset.s = j ? j.status[0] : '';
      if (!j) { li.querySelector('.v').textContent = '–'; return; }
      const v = Math.max(-RANGE, Math.min(RANGE, j.diff));
      li.querySelector('.dot').style.left = `${50 + v / RANGE * 50}%`;
      li.querySelector('.v').textContent = `${j.diff > 0 ? '+' : ''}${num(j.diff, 0)}°`;
    });
    // cue line: framing first, then the debounced correction
    let text = '', sev = 'ok';
    if (S.phase === 'setup') { text = res.hint ? t('hint.' + res.hint) : t('perform.idle'); sev = res.hint ? 'warn' : 'ok'; }
    else if (S.phase === 'gap') { text = t('perform.gap'); }
    else if (res.hint) { text = t('hint.' + res.hint); sev = 'warn'; }
    else if (!res.ref_has_person) { text = t('perform.no_ref_person'); }
    else if (S.phase === 'finishing') { text = t('live.done'); }
    else if (res.cue.key) { text = cueText(...res.cue.key.split('.')); sev = res.cue.level || 'warn'; }
    // the spoken cue is debounced; the written line must still never claim a match that is not there
    else if (res.worst && res.level === 'bad') { text = cueText(res.worst.id, res.worst.dir); sev = 'bad'; }
    else if (res.score != null && res.score >= 70) { text = t('perform.good'); }
    else if (res.worst) { text = cueText(res.worst.id, res.worst.dir); sev = 'warn'; }
    $('#cue').textContent = text;
    $('#cueBar').dataset.s = text ? sev : '';
    const fps = S.sendTimes.length > 1 ? (S.sendTimes.length - 1) / ((S.sendTimes.at(-1) - S.sendTimes[0]) / 1000) : 0;
    $('#camMeta').textContent = `${t('perform.stats', { fps: num(fps, 0), ms: num(res.ms, 0) })}${res.mirrored ? ', ' + t('perform.mirror_on') : ''}`;
  }

  // ------------------------------------------------------------ render loop
  function frame(now) {
    raf = requestAnimationFrame(frame);
    // countdown / gaps
    if (S.phase === 'countdown') {
      const left = Math.ceil((S.countdownEnd - now) / 1000);
      if (left !== S.lastCount && left > 0) { S.lastCount = left; earcon.tick(); say('count.' + left); }
      $('#countdown').hidden = false;
      $('#countdown').textContent = left > 0 ? left : '';
      if (now >= S.countdownEnd) { $('#countdown').hidden = true; earcon.go(); say('count.go'); beginRep(); }
    } else if (S.phase === 'gap') {
      $('#countdown').hidden = false;
      $('#countdown').textContent = Math.max(1, Math.ceil((S.gapEnd - now) / 1000));
      if (now >= S.gapEnd) { $('#countdown').hidden = true; earcon.go(); beginRep(); }
    } else $('#countdown').hidden = true;

    drawRef();
    drawCam();
  }

  function drawRef() {
    const canvas = $('#refPlate canvas');
    const { g, w, h, dpr } = sizeCanvas(canvas);
    g.fillStyle = C.plate; g.fillRect(0, 0, w, h);
    if (refVideo.readyState < 2) return;
    const [cx, cy, cw, ch] = motion.crop;
    const f = fit(g, refVideo, cx, cy, cw, ch, 0, 0, w, h);
    const fi = Math.min(motion.frames - 1, refClock());
    const p = pts(motion.kpts[fi]);
    if (p) skeleton(g, p.map(([x, y, c]) => [...f.map(x, y), c]), { color: C.ref, width: 3, scale: dpr });
    $('#refMeta').textContent = `${num(refVideo.currentTime, 1)} s, ${t('perform.frame', { i: int(fi + 1), n: int(motion.frames) })}`;
  }

  function drawCam() {
    const canvas = $('#camPlate canvas');
    const { g, w, h, dpr } = sizeCanvas(canvas);
    g.fillStyle = C.plate; g.fillRect(0, 0, w, h);
    if (!stream || cam.readyState < 2) return;
    const vw = cam.videoWidth, vh = cam.videoHeight;
    // cover the plate cleanly without gaps regardless of camera/plate aspect ratio
    const s = Math.max(w / vw, h / vh);
    const dw = vw * s, dh = vh * s, ox = (w - dw) / 2, oy = (h - dh) / 2;
    g.save();
    g.translate(w, 0); g.scale(-1, 1);              // selfie view
    g.drawImage(cam, w - ox - dw, oy, dw, dh);
    g.restore();
    const res = S.res;
    if (!res?.kpts) return;
    const k = dw / res.size[0];
    const user = pts(res.kpts).map(([x, y, c]) => [w - (ox + x * k), oy + y * k, c]);
    if (store.layers.ghost && res.ref_has_person) {
      const rp = pts(motion.kpts[res.ref_j]);
      const gp = ghost(rp, user, !res.mirrored);
      if (gp) skeleton(g, gp, { color: C.ref, width: 5, alpha: 0.5, joints: false, scale: dpr });
    }
    const status = S.phase === 'running' ? Object.fromEntries((res.joints || []).map((j) => [j.id, j.status[0]])) : null;
    skeleton(g, user, { color: C.you, width: 3.4, scale: dpr, status });
    // Projector-grade live correction arrow on the offending limb during active reps
    if (S.phase === 'running' && res.worst && res.level && feats[res.worst.id]) {
      correction(g, user, feats[res.worst.id], res.worst.ref, { scale: dpr });
    }
    const pill = $('#phasePill');
    if (S.phase === 'running' && res.ref_has_person && motion?.active) {
      const [a0, b0] = motion.active;
      const frac = Math.max(0, Math.min(0.999, (res.ref_j - a0) / Math.max(1, b0 - a0)));
      const pkey = ['start', 'prep', 'main', 'finish'][Math.floor(frac * 4)];
      pill.hidden = false;
      pill.textContent = t('phase.' + pkey);
    } else if (pill) {
      pill.hidden = true;
    }
  }

  raf = requestAnimationFrame(frame);
  paintButtons();
  pump();

  $('#ghostBtn').addEventListener('click', () => {
    const on = !store.layers.ghost;
    set({ layers: { ...store.layers, ghost: on } });
    $('#ghostBtn').setAttribute('aria-pressed', String(on));
  });
  $('#startBtn').addEventListener('click', start);
  $('#stopBtn').addEventListener('click', finish);
  $('#cancelBtn').addEventListener('click', cancel);

  return {
    unmount() {
      signal?.removeEventListener('abort', cleanup);
      cleanup();
    },
    onLang() { paintStatic(); paintGaugeStatic(); paintReps(); },
    onKey(e) {
      if (e.key === ' ') { e.preventDefault(); start(); }
      if (e.key === 'Enter') { e.preventDefault(); if (!$('#stopBtn').disabled) finish(); }
      if (e.key === 'Escape') { e.preventDefault(); cancel(); }
    },
  };
}
