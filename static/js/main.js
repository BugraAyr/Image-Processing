// Application shell: router, top bar, settings, global keyboard shortcuts.
import { applyStatic, i18n, loadLang, LANGS, stack, t, tIn } from './i18n.js';
import { onChange, set, store } from './store.js';
import { getConfig, post, setConfig } from './api.js';
import { DRAW } from './draw.js';
import { stopSpeech, toneStop, unlock } from './audio.js';

const viewEl = document.getElementById('view');
const VIEWS = {
  moves: () => import('./views/moves.js'),
  perform: () => import('./views/perform.js'),
  results: () => import('./views/results.js'),
  pipeline: () => import('./views/pipeline.js'),
  evidence: () => import('./views/evidence.js'),
};
let active = null, activeName = null, navSeq = 0, navAbort = null;

export function go(name, ...args) {
  const hash = '#/' + [name, ...args.filter((a) => a != null)].join('/');
  if (location.hash === hash) route(); else location.hash = hash;
}

async function route() {
  const seq = ++navSeq;
  navAbort?.abort();
  const ctrl = (navAbort = new AbortController());
  const [name = 'moves', ...args] = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean);
  const loader = VIEWS[name] || VIEWS.moves;
  const mod = await loader();
  if (seq !== navSeq) return;
  try { active?.unmount?.(); } catch (e) { console.error(e); }
  active = null;
  stopSpeech(); toneStop();
  viewEl.replaceChildren();
  activeName = VIEWS[name] ? name : 'moves';
  paintRail();
  const mounted = await mod.mount(viewEl, args.map(decodeURIComponent), ctrl.signal);
  if (seq !== navSeq) {
    try { mounted?.unmount?.(); } catch (e) { console.error(e); }
    return;
  }
  active = mounted;
  paintRail();
}

function paintRail() {
  if (activeName) document.title = `${t('steps.' + activeName)} — HareketKoçu`;
  document.querySelectorAll('.tabs button').forEach((b) => {
    const s = b.dataset.step;
    b.toggleAttribute('aria-current', s === activeName);
    if (s === activeName) b.setAttribute('aria-current', 'step');
    b.disabled = (s === 'perform' && !store.move) || ((s === 'results' || s === 'pipeline') && !store.result);
  });
  document.querySelectorAll('[data-lang]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.lang === i18n.lang)));
  // every state in every language reserves its width: the button never resizes
  const states = ['voice', 'tones', 'off'];
  const labels = [tIn(i18n.lang, 'sound.' + store.sound)];
  LANGS.forEach((l) => states.forEach((s) => { if (l !== i18n.lang || s !== store.sound) labels.push(tIn(l, 'sound.' + s)); }));
  document.getElementById('soundLabel').innerHTML = stack(labels);
  const btn = document.getElementById('soundBtn');
  btn.querySelector('.w1').style.opacity = store.sound === 'off' ? 0 : 1;
  btn.querySelector('.w2').style.opacity = store.sound === 'voice' ? 1 : 0;
}

let supportsDisplayTransition;
function canTransitionDisplay() {
  if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
  if (!window.CSS?.supports?.('transition-behavior', 'allow-discrete') || !document.body) return false;
  const probe = document.createElement('div');
  probe.style.cssText = 'transition: display 1s allow-discrete !important; display: block;';
  document.body.appendChild(probe);
  getComputedStyle(probe).display;
  probe.style.display = 'none';
  supportsDisplayTransition = getComputedStyle(probe).display === 'block';
  probe.remove();
  return supportsDisplayTransition;
}
function supportsTopLayerExit() {
  return Boolean(window.CSS?.supports?.('overlay', 'auto') && canTransitionDisplay());
}

const supportsPopover = Object.hasOwn(HTMLElement.prototype, 'popover');
function isToastOpen(el) {
  return supportsPopover ? el.matches(':popover-open') : !el.hidden;
}

async function hideToast(el) {
  if (!isToastOpen(el)) return;
  if (supportsPopover) {
    if (!supportsTopLayerExit()) {
      el.setAttribute('data-closing', '');
      const anims = el.getAnimations();
      if (anims.length > 0) {
        await Promise.race([
          Promise.allSettled(anims.map((a) => a.finished)),
          new Promise((r) => setTimeout(r, 400)),
        ]);
      }
      if (!el.hasAttribute('data-closing')) return;
      el.removeAttribute('data-closing');
    }
    if (el.matches(':popover-open')) el.hidePopover();
    return;
  }
  if (canTransitionDisplay()) {
    el.hidden = true;
    return;
  }
  el.setAttribute('data-closing', '');
  const anims = el.getAnimations();
  if (anims.length > 0) {
    await Promise.race([
      Promise.allSettled(anims.map((a) => a.finished)),
      new Promise((r) => setTimeout(r, 400)),
    ]);
  }
  if (el.hasAttribute('data-closing')) {
    el.removeAttribute('data-closing');
    el.hidden = true;
  }
}

async function closeTopLayer(dialog) {
  if (!dialog.open) return;
  if (!supportsTopLayerExit()) {
    dialog.setAttribute('data-closing', '');
    const anims = dialog.getAnimations({ subtree: true });
    if (anims.length > 0) {
      await Promise.race([
        Promise.allSettled(anims.map((a) => a.finished)),
        new Promise((r) => setTimeout(r, 400)),
      ]);
    }
    if (!dialog.hasAttribute('data-closing')) return;
    dialog.removeAttribute('data-closing');
  }
  dialog.close();
}

const toastState = { timer: 0, remaining: 0, startedAt: 0, hovered: false, focused: false };
function pauseToast() {
  if (!toastState.timer) return;
  clearTimeout(toastState.timer);
  toastState.timer = 0;
  toastState.remaining = Math.max(0, toastState.remaining - (Date.now() - toastState.startedAt));
}
function resumeToast() {
  const el = document.getElementById('toast');
  if (!el || !isToastOpen(el) || el.hasAttribute('data-closing') || document.hidden || toastState.hovered || toastState.focused || toastState.timer) return;
  if (toastState.remaining <= 0) { hideToast(el); return; }
  toastState.startedAt = Date.now();
  toastState.timer = setTimeout(() => {
    toastState.timer = 0;
    toastState.remaining = 0;
    hideToast(el);
  }, toastState.remaining);
}

export function toast(msg, ms = 4200) {
  const el = document.getElementById('toast');
  const txt = document.getElementById('toastText');
  el.removeAttribute('data-closing');
  if (txt) txt.textContent = msg;
  else el.textContent = msg;
  if (supportsPopover) {
    if (!el.matches(':popover-open')) el.showPopover();
  } else {
    el.hidden = false;
  }
  if (typeof document.ariaNotify === 'function') {
    document.ariaNotify(msg);
  } else {
    const live = document.getElementById('liveStatus');
    if (live) { live.textContent = ''; queueMicrotask(() => { live.textContent = msg; }); }
  }
  clearTimeout(toastState.timer);
  toastState.timer = 0;
  toastState.remaining = ms;
  resumeToast();
}

async function setLang(lang) {
  await loadLang(lang);
  set({ lang });
  applyStatic();
  paintSettings();
  paintRail();
  active?.onLang?.();
}

function cycleSound() {
  const order = ['voice', 'tones', 'off'];
  set({ sound: order[(order.indexOf(store.sound) + 1) % 3] });
  if (store.sound === 'off') { stopSpeech(); toneStop(); }
  paintRail();
}

// ---------------------------------------------------------------- settings
const dlg = document.getElementById('settings');
async function paintSettings() {
  const cfg = await getConfig();
  const seg = (id, val) => document.querySelectorAll(`#${id} button`).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === String(val))));
  seg('strictSeg', store.strictness); seg('repsSeg', store.reps); seg('speedSeg', store.speed);
  const tol = cfg.tolerances[store.strictness];
  document.getElementById('tolText').textContent = t('settings.tolerance', { ok: tol.ok, warn: tol.warn, zero: tol.zero });
  document.getElementById('toneToggle').checked = store.tone;
  seg('backendSeg', cfg.backend);
  document.querySelectorAll('#backendSeg button').forEach((b) => { b.disabled = !(cfg.backends || []).includes(b.dataset.v); });
  document.getElementById('backendHint').textContent = t('settings.backend_hint', { model: cfg.model });
}
async function switchBackend(name) {
  const cfg = await getConfig();
  if (name === cfg.backend) return;
  const hint = document.getElementById('backendHint');
  hint.textContent = t('settings.backend_switching');
  document.querySelectorAll('#backendSeg button').forEach((b) => { b.disabled = true; });
  try {
    setConfig(await post('/api/backend', { backend: name }));
    DRAW.hidden = (await getConfig()).backend === 'mediapipe';
    toast(t('settings.backend_done', { model: (await getConfig()).model }), 5000);
    route();   // the open view reloads: references are prepared again with the new model
  } catch (e) { toast(t('settings.backend_failed')); }
  paintSettings();
}
async function listCameras() {
  const sel = document.getElementById('cameraSel');
  let devs = [];
  try { devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput'); } catch { /* */ }
  sel.replaceChildren(new Option(t('settings.camera_default'), ''),
    ...devs.map((d, k) => new Option(d.label || `${t('settings.camera')} ${k + 1}`, d.deviceId)));
  sel.value = store.camera || '';
}
function bindSettings() {
  const segBind = (id, key, cast = (v) => v) => document.querySelectorAll(`#${id} button`).forEach((b) => b.addEventListener('click', () => { set({ [key]: cast(b.dataset.v) }); paintSettings(); }));
  segBind('strictSeg', 'strictness'); segBind('repsSeg', 'reps', Number); segBind('speedSeg', 'speed', Number);
  document.querySelectorAll('#backendSeg button').forEach((b) => b.addEventListener('click', () => switchBackend(b.dataset.v)));
  const toneEl = document.getElementById('toneToggle');
  if (!('switch' in HTMLInputElement.prototype)) {
    toneEl.setAttribute('role', 'switch');
    toneEl.classList.add('switch-fallback');
  }
  toneEl.addEventListener('change', (e) => { set({ tone: e.target.checked }); if (!store.tone) toneStop(); paintSettings(); });
  document.getElementById('cameraSel').addEventListener('change', (e) => set({ camera: e.target.value }));
  document.getElementById('settingsBtn').addEventListener('click', async () => { await paintSettings(); listCameras(); dlg.removeAttribute('data-closing'); dlg.showModal(); });
  dlg.addEventListener('cancel', (e) => {
    if (!supportsTopLayerExit()) { e.preventDefault(); closeTopLayer(dlg); }
  });
  dlg.querySelector('.close')?.addEventListener('click', (e) => {
    if (!supportsTopLayerExit()) { e.preventDefault(); closeTopLayer(dlg); }
  });
  // Light-dismiss fallback for browsers without <dialog closedby="any"> (e.g. Safari)
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    const outside = (e) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dlg.addEventListener('pointerdown', (e) => { pressedOutside = outside(e); });
    dlg.addEventListener('pointerup', (e) => { if (pressedOutside && outside(e)) closeTopLayer(dlg); });
  }
}

// ---------------------------------------------------------------- keyboard
function onKey(e) {
  if (e.target.closest('input, select, textarea') || e.metaKey || e.ctrlKey || e.altKey) return;
  if (dlg.open) return;
  unlock();
  const k = e.key.toLowerCase();
  if (k === 'l') { setLang(i18n.lang === 'tr' ? 'en' : 'tr'); return; }
  if (k === 'm') { cycleSound(); return; }
  if (k === 'f') { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.(); return; }
  if (['1', '2', '3', '4', '5'].includes(k)) {
    const b = document.querySelectorAll('.tabs button')[+k - 1];
    if (!b.disabled) b.click();
    return;
  }
  active?.onKey?.(e);
}

// ---------------------------------------------------------------- boot
async function boot() {
  await loadLang(store.lang);
  applyStatic();
  bindSettings();
  try { DRAW.hidden = (await getConfig()).backend === 'mediapipe'; } catch { /* config arrives later */ }
  document.querySelectorAll('[data-lang]').forEach((b) => b.addEventListener('click', () => setLang(b.dataset.lang)));
  document.getElementById('soundBtn').addEventListener('click', () => { unlock(); cycleSound(); });
  document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => {
    const s = b.dataset.step;
    if (s === 'moves') go('moves', store.move);
    if (s === 'perform') go('perform', store.move);
    if (s === 'results') go('results', store.result);
    if (s === 'pipeline') go('pipeline', store.result);
    if (s === 'evidence') go('evidence');
  }));
  window.addEventListener('hashchange', route);
  window.addEventListener('keydown', onKey);
  document.addEventListener('visibilitychange', () => (document.hidden ? pauseToast() : resumeToast()));
  const toastEl = document.getElementById('toast');
  if (!supportsPopover) toastEl.hidden = true;
  toastEl.addEventListener('pointerenter', () => { toastState.hovered = true; pauseToast(); });
  toastEl.addEventListener('pointerleave', () => { toastState.hovered = false; resumeToast(); });
  toastEl.addEventListener('focusin', () => { toastState.focused = true; pauseToast(); });
  toastEl.addEventListener('focusout', () => { toastState.focused = false; resumeToast(); });
  toastEl.addEventListener('toggle', (e) => { if (e.newState === 'closed') { clearTimeout(toastState.timer); toastState.timer = 0; toastState.remaining = 0; } });
  toastEl.querySelector('.toast-close')?.addEventListener('click', () => { if (!supportsPopover) hideToast(toastEl); });
  ['pointerdown', 'keydown'].forEach((ev) => window.addEventListener(ev, unlock, { once: true }));
  onChange(() => paintRail());
  route();
}
boot();
