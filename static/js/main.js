// Application shell: router, top bar, settings, global keyboard shortcuts.
import { applyStatic, i18n, loadLang, LANGS, stack, t, tIn } from './i18n.js';
import { onChange, set, store } from './store.js';
import { getConfig } from './api.js';
import { stopSpeech, toneStop, unlock } from './audio.js';

const viewEl = document.getElementById('view');
const VIEWS = {
  moves: () => import('./views/moves.js'),
  perform: () => import('./views/perform.js'),
  results: () => import('./views/results.js'),
  pipeline: () => import('./views/pipeline.js'),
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

export function toast(msg, ms = 4200) {
  const el = document.getElementById('toast');
  el.textContent = msg; el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.hidden = true; }, ms);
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
  document.getElementById('toneToggle').addEventListener('change', (e) => { set({ tone: e.target.checked }); if (!store.tone) toneStop(); paintSettings(); });
  document.getElementById('cameraSel').addEventListener('change', (e) => set({ camera: e.target.value }));
  document.getElementById('settingsBtn').addEventListener('click', async () => { await paintSettings(); listCameras(); dlg.showModal(); });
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
  if (['1', '2', '3', '4'].includes(k)) {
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
  document.querySelectorAll('[data-lang]').forEach((b) => b.addEventListener('click', () => setLang(b.dataset.lang)));
  document.getElementById('soundBtn').addEventListener('click', () => { unlock(); cycleSound(); });
  document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => {
    const s = b.dataset.step;
    if (s === 'moves') go('moves', store.move);
    if (s === 'perform') go('perform', store.move);
    if (s === 'results') go('results', store.result);
    if (s === 'pipeline') go('pipeline', store.result);
  }));
  window.addEventListener('hashchange', route);
  window.addEventListener('keydown', onKey);
  ['pointerdown', 'keydown'].forEach((ev) => window.addEventListener(ev, unlock, { once: true }));
  onChange(() => paintRail());
  route();
}
boot();
