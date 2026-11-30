// Settings that survive a reload, plus a tiny change notifier.
const KEY = 'hareketkocu.v4';
const defaults = {
  lang: 'tr', sound: 'voice', strictness: 'normal', camera: '', reps: 2, speed: 1, tone: true,
  layers: { skeleton: true, angles: true, ghost: false, ball: true }, move: null, result: null,
};
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch { saved = {}; }

export const store = { ...defaults, ...saved, layers: { ...defaults.layers, ...(saved.layers || {}) } };
const listeners = new Set();

export function set(patch) {
  Object.assign(store, patch);
  try { localStorage.setItem(KEY, JSON.stringify(store)); } catch { /* private mode */ }
  listeners.forEach((fn) => fn(patch));
}
export const onChange = (fn) => { listeners.add(fn); return () => listeners.delete(fn); };
