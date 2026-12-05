// Bilingual text. static/i18n/<lang>.json is the single source for both the interface ("ui")
// and the spoken clips ("voice"), so what is shown and what is said never drift apart.
const dicts = {};
export const LANGS = ['tr', 'en'];
export const i18n = { lang: 'tr' };

// Both dictionaries are loaded up front: controls reserve the width of their longest translation
// (see fx), so switching the language never moves anything on screen.
export async function loadLang(lang) {
  await Promise.all(LANGS.map(async (l) => { dicts[l] ??= await (await fetch(`/static/i18n/${l}.json`)).json(); }));
  i18n.lang = lang;
  document.documentElement.lang = lang;
}

export function tIn(lang, key, vars) {
  const d = dicts[lang] || {};
  let s = d.ui?.[key] ?? d.voice?.[key] ?? key;
  if (vars) s = s.replace(/\{(\w+)\}/g, (_, k) => (vars[k] ?? ''));
  return s;
}
export const t = (key, vars) => tIn(i18n.lang, key, vars);

// Every alternative stacked in one grid cell, only the active one visible: the element is as wide
// as its longest text in any language (or state), so its neighbours stay put.
export function stack(texts, active = 0) {
  return `<span class="fx">${texts.map((s, k) => (k === active ? `<span>${s}</span>` : `<span class="alt" aria-hidden="true">${s}</span>`)).join('')}</span>`;
}
// A translated label that keeps one size in every language.
export function fx(key, vars, pre = '') {
  const all = LANGS.map((l) => pre + tIn(l, key, vars));
  return stack([all[LANGS.indexOf(i18n.lang)], ...all.filter((_, k) => LANGS[k] !== i18n.lang)]);
}

export const has = (key) => !!(dicts[i18n.lang]?.ui?.[key] ?? dicts[i18n.lang]?.voice?.[key]);
export const joint = (id) => t('joint.' + id);
export const cue = (id, dir) => t(`cue.${id}.${dir}`);

const fmts = {};
export function num(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return '–';
  const k = i18n.lang + digits;
  fmts[k] ??= new Intl.NumberFormat(i18n.lang === 'tr' ? 'tr-TR' : 'en-GB',
    { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return fmts[k].format(v);
}
export const int = (v) => num(v, 0);
export const pct = (v, digits = 0) => t('pct', { v: num(v, digits) });

export function errorText(e) {
  const key = e?.key || 'generic';
  return has('err.' + key) ? t('err.' + key) : t('err.generic');
}

export function applyStatic(root = document) {
  root.querySelectorAll('[data-t]').forEach((el) => {
    if (el.hasAttribute('data-fx')) el.innerHTML = fx(el.dataset.t, undefined, el.dataset.n ? `<span class="n">${el.dataset.n}</span>` : ''); else el.textContent = t(el.dataset.t);
  });
  root.querySelectorAll('[data-t-title]').forEach((el) => { el.title = t(el.dataset.tTitle); });
  root.querySelectorAll('[data-t-label]').forEach((el) => { el.setAttribute('aria-label', t(el.dataset.tLabel)); });
}
