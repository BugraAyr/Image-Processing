// Evidence: the four test cases of the course brief, each shown on one result of the library at the
// frame that demonstrates it (left half: no alignment, right half: time + space aligned), with its
// numbers, and the checks against a known answer (scripts/alignment_check.py, spatial_ablation.py).
// Every text is stacked with its other translation (see i18n.fx), so nothing moves on a language switch.
import { i18n, LANGS, tIn, errorText } from '../i18n.js';
import { get, post } from '../api.js';
import { store } from '../store.js';
import { go, toast } from '../main.js';
import { runJob } from './analyzing.js';

const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const ORDER = ['speed', 'space', 'difference', 'difficult'];

// a text in the current language with its other translations stacked invisibly behind it;
// vars may be a function of the language (names that are translated themselves)
function tx(key, vars) {
  const v = (l) => (typeof vars === 'function' ? vars(l) : vars);
  const alts = LANGS.filter((l) => l !== i18n.lang)
    .map((l) => `<span class="alt" aria-hidden="true">${tIn(l, key, v(l))}</span>`).join('');
  return `<span class="fxb"><span>${tIn(i18n.lang, key, v(i18n.lang))}</span>${alts}</span>`;
}
const fmt = (l, v, d = 1) => (v == null ? '–' : new Intl.NumberFormat(l === 'tr' ? 'tr-TR' : 'en-GB',
  { minimumFractionDigits: d, maximumFractionDigits: d }).format(v));
// joint names in a sentence: "Right elbow, right shoulder" (the names are capitalised as labels)
const jointList = (l, ids) => ids.map((j, i) => {
  const s = tIn(l, 'joint.' + j);
  return i === 0 ? s : s.charAt(0).toLocaleLowerCase(l === 'tr' ? 'tr-TR' : 'en-GB') + s.slice(1);
}).join(', ');

export async function mount(root, _args, signal) {
  const el = document.createElement('section');
  el.className = 'view view-evidence';
  root.appendChild(el);
  const stale = () => signal?.aborted || !el.isConnected;
  let D = null, moves = [], busy = false;

  async function load() {
    try {
      [D, moves] = await Promise.all([get(`/api/evidence?lang=${i18n.lang}`), get('/api/moves').catch(() => [])]);
    } catch (e) { if (!stale()) { toast(errorText(e)); el.innerHTML = `<div class="empty">${errorText(e)}</div>`; } return; }
    if (!stale()) render();
  }
  const moveName = (id, l) => { const m = moves.find((x) => x.id === id); return m ? (m.name[l] || m.name.en) : id; };
  const pairTx = (r, u) => tx('ev.pair', { r, u });

  // rows: [label, without alignment, with alignment]; a row with one value spans both columns
  function rows(c) {
    const f = c.facts, sp = D.spatial;
    if (!f) return [];
    if (c.key === 'speed') {
      return [
        [tx('ev.row.pair'), f.pair_equal != null ? pairTx(f.pair_equal, f.pair_user) : '–',
          f.pair_ref != null ? `${pairTx(f.pair_ref, f.pair_user)}<span class="sub">${tx('ev.correct_frame', { t: f.pair_true })}</span>` : '–'],
        [tx('ev.row.frame_err'), f.equal_err != null ? tx('ev.mean_max', (l) => ({ m: fmt(l, f.equal_err), x: f.equal_max })) : '–',
          f.dtw_err != null ? tx('ev.mean_max', (l) => ({ m: fmt(l, f.dtw_err), x: f.dtw_max })) : '–'],
      ];
    }
    if (c.key === 'space') {
      return [
        [tx('ev.row.scale'), tx('ev.scale_none'), tx('ev.scale_found', (l) => ({ s: fmt(l, f.scale, 2), t: fmt(l, f.scale_true, 2) }))],
        [tx('ev.row.joint_err'), tx('ev.torso', (l) => ({ v: fmt(l, f.err_none, 2) })), tx('ev.torso', (l) => ({ v: fmt(l, f.err_aligned, 2) }))],
      ];
    }
    if (c.key === 'difference') {
      if (!f.joint) return [];
      const out = [
        [tx('ev.row.pair'), pairTx(f.pair_user, f.pair_user), pairTx(f.pair_ref, f.pair_user)],
        [tx('ev.row.angle', (l) => ({ joint: tIn(l, 'joint.' + f.joint) })), tx('ev.angle_pair', { u: Math.round(f.user), r: Math.round(f.ref) })],
        [tx('ev.row.marked'), tx('ev.marked', (l) => ({ cue: tIn(l, `cue.${f.joint}.${f.dir}`) }))],
      ];
      const real = sp?.real;
      if (real && c.attempt.endsWith(real.attempt)) {
        const m = real.methods;
        out.push([tx('ev.row.kept'), tx('ev.kept', (l) => ({ a: fmt(l, m.ours.arm_offset_torso, 2), l: fmt(l, m.ours.leg_offset_torso, 2), p: fmt(l, m.per_limb.arm_offset_torso, 2) }))]);
      }
      return out;
    }
    const out = [];   // difficult
    if (f.unreliable_joints) {
      out.push([tx('ev.row.hidden'), tx('ev.hidden', (l) => ({
        joints: jointList(l, f.unreliable_joints),
        span: tIn(l, 'ev.span', { a: f.unreliable_from, b: f.unreliable_to }),
      }))]);
    }
    if (f.hidden_joints) {
      out.push([tx('ev.row.hidden_release'), tx(f.release_elbow_na ? 'ev.hidden_release_na' : 'ev.hidden_release', (l) => ({
        joints: jointList(l, f.hidden_joints),
        at: tIn(l, 'ev.at', { i: f.release }),
        c: fmt(l, f.hidden_conf, 2),
        span: tIn(l, 'ev.span', { a: f.hidden_from, b: f.hidden_to }),
      }))]);
    }
    if (f.facing === 'turning') out.push([tx('ev.row.view'), tx('ev.view_turning')]);
    if (f.leaves_after != null && f.absent_from != null) out.push([tx('ev.row.leaves'), tx('ev.leaves', { a: f.leaves_after + 1, b: f.absent_from })]);
    return out;
  }

  // the synthetic copies are the reference itself: every warning on them is false, said as such
  function note(c) {
    const w = c.facts?.warnings;
    if (!w) return '';
    if (!w.length) return `<p class="ev-note ok">${tx('ev.warn_none')}</p>`;
    const items = w.map((x) => `<li>${both((l) => `${tIn(l, 'ev.at', { i: x.peak_i })}, ${tIn(l, 'joint.' + x.id)}: ${tIn(l, 'ev.cause.' + (x.cause || 'none'))}`)}</li>`).join('');
    return `<div class="ev-note warn"><p>${tx('ev.warn_false')}</p><ul>${items}</ul></div>`;
  }

  function table(c) {
    const rs = rows(c);
    if (!rs.length) return '';
    const split = rs.some((r) => r.length === 3);
    return `<table class="data ev-facts">
      ${split ? `<thead><tr><td></td><th scope="col">${tx('ev.col_without')}</th><th scope="col">${tx('ev.col_with')}</th></tr></thead>` : ''}
      <tbody>${rs.map((r) => `<tr><th scope="row">${r[0]}</th>${r.length === 3 ? `<td>${r[1]}</td><td class="w">${r[2]}</td>` : `<td colspan="${split ? 2 : 1}">${r[1]}</td>`}</tr>`).join('')}</tbody>
    </table>`;
  }

  function still(c) {
    const r = c.result, f = c.facts;
    if (!r) {
      return `<div class="ev-still empty-still"><div>
        <p>${c.available ? tx('ev.missing') : tx('ev.unavailable')}</p>
        ${c.available ? `<button type="button" class="btn small" data-analyze="${c.key}">${tx('ev.analyze')}</button>` : ''}
      </div></div>`;
    }
    const frame = f?.frame ?? 0;
    const alt = `${tIn(i18n.lang, 'ev.' + c.key + '.title')}: ${tIn(i18n.lang, 'ev.col_without')} | ${tIn(i18n.lang, 'ev.col_with')}`;
    return `<a class="ev-still" href="#/results/${r.id}/f${frame}/compare" data-open="${c.key}">
      <img src="/api/results/${r.id}/still/compare/${frame}.jpg?w=1080" width="1080" height="720" alt="${esc(alt)}" loading="lazy" decoding="async">
    </a>`;
  }

  function recText(c) {
    const f = c.facts || {};
    if (c.key === 'speed') return tx('ev.speed.rec', (l) => ({ u: fmt(l, f.user_sec), r: fmt(l, f.ref_sec) }));
    if (c.key === 'space') return tx('ev.space.rec', (l) => ({ s: fmt(l, f.scale_true ?? 0.6, 1) }));
    return tx(`ev.${c.key}.rec`);
  }

  function caseHtml(c) {
    const r = c.result, f = c.facts;
    const langNote = r && r.lang && r.lang !== i18n.lang ? `<span class="muted small">${tx('ev.video_lang.' + r.lang)}</span>` : '';
    return `<article class="panel ev-case" id="case-${c.key}" aria-labelledby="h-${c.key}">
      ${still(c)}
      <div class="ev-body">
        <h2 id="h-${c.key}">${tx(`ev.${c.key}.title`)}</h2>
        <blockquote class="ev-brief">${both((l) => `<b>${tIn(l, 'ev.brief')}</b> ${tIn(l, `ev.${c.key}.brief`)}`)}</blockquote>
        <p class="ev-rec">${recText(c)}</p>
        ${f?.error ? `<p class="ev-note warn">${esc(f.error)}</p>` : ''}
        ${table(c)}
        ${note(c)}
        ${r ? `<div class="ev-acts">
          <button type="button" class="btn primary" data-open="${c.key}">${tx('ev.open')}</button>
          ${langNote}${langNote ? `<button type="button" class="btn small" data-analyze="${c.key}">${tx('ev.analyze')}</button>` : ''}
        </div>` : ''}
      </div>
    </article>`;
  }

  function checksHtml() {
    const A = D.alignment, S = D.spatial;
    const parts = [];
    if (A?.rows?.length) {
      const mm = (l, s) => tIn(l, 'ev.cell_mean_max', { m: fmt(l, s.mean, 2), x: s.max });
      parts.push(`<section class="panel ev-check" aria-labelledby="h-checks">
        <div class="panel-body">
          <h2 id="h-checks">${tx('ev.checks.title')}</h2>
          <p class="ev-lead-s">${tx('ev.checks.lead', { model: esc(A.model || '') })}</p>
        </div>
        <div class="tbl-scroll"><table class="data">
          <thead><tr><th>${tx('ev.th.move')}</th><th>${tx('ev.th.copy')}</th><th class="n">${tx('ev.th.dtw')}</th><th class="n">${tx('ev.th.equal')}</th><th class="n">${tx('ev.th.scale')}</th><th class="n">${tx('ev.th.joint')}</th></tr></thead>
          <tbody>${A.rows.map((r) => {
            const je = r.spatial.joint_err_torso;
            return `<tr><td>${both((l) => esc(moveName(r.move, l)))}</td><td>${tx('ev.copy.' + r.case)}</td>
              <td class="n"><b>${both((l) => mm(l, r.temporal.dtw))}</b></td>
              <td class="n">${both((l) => mm(l, r.temporal.equal_frames))}</td>
              <td class="n">${both((l) => `×${fmt(l, r.spatial.scale_found, 3)} (×${fmt(l, r.spatial.scale_true, 2)})`)}</td>
              <td class="n">${both((l) => `<b>${fmt(l, je.both_aligned, 3)}</b> / ${fmt(l, je.none, 3)}`)}</td></tr>`;
          }).join('')}</tbody>
        </table></div>
        <p class="panel-body ev-foot">${tx('ev.checks.note')}</p>
      </section>`);
    }
    if (S?.arm && S?.lean) {
      const methods = ['ours', 'procrustes', 'per_limb'];
      const pc = (l, v) => (v == null ? '–' : tIn(l, 'pct', { v: fmt(l, v, 0) }));
      const real = S.real;
      parts.push(`<section class="panel ev-check" aria-labelledby="h-spatial">
        <div class="panel-body">
          <h2 id="h-spatial">${tx('ev.spatial.title')}</h2>
          <p class="ev-lead-s">${tx('ev.spatial.lead')}</p>
        </div>
        <div class="tbl-scroll"><table class="data">
          <thead><tr><th>${tx('ev.th.method')}</th><th class="n">${tx('ev.th.arm')}</th><th class="n">${tx('ev.th.lean')}</th><th class="n">${tx('ev.th.false')}</th></tr></thead>
          <tbody>${methods.map((m) => `<tr${m === 'ours' ? ' class="sel"' : ''}><td>${tx('ev.m.' + m)}</td>
            <td class="n">${both((l) => pc(l, S.arm[m].visible_pct))}</td>
            <td class="n">${both((l) => pc(l, S.lean[m].visible_pct))}</td>
            <td class="n">${both((l) => tIn(l, 'ev.torso', { v: fmt(l, Math.max(S.arm[m].false_torso, S.lean[m].false_torso), 2) }))}</td></tr>`).join('')}</tbody>
        </table></div>
        ${D.figure && real ? `<figure class="ev-fig">
          <img src="/media/docs/${esc(D.figure[i18n.lang] || D.figure.en)}" alt="${esc(tIn(i18n.lang, 'ev.spatial.title'))}" loading="lazy" decoding="async" width="1186" height="584">
          <figcaption>${tx('ev.fig', (l) => ({ u: real.peak_user_frame, ours: fmt(l, real.methods.ours.arm_offset_torso, 2), pro: fmt(l, real.methods.procrustes.arm_offset_torso, 2), pl: fmt(l, real.methods.per_limb.arm_offset_torso, 2) }))}</figcaption>
        </figure>` : ''}
      </section>`);
    }
    return parts.join('');
  }
  // a value built per language (numbers formatted in each language), stacked like tx
  function both(fn) {
    const alts = LANGS.filter((l) => l !== i18n.lang).map((l) => `<span class="alt" aria-hidden="true">${fn(l)}</span>`).join('');
    return `<span class="fxb"><span>${fn(i18n.lang)}</span>${alts}</span>`;
  }

  function render() {
    const cases = ORDER.map((k) => D.cases.find((c) => c.key === k)).filter(Boolean);
    el.innerHTML = `
      <header class="ev-head">
        <div>
          <h1>${tx('ev.title')}</h1>
          <p class="ev-lead">${tx('ev.lead')}</p>
        </div>
        <div class="ev-head-acts">
          ${D.reel ? `<a class="btn" href="/media/docs/${esc(D.reel[i18n.lang] || D.reel.en)}" target="_blank" rel="noopener">${tx('ev.reel')}</a>` : ''}
          <button type="button" class="btn" data-analyze="all" ${cases.some((c) => c.available) ? '' : 'disabled'}>${tx('ev.analyze_all')}</button>
        </div>
      </header>
      <div class="ev-cases">${cases.map(caseHtml).join('')}</div>
      <div class="ev-checks">${checksHtml()}</div>
      <p class="ev-repro muted small">${tx('ev.repro')}</p>`;
    el.querySelectorAll('[data-open]').forEach((b) => b.addEventListener('click', (e) => {
      e.preventDefault();
      const c = D.cases.find((x) => x.key === b.dataset.open);
      if (c?.result) go('results', c.result.id, 'f' + (c.facts?.frame ?? 0), 'compare');
    }));
    el.querySelectorAll('[data-analyze]').forEach((b) => b.addEventListener('click', () => {
      const k = b.dataset.analyze;
      analyze(D.cases.filter((c) => c.available && (k === 'all' || c.key === k)));
    }));
  }

  // one analysis after the other, each with the usual progress dialog; the page reloads at the end
  async function analyze(list) {
    if (busy || !list.length) return;
    busy = true;
    try {
      for (const c of list) {
        const { job } = await post('/api/analyze', { move: c.move, attempt: c.attempt, strictness: store.strictness, lang: i18n.lang });
        const rid = await runJob(el, job);
        if (!rid || stale()) break;
      }
    } catch (e) { toast(errorText(e)); }
    busy = false;
    if (!stale()) load();
  }

  await load();
  return {
    onLang() { if (D) load(); },
  };
}
