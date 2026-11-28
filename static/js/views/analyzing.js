// Progress overlay for an analysis job: the real pipeline stages with live counters.
import { t, num, int, errorText } from '../i18n.js';
import { post, waitJob } from '../api.js';
import { toast } from '../main.js';
import { earcon } from '../audio.js';

const STAGES = ['detect_ref', 'detect_user', 'align', 'compare', 'render'];

export function runJob(host, jobId) {
  const el = document.createElement('div');
  el.className = 'analyzing';
  el.innerHTML = `
    <div class="analyzing-card" role="dialog" aria-modal="true">
      <div class="panel-h"><h2>${t('analyzing.title')}</h2></div>
      <ol class="stage-list">${STAGES.map((s) => `
        <li data-stage="${s}" data-state="pending" title="${t('stage.desc.' + s)}">
          <span class="ic"></span><span class="nm">${t('stage.' + s)}</span><span class="st"></span>
          <div class="pr"><i style="width:0"></i></div>
        </li>`).join('')}
      </ol>
      <div class="foot"><button class="btn" data-act="cancel">${t('analyzing.cancel')}</button></div>
    </div>`;
  host.appendChild(el);
  const ctrl = new AbortController();
  const cancelBtn = el.querySelector('[data-act=cancel]');
  const doCancel = () => { post(`/api/jobs/${jobId}/cancel`); ctrl.abort(); };
  cancelBtn.addEventListener('click', doCancel);
  cancelBtn.focus();
  const onKey = (e) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); doCancel(); } };
  window.addEventListener('keydown', onKey, true);

  const info = {};
  const paint = (j) => {
    const cur = STAGES.indexOf(j.stage);
    STAGES.forEach((s, k) => {
      const li = el.querySelector(`[data-stage="${s}"]`);
      const state = j.stage === 'done' || k < cur ? 'done' : k === cur ? 'active' : 'pending';
      li.dataset.state = state;
      const p = state === 'done' ? 1 : state === 'active' ? j.progress : 0;
      li.querySelector('.pr i').style.width = `${Math.round(p * 100)}%`;
      if (k === cur && j.info) info[s] = j.info;
      const inf = info[s];
      let st = '';
      if (inf?.cached) st = t('stage.cached');
      else if (inf?.total) st = t('stage.frames', { i: int(inf.frame), n: int(inf.total), ms: inf.ms_per_frame == null ? '–' : num(inf.ms_per_frame, 0) });
      li.querySelector('.st').textContent = st;
    });
  };

  return waitJob(jobId, paint, ctrl.signal)
    .then((rid) => { earcon.done(); return rid; })
    .catch((e) => {
      if (e.key !== 'cancelled') toast(`${t('analyzing.failed')}: ${errorText(e)}`, 7000);
      return null;
    })
    .finally(() => { window.removeEventListener('keydown', onKey, true); el.remove(); });
}
