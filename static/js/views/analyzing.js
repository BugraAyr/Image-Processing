// Progress overlay for an analysis job: the real pipeline stages with live counters.
import { t, num, int, errorText } from '../i18n.js';
import { post, waitJob } from '../api.js';
import { toast } from '../main.js';
import { earcon } from '../audio.js';

const STAGES = ['detect_ref', 'detect_user', 'align', 'compare', 'render'];

export function runJob(host, jobId) {
  const el = document.createElement('dialog');
  el.className = 'analyzing';
  el.setAttribute('aria-labelledby', 'analyzingTitle');
  el.innerHTML = `
    <div class="panel-h"><h2 id="analyzingTitle">${t('analyzing.title')}</h2></div>
    <p class="queue-note" hidden></p>
    <ol class="stage-list">${STAGES.map((s) => `
      <li data-stage="${s}" data-state="pending" title="${t('stage.desc.' + s)}">
        <span class="ic" aria-hidden="true"></span><span class="nm">${t('stage.' + s)}</span><span class="st"></span>
        <progress class="pr" max="1" value="0" aria-label="${t('stage.' + s)}"></progress>
      </li>`).join('')}
    </ol>
    <div class="foot"><button type="button" class="btn" data-act="cancel" autofocus>${t('analyzing.cancel')}</button></div>`;
  // on the document body, not inside the view: the moves view re-renders itself while references
  // are still being prepared, which used to remove the dialog the moment it opened
  (document.body || host).appendChild(el);
  el.showModal();
  const ctrl = new AbortController();
  const cancelBtn = el.querySelector('[data-act=cancel]');
  const doCancel = () => { post(`/api/jobs/${jobId}/cancel`); ctrl.abort(); };
  cancelBtn.addEventListener('click', doCancel);
  el.addEventListener('cancel', (e) => { e.preventDefault(); doCancel(); });

  const info = {};
  const note = el.querySelector('.queue-note');
  const paint = (j) => {
    // waiting for the analysis in front (one runs at a time): say so instead of looking frozen
    note.hidden = j.stage !== 'queued';
    if (j.stage === 'queued') note.textContent = t('analyzing.queued', { n: Math.max(1, j.info?.ahead || 1) });
    const cur = STAGES.indexOf(j.stage);
    STAGES.forEach((s, k) => {
      const li = el.querySelector(`[data-stage="${s}"]`);
      const state = j.stage === 'done' || k < cur ? 'done' : k === cur ? 'active' : 'pending';
      li.dataset.state = state;
      const p = state === 'done' ? 1 : state === 'active' ? j.progress : 0;
      li.querySelector('progress.pr').value = Math.max(0, Math.min(1, p));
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
    .finally(() => { if (el.open) el.close(); el.remove(); });
}
