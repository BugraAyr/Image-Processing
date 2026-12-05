// Fetch helpers. Server errors arrive as {error: "<key>"}; the key is localized by i18n.errorText.
async function handle(res) {
  let body = null;
  try { body = await res.json(); } catch { /* not json */ }
  if (!res.ok) {
    const e = new Error(body?.error || `http_${res.status}`);
    e.key = body?.error || 'generic';
    throw e;
  }
  return body;
}
function net(e) { if (!e.key) e.key = 'network'; throw e; }

export const get = (url) => fetch(url).then(handle, net);
export const del = (url) => fetch(url, { method: 'DELETE' }).then(handle, net);
export const post = (url, data) => fetch(url, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data ?? {}),
}).then(handle, net);
export const postBlob = (url, blob) => fetch(url, { method: 'POST', body: blob }).then(handle, net);

export function upload(url, file, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    const fd = new FormData();
    fd.append('file', file);
    x.open('POST', url);
    x.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
    x.onload = () => {
      let b = null;
      try { b = JSON.parse(x.responseText); } catch { /* */ }
      if (x.status >= 200 && x.status < 300) resolve(b);
      else { const e = new Error(b?.error || 'generic'); e.key = b?.error || 'generic'; reject(e); }
    };
    x.onerror = () => { const e = new Error('network'); e.key = 'network'; reject(e); };
    x.send(fd);
  });
}

// Poll an analysis job until it finishes. onUpdate receives every status snapshot.
export async function waitJob(id, onUpdate, signal) {
  for (;;) {
    if (signal?.aborted) throw Object.assign(new Error('cancelled'), { key: 'cancelled' });
    const j = await get(`/api/jobs/${id}`);
    onUpdate?.(j);
    if (j.status === 'done') return j.result;
    if (j.status === 'cancelled') throw Object.assign(new Error('cancelled'), { key: 'cancelled' });
    if (j.status === 'error') throw Object.assign(new Error(j.error), { key: j.error || 'generic' });
    await new Promise((r) => setTimeout(r, 250));
  }
}

let config = null;
export async function getConfig() { return (config ??= await get('/api/config')); }
export function setConfig(c) { config = c; }
