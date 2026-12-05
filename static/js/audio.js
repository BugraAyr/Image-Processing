// Sound as an information channel, not decoration.
//
// Every cue is designed to be understood WITHOUT speech:
//   countdown   three short high ticks, then a rising chord on "go"
//   correction  a short pulse panned to the side of the body that is wrong (your left = left
//               speaker) and pitched by region (upper body high, lower body low);
//               an error is two pulses, a small deviation one quieter pulse
//   repetition  an arpeggio whose shape encodes the score: rising major triad (≥85),
//               rising fifth (70–85), single note (50–70), falling minor third (<50)
//   similarity  an optional continuous tone of two oscillators: in unison (smooth) when you
//               match the reference, detuned (audible beating) and darker as you drift away
// Speech, when enabled, is layered on top using pre-rendered neural voice clips.
import { store } from './store.js';
import { i18n, tIn } from './i18n.js';

let ctx = null, master = null, speechBus = null, toneBus = null;
const buffers = new Map();
const manifests = {};
let current = null;          // playing speech source
let tone = null;             // similarity tone nodes

export function unlock() {
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    master = ctx.createGain(); master.gain.value = 0.9; master.connect(ctx.destination);
    speechBus = ctx.createGain(); speechBus.connect(master);
    toneBus = ctx.createGain(); toneBus.gain.value = 1; toneBus.connect(master);
  }
  if (ctx.state === 'suspended') ctx.resume();
}
const on = () => store.sound !== 'off' && ctx;

function note(freq, { at = 0, dur = 0.12, type = 'sine', gain = 0.18, pan = 0, attack = 0.006 } = {}) {
  const t0 = ctx.currentTime + at;
  const o = ctx.createOscillator(); o.type = type; o.frequency.value = freq;
  const g = ctx.createGain();
  g.gain.setValueAtTime(0, t0);
  g.gain.linearRampToValueAtTime(gain, t0 + attack);
  g.gain.exponentialRampToValueAtTime(0.0008, t0 + dur);
  const p = ctx.createStereoPanner(); p.pan.value = pan;
  o.connect(g).connect(p).connect(master);
  o.start(t0); o.stop(t0 + dur + 0.02);
}
const hz = (midi) => 440 * 2 ** ((midi - 69) / 12);

export const earcon = {
  tick() { if (on()) note(1320, { dur: 0.07, gain: 0.16, type: 'triangle' }); },
  go() { if (on()) [72, 76, 79, 84].forEach((m, k) => note(hz(m), { at: k * 0.035, dur: 0.5, gain: 0.11, type: 'triangle' })); },
  cue(side, region, level) {
    if (!on()) return;
    const pan = side === 'left' ? -0.75 : side === 'right' ? 0.75 : 0;
    const f = region === 'upper' ? 740 : 330;
    const g = level === 'bad' ? 0.2 : 0.12;
    note(f, { dur: 0.09, gain: g, pan, type: 'square' });
    if (level === 'bad') note(f, { at: 0.13, dur: 0.09, gain: g, pan, type: 'square' });
  },
  rep(score) {
    if (!on() || score == null) return;
    const seq = score >= 85 ? [72, 76, 79, 84] : score >= 70 ? [72, 79] : score >= 50 ? [74] : [72, 69];
    seq.forEach((m, k) => note(hz(m), { at: k * 0.11, dur: 0.35, gain: 0.14, type: 'triangle' }));
  },
  event(severity) { // a marker reached during replay
    if (on()) note(severity === 'bad' ? 520 : 880, { dur: 0.08, gain: 0.12, type: 'triangle' });
  },
  done() { if (on()) [79, 84].forEach((m, k) => note(hz(m), { at: k * 0.12, dur: 0.6, gain: 0.1 })); },
};

// ---------------------------------------------------------------- similarity tone
export function toneStart() {
  if (!on() || !store.tone || tone) return;
  const base = 196; // G3
  const a = ctx.createOscillator(), b = ctx.createOscillator();
  a.type = 'sine'; b.type = 'sine'; a.frequency.value = base; b.frequency.value = base;
  const lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 900; lp.Q.value = 0.7;
  const g = ctx.createGain(); g.gain.value = 0;
  a.connect(lp); b.connect(lp); lp.connect(g).connect(toneBus);
  a.start(); b.start();
  g.gain.setTargetAtTime(0.05, ctx.currentTime, 0.3);
  tone = { a, b, lp, g };
}
export function toneUpdate(score) {
  if (!tone) return;
  const t = ctx.currentTime;
  if (score == null) { tone.g.gain.setTargetAtTime(0.012, t, 0.2); return; }
  const miss = Math.max(0, Math.min(1, (100 - score) / 60));
  tone.b.detune.setTargetAtTime(miss * 70, t, 0.12);          // cents: beating grows with error
  tone.lp.frequency.setTargetAtTime(1500 - miss * 1150, t, 0.15); // darker as you drift away
  tone.g.gain.setTargetAtTime(0.05, t, 0.2);
}
export function toneStop() {
  if (!tone) return;
  const { a, b, g } = tone; tone = null;
  g.gain.setTargetAtTime(0, ctx.currentTime, 0.15);
  setTimeout(() => { try { a.stop(); b.stop(); } catch { /* */ } }, 600);
}

// ---------------------------------------------------------------- speech clips
async function manifest(lang) {
  return (manifests[lang] ??= fetch(`/static/audio/${lang}/manifest.json`).then((r) => r.json()).catch(() => ({ clips: {} })));
}
async function buffer(lang, key) {
  const id = `${lang}/${key}`;
  if (buffers.has(id)) return buffers.get(id);
  const p = (async () => {
    const m = await manifest(lang);
    if (!m.clips[key]) return null;
    const data = await (await fetch(`/static/audio/${lang}/${m.clips[key].file}`)).arrayBuffer();
    return await ctx.decodeAudioData(data);
  })().catch(() => null);
  buffers.set(id, p);
  return p;
}
export function preload(keys) {
  if (!ctx) return;
  keys.forEach((k) => buffer(i18n.lang, k));
}

export function stopSpeech() {
  if (current) { try { current.onended = null; current.stop(); } catch { /* */ } current = null; }
  if (window.speechSynthesis && synthBusy) { window.speechSynthesis.cancel(); synthBusy = false; }
}

// Fallback voice: the browser's own speech synthesis (Web Speech API), for sentences that have no
// pre-rendered clip (new moves, warnings added later). Resolves when the sentence has been spoken.
let synthBusy = false;
function speakText(text, interrupt) {
  const ss = window.speechSynthesis;
  if (!ss || !text) return Promise.resolve();
  if (!interrupt && (synthBusy || current)) return Promise.resolve();
  if (interrupt) ss.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = i18n.lang === 'tr' ? 'tr-TR' : 'en-US';
  const v = ss.getVoices().find((x) => x.lang?.toLowerCase().startsWith(i18n.lang));
  if (v) u.voice = v;
  u.rate = 1.0;
  synthBusy = true;
  return new Promise((resolve) => {
    const done = () => { synthBusy = false; resolve(); };
    u.onend = done; u.onerror = done;
    setTimeout(done, 9000);   // never hang the guided replay on a silent engine
    ss.speak(u);
  });
}

// Plays a clip; resolves when it ends (or immediately if speech is off). A key without a clip is
// read by the browser's speech synthesis; `text` speaks an arbitrary sentence the same way.
export async function say(key, { interrupt = true, text = null } = {}) {
  if (store.sound !== 'voice') return;
  if (text) return speakText(text, interrupt);
  if (!interrupt && (current || synthBusy)) return;
  const buf = ctx ? await buffer(i18n.lang, key) : null;
  if (!buf) {
    const s = tIn(i18n.lang, key);
    return s && s !== key ? speakText(s, interrupt) : undefined;
  }
  if (interrupt) stopSpeech();
  if (toneBus) toneBus.gain.setTargetAtTime(0.35, ctx.currentTime, 0.05);  // duck the tone
  const src = ctx.createBufferSource(); src.buffer = buf; src.connect(speechBus);
  current = src;
  return new Promise((resolve) => {
    src.onended = () => {
      if (current === src) current = null;
      if (toneBus && !current) toneBus.gain.setTargetAtTime(1, ctx.currentTime, 0.2);
      resolve();
    };
    src.start();
  });
}
export const speaking = () => !!current;
