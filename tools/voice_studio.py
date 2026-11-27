"""
Studio-quality voice pack, rendered once with an open model and committed like the edge-tts one.

The phrase set is finite (every correction, countdown, hint, verdict and the scores 0-100), so
quality matters far more than speed: every clip is rendered several times, each take is
transcribed by Whisper, and the take that says exactly the text wins. One designed voice per
language is cloned for every clip, so the coach sounds like the same person throughout.

Model: VoxCPM2 (openbmb/VoxCPM2, Apache-2.0, 2B, 48 kHz, Turkish and English). Runs on a CUDA
GPU (Colab L4/A100: ~15 min for both languages) or on Apple Silicon (MPS: ~2 h).

    pip install voxcpm transformers num2words pyloudnorm soundfile     # + ffmpeg on PATH

    # 1. design: N candidate voices for a calibration sentence; listen and pick one
    python tools/voice_studio.py design --lang tr --takes 6
    # 2. render every phrase in the picked voice (resumable; only missing / changed clips)
    python tools/voice_studio.py render --lang tr --pick 3
    # same voice for English as well (one coach, two languages):
    python tools/voice_studio.py render --lang en --pick 3 --voice-from tr

    # Colab: pack the inputs here, run tools/voice_studio.ipynb there, unpack the result here
    python tools/voice_studio.py pack                  # -> voice_job.zip
    python tools/voice_studio.py unpack voice_pack.zip # -> static/audio/<lang>/

Design takes and raw renders live in build/voice/ (not committed).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import zipfile

try:
    import numpy as np
except ImportError:                              # only design / render need it; pack and unpack run anywhere
    np = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
I18N = os.path.join(ROOT, "static", "i18n")
OUT = os.path.join(ROOT, "static", "audio")
WORK = os.path.join(ROOT, "build", "voice")
ENGINE = "voxcpm2"
MODEL = "openbmb/VoxCPM2"
SR_OUT = 48000
LUFS = -16.0

DESCRIBE = ("(A warm, clear female voice of a friendly sports coach in her thirties; calm, confident and "
            "encouraging; natural pace; studio recording, close microphone)")
CALIBRATION = {
    "tr": "Merhaba, ben senin koçunum. Sağ dirseğini biraz daha bük, dizlerini esnek tut ve topu yukarı doğru bırak.",
    "en": "Hi, I'm your coach. Bend your right elbow a little more, keep your knees soft and release the ball upwards.",
}
ASR_LANG = {"tr": "turkish", "en": "english"}


# ---------------------------------------------------------------- text
def phrases(lang):
    """key -> text shown in the manifest (the same set build_voice.py renders)."""
    with open(os.path.join(I18N, f"{lang}.json"), encoding="utf-8") as fh:
        v = dict(json.load(fh)["voice"])
    tpl = v.pop("score_template")
    for n in range(101):
        v[f"score.{n}"] = tpl.format(n=n)
    return v


TR_ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
TR_TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]


def turkish_number(n):
    """Turkish numbers as separate words ("seksen yedi"); num2words glues them together."""
    if n == 0:
        return "sıfır"
    words = []
    if n >= 1000:
        k, n = divmod(n, 1000)
        words += ([] if k == 1 else [turkish_number(k)]) + ["bin"]
    if n >= 100:
        h, n = divmod(n, 100)
        words += ([] if h == 1 else [TR_ONES[h]]) + ["yüz"]
    words += [w for w in (TR_TENS[n // 10], TR_ONES[n % 10]) if w]
    return " ".join(words)


def spoken(text, lang):
    """What the model is asked to say: digits spelled out, so no number is ever guessed."""
    if lang == "tr":
        return re.sub(r"\d+", lambda m: turkish_number(int(m.group())), text)
    from num2words import num2words
    return re.sub(r"\d+", lambda m: num2words(int(m.group()), lang=lang), text)


def norm(text, lang):
    """Comparable form of a sentence: spelled numbers, Turkish-aware lower case, no punctuation."""
    text = spoken(text, lang)
    if lang == "tr":
        text = text.replace("I", "ı").replace("İ", "i")
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def cer(ref, hyp):
    """Character error rate (Levenshtein distance / reference length)."""
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / len(ref)


# ---------------------------------------------------------------- audio
def finish(wav, sr):
    """Trim silence, even out loudness, keep peaks below -1 dBFS. Returns float32 mono at sr."""
    import pyloudnorm
    x = np.asarray(wav, np.float32).reshape(-1)
    if not len(x) or not np.isfinite(x).all() or np.abs(x).max() < 1e-4:
        return None
    hop = int(sr * 0.01)
    rms = np.sqrt(np.convolve(x ** 2, np.ones(hop) / hop, mode="same") + 1e-12)
    on = np.where(rms > rms.max() * 10 ** (-40 / 20))[0]
    a, b = max(0, on[0] - int(0.03 * sr)), min(len(x), on[-1] + int(0.12 * sr))
    x = x[a:b].copy()
    f = min(len(x) // 2, int(0.008 * sr))
    if f:
        ramp = np.linspace(0, 1, f, dtype=np.float32)
        x[:f] *= ramp
        x[-f:] *= ramp[::-1]
    meter = pyloudnorm.Meter(sr)
    probe = np.pad(x, (0, max(0, int(0.5 * sr) - len(x))))     # the meter needs at least one 400 ms block
    loud = meter.integrated_loudness(probe)
    if np.isfinite(loud):
        x = x * 10 ** ((LUFS - loud) / 20)
    peak = np.abs(x).max()
    if peak > 10 ** (-1 / 20):
        x = x * (10 ** (-1 / 20) / peak)
    return x.astype(np.float32)


def write_mp3(x, sr, path):
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, x, sr, subtype="PCM_24")
    try:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", tmp.name, "-ac", "1", "-ar", str(SR_OUT),
                        "-c:a", "libmp3lame", "-q:a", "2", path + ".part.mp3"], check=True)
        os.replace(path + ".part.mp3", path)
    finally:
        os.remove(tmp.name)


# ---------------------------------------------------------------- models
class Studio:
    def __init__(self, asr_model="openai/whisper-large-v3-turbo", verify=True):
        import torch
        from voxcpm import VoxCPM
        self.torch = torch
        self.tts = VoxCPM.from_pretrained(MODEL, load_denoiser=False)
        self.sr = self.tts.tts_model.sample_rate
        self.asr = None
        if verify:
            from transformers import pipeline
            dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            self.asr = pipeline("automatic-speech-recognition", model=asr_model, device=dev,
                                dtype=torch.float16 if dev == "cuda" else torch.float32)

    def say(self, text, seed, prompt=None):
        self.torch.manual_seed(seed)
        kw = dict(text=text, cfg_value=2.0, inference_timesteps=10)
        if prompt:   # clone the picked voice: its audio plus the exact words it says
            kw.update(prompt_wav_path=prompt["wav"], prompt_text=prompt["text"], reference_wav_path=prompt["wav"])
        return self.tts.generate(**kw)

    def hear(self, x, lang):
        if self.asr is None:
            return None
        n = int(len(x) * 16000 / self.sr)
        x16 = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        out = self.asr({"raw": x16, "sampling_rate": 16000},
                       generate_kwargs={"language": ASR_LANG[lang], "task": "transcribe"})
        return out["text"].strip()


def pick_take(takes, lang, target):
    """Lowest CER wins; among equally accurate takes the one closest to the median length
    (neither rushed nor dragged)."""
    med = np.median([len(x) for x, _ in takes])
    ref = norm(target, lang)
    scored = []
    for x, heard in takes:
        e = cer(ref, norm(heard, lang)) if heard is not None else 0.0
        scored.append((round(e, 3), abs(len(x) - med), x, heard, e))
    scored.sort(key=lambda s: (s[0], s[1]))
    return scored[0][2], scored[0][3], scored[0][4]


# ---------------------------------------------------------------- commands
def cmd_design(a):
    import soundfile as sf
    st = Studio(a.asr, verify=not a.no_verify)
    d = os.path.join(WORK, a.lang, "design")
    os.makedirs(d, exist_ok=True)
    text = CALIBRATION[a.lang]
    print(f"[{a.lang}] {a.takes} voice designs of: {text}")
    for k in range(a.takes):
        x = finish(st.say(a.describe + spoken(text, a.lang), seed=1000 + k), st.sr)
        if x is None:
            print(f"  {k}: silent take, skipped")
            continue
        p = os.path.join(d, f"{k}.wav")
        sf.write(p, x, st.sr)
        heard = st.hear(x, a.lang)
        e = cer(norm(text, a.lang), norm(heard, a.lang)) if heard is not None else None
        print(f"  {k}: {p}  {len(x) / st.sr:.1f} s" + (f"  CER {e:.1%}  heard: {heard}" if e is not None else ""))
    print("listen, then: render --lang", a.lang, "--pick <n>")


def cmd_render(a):
    src = a.voice_from or a.lang
    prompt_wav = os.path.join(WORK, src, "design", f"{a.pick}.wav")
    if not os.path.exists(prompt_wav):
        sys.exit(f"{prompt_wav} not found: run design --lang {src} first")
    prompt = {"wav": prompt_wav, "text": spoken(CALIBRATION[src], src)}
    voice_id = hashlib.md5(open(prompt_wav, "rb").read()).hexdigest()[:10]
    d = os.path.join(a.out, a.lang)
    os.makedirs(d, exist_ok=True)
    man_path = os.path.join(d, "manifest.json")
    old = {}
    if os.path.exists(man_path):
        with open(man_path, encoding="utf-8") as fh:
            m = json.load(fh)
        if m.get("engine") == ENGINE:
            old = m.get("clips", {})
    items = phrases(a.lang)
    if a.only:
        keep = set(a.only.split(","))
        items = {k: v for k, v in items.items() if k in keep}
    clips, todo = dict(old), []
    for key, text in items.items():
        sig = hashlib.md5(f"{ENGINE}|{voice_id}|{text}".encode("utf-8")).hexdigest()[:10]
        if a.force or old.get(key, {}).get("sig") != sig or not os.path.exists(os.path.join(d, f"{key}.mp3")):
            todo.append((key, text, sig))
        else:
            clips[key] = old[key]
    print(f"[{a.lang}] voice {src}/{a.pick} ({voice_id}): {len(todo)} of {len(items)} clips to render, {a.takes} takes each")
    st = Studio(a.asr, verify=not a.no_verify)
    report = []

    def save_manifest():
        with open(man_path, "w", encoding="utf-8") as fh:
            json.dump({"engine": ENGINE, "voice": f"VoxCPM2, designed voice {src}/{a.pick} ({voice_id})",
                       "clips": dict(sorted(clips.items()))}, fh, ensure_ascii=False, indent=1)

    for n, (key, text, sig) in enumerate(todo, 1):
        say = spoken(text, a.lang)
        takes = []
        for k in range(a.takes):
            x = finish(st.say(say, seed=7 + k, prompt=prompt), st.sr)
            if x is None:
                continue
            takes.append((x, st.hear(x, a.lang)))
            if takes[-1][1] is not None and cer(norm(text, a.lang), norm(takes[-1][1], a.lang)) == 0 and k + 1 >= a.min_takes:
                break   # a perfect take: no need to keep rolling the dice
        if not takes:
            print(f"  {key}: no usable take")
            continue
        x, heard, e = pick_take(takes, a.lang, text)
        write_mp3(x, st.sr, os.path.join(d, f"{key}.mp3"))
        clips[key] = {"file": f"{key}.mp3", "text": text, "sig": sig}
        report.append((e, key, text, heard))
        flag = "" if e < 0.05 else "  <-- check"
        print(f"  [{n}/{len(todo)}] {key}: {len(x) / st.sr:.1f} s, {len(takes)} takes, CER {e:.1%}{flag}")
        if n % 10 == 0:
            save_manifest()
    save_manifest()
    bad = [r for r in report if r[0] >= 0.05]
    if bad:
        print("\nClips whose best take was not transcribed exactly (listen to these; re-render with --only KEY --takes 6):")
        for e, key, text, heard in sorted(bad, reverse=True):
            print(f"  {key}  CER {e:.1%}\n    want:  {text}\n    heard: {heard}")
    print("done:", d)


def cmd_pack(a):
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.abspath(__file__), "tools/voice_studio.py")
        for f in os.listdir(I18N):
            if f.endswith(".json"):
                z.write(os.path.join(I18N, f), f"static/i18n/{f}")
    print("wrote", a.out)


def cmd_unpack(a):
    with zipfile.ZipFile(a.zip) as z:
        names = [n for n in z.namelist() if n.startswith("static/audio/") and not n.endswith("/")]
        langs = sorted({n.split("/")[2] for n in names})
        for lang in langs:                       # replace the language folder as a whole: no stale clips
            shutil.rmtree(os.path.join(OUT, lang), ignore_errors=True)
        for n in names:
            dst = os.path.join(ROOT, *n.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(n) as src, open(dst, "wb") as fh:
                shutil.copyfileobj(src, fh)
    print("installed:", ", ".join(f"static/audio/{lang}" for lang in langs))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--lang", choices=sorted(CALIBRATION), required=True)
    common.add_argument("--asr", default="openai/whisper-large-v3-turbo", help="Whisper model used to check every take")
    common.add_argument("--no-verify", action="store_true", help="skip the Whisper check (faster, no take selection)")
    p = sub.add_parser("design", parents=[common])
    p.add_argument("--takes", type=int, default=6)
    p.add_argument("--describe", default=DESCRIBE, help="voice description, in parentheses")
    p = sub.add_parser("render", parents=[common])
    p.add_argument("--pick", type=int, required=True, help="number of the design take to use as the voice")
    p.add_argument("--voice-from", choices=sorted(CALIBRATION), help="use a voice designed for another language")
    p.add_argument("--takes", type=int, default=3, help="maximum takes per clip")
    p.add_argument("--min-takes", type=int, default=1, help="takes before a perfect one may stop the search")
    p.add_argument("--only", help="comma-separated clip keys")
    p.add_argument("--force", action="store_true")
    p.add_argument("--out", default=OUT, help="audio folder (default: static/audio)")
    p = sub.add_parser("pack")
    p.add_argument("--out", default="voice_job.zip")
    p = sub.add_parser("unpack")
    p.add_argument("zip")
    a = ap.parse_args()
    {"design": cmd_design, "render": cmd_render, "pack": cmd_pack, "unpack": cmd_unpack}[a.cmd](a)


if __name__ == "__main__":
    main()
