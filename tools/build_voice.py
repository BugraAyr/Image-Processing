"""
Builds the spoken-feedback clip pack from static/i18n/<lang>.json ("voice" section).

    pip install -r requirements-dev.txt
    python tools/build_voice.py                 # all languages, only missing / changed clips
    python tools/build_voice.py --force         # re-render everything
    python tools/build_voice.py --voice-tr tr-TR-AhmetNeural

Clips are rendered once with Microsoft's neural voices (edge-tts, needs internet at build time
only) and committed under static/audio/<lang>/, so the app speaks with natural voices fully
offline. For studio quality see tools/voice_studio.py (open model on a GPU, every take checked by
Whisper); this script stays as the quick, no-GPU fallback. The phrase set is finite: every correction, countdown, hint, verdict and the
scores 0–100, which is why pre-rendering beats any runtime TTS here.
"""
import argparse
import asyncio
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
I18N = os.path.join(ROOT, "static", "i18n")
OUT = os.path.join(ROOT, "static", "audio")
VOICES = {"tr": "tr-TR-EmelNeural", "en": "en-US-AvaMultilingualNeural"}


def phrases(lang):
    with open(os.path.join(I18N, f"{lang}.json"), encoding="utf-8") as fh:
        v = dict(json.load(fh)["voice"])
    tpl = v.pop("score_template")
    for n in range(101):
        v[f"score.{n}"] = tpl.format(n=n)
    return v


async def render(text, voice, path, rate):
    import edge_tts
    tmp = path + ".part"
    await edge_tts.Communicate(text, voice, rate=rate).save(tmp)
    os.replace(tmp, path)


async def build(lang, voice, force, rate, parallel=6):
    d = os.path.join(OUT, lang)
    os.makedirs(d, exist_ok=True)
    man_path = os.path.join(d, "manifest.json")
    old = {}
    if os.path.exists(man_path):
        with open(man_path, encoding="utf-8") as fh:
            m = json.load(fh)
        if m.get("engine", "edge-tts") != "edge-tts" and not force:
            # a studio pack (tools/voice_studio.py) is in place: never replace it by accident
            print(f"[{lang}] keeps the {m['engine']} voice pack; tools/voice_studio.py renders changed phrases (--force overrides)")
            return
        old = m.get("clips", {})
    items = phrases(lang)
    sem = asyncio.Semaphore(parallel)
    clips, todo = {}, []
    for key, text in items.items():
        sig = hashlib.md5(f"{voice}|{rate}|{text}".encode("utf-8")).hexdigest()[:10]
        clips[key] = {"file": f"{key}.mp3", "text": text, "sig": sig}
        if force or old.get(key, {}).get("sig") != sig or not os.path.exists(os.path.join(d, f"{key}.mp3")):
            todo.append(key)

    async def one(key):
        async with sem:
            for attempt in range(3):
                try:
                    await render(items[key], voice, os.path.join(d, f"{key}.mp3"), rate)
                    return
                except Exception as e:  # network hiccup: retry
                    if attempt == 2:
                        print(f"  {lang}/{key}: {e}")
                    await asyncio.sleep(1.5)

    print(f"[{lang}] {voice}: {len(todo)} of {len(items)} clips to render")
    await asyncio.gather(*(one(k) for k in todo))
    for f in os.listdir(d):  # remove clips of phrases that no longer exist
        if f.endswith(".mp3") and f[:-4] not in clips:
            os.remove(os.path.join(d, f))
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump({"engine": "edge-tts", "voice": voice, "rate": rate, "clips": clips}, fh, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--rate", default="+0%")
    for lang, v in VOICES.items():
        ap.add_argument(f"--voice-{lang}", default=v)
    args = ap.parse_args()
    for lang in VOICES:
        asyncio.run(build(lang, getattr(args, f"voice_{lang}"), args.force, args.rate))
    print("done")


if __name__ == "__main__":
    main()
