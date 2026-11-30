# HareketKoçu

**Movement analysis against a reference video.** Pick a movement, perform it in front of a webcam,
and the system compares your skeleton with the reference frame by frame: where you diverge, by how
many degrees, and how to correct it. Every step of the image-processing chain can be inspected on
the real frames of your attempt.

Image Processing course project. Two basketball movements are included: the group's own jump shot and a set shot
from public footage. The interface and the spoken feedback are bilingual (Turkish / English).

## Quick start

| | |
|---|---|
| **Windows** | double-click `baslat.bat` |
| **macOS / Linux** | run `./baslat.command` (Finder: double-click) |

The first start installs the packages (about 1–2 GB, mostly PyTorch), downloads the two pose models
(about 60 MB) and the sample clips, and analyses the references once (up to a minute on a laptop); then the browser opens `http://127.0.0.1:5050`. By hand:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tools/fetch_moves.py                            # stock sample clips (not stored in git)
python app.py
```

The camera is opened by the browser (Chrome or Edge recommended), so the first live attempt asks
for camera permission there. Everything runs offline once installed.

## Presenting

See **[docs/DEMO.md](docs/DEMO.md)**: a 5-minute run sheet with a backup plan. The keyboard drives everything:

| Key | |
|---|---|
| `1` – `4` | Movement · Perform · Results · How it works |
| `Space` | start a live attempt / play–pause |
| `Enter` | finish the live attempt and analyze |
| `←` `→` | one frame (with `Shift`: ten) |
| `N` `P` | next / previous moment of difference |
| `G` | guided replay: stops at the 3 largest differences and says the correction |
| `L` | Turkish ⇄ English |
| `M` | sound: voice + tones → tones only → off |
| `F` | full screen |

## How it works

| Stage | What happens | Code |
|---|---|---|
| 1 Input | OpenCV decodes the video frame by frame | `core/motion.py` |
| 2 Network input | letterbox to 640 × 640 | `core/pose_detector.py` |
| 3 Person detection | YOLOv8m-pose for recorded video (detected once, cached), YOLOv8n-pose for the live camera; main person chosen by area, confidence and continuity | `core/pose_detector.py` |
| 4 Keypoints | 17 COCO keypoints; small subjects are cropped and re-inferred; left/right swaps repaired | `core/pose_detector.py` |
| 5 Joint angles | 8 joint angles + torso lean: scale- and position-invariant features | `core/features.py` |
| 6 Signal cleaning | keypoint trajectories smoothed without lag (confidence-weighted local quadratic fit over ±0.1 s, one robust pass), impossible-speed angle spikes rejected, short gaps interpolated | `core/features.py` |
| 7 Time alignment | subsequence DTW finds every repetition; DTW aligns each frame-to-frame | `core/comparator.py` |
| 8 Scoring | tolerance curve per joint, weighted RMS per frame; pose × range of motion + timing | `core/comparator.py`, `core/analysis.py` |

Live mode (`core/live.py`) runs stages 1–5 and 8 per camera frame, with a One Euro filter
(`core/filters.py`) and a reaction-delay window instead of DTW. It keeps the frames and their
keypoints, so the detailed analysis after a live attempt needs no second detection pass.

The analysis writes a language-neutral report (`results/<id>/report.json`) and an aligned
side-by-side video of raw pixels (`core/aligned.py`). The browser draws every overlay as vectors
from the stored keypoints, so changing the language or the layers never re-renders anything.

A second video, `overlay.mp4` (`core/overlay.py`), blends the user's frame 50/50 onto the DTW-matched reference
frame after a shoulder+hip similarity alignment (reference skeleton blue, yours orange, wrong joints red,
Turkish cue burned in). It is the **Overlay (transparent)** tab of the results screen; if it cannot be
rendered the analysis still succeeds and the report's `blend.error` says why.

## Sound

Feedback is designed to work without speech: countdown ticks, a correction pulse panned to the side
of the body that is wrong and pitched by body region, a repetition arpeggio whose shape encodes the
score, and an optional continuous tone that beats more as you drift from the reference
(`static/js/audio.js`).

Speech is layered on top using pre-rendered clips committed under `static/audio/`, so the demo
needs neither internet nor an API key. The phrase set is finite (corrections, countdown, hints,
verdicts and the scores 0–100), so the clips are rendered once, offline, with as much care as wanted:

- **Studio pack** (`tools/voice_studio.py`, open model VoxCPM2): one designed voice per language,
  cloned for every clip; each clip is rendered up to three times and Whisper checks every take, so
  the clip that ends up in the app says exactly its text. Loudness is evened out (−16 LUFS).
  Runs on a CUDA GPU or Apple Silicon; `tools/voice_studio.ipynb` does it on Colab:

  ```bash
  python tools/voice_studio.py pack                  # upload voice_job.zip to the notebook
  python tools/voice_studio.py unpack voice_pack.zip # install what the notebook produced
  ```
- **Quick fallback** (`tools/build_voice.py`, Microsoft neural voices through edge-tts, internet
  at build time only). It leaves a studio pack alone unless given `--force`.

After changing a phrase in `static/i18n/<lang>.json`, render again: only changed clips are redone.

## Adding a movement

Create `moves/<id>/move.json` (copy one of the existing ones) and put one clean repetition at
`moves/<id>/reference.mp4`; recorded attempts go to `moves/<id>/attempts/`. Clips from a stock
library can be described in `"sources"` with URL and trim times instead, and
`python tools/fetch_moves.py` will download and cut them. **[docs/FILMING.md](docs/FILMING.md)**
explains how to record clips that compare well.

## Project layout

```
app.py                Flask server: pages, API, live frames
main.py               command line (python main.py analyze set-shot attempt.mp4)
core/                 pose detection, features, comparison, DTW, analysis, live session
moves/                the movement library
static/               interface (vanilla ES modules, no build step), fonts, i18n, voice clips
templates/index.html  page shell
tools/                fetch_moves.py, voice_studio.py (+ Colab notebook), build_voice.py
tests/                python -m pytest -q
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

`tests/test_core.py` covers the engine with synthetic data. `tests/test_pipeline.py` runs on the
real clips: self-comparison, score ordering, the live session and its recording cache, the HTTP
API, and that the score recomputed in the "Scoring" view matches the server's.

## Course report

Rebuild the PDF report (`docs/HareketKocu_Rapor.pdf`, Turkish): `python tools/build_report.py` (needs `pip install reportlab`).

## Credits and licenses

- Pose model: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- Jump shot clips (`orijinal.mp4`, `test.mp4`): recorded by the project group
- Set shot clips: [Mixkit](https://mixkit.co/license/#videoFree) #2284, #2278, #2287 (Mixkit Stock Video Free License; downloaded by `tools/fetch_moves.py`, not redistributed)
- Voice clips: generated with the open model [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0) by `tools/voice_studio.py`, every take checked with [Whisper](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT)
