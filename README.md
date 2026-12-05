# HareketKoçu

**Movement analysis against a reference video.** Pick a movement, perform it in front of a webcam,
and the system compares your skeleton with the reference frame by frame: where you diverge, by how
many degrees, and how to correct it. Every step of the image-processing chain can be inspected on
the real frames of your attempt.

Image Processing course project. The library holds eight movements: two basketball shots (the
group's own jump shot; a set shot from public footage, with attempts by the same player and by two
other players), two yoga moves (a Warrior I → II flow; a seated side bend done by two different people
in the same class), and four exercises with labelled correct and deliberately wrong takes (squat,
biceps curl, lunge, plank). The interface and the spoken feedback are bilingual (Turkish / English).

> **Türkçe özet.** HareketKoçu, bir hareketi referans videoyla kıyaslayan bir Görüntü İşleme dersi
> projesidir. Kamerada ya da kayıtlı videoda kişinin iskeleti çıkarılır (MediaPipe Pose, istenirse
> YOLOv8), hareket zamanda DTW ile, uzayda kalça merkezi ve gövde ölçeğiyle referansa hizalanır, fark
> anları eklem açıları ve duruş kontrolleriyle bulunur ve düzeltme Türkçe yazılı ve sesli söylenir.
> Kütüphanede basketbol şutları, yoga hareketleri ve doğru/yanlış örnekli egzersizler var.
> Çalıştırmak için Windows'ta `baslat.bat`, macOS/Linux'ta `./baslat.command`.

## Quick start

| | |
|---|---|
| **Windows** | double-click `baslat.bat` |
| **macOS / Linux** | run `./baslat.command` (Finder: double-click) |

The first start installs the packages (about 1–2 GB, mostly PyTorch for the optional YOLO model),
downloads the MediaPipe pose models (about 40 MB) and the sample clips, and analyses the references
once (a few minutes on a laptop CPU); then the browser opens `http://127.0.0.1:5050`. Later starts take
seconds. By hand:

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
| `G` | guided replay: stops at every moment of difference (up to 12) and says the corrections |
| `V` | video view: side by side → aligned overlay → unaligned overlay |
| `R` | play the current segment on repeat (again: stop) |
| `L` | Turkish ⇄ English |
| `M` | sound: voice + tones → tones only → off |
| `F` | full screen |

## Using the results screen

- **Score and sub-scores** at the top; a warning appears when the attempt hardly resembles the
  reference ("this may not be the reference movement") or the camera angle differs.
- **Video**: side by side, aligned overlay or unaligned overlay (`V`). With speech on, playback stops
  on each moment of difference, reads its correction (and those of the joints that differ at the
  same moment), then plays on; Play / `Space` skips the sentence.
- **Segment strip** under the video: grey = not judged, green = correct, red / amber = a numbered
  moment of difference. Click a segment to play it on repeat (`R`); *Copy link* gives an address
  (`#/results/<id>/s<k>`) that opens the result right at that segment.
- **Moments of difference** on the right: the correction, the joint or body measure, your value
  against the reference's (degrees, or % of a body length for position checks); ↻ loops that moment.
- **Settings** (top right): strictness, camera, repetitions, reference speed, and the **pose model**
  (MediaPipe or YOLOv8); switching the model prepares the references again.

## How it works

| Stage | What happens | Code |
|---|---|---|
| 1 Input | OpenCV decodes the video frame by frame | `core/motion.py` |
| 2 Network input | letterbox to the detector input (MediaPipe 224 × 224, YOLO 640 × 640) | `core/pose_detector.py` |
| 3 Person detection | **MediaPipe Pose Landmarker** (default): *heavy* model for recorded video (detected once, cached), *full* for the live camera; YOLOv8m/n-pose with `POSE_BACKEND=yolo`. Main person chosen by area, confidence and continuity; if MediaPipe misses a small person, square crops are searched at a larger scale | `core/pose_detector.py` |
| 4 Keypoints | MediaPipe's 33 landmarks mapped onto the 17 COCO body points (visibility = confidence); small subjects are cropped and re-inferred; left/right swaps repaired | `core/pose_detector.py` |
| 5 Joint angles | 8 joint angles + torso lean: scale- and position-invariant features | `core/features.py` |
| 6 Signal cleaning | keypoint trajectories smoothed without lag (confidence-weighted local quadratic fit over ±0.1 s, one robust pass), impossible-speed angle spikes rejected, short gaps interpolated | `core/features.py` |
| 7 Time alignment | subsequence DTW finds every repetition; DTW aligns each frame-to-frame | `core/comparator.py` |
| 8 Scoring | tolerance curve per joint, weighted RMS per frame; pose × range of motion + timing | `core/comparator.py`, `core/analysis.py` |
| 8b Form checks | faults angles miss or misname: stance width, knees caving in (front view), hip line in a plank, front knee past the toes (side view); ratios of body lengths, on the DTW-matched frames, as extra moments of difference | `core/form_checks.py` |
| 9 Segments | the user video cut into consecutive segments (not judged / correct / each error moment); the strip under the video plays one on repeat, `#/results/<id>/s<k>` opens it directly | `core/analysis.py`, `static/js/views/results.js` |

Live mode (`core/live.py`) runs stages 1–5 and 8 per camera frame, with a One Euro filter
(`core/filters.py`) and a reaction-delay window instead of DTW, using the fast model (MediaPipe
*full*; YOLOv8n with `POSE_BACKEND=yolo`). It records the frames, their keypoints and which frames were inside a
repetition. When the attempt is analyzed, those repetition frames (±0.3 s) are detected again with
the accurate model (MediaPipe *heavy* or YOLOv8m: too slow for live, fine once afterwards), so a
live attempt is measured as precisely as a recorded video. This adds about 2–3 s per second of
repetition before the result opens; the progress is shown on the analysis screen.

The analysis writes a language-neutral report (`results/<id>/report.json`) and an aligned
side-by-side video of raw pixels (`core/aligned.py`). The browser draws every overlay as vectors
from the stored keypoints, so changing the language or the layers never re-renders anything.

### Overlay: the reference drawn on your video

`core/overlay.py` renders the comparison the course brief asks for: one video, the user's own
frames, with the reference skeleton (translucent blue) and the user's skeleton (orange) on top. Joints
out of tolerance are red, and a red line joins the reference and user position of the limb end that
differs. Both alignment stages are visible on every frame:

| Stage | Method | Shown as |
|---|---|---|
| Temporal | DTW on the joint-angle sequences (above); user frame *i* shows reference frame `u2r[i]` | `Ref f75 = User f66` label and a small plot of the DTW path against equal frame numbers |
| Spatial | the reference pose is moved into the user's image: `p = s·F·(p_ref − pelvis_ref) + pelvis_user`. Pelvis = midpoint of the hips (per frame); `s` = median of user torso length / reference torso length over the DTW-matched frame pairs, so both are measured in the same pose (one value per clip); `F` = horizontal reflection only when the user mirrors the reference, else identity. **No rotation**: both cameras are level, and a fitted rotation would cancel the torso lean being compared. Limbs are never moved one by one. | `Space: pelvis-centred, torso scale ×1.20` |

Hidden limbs: with MediaPipe, a limb behind the body (the far arm raised behind the near one) is still
placed, with a low visibility; it is drawn dashed and thin and is not compared.

Missing landmarks: a keypoint below confidence 0.35 (MediaPipe: the lower of visibility and presence,
and zero for a landmark outside the image; YOLO: keypoint confidence) is neither drawn nor compared. Elbow and knee angles below 20° are anatomically impossible (collapsed keypoints)
and are dropped too. When the hips are
missing for up to 0.5 s, the pelvis is interpolated from the neighbouring frames and the frame is
marked "position estimated"; in a longer gap (the player left the picture) the video says "user not
visible" and draws no reference. With no usable pelvis in the whole clip the reference falls back to
its own image position and the video says "NO SPATIAL ALIGNMENT".

The analysis renders two versions: **aligned** (`overlay.mp4`) and **unaligned** (`overlay_raw.mp4`:
equal frame numbers, reference at its own image position), so the contribution of the alignment is
visible. The results screen switches between side by side, aligned and unaligned (`V`). The command
line can also render each stage on its own:

```bash
python main.py analyze jump-shot moves/jump-shot/attempts/teammate-take.mp4 --overlays all --lang en
# -> results/<id>/overlay.mp4, overlay_raw.mp4, overlay_time_only.mp4, overlay_space_only.mp4
```

Labels in the overlay videos are burned in, in the interface language at the time of the analysis
(command line: `--lang`, default English). If a render fails, the analysis still succeeds and
`blends.<variant>.error` in the report says why.

### Checking the alignment against a known answer

`tools/make_cases.py` makes two edited copies of the jump-shot reference for which the right
alignment is known, and `scripts/alignment_check.py` measures both stages against it
(`eval_report/alignment.md`, plus all four overlay videos of each case):

```bash
python tools/make_cases.py          # moves/jump-shot/attempts/synthetic-*.mp4 + ground truth .json
python scripts/alignment_check.py   # -> eval_report/alignment.md, alignment.json
```

| Case | Measure | Without alignment | With alignment |
|---|---|---|---|
| Slower, with a 0.6 s pause (182 vs 147 frames) | frames from the true reference frame, mean (max) | 14.7 (45), equal frame numbers | 0.24 (2), DTW |
| Shrunk to 0.6× and moved to the lower right | drawn reference joint to user joint, in torso lengths | 4.63 | 0.105 (scale found 0.596) |

Measured with MediaPipe. The aligned error equals the detector noise floor (same person, true
timing): 0.052 and 0.104 torso lengths; the small, distant copy is noisier for MediaPipe than for
YOLO (0.061 in v4). Both clips are synthetic (the reference person against themself) and are labelled so in the
app; they test the alignment, not the coaching.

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
A sentence without a rendered clip (for example a newly added warning) is read by the browser's own
speech synthesis (Web Speech API) instead of staying silent.

Spoken warnings on the results screen: the score and verdict when it opens (plus a warning when the
attempt hardly resembles the reference); during playback the video pauses on each moment of
difference until its correction and those of the joints differing at the same moment have been read;
the correction of a segment when it is opened from the strip; and the guided replay (`G`).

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
tools/                fetch_moves.py, make_cases.py, build_one_page.py, build_report.py, voice tools
scripts/              alignment_check.py, benchmark.py, preflight.py
docs/                 one-page report, detailed report (Turkish), demo run sheet, filming guide
tests/                python -m pytest -q
```

## Tested environment

- v5 (MediaPipe): Linux x86-64, Python 3.13.18, mediapipe 0.10.32 (Pose Landmarker *heavy* /
  *full* float16 models, ≈30 / 9 MB, downloaded on first start from
  `storage.googleapis.com/mediapipe-models/pose_landmarker/…`), opencv-python 5.0.0, numpy 2.5.3,
  Flask 3.1.3, imageio-ffmpeg 0.6.0, Pillow 13.0.0; and Windows 11, Python 3.11.9 (the launcher
  installs MediaPipe on first start).
- v4 (YOLO): macOS 27 on Apple Silicon (MPS), Python 3.14.10, opencv-python 5.1.0, ultralytics
  8.4.219 (YOLOv8m-pose / YOLOv8n-pose weights), torch 2.15.0, numpy 2.5.5.

`requirements.txt` gives minimum versions so the project installs on Windows, macOS and Linux
(Python 3.10+). Where MediaPipe has no wheel, the app falls back to YOLOv8-Pose by itself.

Key parameters: pose backend MediaPipe (switch to YOLOv8 in **Settings → Pose model**, saved in `cache/settings.json`, or with `POSE_BACKEND=yolo`); keypoint confidence
threshold 0.35 (below it a joint is not drawn or compared; short gaps are interpolated); DTW Sakoe-Chiba band 60% of the longer sequence; overlay output 720 px high;
reference skeleton opacity 0.55; "may not match" warning below 40 pose similarity.

## Benchmark: correct versus deliberately wrong takes

`scripts/benchmark.py` runs a labelled set (each exercise: a reference, another correct take by the
same person and deliberately wrong takes; basketball: nine controlled cases) and checks that every
correct take scores above every wrong one:

```bash
python scripts/benchmark.py <folder> --backend mediapipe --json bench.json
```

Result on our set (4 exercises, 13 takes; 9 basketball cases), CPU only:

| Check | MediaPipe (heavy) | YOLOv8m-pose |
|---|---|---|
| squat: correct > every wrong (margin) | pass (19.6) | pass (18.2) |
| biceps curl | pass (4.7) | pass (2.9) |
| lunge | pass (45.2) | pass (20.7) |
| plank | pass (27.0) | pass (2.9) |
| basketball 01/02/04 above 06/07/09; 09 lowest of the ranked cases | pass; pass | pass; pass |
| run time for the whole set | 391 s | 2931 s |

Both rank every correct take first; MediaPipe is about seven times faster on a CPU and separates the
plank and lunge faults far more clearly, so it is the default. Its weak spot is a small, distant person, which
the crop search covers.

Every labelled position fault is named by the form checks (`core/form_checks.py`): knees caving in,
feet too narrow or too wide, front knee past the toes, lower back sagging, hips too high; correct takes
get no warning. A biceps curl that stops about 14° short at the top is not reported as a moment: at
turning points, two copies of the same clip already differ by 20–30° (fast arms, small person), so
such a check raised false alarms; the stop-short still lowers the score (89 against 94).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

`tests/test_core.py` covers the engine with synthetic data. `tests/test_pipeline.py` runs on the
real clips: self-comparison, score ordering, the live session and its recording cache, the HTTP
API, and that the score recomputed in the "Scoring" view matches the server's.

## Course report

- **One-page report** (the course template, English): `docs/report_one_page.docx`, built from
  `docs/course_brief_template.docx` by `python tools/build_one_page.py docs/course_brief_template.docx docs/report_one_page.docx`.
  The deliberate difference is the biceps curl with the upper arm swinging forward.
- **Detailed report** (Turkish): `docs/HareketKocu_Rapor.pdf`, rebuilt with `python tools/build_report.py`
  (needs `pip install reportlab`).
- **Demo run sheet** (5 minutes, the four evidence cases): `docs/DEMO.md`.

## Versions

`main` holds the current version (v5). The branches `v3`, `v4` and `v5` keep the earlier states: v4
used YOLOv8-Pose and basketball only; v5 added MediaPipe, the form checks, the segment strip, yoga
and the exercises.

## What we implemented and what we reused

| Reused (existing code and models) | Implemented in this project |
|---|---|
| MediaPipe Pose Landmarker and YOLOv8-pose models and their inference (Google, Ultralytics) | the 33→17 landmark mapping, choosing and tracking the main person, crop search and refinement, left/right repair (`core/pose_detector.py`, `core/features.py`) |
| OpenCV: video decoding, resize, `addWeighted`, colour conversion, morphology, contours | keypoint smoothing, joint angles, reliability masks (`core/features.py`, `core/filters.py`) |
| NumPy | DTW and subsequence DTW, written from scratch, no DTW library (`core/comparator.py`) |
| imageio-ffmpeg (H.264 writing), Pillow (text with Turkish letters) | spatial alignment and overlay rendering (`core/overlay.py`), side-by-side video (`core/aligned.py`) |
| Flask (web server) | scoring, events, biomechanics, ball tracking, evaluation and alignment check, the web interface |

**Generative AI:** Claude Code (Anthropic) was used as a programming assistant: to write and refactor
code, tests and documentation drafts and to review the code against the course brief. The group chose
the movement, recorded the videos, decided the method and checked the results.

## Credits and licenses

- Pose models: [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) (Apache-2.0, default) and [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0, optional)
- Jump shot clips (`orijinal.mp4`, `test.mp4`): recorded by the project group
- Set shot clips: [Mixkit](https://mixkit.co/license/#videoFree) #2284, #2278, #44451, #746, #2287 (Mixkit Stock Video Free License; downloaded by `tools/fetch_moves.py`, not redistributed)
- Yoga clips: Mixkit #1053 (warrior flow) and #43737 (side bend, two people; two crops), same license, downloaded by `tools/fetch_moves.py`. The two synthetic warrior clips: `python tools/make_cases.py --move warrior-ii`
- Squat, biceps curl, lunge and plank clips (correct and deliberately wrong takes): demo videos of [Exercise-Correction](https://github.com/NgoQuocBao1010/Exercise-Correction) (MIT), cut to single repetitions, kept in the repository
- Voice clips: generated with the open model [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0) by `tools/voice_studio.py`, every take checked with [Whisper](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT)
