# HareketKoçu

**Movement analysis against a reference video.** Pick a movement, perform it in front of a webcam,
and the system compares your skeleton with the reference frame by frame: where you diverge, by how
many degrees, and how to correct it. Every step of the image-processing chain can be inspected on
the real frames of your attempt.

Image Processing course project. The library holds nine movements: two basketball shots (the
group's own jump shot; a set shot from public footage, with attempts by the same player and by two
other players), three yoga moves (a Warrior I → II flow; a seated side bend done by two different people
in the same class; and a triangle pose with a correct and a wrong take by the same instructor),
and four exercises with labelled correct and deliberately wrong takes (squat,
biceps curl, lunge, plank). The interface and the spoken feedback are bilingual (Turkish / English).

For the course: the [submission checklist](#submission-checklist) maps every requirement of the
brief to a file, and the **Evidence** screen of the app (`5`) opens each of the brief's four test
cases on the frame that shows it. The output video is
[`docs/media/showreel_en.mp4`](docs/media/showreel_en.mp4) (57 s; Turkish: `showreel_tr.mp4`).

## Submission checklist

| The brief asks for | Where |
|---|---|
| One-page report | [`docs/report_one_page.docx`](docs/report_one_page.docx), built by `tools/build_one_page.py` (save as PDF from Word for the upload) |
| Runnable source code | this repository; run with `python app.py` or `python main.py analyze …` ([Quick start](#quick-start)) |
| README with setup and run commands | this file |
| Short output video | [`docs/media/showreel_en.mp4`](docs/media/showreel_en.mp4), rendered by `python tools/make_showreel.py` from the four evidence results |
| Input videos | in the repository: `moves/jump-shot/` (our own recordings), and the MIT-licensed exercise clips; downloaded by `python tools/fetch_moves.py`: the Mixkit clips and the triangle pose clips (their licenses forbid redistribution) |
| Model downloads and key parameters | [Tested environment](#tested-environment): MediaPipe Pose Landmarker *heavy* / *full*, confidence 0.35, DTW band 60%, … |
| Python and package versions | [`requirements-lock.txt`](requirements-lock.txt) (exact) and [Tested environment](#tested-environment) |
| Low-confidence or missing landmarks | [Overlay](#overlay-the-reference-drawn-on-your-video): not drawn or compared below 0.35, short gaps interpolated, long gaps marked |
| Own code vs existing code; generative AI | [What we implemented and what we reused](#what-we-implemented-and-what-we-reused) |
| Sources of videos, models, borrowed code | [Credits and licenses](#credits-and-licenses), [Sources](#sources) |
| Both alignments visible; unaligned vs aligned | every analysis renders `overlay.mp4`, `overlay_raw.mp4` and both side by side, `overlay_compare.mp4`; [the four test cases](#the-four-test-cases-of-the-brief) |
| Frame correspondence ("reference frame 42 = user frame 57") | burned into every overlay frame (`Ref f84 = User f104`) and on the evidence screen |

## Quick start

| | |
|---|---|
| **Windows** | double-click `baslat.bat` |
| **macOS / Linux** | run `./baslat.command` (Finder: double-click) |

The first start installs the packages (about 1–2 GB, mostly PyTorch), downloads the two pose models
(about 60 MB) and the sample clips, and analyses the references once (up to a minute on a laptop); then the browser opens `http://127.0.0.1:5050`. Meanwhile the Movement screen already plays each reference and draws its skeleton when it is ready, the move on screen first; the terminal prints each reference it prepares. By hand:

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
| `1` – `5` | Movement, Perform, Results, How it works, Evidence |
| `Space` | start a live attempt / play–pause |
| `Enter` | finish the live attempt and analyze |
| `←` `→` | one frame (with `Shift`: ten) |
| `N` `P` | next / previous moment of difference |
| `G` | guided replay: stops at the 3 largest differences and says the correction |
| `V` | video view: side by side → aligned overlay → unaligned overlay → unaligned and aligned next to each other |
| `R` | play the current segment on repeat (again: stop) |
| `L` | Turkish ⇄ English |
| `M` | sound: voice + tones → tones only → off |
| `F` | full screen |

## How it works

| Stage | What happens | Code |
|---|---|---|
| 1 Input | OpenCV decodes the video frame by frame | `core/motion.py` |
| 2 Network input | letterbox to the detector input (MediaPipe 224 × 224, YOLO 640 × 640) | `core/pose_detector.py` |
| 3 Person detection | **MediaPipe Pose Landmarker** (default): *heavy* model for recorded video (detected once, cached), *full* for the live camera; YOLOv8m/n-pose with `POSE_BACKEND=yolo`. Main person chosen by area, confidence and continuity; if MediaPipe misses a small person, square crops are searched at a larger scale; a pose that collapses onto part of the body is detected again in a crop around where the person was | `core/pose_detector.py`, `core/features.py` (`select_subject`) |
| 4 Keypoints | MediaPipe's 33 landmarks mapped onto the 17 COCO body points (visibility = confidence); small subjects are cropped and re-inferred; left/right swaps repaired | `core/pose_detector.py` |
| 5 Joint angles | 8 joint angles + torso lean: scale- and position-invariant features | `core/features.py` |
| 6 Signal cleaning | a frame the detector got wrong (the whole body misplaced for a frame) and detection gaps up to 0.15 s are rebuilt from the frames around them; trajectories smoothed without lag (confidence-weighted local quadratic over ±0.1 s, over ±0.3 s where the movement is slow; robust leave-one-out pass); confidence smoothed so a joint does not blink on or off; impossible-speed angle spikes rejected, short gaps interpolated ([details](#steady-keypoints)) | `core/features.py` |
| 7 Time alignment | subsequence DTW (with stall penalty and ROM-adjusted candidate ranking so high-error parts are not skipped) finds every repetition; DTW aligns each frame-to-frame | `core/comparator.py` |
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
equal frame numbers, reference at its own image position), and puts them next to each other, frame
for frame (`overlay_compare.mp4`: left without alignment, right with both), so the contribution of
the alignment is visible on the same user frame. The results screen switches between side by side,
aligned, unaligned and the two next to each other (`V`); `#/results/<id>/f<frame>/compare` opens a
result on one frame in that view. The command line can also render each stage on its own:

```bash
python main.py analyze jump-shot moves/jump-shot/attempts/teammate-take.mp4 --overlays all --lang en
# -> results/<id>/overlay.mp4, overlay_raw.mp4, overlay_time_only.mp4, overlay_space_only.mp4,
#    overlay_compare.mp4
```

Labels in the overlay videos are burned in, in the interface language at the time of the analysis
(command line: `--lang`, default English). If a render fails, the analysis still succeeds and
`blends.<variant>.error` in the report says why.

### The four test cases of the brief

The **Evidence** screen (`5`, `core/evidence.py`) shows the brief's four cases, each on one recording
of the library, as a still of `overlay_compare.mp4` on the frame that demonstrates it, with its
numbers; *Open at this frame* opens the result there. *Analyze all four again* prepares them (one
minute on a laptop), and `python tools/make_showreel.py` turns the same four results into the output
video.

| Case (brief) | Recording | Result |
|---|---|---|
| Different movement speeds | jump shot, synthetic copy: the dip at half speed, a 0.6 s hold, the release at 0.7× (6.1 s instead of 4.9 s) | user frame 104 shows reference frame 84 (correct: 84); equal frame numbers would show 104. On average 0.5 frames from the correct frame (max 5) against 13.9 (max 45) |
| Different position or scale | jump shot, synthetic copy at 0.6× the size, moved to the lower right | scale found ×0.587 (correct ×0.6); reference joint to user joint 0.07 torso lengths, against 4.66 without alignment |
| A visible movement difference | biceps curl, a take where the upper arm swings forward and up | right shoulder 103° against 4° in the reference at user frame 28 = reference frame 28: drawn red, with the correction; the whole-body transform keeps 0.71 torso lengths of arm offset, a per-limb fit would leave 0.03 |
| A difficult frame or sequence | jump shot by a teammate, another camera angle | at the release (user frame 77) the right arm crosses in front of the head: the elbow's confidence drops to 0.27, so the right elbow and shoulder angles are not measured in frames 72–94 and the release elbow angle is shown as – rather than guessed; the player walks out of the picture after frame 94, so the reference is placed by estimate for a few frames and then not drawn from frame 109 |

The two synthetic copies are the reference itself, so every warning on them is false, and the
evidence screen says so. Their known answer lets it check the cause: on the slowed copy the one
warning (right knee, frame 128) comes from MediaPipe swapping the left and right leg at take-off for a
few frames, a detector failure the alignment cannot fix (the difficult-frame story of the demo).

### Checking the alignment against a known answer

`tools/make_cases.py` makes two edited copies of a reference for which the right alignment is known,
and `scripts/alignment_check.py` measures both stages against it (`eval_report/alignment.md`, plus
all overlay videos of each case):

```bash
python tools/make_cases.py --move jump-shot      # moves/<move>/attempts/synthetic-*.mp4 + ground truth .json
python tools/make_cases.py --move warrior-ii
python scripts/alignment_check.py                # -> eval_report/alignment.md, alignment.json
```

| Move | Copy | DTW error, frames: mean (max) | equal frame numbers | scale found (true) | joint distance, aligned / unaligned |
|---|---|---|---|---|---|
| Jump shot | slower, with a hold | **0.49** (5) | 13.88 (45) | 0.993 (1.0) | **0.095** / 0.313 |
| Jump shot | smaller, off-centre | 0.46 (2) | 0 (timing unchanged) | **0.587** (0.6) | **0.068** / 4.656 |
| Warrior I → II | slower, with a hold | **0.68** (5) | 20.65 (50) | 0.999 (1.0) | **0.009** / 0.155 |
| Warrior I → II | smaller, off-centre | 1.70 (9) | 0 (timing unchanged) | **0.597** (0.6) | **0.015** / 2.222 |

Joint distance: mean distance from each drawn reference joint to the detected user joint, in torso
lengths (MediaPipe *heavy*, 2026-12-08). The aligned values sit at the detector's noise floor
(same person, true timing: 0.092, 0.067, 0.009, 0.014); the jump shot copies are 0.003 and 0.001 above it.
Warrior II is a held pose: many frames look alike, so DTW may pick a neighbouring frame (1.70
frames) without moving the drawing. The copies are labelled
"Synthetic" in the app; they test the alignment, not the coaching.

### Why one transform for the whole body

The brief asks for a consistent whole-body transform and warns against moving each limb to force
agreement. `scripts/spatial_ablation.py` measures what the alternatives would hide: a known change is
added to a synthetic copy (0.7×, moved), and each transform is asked how much of it the overlay still
shows (`eval_report/spatial.md`, figure `docs/media/spatial_transforms.png`):

| Transform | arm raised 35°: shown | upper body leaning 15°: shown | false offset on unchanged joints |
|---|---|---|---|
| **Ours**: pelvis + median torso scale, no rotation | **100%** | **100%** | **0.00** torso lengths |
| Procrustes (Umeyama similarity fit) per frame | 76% | 44% | 0.06–0.07 (rotates by 0.9° / 6.5°) |
| Each limb fitted on its own | 0% | 1% | 0.00–0.02 |

A per-frame Procrustes fit spends part of a real difference on rotating the whole skeleton (a lean
becomes a 6.5° tilt of everything); a per-limb fit removes it. On the real biceps-curl take (above),
ours keeps 0.71 torso lengths of arm offset with 0.03 on the legs; Procrustes 0.50 with 0.10 on the
legs; per limb 0.03.

![The biceps-curl take at user frame 28, three transforms](docs/media/spatial_transforms.png)

### Steady keypoints

MediaPipe looks at each frame on its own, so its output jitters, and on some clips (the yoga flows, a
small or partly hidden person) it misplaces the whole body for a single frame, loses the person for a
few frames, or lets a joint's confidence hover around the 0.35 threshold, which would make limbs blink
on and off. `smooth_keypoints` in `core/features.py` cleans each track before anything is drawn or
measured:

- a frame where most joints jump away from both neighbours (more than 0.4 torso lengths) and gaps
  of up to 0.15 s are rebuilt from the frames around them;
- each coordinate is fitted with a confidence-weighted local quadratic over ±0.1 s, which follows a
  jump without lag (with fewer than three confident frames in that window, their weighted mean);
  where the movement is slow (a held pose) a ±0.3 s fit is blended in, judged by how far the two
  fits differ against the local noise, so a fast movement keeps the short window; a robust pass
  compares each frame with a fit made without it, so one wrong frame cannot pull the curve towards
  itself;
- the confidence is a running median, so a joint does not blink, and a joint shown for less than
  0.2 s is not shown at all;
- a joint drawn dashed is MediaPipe's guess for a joint it cannot see (the far leg of someone filmed
  from the side). It is never measured, and it takes a plain ±0.3 s fit, so it stays steady instead
  of hopping between guesses. Its shape is still a guess: on the biceps-curl reference the hidden
  shin is drawn folded at knee height on some frames;
- a detection counts as the same person if its size, measured over every point with confidence of at
  least 0.1, matches. Measured over the confident points only, a plank filmed from the side shrank
  to half whenever an ankle dipped below 0.35, and every other frame of the sagging-hip take was
  thrown away;
- a pose that collapses onto part of the body is detected again in a crop around where the person
  was a moment ago (`core/pose_detector.py`).

`scripts/keypoint_stability.py` measures the result on all 33 videos of the library
(`eval_report/stability.md`):

| | style changes of a joint ("blinks") | styles shorter than 0.2 s | one-frame jumps | wobble, median of videos |
|---|---:|---:|---:|---:|
| detector output | 2334 | 1712 | 1349 | 0.060 |
| drawn | **528** | **89** | **61** | **0.009** |

On the warrior copy at 0.6× the size, the drawn joints of the copy are 0.012 torso lengths from the
reference's drawn joints carried over by the known scale and offset, against 0.059 for the detector
output (jump shot: 0.061 against 0.123). Peaks are kept: the highest hip position of the jump moves
by 1 px on the reference and 4 px on the teammate's take. At the release, where MediaPipe reads the
shooting wrist confidently only every other frame, that wrist is drawn dashed, 10 px below its one
confident reading.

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
attempt hardly resembles the reference), the correction of each moment of difference as playback
reaches it, the correction of a segment when it is opened from the strip, and the guided replay (`G`).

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
core/                 pose detection, features, comparison, DTW, analysis, overlay, live session,
                      evidence (the brief's four test cases)
moves/                the movement library
static/               interface (vanilla ES modules, no build step), fonts, i18n, voice clips
templates/index.html  page shell
scripts/              alignment_check.py, spatial_ablation.py, keypoint_stability.py, benchmark.py, evaluate.py,
                      preflight.py
tools/                fetch_moves.py, make_cases.py, make_showreel.py, build_one_page.py, voice tools
docs/                 one-page report, detailed report, demo run sheet, filming guide, media/ (video, figures)
eval_report/          measured results (alignment.md, spatial.md, stability.md, …)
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

- Evidence numbers, output video and figures (2026-12-08): macOS 27.2 on Apple Silicon, CPU
  inference, Python 3.13.18, mediapipe 0.10.32, opencv-python 5.1.0.95, numpy 2.5.5, Flask 3.1.3,
  imageio-ffmpeg 0.8.2, Pillow 13.0.0: pinned in [`requirements-lock.txt`](requirements-lock.txt).

`requirements.txt` gives minimum versions so the project installs on Windows, macOS and Linux
(Python 3.10+). MediaPipe ships one wheel for every Python 3 (also 3.14: the app on macOS runs
Python 3.14.10 with mediapipe 0.10.32, with the same keypoints as 3.13 on the three references compared). Where MediaPipe
cannot install, the app falls back to YOLOv8-Pose by itself; `scripts/preflight.py` warns when it does.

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
the crop search covers. A biceps curl that stops short is caught by both only narrowly: the elbow
differs by about 16° at the top, close to the tolerance.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

`tests/test_core.py` covers the engine with synthetic data. `tests/test_pipeline.py` runs on the
real clips: self-comparison, score ordering, the live session and its recording cache, the HTTP
API, and that the score recomputed in the "Scoring" view matches the server's.
`tests/test_overlay.py` covers the spatial transform and every overlay video (including the
side-by-side one); `tests/test_evidence.py` checks the evidence cases, among them the slowed
jump shot against its known answer. 88 tests, about 30 s with the keypoint cache.

## Course report

- **One-page report** (the course template, English): `docs/report_one_page.docx`, built from
  `docs/course_brief_template.docx` by `python tools/build_one_page.py docs/course_brief_template.docx docs/report_one_page.docx`.
- **Detailed report** (Turkish): `docs/HareketKocu_Rapor.pdf`, rebuilt with `python tools/build_report.py`
  (needs `pip install reportlab`).
- **Demo run sheet** (5 minutes, the four evidence cases): `docs/DEMO.md`.
- **Output video** (57 s): `docs/media/showreel_en.mp4`, `showreel_tr.mp4` (`python tools/make_showreel.py [--lang tr]`).

## What we implemented and what we reused

| Reused (existing code and models) | Implemented in this project |
|---|---|
| MediaPipe Pose Landmarker and YOLOv8-pose models and their inference (Google, Ultralytics) | the 33→17 landmark mapping, choosing and tracking the main person, crop search and refinement, left/right repair (`core/pose_detector.py`, `core/features.py`) |
| OpenCV: video decoding, resize, `addWeighted`, colour conversion, morphology, contours | keypoint smoothing, joint angles, reliability masks (`core/features.py`, `core/filters.py`) |
| NumPy | DTW and subsequence DTW, written from scratch, no DTW library (`core/comparator.py`) |
| imageio-ffmpeg (H.264 writing), Pillow (text with Turkish letters) | spatial alignment and overlay rendering (`core/overlay.py`), side-by-side video (`core/aligned.py`) |
| Flask (web server) | scoring, events, form checks, biomechanics, ball tracking, the web interface |
| published methods we implemented ourselves: DTW with a Sakoe-Chiba band (Sakoe & Chiba 1978), similarity fit (Umeyama 1991, used only for the comparison) | alignment check against a known answer, spatial-transform comparison, evidence screen and output video (`scripts/`, `core/evidence.py`, `tools/make_showreel.py`) |

**Generative AI:** Claude Code (Anthropic) was used as a programming assistant: to write and refactor
code, tests and documentation drafts and to review the code against the course brief. The group chose
the movement, recorded the videos, decided the method and checked the results.

## Credits and licenses

- Pose models: [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) (Apache-2.0, default) and [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0, optional)
- Jump shot clips (`orijinal.mp4`, `test.mp4`): recorded by the project group
- Set shot clips: [Mixkit](https://mixkit.co/license/#videoFree) #2284, #2278, #44451, #746, #2287 (Mixkit Stock Video Free License; downloaded by `tools/fetch_moves.py`, not redistributed)
- Yoga clips: Mixkit #1053 (warrior flow) and #43737 (side bend, two people; two crops), same license, downloaded by `tools/fetch_moves.py`; triangle pose (reference, correct and wrong takes): three cuts of Health, ["Kirby Koo's How To Fix Yoga Poses You Get Wrong"](https://www.youtube.com/watch?v=LibRzVj2J10) (standard YouTube license), downloaded by `tools/fetch_moves.py` with yt-dlp, not redistributed. The two synthetic warrior clips: `python tools/make_cases.py --move warrior-ii`
- Squat, biceps curl, lunge and plank clips (correct and deliberately wrong takes): demo videos of [Exercise-Correction](https://github.com/NgoQuocBao1010/Exercise-Correction) (MIT), cut to single repetitions, kept in the repository
- Voice clips: generated with the open model [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0) by `tools/voice_studio.py`, every take checked with [Whisper](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT)

## Sources

1. Google, *MediaPipe Pose Landmarker* (documentation and models),
   https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker, accessed 2026-12-08.
2. H. Sakoe and S. Chiba, "Dynamic programming algorithm optimization for spoken word recognition",
   *IEEE Trans. ASSP* 26(1), 1978: the DTW recursion and the band constraint in `core/comparator.py`.
3. S. Umeyama, "Least-squares estimation of transformation parameters between two point patterns",
   *IEEE Trans. PAMI* 13(4), 1991: the similarity fit compared against in `scripts/spatial_ablation.py`.
4. OpenCV, *Operations on arrays: addWeighted* (image blending),
   https://docs.opencv.org/4.x/d2/de8/group__core__array.html, accessed 2026-12-08.
5. NgoQuocBao1010, *Exercise-Correction* (demo videos, MIT), https://github.com/NgoQuocBao1010/Exercise-Correction,
   accessed 2026-12-08: the exercise clips; the jump-shot reference video was recorded by the group.
6. Health, *Kirby Koo's How To Fix Yoga Poses You Get Wrong* (video), https://www.youtube.com/watch?v=LibRzVj2J10,
   accessed 2026-12-20: the triangle pose reference and its correct and wrong takes.
