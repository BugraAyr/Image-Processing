# Presenting HareketKoçu (about 5 minutes)

A run sheet for the class presentation. The course brief grades one thing: **can the viewer see the
temporal alignment and the spatial alignment in the output?** So the demo walks through the brief's
four test cases on the **Evidence** screen (`5`). Each case opens its result on one frame, with the
overlay **without alignment** on the left and **with alignment** on the right, frame for frame.
Everything else (live camera, scoring, sound, ball tracking) is kept back for questions. Rehearse
it twice with a stopwatch, on the same laptop and at the projector resolution if possible.

## Before the slot

1. Run `.venv/bin/python scripts/preflight.py`. It checks the models and the reference caches
   (add `--camera` only if you plan to show the live camera during questions).
2. Start the app (`baslat.bat` / `baslat.command`). The first start on a new laptop needs internet
   and a few minutes, so do it once at home beforehand. After pulling new code, start it once more
   before the slot: a change to the pose step prepares the references again (the terminal prints
   each one, then "all references ready").
3. **Pick the presentation language first** (`L`): the labels inside the overlay videos are written
   in the language that was active when the analysis ran.
4. Press `5` (**Evidence**) and click **Analyze all four again** (about a minute; the poses are
   cached). Each case then shows its frame and its numbers. The numbers below are from
   2026-12-08 (MediaPipe *heavy*); read them off the screen if they differ.
5. Keep the output video ready as a backup: **Watch the output video** on the same screen, or
   `docs/media/showreel_en.mp4` / `showreel_tr.mp4` (57 s, all four cases).
6. Press `F` for full screen. Sound: **Voice** if the room has speakers, otherwise **Off** (`M`).
7. Decide who presents which part. The presenter at the laptop stays the same.

## The run

| Time | Screen | Say / do |
|---|---|---|
| 0:00 | **Evidence** | "We place a reference jump shot, recorded by our group, on top of a user's jump shot, so you can see where the two agree and where they differ. Two things must line up: **time** and **space**. The brief asks for four test cases; here they are. In every picture the left half has no alignment, the right half both." |
| 0:20 | **Case 1: different speeds.** *Open at this frame* | The result opens on **User f104**, view *Unaligned vs aligned*. "This is a copy of the reference, slowed down, with a 0.6 s hold, so we know the right answer for every frame. Left, equal frame numbers: reference frame 104, where the ball is already gone and the reference player has landed, while the user is still in the air with the ball. Right, DTW: user frame 104 is reference frame 84, the true answer." Point at the small DTW plot: "Where the user holds, the path goes flat: the reference waits. On average DTW is half a frame off, equal frame numbers 14." |
| 1:05 | `4` **How it works** (same result) | One sentence per stage, clicking the stage bar: MediaPipe gives 33 landmarks, we keep 17 → joint angles → cleaning → stop on **Stage 7, DTW**: "We compare joint angles, not pixels, so the time match does not depend on position or size." `5` back. |
| 1:40 | **Case 2: position and size.** *Open at this frame* | "The same jump, shrunk to 0.6× and moved to the lower right. Left: the reference is drawn where it stood in its own video, at its own size. Right: we put its pelvis on the user's pelvis and scale it by the ratio of torso lengths: 0.59 found, 0.60 true. The drawn joints are 0.07 torso lengths from the user's, against 4.7 without." |
| 2:20 | **Case 3: a visible difference.** *Open at this frame* | Biceps curl, a take where the upper arm swings forward. "Shoulder 103° against 4° in the reference, drawn red, with the correction." Click the red segment in the strip under the video: it plays on repeat and the correction is spoken. `5` back, scroll to **One transform for the whole body**: "Why one transform? We added a known change to a copy and measured: our transform shows all of it. A Procrustes fit per frame shows 76% of a raised arm and 44% of a lean, because it rotates the whole skeleton. Fitting each limb shows nothing." |
| 3:20 | **Case 4: a difficult sequence.** *Open at this frame* | A teammate, filmed from another angle. The result opens on the release, **User f77**. "Here the right arm crosses in front of the head. MediaPipe's confidence in the elbow drops to 0.27, below our 0.35 threshold, so the right elbow and shoulder angles are not measured in frames 72–94, and the release elbow angle is shown as a dash rather than guessed. The other camera angle is a limitation too: a 2D transform cannot undo a change of viewpoint." Play to the end: "The player walks out after frame 94; for a few frames the position is estimated, then from frame 109 the video says **user not visible** and draws no reference, rather than guessing." |
| 4:10 | **Evidence**, case 1 note | "One more failure, found by the known answer: on the slowed copy, the only warning is a right knee at frame 128. The copy is the reference itself, so it is false: MediaPipe swapped the left and right leg at take-off. The alignment cannot fix a detector error, but we can show where it happens." |
| 4:35 | Closing | "Both alignments are visible in every frame: the frame pair for time, the pelvis and torso scale for space, and both checked against a known answer. Main limitation: a single 2D camera, so reference and user must be filmed from the same side. Thank you." |

About 4:50 if nothing goes wrong.

## Backup

| Problem | Do this |
|---|---|
| The app does not start | Play `docs/media/showreel_en.mp4` (or `_tr`): the four cases with their numbers, 57 s. For more, `eval_report/alignment/<move>/<id>/overlay_compare.mp4`. |
| A case shows "Not analyzed yet" | Click **Analyze** on it (about 10 s; the poses are cached). |
| The overlay labels are in the wrong language | The case says so; click **Analyze** next to the note. |

## Kept back for questions

- **Each alignment on its own:** `python main.py analyze jump-shot <video> --overlays all` also
  writes `overlay_time_only.mp4` and `overlay_space_only.mp4`; `eval_report/alignment.md` gives the
  joint distance for all four combinations, for the jump shot and the yoga flow.
- **Live camera** (`2` Perform): a live attempt is analyzed exactly like a recorded one. After
  `Enter` the repetition is detected again with the accurate model, so the result opens after about
  10–15 s for one repetition (speed 1×); the progress bar shows it. Say so while it runs.
- **Scoring and coaching** (Results side panel, guided replay `G`), **Stage 9 ball and arc**, sound.
- **Benchmarks** in `eval_report/`: correct vs deliberately wrong takes, distance invariance,
  speed-warp ablation, smoothing jitter reduction.

## Good to know for questions

- *Why not rotate the reference to fit?* The cameras are level; a rotation fitted to the body would
  cancel exactly the torso lean we compare. Measured: a per-frame Procrustes fit shows only 44% of a
  15° lean (`scripts/spatial_ablation.py`).
- *Why is the scale measured over matched frames?* A leaning torso looks shorter in 2D. Averaging over
  the whole clip let a pause in the dip bias the scale (1.14 instead of 1.00); comparing DTW-matched
  frames compares the same pose and gives 1.00.
- *Why angles for DTW and not pixel positions?* Angles do not change with height, distance or position
  in the frame, so the time match does not depend on the spatial alignment.
- *What happens when the user mirrors the reference* (other hand, facing the other way)? The analysis
  detects it, and the reference is reflected about its pelvis; the video says "reference reflected".
- *Why a pretrained network if the course is image processing?* The brief allows it: the network
  gives the keypoints; everything after that (cleaning, angles, DTW, the geometric transform,
  blending, the overlay, ball detection) is our own code.
- *How do you know the alignment is right?* Two synthetic copies of each reference come with the
  right answer (`tools/make_cases.py`); `scripts/alignment_check.py` measures DTW within 1–2 frames
  and the scale within 2% on both the jump shot and the yoga flow.
