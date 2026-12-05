# Presenting HareketKoçu (about 5 minutes)

A run sheet for the class presentation. The course brief grades one thing: **can the viewer see the
temporal alignment and the spatial alignment in the output?** So the demo walks through the four
evidence cases of the brief, each shown first **unaligned** and then **aligned** on the same video
(key `V`). Everything else (live camera, scoring, sound, ball tracking) is kept back for questions.
Rehearse it twice with a stopwatch, on the same laptop and at the projector resolution if possible.

## Before the slot

1. Run `.venv/bin/python scripts/preflight.py`. It checks the models and the reference caches
   (add `--camera` only if you plan to show the live camera during questions).
2. Start the app (`baslat.bat` / `baslat.command`). The first start on a new laptop needs internet
   and a few minutes, so do it once at home beforehand.
3. **Pick the presentation language first** (`L`): the labels inside the overlay videos are written
   in the language that was active when the analysis ran.
4. Under **1 Movement → Jump shot**, analyze these attempts once, in this order, so they are ready
   under "Recent results" (about 10 s each):
   1. **Synthetic: slower, with a pause**
   2. **Synthetic: smaller, off-centre**
   3. **Biceps curl → Wrong: upper arm moves forward** (the deliberate difference; under 1 Movement →
      Biceps curl)
   4. **Teammate, on court**
5. Open `eval_report/alignment.md` in a second window (run `python scripts/alignment_check.py` if it
   is missing): the numbers below come from it.
6. Press `F` for full screen and stay on the Movement screen. Playback speed **0.5×**.
7. Decide who presents which part. The presenter at the laptop stays the same.

## The run

| Time | Screen | Say / do |
|---|---|---|
| 0:00 | **1 Movement** (Jump shot) | "We place a reference jump shot, recorded by our group, on top of a user's jump shot, so you can see where the two agree and where they differ. Two things must line up: **time** and **space**." |
| 0:20 | `4` **How it works** | One sentence per stage, clicking the stage bar: YOLOv8-pose gives 17 keypoints per frame → we turn them into joint angles → the angles are cleaned → stop on **Stage 7, DTW**: "People shoot at different speeds. DTW pairs every frame of the user with the matching moment of the reference, not the frame with the same number." |
| 1:00 | **Case 1: different speed.** Recent results → *Synthetic: slower, with a pause* | Press `V` until **Overlay, unaligned**. Play, then pause at **User f98** (bottom-left label; `←` `→` step one frame): "Equal frame numbers: the blue reference is already landing while the user is still in the air." Press `V` → **Overlay, aligned**, same frame: "With DTW the two bodies lie on top of each other: Ref f82 = User f98." Point at the DTW plot next to the label: "The path goes flat where the user pauses: the reference waits. Against the known answer DTW is 0.3 frames off on average; equal frame numbers are 15 frames off." (After User f108 the reference player has left their video, so the unaligned view has nothing left to draw.) |
| 2:00 | **Case 2: different position and size.** *Synthetic: smaller, off-centre* | Unaligned: "The reference is drawn where it stood in its own video, at its own size: a large skeleton floating above the small player." Aligned: "We move the reference's pelvis onto the user's pelvis and scale it by the ratio of torso lengths: 0.60 found, 0.60 true. One transform for the whole body, no rotation, so we never bend a limb to make it fit." |
| 2:45 | **Case 3: a visible difference.** *Biceps curl → Wrong: upper arm moves forward* | Aligned overlay, step to the moment with `N` (user frame 29): "The reference upper arm stays at the side, this person's swings forward: shoulder 104° against 8°. The red line joins the two elbows. The alignment moves the whole body by one transform, so the difference stays visible." Then click the red segment in the strip under the video: it plays on repeat and the correction is spoken. |
| 3:30 | **Case 4: a difficult sequence.** *Teammate, on court* | "This take was filmed closer and more from the front than the reference. The torso scale (×1.17) absorbs the distance, but a 2D transform cannot undo a change of viewpoint: the angles carry projection error, our main limitation." In the similarity chart point at the hatched **Unreliable detection** stretch (User f44–f53): "The far arm is behind the body there; those elbow angles are not scored." Aligned overlay, play to the end: "The player walks out of the picture after f93. For half a second the position is estimated and labelled; after that the video says **user not visible** and draws no reference, rather than guessing." |
| 4:20 | Closing | "Both alignments are visible in every frame: the frame pair for time, the pelvis and torso scale for space. Main limitation: a single 2D camera, so reference and user must be filmed from the same side. Thank you." |

About 4:40 if nothing goes wrong.

## Backup

| Problem | Do this |
|---|---|
| The app does not start | Play the videos in `eval_report/alignment/<id>/` directly: `overlay_raw.mp4` then `overlay.mp4` for each case (same content as cases 1 and 2). |
| A result is missing from "Recent results" | Analyze it again (about 10 s); the poses are cached. |
| The overlay labels are in the wrong language | Switch language and analyze again; nothing else changes. |

## Kept back for questions

- **Each alignment on its own:** `python main.py analyze jump-shot <video> --overlays all` also
  writes `overlay_time_only.mp4` and `overlay_space_only.mp4`; `eval_report/alignment.md` gives the
  joint error for all four combinations.
- **Live camera** (`2` Perform): a live attempt is analyzed exactly like a recorded one. After
  `Enter` the repetition is detected again with the accurate model, so the result opens after about
  10–15 s for one repetition (speed 1×); the progress bar shows it. Say so while it runs.
- **Scoring and coaching** (Results side panel, guided replay `G`), **Stage 9 ball and arc**, sound.
- **Benchmarks** in `eval_report/` from `scripts/evaluate.py`: distance invariance, speed-warp ablation,
  smoothing jitter reduction.

## Good to know for questions

- *Why not rotate the reference to fit?* The cameras are level; a rotation fitted to the torso would
  cancel exactly the torso lean we want to compare.
- *Why is the scale measured over matched frames?* A leaning torso looks shorter in 2D. Averaging over
  the whole clip let a pause in the dip bias the scale (1.14 instead of 1.00); comparing DTW-matched
  frames compares the same pose and gives 1.00.
- *Why angles for DTW and not pixel positions?* Angles do not change with height, distance or position
  in the frame, so the time match does not depend on the spatial alignment.
- *What happens when the user mirrors the reference* (other hand, facing the other way)? The analysis
  detects it, and the reference is reflected about its pelvis; the video says "reference reflected".
- *Why YOLOv8 if the course is image processing?* The network gives the keypoints; everything after
  that (cleaning, angles, DTW, the geometric transform, blending, ball detection) is our own code.
