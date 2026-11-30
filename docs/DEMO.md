# Presenting HareketKoçu (about 5 minutes)

A run sheet for the class presentation. The demo tells one story: **camera → joint angles → DTW →
score**. Everything else is kept back for questions. Rehearse it twice with a stopwatch, on the same
laptop and at the projector resolution if possible.

## Before the slot

1. Run `.venv/bin/python scripts/preflight.py --camera`. It checks the models, the reference caches,
   the voice clips and the webcam. If it warns about many saved runs, delete the test runs with `×`
   under "Recent analyses" so the backup is easy to find.
2. Start the app (`baslat.bat` / `baslat.command`) before your turn. The first start on a new laptop
   needs internet and a few minutes, so do it once at home beforehand.
3. Open Settings and check: **1 repetition**, speed **1×**, strictness **Normal**, the right camera.
4. Do one live attempt yourself. This grants camera permission, warms up the model and leaves a
   result under "Recent analyses" as a backup.
5. Choose **Set shot**, press `F` for full screen and stay on the Movement screen.
6. Position: the **performer is a group member** who already knows the movement. They stand
   **2.5–3 m** from the camera, full body visible, with the light in front of them (not a window
   behind). Mark the spot on the floor.
7. Sound: connect to the room speakers. `M` cycles voice + tones → tones only → off.
8. Decide who presents which part. Changing speakers between parts costs nothing; finding the next
   screen does, so the presenter at the laptop stays the same.

## The run

| Time | Screen | Say / do |
|---|---|---|
| 0:00 | **1 Movement** (Set shot) | "We compare a basketball shot with a reference video, using only a camera. The system tells you where your form differs, by how many degrees, and how to fix it." |
| 0:20 | `Space` → **2 Perform** | The performer is already on the mark. While they shoot, point at the live similarity score and the four deciding joints (a dot inside the green band is within tolerance). |
| 0:50 | (automatic) | The analysis runs in a few seconds and opens the results. **If live has not worked by 0:50, switch to the backup below. Do not retry.** |
| 1:00 | **3 Results** | Read the score and the formula under it (pose × range of motion + timing). Press `G`: the guided replay stops at the **3 largest differences**, says the correction and draws the target limb. Press `G` again to stop early. |
| 2:00 | `4` **How it works** | "Behind this score is a classical image-processing chain." Click through the stage bar once (input → network input → detection → keypoints), then stop on three stages: |
| 2:20 | Stage **5** Joint angles | "We compare angles, not pixel positions. Angles stay the same when you are taller, further away or somewhere else in the frame." |
| 2:50 | Stage **6** Signal cleaning | Raw vs. cleaned signal: smoothing without lag, impossible jumps rejected. Read the **Jitter reduction** %. |
| 3:20 | Stage **7** Time alignment | The DTW cost matrix: "People shoot faster or slower. DTW pairs each of your frames with the matching moment of the reference." Press **Linear diagonal** to show the straight match, and read the **DTW error reduction**. |
| 4:00 | Stage **8** Scoring | One sentence: every joint has a tolerance curve; the frame scores add up to the number you saw. |
| 4:20 | Closing | Name the limitation: 2D keypoints from one camera, so the reference and the attempt must be filmed from the same side. "Thank you, we're happy to take questions." |

About 4:30 if nothing goes wrong. The spare time is there for the live attempt.

## Backup: no live attempt

Use this when the camera fails, the room is too dark or too small, or live is not working by 0:50.

1. `1`, **Set shot**, then **Analyze** next to **"Same shot, filmed from further away"** under
   Recorded attempts. It scores ≈ 99: distance does not matter. This replaces the live attempt;
   continue at 1:00 with this result.
2. Or open the result of your own warm-up attempt under "Recent analyses".

Analysis of a recorded attempt takes about 2 seconds, so the backup costs no extra time.

| Problem | Do this |
|---|---|
| No sound | Everything is also on screen. Tones-only mode needs no speech. |
| Slow laptop | Live works from ~8 frames/s. Close other apps; the frame rate is shown under the camera image. |
| The guided replay is too long or says nothing | Press `G` to stop, then use `N` / `P` to step to one or two moments yourself. |

## Kept back for questions

Have these ready, but do not show them unless asked:

- **More recorded attempts** (Set shot): "Same player, next shot" ≈ 90, "Another player, from behind"
  ≈ 35. **Jump shot**: the group's own clips, ≈ 70 (filmed from different angles).
- **Results → Form, phases & reps**: shooting-form biomechanics (knee load, release elbow, release
  height, vertical lift), per-phase tempo, and **Compare with previous** attempt.
- **Stage 9 Ball & arc**: classical ball detection (HSV mask → morphology → contours) and the
  parabolic release arc.
- **Benchmarks** from `scripts/evaluate.py` in `eval_report/`: distance invariance, speed-warp and
  idle-padding ablation (subsequence DTW vs. linear), smoothing jitter reduction (−31% to −49%), and
  2-pass crop refinement.
- **+ New ref**: any basketball clip can become a reference. **Export report**: a printable summary.
- `L` switches between Turkish and English.

## Good to know for questions

- Why angles and not pixel positions? Angles do not change with body height, distance to the camera
  or position in the frame (stage 5).
- Why DTW? People perform faster or slower; DTW pairs each of your frames with the matching moment
  of the reference (stage 7). Subsequence DTW also finds repetitions and ignores idle time.
- What limits accuracy? 2D keypoints from one camera: a different viewing angle changes the
  projected angles. That is why the reference and the attempt should be filmed from the same side
  (see FILMING.md). The group's jump shot (reference and attempt filmed from different angles) and
  "Another player, from behind" show the effect.
- Why YOLOv8 for detection if the course is about image processing? The network finds the person
  and the keypoints; everything after that (angles, filtering, alignment, scoring, and the ball
  detection in stage 9) is classical signal and image processing.
