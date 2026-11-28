# Presenting HareketKoçu (≤ 10 minutes)

A run sheet for the class presentation. Rehearse it once with the same laptop, the projector
resolution and the room's lighting if possible.

## Before the slot

1. Start the app (`baslat.bat` / `baslat.command`) **10 minutes early**, and once at home on the presentation laptop with internet so the pose models download and the references are analysed and cached. The references are
   analysed in the background at start; the move list shows their frame counts when ready.
2. Open Settings: choose the camera, **2 repetitions**, speed **1×**, strictness **Normal**.
3. Do one live attempt yourself. This grants camera permission and warms up the model, and the
   result appears under "Recent analyses" as a backup.
4. Press `F` for full screen. Put the laptop so the camera sees a person **2.5–3 m** away, full body,
   with the light in front of them (not a window behind).
5. Sound: connect to the room speakers; `M` cycles voice + tones → tones only → off.

## The run (about 6 minutes)

| Time | Screen | Say / do |
|---|---|---|
| 0:00 | **1 Movement** | "We compare a movement with a reference using only a camera." Choose **Set shot** (front view, best for the laptop camera). The skeleton on the reference clip is what the model detects in every frame. |
| 0:45 | `Space` → **2 Perform** | A volunteer (or you) stands in frame. The cue line coaches the framing ("step back, feet not visible"). Toggle **Reference ghost** on the camera plate to show the aligned reference skeleton overlaid directly on you. |
| 1:15 | `Space` | 3-2-1 countdown. Point out the live similarity, the four deciding joints (dot inside the green band = within tolerance) and that corrections are panned left/right in the speakers. |
| 2:00 | (automatic) | After 2 repetitions the analysis runs; the five stages show frame counts and ms per frame. |
| 2:30 | **3 Results** | Score and the formula behind it. Press `G` for the guided replay: it stops at every moment of difference and says the correction; the blue dashed limb shows where the limb should be. Flip the right sidebar to **Phases & reps** to show per-phase tempo ratios (Start / Prep / Main / Finish) and individual repetition scores (click a rep or phase to jump there). |
| 3:30 | `4` **How it works** | Walk stages 1→8 with `↓`: network input, candidate boxes and selection score, keypoint confidences (including first- vs. second-pass crop refinement confidence), angle arcs, raw vs. cleaned signal (with frame-to-frame jitter reduction %), the DTW cost matrix with the warping path, and the tolerance curve. Every number is recomputed on this frame live, and any figure can be exported with **Save PNG**. |
| 5:30 | `L` | Switch to English and back to show the bilingual interface (optional). |

## If something goes wrong

| Problem | Do this |
|---|---|
| Camera not found / blocked | `1`, **Set shot**, then **Analyze** under Recorded attempts. A strong story in three clicks: "Same shot, filmed from further away" scores ≈ 99 (distance does not matter), "Same player, next shot" ≈ 90, "Another player, from behind" ≈ 35. Then **Jump shot**: the group's own clips, ≈ 70. |
| Room too dark / too small for full body | Use the recorded attempts as above; the story is identical from step 3 on. |
| No sound | Everything is also on screen; tones-only mode needs no speech. |
| Slow laptop | Live works from ~8 frames/s. Close other apps; the frame rate is shown under the camera plate. |

## Good to know for questions

- Why angles and not pixel positions? Angles do not change with body height, distance to the camera
  or position in the frame (stage 5).
- Why DTW? People perform faster or slower; DTW pairs each of your frames with the matching moment
  of the reference (stage 7). Subsequence DTW also finds repetitions and ignores idle time.
- What limits accuracy? 2D keypoints from one camera: a different viewing angle changes the
  projected angles. That is why the reference and the attempt should be filmed from the same side
  (see FILMING.md); the group's jump shot (reference and attempt filmed from different angles) and "Another player, from behind" demonstrate the effect.
