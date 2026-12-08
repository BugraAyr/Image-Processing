# Alignment check (controlled cases)

Synthetic copies of a reference clip with a known answer (`tools/make_cases.py`). Temporal error in frames inside the movement; joint error = mean distance between the drawn reference joints and the detected user joints, in torso lengths. Pose model: MediaPipe Pose Landmarker (heavy).

| Move | Case | DTW error, mean (max) | equal frame numbers, mean (max) | scale found (true) | joint error aligned / unaligned |
|---|---|---|---|---|---|
| jump-shot | synthetic-slow-pause | 0.49 (5) | 13.88 (45) | 0.993 (1.0) | 0.095 / 0.313 |
| jump-shot | synthetic-small-offcentre | 0.46 (2) | 0.0 (0) | 0.587 (0.6) | 0.068 / 4.656 |
| warrior-ii | synthetic-slow-pause | 0.68 (5) | 20.65 (50) | 0.999 (1.0) | 0.009 / 0.155 |
| warrior-ii | synthetic-small-offcentre | 1.7 (9) | 0.0 (0) | 0.597 (0.6) | 0.015 / 2.222 |

## jump-shot: synthetic-slow-pause

182 frames (reference 147); 152 inside the movement.

| Temporal match | mean err (frames) | median | max | within 2 frames |
|---|---|---|---|---|
| DTW | 0.49 | 0.0 | 5 | 94.1% |
| equal frame numbers | 13.88 | 5.5 | 45 | 46.7% |

Torso scale found 0.993 (true 1.0).

| Overlay | joint error (torso lengths) |
|---|---|
| time + space aligned | 0.095 |
| time only | 0.124 |
| space only | 0.158 |
| none | 0.313 |
| true timing + space aligned (detector noise floor) | 0.092 |

Example pair: user frame 104 = reference frame 84 by DTW (true 84; equal frame numbers would give 104).

Videos (written by this script on your machine; not in the repository): `eval_report/alignment/jump-shot/20261208-201525-cc28/overlay.mp4`, `eval_report/alignment/jump-shot/20261208-201525-cc28/overlay_raw.mp4`, `eval_report/alignment/jump-shot/20261208-201525-cc28/overlay_time_only.mp4`, `eval_report/alignment/jump-shot/20261208-201525-cc28/overlay_space_only.mp4`, `eval_report/alignment/jump-shot/20261208-201525-cc28/overlay_compare.mp4`

## jump-shot: synthetic-small-offcentre

147 frames (reference 147); 105 inside the movement.

| Temporal match | mean err (frames) | median | max | within 2 frames |
|---|---|---|---|---|
| DTW | 0.46 | 0.0 | 2 | 100.0% |
| equal frame numbers | 0.0 | 0.0 | 0 | 100.0% |

Torso scale found 0.587 (true 0.6).

| Overlay | joint error (torso lengths) |
|---|---|
| time + space aligned | 0.068 |
| time only | 4.694 |
| space only | 0.067 |
| none | 4.656 |
| true timing + space aligned (detector noise floor) | 0.067 |

Timing unchanged in this case: it tests the spatial alignment only.

Videos (written by this script on your machine; not in the repository): `eval_report/alignment/jump-shot/20261208-201535-9610/overlay.mp4`, `eval_report/alignment/jump-shot/20261208-201535-9610/overlay_raw.mp4`, `eval_report/alignment/jump-shot/20261208-201535-9610/overlay_time_only.mp4`, `eval_report/alignment/jump-shot/20261208-201535-9610/overlay_space_only.mp4`, `eval_report/alignment/jump-shot/20261208-201535-9610/overlay_compare.mp4`

## warrior-ii: synthetic-slow-pause

226 frames (reference 276); 226 inside the movement.

| Temporal match | mean err (frames) | median | max | within 2 frames |
|---|---|---|---|---|
| DTW | 0.68 | 0.0 | 5 | 94.7% |
| equal frame numbers | 20.65 | 21.0 | 50 | 6.2% |

Torso scale found 0.999 (true 1.0).

| Overlay | joint error (torso lengths) |
|---|---|
| time + space aligned | 0.009 |
| time only | 0.009 |
| space only | 0.14 |
| none | 0.155 |
| true timing + space aligned (detector noise floor) | 0.009 |

Example pair: user frame 224 = reference frame 274 by DTW (true 274; equal frame numbers would give 224).

Videos (written by this script on your machine; not in the repository): `eval_report/alignment/warrior-ii/20261208-201542-dc34/overlay.mp4`, `eval_report/alignment/warrior-ii/20261208-201542-dc34/overlay_raw.mp4`, `eval_report/alignment/warrior-ii/20261208-201542-dc34/overlay_time_only.mp4`, `eval_report/alignment/warrior-ii/20261208-201542-dc34/overlay_space_only.mp4`, `eval_report/alignment/warrior-ii/20261208-201542-dc34/overlay_compare.mp4`

## warrior-ii: synthetic-small-offcentre

276 frames (reference 276); 276 inside the movement.

| Temporal match | mean err (frames) | median | max | within 2 frames |
|---|---|---|---|---|
| DTW | 1.7 | 1.0 | 9 | 79.3% |
| equal frame numbers | 0.0 | 0.0 | 0 | 100.0% |

Torso scale found 0.597 (true 0.6).

| Overlay | joint error (torso lengths) |
|---|---|
| time + space aligned | 0.015 |
| time only | 2.225 |
| space only | 0.014 |
| none | 2.222 |
| true timing + space aligned (detector noise floor) | 0.014 |

Timing unchanged in this case: it tests the spatial alignment only.

Videos (written by this script on your machine; not in the repository): `eval_report/alignment/warrior-ii/20261208-201554-ba3b/overlay.mp4`, `eval_report/alignment/warrior-ii/20261208-201554-ba3b/overlay_raw.mp4`, `eval_report/alignment/warrior-ii/20261208-201554-ba3b/overlay_time_only.mp4`, `eval_report/alignment/warrior-ii/20261208-201554-ba3b/overlay_space_only.mp4`, `eval_report/alignment/warrior-ii/20261208-201554-ba3b/overlay_compare.mp4`
