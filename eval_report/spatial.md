# Spatial transform: whole body, no rotation (and why)

`scripts/spatial_ablation.py`. Four ways to bring the reference pose into the user's image.

## Known answer (keypoint level)

The user is the reference's own skeleton, moved and drawn at 0.7x, with one change of known size. *Visible*: share of the true change the overlay shows at the changed joints. *False*: mean offset drawn on the joints that were not changed, in torso lengths.

### A. Right arm raised 35° at the shoulder

23 frames; torso scale found 0.7 (true 0.7).

| Transform | change visible | false difference (torso lengths) | mean rotation applied |
|---|---|---|---|
| Ours: pelvis + torso scale, no rotation | 100.0% | 0.0 | — |
| Procrustes per frame (with rotation) | 75.7% | 0.062 | 0.9° |
| Each limb fitted on its own | 0.0% | 0.0 | — |
| No spatial alignment | — (whole body offset) | 1.941 | — |

### B. Upper body leaning 15° further forward

23 frames; torso scale found 0.7 (true 0.7).

| Transform | change visible | false difference (torso lengths) | mean rotation applied |
|---|---|---|---|
| Ours: pelvis + torso scale, no rotation | 100.0% | 0.0 | — |
| Procrustes per frame (with rotation) | 43.8% | 0.074 | 6.5° |
| Each limb fitted on its own | 1.0% | 0.015 | — |
| No spatial alignment | — (whole body offset) | 2.112 | — |

## Real video

`moves/biceps-curl/attempts/test3_YANLIS_ust_kol_one_kalkiyor.mp4` against the reference, 84 DTW-matched frames of the repetition. Mean distance between drawn reference and user, in torso lengths.

| Transform | elbows + wrists (the arm that differs) | knees + ankles (unchanged) | mean rotation applied |
|---|---|---|---|
| Ours: pelvis + torso scale, no rotation | 0.71 | 0.026 | — |
| Procrustes per frame (with rotation) | 0.503 | 0.104 | 2.4° |
| Each limb fitted on its own | 0.033 | 0.012 | — |
| No spatial alignment | 0.691 | 0.023 | — |

Figure: `docs/media/spatial_transforms.png`, user frame 28 (reference frame 28).
