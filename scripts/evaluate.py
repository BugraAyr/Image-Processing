#!/usr/bin/env python3
"""
Run the HareketKoçu evaluation & ablation suite and export:
  - eval_report/metrics.json
  - eval_report/report.md
  - eval_report/fig1_library_benchmark.png
  - eval_report/fig2_speed_warp_ablation.png
  - eval_report/fig3_smoothing_noise_ablation.png
  - eval_report/fig4_crop_refinement.png  (unless --fast is passed)

Usage:
    .venv/bin/python scripts/evaluate.py [--fast] [--out eval_report]
"""
import argparse
import json
import os
import sys
import tempfile
import textwrap

# Ensure matplotlib has a writable config dir even in sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_hareketkocu"))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.evaluation import (eval_crop_refinement, eval_geometric_invariance,
                             eval_library_clips, eval_noise_smoothing,
                             eval_speed_warp)
from core.motion import extract_motion


# Clean publication styling
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.8,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#e2e8f0",
})

PALETTE = {
    "primary": "#0f766e",
    "secondary": "#2563eb",
    "accent": "#d97706",
    "danger": "#dc2626",
    "muted": "#64748b",
}


def plot_library_benchmark(rows, out_path):
    if not rows:
        return
    labels = [f"{r['move_id']}\n{textwrap.fill(r['label'], 17)}" for r in rows]
    x = np.arange(len(labels))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)

    overall = [r["overall"] or 0 for r in rows]
    pose_dtw = [r["pose"] or 0 for r in rows]
    pose_lin = [r["linear_pose"] or 0 for r in rows]

    b1 = ax1.bar(x - w, overall, w, label="Overall (Production)", color=PALETTE["primary"])
    b2 = ax1.bar(x, pose_dtw, w, label="Pose (Subseq + DTW)", color=PALETTE["secondary"])
    b3 = ax1.bar(x + w, pose_lin, w, label="Pose (Naive Linear)", color=PALETTE["muted"], alpha=0.75)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(0, 112)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Score (0–100)")
    ax1.set_title("Cross-Clip Scores: Production DTW vs. Linear")
    ax1.legend(loc="lower left", fontsize=8.5)

    dtw_err = [r["dtw_err_deg"] or 0 for r in rows]
    lin_err = [r["linear_err_deg"] or 0 for r in rows]
    b4 = ax2.bar(x - 0.18, dtw_err, 0.36, label="DTW Mean Error (°)", color=PALETTE["primary"])
    b5 = ax2.bar(x + 0.18, lin_err, 0.36, label="Linear Mean Error (°)", color=PALETTE["danger"], alpha=0.8)
    for bars in (b4, b5):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}°",
                     ha="center", va="bottom", fontsize=8)
    ax2.set_ylim(0, max(max(lin_err, default=30), max(dtw_err, default=30)) * 1.22)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Mean Joint Angle Error (°)")
    ax2.set_title("Alignment Error Reduction via DTW")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_speed_warp(rows, out_path):
    speeds = [r["speed"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    ax1.plot(speeds, [r["subseq_dtw_score"] for r in rows], "-o", lw=2.3,
             color=PALETTE["primary"], label="Subsequence DTW (Production)")
    ax1.plot(speeds, [r["classic_dtw_score"] for r in rows], "--s", lw=2.0,
             color=PALETTE["secondary"], label="Classic DTW (no trimming)")
    ax1.plot(speeds, [r["linear_score"] for r in rows], ":^", lw=2.0,
             color=PALETTE["danger"], label="Naive Linear Alignment")
    ax1.set_ylim(0, 105)
    ax1.set_xticks(speeds)
    ax1.set_xticklabels([f"{s:g}×" for s in speeds])
    ax1.set_xlabel("Playback Speed Factor (+1.0s idle before & after)")
    ax1.set_ylabel("Pose Score (0–100)")
    ax1.set_title("Temporal Speed-Warp & Idle-Padding Robustness")
    ax1.legend(loc="lower left", fontsize=8.5)

    ax2.plot(speeds, [r["subseq_dtw_err_deg"] for r in rows], "-o", lw=2.3,
             color=PALETTE["primary"], label="Subsequence DTW")
    ax2.plot(speeds, [r["classic_dtw_err_deg"] for r in rows], "--s", lw=2.0,
             color=PALETTE["secondary"], label="Classic DTW")
    ax2.plot(speeds, [r["linear_err_deg"] for r in rows], ":^", lw=2.0,
             color=PALETTE["danger"], label="Naive Linear")
    ax2.set_xticks(speeds)
    ax2.set_xticklabels([f"{s:g}×" for s in speeds])
    ax2.set_xlabel("Playback Speed Factor (+1.0s idle before & after)")
    ax2.set_ylabel("Mean Angle Error (°)")
    ax2.set_title("Mean Joint Angle Error vs. Speed")
    ax2.legend(loc="center left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_noise_smoothing(rows, out_path):
    # Plot dropout=0.0 curve for jitter and dropout=0.1 for score retention
    no_drop = [r for r in rows if r["dropout_rate"] == 0.0]
    with_drop = [r for r in rows if r["dropout_rate"] == 0.1] or no_drop
    sigmas = [r["sigma_px"] for r in no_drop]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    ax1.plot(sigmas, [r["jitter_raw"] for r in no_drop], "--o", lw=2.1,
             color=PALETTE["danger"], label="Raw Keypoints")
    ax1.plot(sigmas, [r["jitter_smooth"] for r in no_drop], "-s", lw=2.3,
             color=PALETTE["primary"], label="Zero-Lag Smoothed")
    for r in no_drop:
        if r["sigma_px"] > 0:
            ax1.annotate(f"-{r['jitter_reduction_pct']:.0f}%",
                         (r["sigma_px"], r["jitter_smooth"]),
                         textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=8.5, color=PALETTE["primary"], fontweight="bold")
    ax1.set_xlabel("Injected Keypoint Noise σ (pixels)")
    ax1.set_ylabel("Frame-to-Frame Angle Jitter (°/frame)")
    ax1.set_title("Temporal Smoothing: Jitter Suppression")
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.plot([r["sigma_px"] for r in with_drop], [r["raw_score"] for r in with_drop], "--o", lw=2.1,
             color=PALETTE["danger"], label="Raw (10% frame dropout)")
    ax2.plot([r["sigma_px"] for r in with_drop], [r["smooth_score"] for r in with_drop], "-s", lw=2.3,
             color=PALETTE["primary"], label="Smoothed (10% frame dropout)")
    ax2.set_ylim(50, 103)
    ax2.set_xlabel("Injected Keypoint Noise σ (pixels)")
    ax2.set_ylabel("Pose Score vs. Clean Reference (0–100)")
    ax2.set_title("Score Retention Under Noise + 10% Dropouts")
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_crop_refinement(rows, out_path):
    valid = [r for r in rows if r["conf_before"] is not None and r["conf_after"] is not None]
    if not valid:
        return
    labels = [os.path.basename(r["video"]) for r in valid]
    x = np.arange(len(labels))
    w = 0.34

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
    b1 = ax.bar(x - w / 2, [r["conf_before"] * 100 for r in valid], w,
                label="1st Pass (Full Frame)", color=PALETTE["muted"])
    b2 = ax.bar(x + w / 2, [r["conf_after"] * 100 for r in valid], w,
                label="2nd Pass (Person Crop)", color=PALETTE["primary"])
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Keypoint Confidence (%)")
    ax.set_title("Two-Pass Crop Refinement Confidence Gain")
    ax.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(metrics, out_path):
    lines = [
        "# HareketKoçu — Quantitative Evaluation & Ablation Report",
        "",
        "Reproducible benchmark generated by `scripts/evaluate.py` using the exact production modules in `core/`.",
        "",
        "## 1. Cross-Clip Library Benchmark (Discrimination & Invariance)",
        "",
        "| Move | Attempt | Overall | Pose (DTW) | Pose (Linear) | ROM | Timing | DTW Err (°) | Linear Err (°) | Jitter Raw→Smooth (°/f) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in metrics["library"]:
        lines.append(
            f"| {r['move_id']} | {r['label']} | **{r['overall']}** | {r['pose']} | {r['linear_pose']} | "
            f"{r['rom']} | {r['timing']} | {r['dtw_err_deg']}° | {r['linear_err_deg']}° | "
            f"{r['jitter_raw']} → {r['jitter_smooth']} |"
        )

    lines += [
        "",
        "## 2. Geometric Scale & Translation Invariance (Joint Angles vs. Pixel Coordinates)",
        "",
        "| Scale | Translation (px) | Joint-Angle Score | Angle Err (°) | Normalized-Pixel Score | Pixel Err (% diag) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in metrics["geometric_invariance"]:
        dx, dy = r["shift_px"]
        lines.append(
            f"| {r['scale']:.2f}× | ({dx:+.0f}, {dy:+.0f}) | **{r['angle_score']}** | {r['angle_err_deg']}° | "
            f"{r['pixel_score']} | {r['pixel_err_pct_diag']}% |"
        )

    lines += [
        "",
        "## 3. Temporal Speed-Warp & Idle-Padding Ablation (+1.0s Idle Padding)",
        "",
        "| Speed | Subseq DTW Score | Classic DTW Score | Linear Score | Subseq Err (°) | Classic Err (°) | Linear Err (°) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in metrics["speed_warp"]:
        lines.append(
            f"| {r['speed']:.2f}× | **{r['subseq_dtw_score']}** | {r['classic_dtw_score']} | {r['linear_score']} | "
            f"{r['subseq_dtw_err_deg']}° | {r['classic_dtw_err_deg']}° | {r['linear_err_deg']}° |"
        )

    lines += [
        "",
        "## 4. Temporal Smoothing & Dropout Robustness Ablation",
        "",
        "| Dropout | Noise σ (px) | Raw Score | Smoothed Score | Δ Score | Jitter Raw (°/f) | Jitter Smooth (°/f) | Jitter Reduction |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in metrics["noise_smoothing"]:
        lines.append(
            f"| {r['dropout_rate']*100:.0f}% | {r['sigma_px']:.0f} | {r['raw_score']} | **{r['smooth_score']}** | "
            f"{r['score_gain']:+.2f} | {r['jitter_raw']} | {r['jitter_smooth']} | **-{r['jitter_reduction_pct']}%** |"
        )

    if metrics.get("crop_refinement"):
        lines += [
            "",
            "## 5. Two-Pass Crop Refinement Ablation (Real Video Frames)",
            "",
            "| Video | Refined Frames | 1st Pass Conf | 2nd Pass Conf | Δ Conf | 1st Pass (ms) | 2nd Pass (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in metrics["crop_refinement"]:
            cb = f"{r['conf_before']*100:.1f}%" if r["conf_before"] is not None else "—"
            ca = f"{r['conf_after']*100:.1f}%" if r["conf_after"] is not None else "—"
            cd = f"{r['conf_delta']*100:+.1f}%" if r["conf_delta"] is not None else "—"
            t2 = f"{r['second_pass_ms']}" if r["second_pass_ms"] is not None else "—"
            lines.append(
                f"| `{r['video']}` | {r['frames_refined']}/{r['frames_detected']} ({r['refine_rate_pct']}%, {r.get('frames_accepted', 0)} accepted) | "
                f"{cb} | **{ca}** | **{cd}** | {r['first_pass_ms']} | {t2} |"
            )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Run HareketKoçu quantitative evaluation & ablation suite.")
    ap.add_argument("--fast", action="store_true", help="Skip live YOLO crop-refinement sampling (uses cached motions only).")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval_report"), help="Output directory for report & figures.")
    ap.add_argument("--frames", type=int, default=16, help="Frames per video for crop-refinement ablation.")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    moves_dir = os.path.join(ROOT, "moves")
    cache_dir = os.path.join(ROOT, "cache")

    print("[1/4] Evaluating library clips (DTW vs. Linear)...")
    lib_rows = eval_library_clips(moves_dir, cache_dir)

    ref_path = os.path.join(moves_dir, "set-shot", "reference.mp4")
    if not os.path.exists(ref_path):
        ref_path = os.path.join(moves_dir, "jump-shot", "reference.mp4")
    ref_motion = extract_motion(ref_path, cache_dir=cache_dir)

    print("[2/4] Evaluating geometric scale & translation invariance...")
    geom_rows = eval_geometric_invariance(ref_motion)

    print("[3/4] Evaluating temporal speed-warp & noise/smoothing ablations...")
    speed_rows = eval_speed_warp(ref_motion)
    noise_rows = eval_noise_smoothing(ref_motion)

    crop_rows = []
    if not args.fast:
        print(f"[4/4] Evaluating two-pass crop refinement ({args.frames} frames/video)...")
        vids = [
            os.path.join(moves_dir, "set-shot", "attempts", "wide-camera.mp4"),
            os.path.join(moves_dir, "set-shot", "reference.mp4"),
            os.path.join(moves_dir, "jump-shot", "reference.mp4"),
        ]
        crop_rows = eval_crop_refinement(vids, max_frames=args.frames)
    else:
        print("[4/4] Skipping live crop-refinement ablation (--fast).")

    metrics = {
        "library": lib_rows,
        "geometric_invariance": geom_rows,
        "speed_warp": speed_rows,
        "noise_smoothing": noise_rows,
        "crop_refinement": crop_rows,
    }

    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    write_markdown_report(metrics, os.path.join(args.out, "report.md"))

    plot_library_benchmark(lib_rows, os.path.join(args.out, "fig1_library_benchmark.png"))
    plot_speed_warp(speed_rows, os.path.join(args.out, "fig2_speed_warp_ablation.png"))
    plot_noise_smoothing(noise_rows, os.path.join(args.out, "fig3_smoothing_noise_ablation.png"))
    if crop_rows:
        plot_crop_refinement(crop_rows, os.path.join(args.out, "fig4_crop_refinement.png"))

    print(f"Done! Report and figures saved to: {args.out}")


if __name__ == "__main__":
    main()
