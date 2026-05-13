"""Trajectory and residual visualisation.

All plotting functions accept a ``show`` parameter; set it to False
when running in headless (no-display) environments.  The module imports
matplotlib lazily so that it is not required when plotting is disabled.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from slam_signals_analyze.core.types import PoseSequence, SolverResult


def plot_trajectories(
    seq_a: PoseSequence,
    seq_b: PoseSequence,
    result: SolverResult,
    show: bool = True,
) -> None:
    """3-D trajectory plot: Signal A (aligned) overlaid on Signal B.

    Transforms Signal A using the estimated SimilarityTransform, then plots
    both trajectories in 3-D. Outliers are highlighted as red dots on Signal
    B positions. When alignment is successful, the two curves should overlap
    closely (residual scatter indicates noise/mismatch).

    Args:
        seq_a: Source pose sequence (SLAM frame).
        seq_b: Target pose sequence (GPS frame).
        result: SolverResult containing the estimated transform.
        show: If True (default), call plt.show(). Set False for headless
            environments (e.g. batch processing, CI/CD).
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3d projection

    tf = result.transform
    pts_a = np.array([p.translation for p in seq_a.poses])
    pts_b = np.array([p.translation for p in seq_b.poses])

    # Apply estimated transform to A: A_aligned = s * R @ A + t
    pts_a_aligned = tf.scale * (pts_a @ tf.rotation.T) + tf.translation

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(
        pts_a_aligned[:, 0], pts_a_aligned[:, 1], pts_a_aligned[:, 2],
        color="steelblue", linewidth=1.2, alpha=0.8, label="Signal A (aligned)"
    )
    ax.plot(
        pts_b[:, 0], pts_b[:, 1], pts_b[:, 2],
        color="darkorange", linewidth=1.2, alpha=0.8, label="Signal B (reference)"
    )

    # Highlight outliers (red dots on B positions).
    outlier_mask = ~result.inlier_mask
    if outlier_mask.any():
        ax.scatter(
            pts_b[outlier_mask, 0],
            pts_b[outlier_mask, 1],
            pts_b[outlier_mask, 2],
            c="red", s=20, zorder=5, label="Outliers (B)"
        )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Trajectory Alignment: A (aligned) vs B (reference)")
    ax.legend(loc="best")
    plt.tight_layout()

    if show:
        plt.show()


def plot_axis_comparison(
    seq_a: PoseSequence,
    seq_b: PoseSequence,
    result: SolverResult,
    show: bool = True,
) -> None:
    """Per-axis time-series + residual plot: aligned Signal A vs reference Signal B.

    Four stacked subplots sharing a time axis:
    - Top three: X / Y / Z position of Signal A (aligned, dashed blue) and
      Signal B (reference, solid orange). Outlier poses are marked with red
      crosses on Signal B.
    - Bottom: signed per-axis residual (A_aligned − B_ref) with per-axis RMSE
      annotated on the right. Zero line shown for reference.

    Args:
        seq_a: Source pose sequence (SLAM frame).
        seq_b: Target pose sequence (GPS frame, meters).
        result: SolverResult containing the estimated transform and inlier mask.
        show: If True (default), call plt.show().
    """
    import matplotlib.pyplot as plt

    tf = result.transform
    pts_a = np.array([p.translation for p in seq_a.poses])
    pts_b = np.array([p.translation for p in seq_b.poses])
    pts_a_aligned = tf.scale * (pts_a @ tf.rotation.T) + tf.translation

    # Signed per-axis residual (inliers only for RMSE; all points plotted)
    residuals_signed = pts_a_aligned - pts_b   # (N, 3)
    inlier_mask = result.inlier_mask
    axis_rmse = np.sqrt(np.mean(residuals_signed[inlier_mask] ** 2, axis=0))  # (3,)

    time = seq_b.timestamps - seq_b.timestamps[0]
    outlier_mask = ~inlier_mask
    axis_labels = ["X", "Y", "Z"]

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 2, 1.5]})
    fig.suptitle("Per-Axis Alignment: Signal A (aligned) vs Signal B (reference)", fontsize=13)

    # Y-axis limits from inlier data only — outlier spikes must not compress the signal.
    inlier_vals = np.concatenate([pts_a_aligned[inlier_mask], pts_b[inlier_mask]])

    for i, (ax, label) in enumerate(zip(axes[:3], axis_labels)):
        # Reference: solid, thicker; aligned: dashed so both are visible when overlapping
        ax.plot(time, pts_b[:, i], color="darkorange", linewidth=1.6,
                alpha=0.9, label="B reference", zorder=2)
        ax.plot(time, pts_a_aligned[:, i], color="steelblue", linewidth=1.2,
                linestyle="--", alpha=0.9, label="A aligned", zorder=3)

        # Clip axis to inlier range so outlier spikes don't crush the signal.
        margin = 0.15 * (inlier_vals.max() - inlier_vals.min()) + 1.0
        ylim_lo = inlier_vals.min() - margin
        ylim_hi = inlier_vals.max() + margin
        ax.set_ylim(ylim_lo, ylim_hi)

        if outlier_mask.any():
            # Show only outliers within the y-range; count clipped ones separately.
            out_y = pts_b[outlier_mask, i]
            visible = (out_y >= ylim_lo) & (out_y <= ylim_hi)
            n_clipped = int((~visible).sum())
            if visible.any():
                ax.scatter(time[outlier_mask][visible], out_y[visible],
                           marker="x", color="red", s=35, linewidths=1.4,
                           zorder=5, label=f"RANSAC outliers ({outlier_mask.sum()} total)")
            else:
                # No visible outliers — add an invisible proxy for the legend entry
                ax.scatter([], [], marker="x", color="red", s=35,
                           label=f"RANSAC outliers ({outlier_mask.sum()} total, all off-chart)")
            if n_clipped > 0:
                ax.text(0.01, 0.97, f"↕ {n_clipped} outliers outside range",
                        transform=ax.transAxes, fontsize=7, color="red",
                        va="top", ha="left")

        ax.set_ylabel(f"{label} (m)")
        ax.grid(True, linestyle="--", alpha=0.35)

        if i == 0:
            ax.legend(loc="upper right", fontsize=8)

    # Residual subplot
    ax_res = axes[3]
    colors_res = ["steelblue", "seagreen", "darkorchid"]
    for i, (label, col) in enumerate(zip(axis_labels, colors_res)):
        ax_res.plot(time, residuals_signed[:, i], color=col, linewidth=0.9,
                    alpha=0.8, label=f"{label}  RMSE={axis_rmse[i]*1000:.1f} mm")
        # Mark outliers on residual panel too
        if outlier_mask.any():
            ax_res.scatter(time[outlier_mask], residuals_signed[outlier_mask, i],
                           marker="x", color="red", s=20, linewidths=1.0,
                           alpha=0.6, zorder=5, clip_on=True)

    ax_res.axhline(0, color="black", linewidth=0.8, linestyle="-")
    ax_res.set_ylabel("Error (m)")
    ax_res.set_xlabel("Time (s)")
    ax_res.grid(True, linestyle="--", alpha=0.35)
    ax_res.legend(loc="upper right", fontsize=8)

    # Clip residual axis to inlier errors so outlier spikes don't crush the scale.
    inlier_res_vals = residuals_signed[inlier_mask]
    if inlier_res_vals.size > 0:
        res_max = float(np.abs(inlier_res_vals).max()) * 2.0 + 0.001
        ax_res.set_ylim(-res_max, res_max)

    plt.tight_layout()

    if show:
        plt.show()


def plot_residuals(
    seq_a: PoseSequence,
    seq_b: PoseSequence,
    result: SolverResult,
    show: bool = True,
) -> None:
    """Histogram of per-point translation residuals after alignment.

    Shows the distribution of ||B_pred - B_actual|| for each pose.
    Inliers (green bars) should cluster near zero; outliers (red bars)
    are typically far right. A dashed line marks the overall RMSE.

    Args:
        seq_a: Source pose sequence.
        seq_b: Target pose sequence.
        result: SolverResult containing the estimated transform and inlier
            mask.
        show: If True (default), call plt.show().
    """
    import matplotlib.pyplot as plt

    tf = result.transform
    pts_a = np.array([p.translation for p in seq_a.poses])
    pts_b = np.array([p.translation for p in seq_b.poses])

    pts_a_aligned = tf.scale * (pts_a @ tf.rotation.T) + tf.translation
    residuals = np.linalg.norm(pts_a_aligned - pts_b, axis=1)

    inlier_res = residuals[result.inlier_mask]
    outlier_res = residuals[~result.inlier_mask]

    fig, ax = plt.subplots(figsize=(9, 5))

    bins = max(20, int(np.sqrt(len(residuals))))
    max_val = float(np.percentile(residuals, 99)) * 1.1
    bin_edges = np.linspace(0.0, max_val, bins + 1)

    if inlier_res.size > 0:
        ax.hist(
            inlier_res, bins=bin_edges,
            color="mediumseagreen", alpha=0.75, label=f"Inliers  (n={inlier_res.size})"
        )
    if outlier_res.size > 0:
        ax.hist(
            outlier_res, bins=bin_edges,
            color="tomato", alpha=0.75, label=f"Outliers (n={outlier_res.size})"
        )

    ax.axvline(
        result.position_rmse, color="black", linestyle="--", linewidth=1.5,
        label=f"RMSE = {result.position_rmse:.4f} m"
    )

    ax.set_xlabel("Residual (m)")
    ax.set_ylabel("Count")
    ax.set_title("Per-Point Translation Residuals")
    ax.legend(loc="best")
    plt.tight_layout()

    if show:
        plt.show()
