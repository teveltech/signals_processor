"""Human-readable result reporting for the trajectory alignment solver."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from slam_signals_analyze.core.types import SolverResult


def print_results(result: SolverResult, mode: str = "") -> None:
    """Print a formatted summary of solver results to stdout.

    Outputs the estimated transform (scale, rotation matrix, translation),
    fit metrics (RMSE, inlier count), solver diagnostics (condition number,
    singular values, geometry ratios), and optional ground-truth comparison.
    Warnings are displayed if any were raised during fitting.

    Args:
        result: SolverResult from solve_with_ransac().
        mode: Optional run-mode label ("simulate" or "load"), used in header.
            Typically set by main.py depending on which code path ran.
    """
    sep = "=" * 60
    thin = "-" * 60

    header = "TRAJECTORY ALIGNMENT RESULTS"
    if mode:
        header += f"  [{mode.upper()}]"

    print(f"\n{sep}")
    print(f"  {header}")
    print(sep)

    tf = result.transform

    # --- Scale ---
    print(f"\n  Scale factor:      {tf.scale:.6f}")

    # --- Rotation ---
    print("\n  Rotation matrix (R):")
    for row in tf.rotation:
        print(f"    [{row[0]:+.6f}  {row[1]:+.6f}  {row[2]:+.6f}]")

    # --- Translation ---
    print(f"\n  Translation (t):   [{tf.translation[0]:.4f},"
          f" {tf.translation[1]:.4f},"
          f" {tf.translation[2]:.4f}]")

    # --- Fit quality ---
    print(f"\n{thin}")
    print("  Fit Metrics")
    print(thin)
    print(f"  Position RMSE:     {result.position_rmse:.6f} m  (inliers only)")
    if math.isnan(result.rotation_rmse_rad):
        print("  Rotation RMSE:     N/A  (no orientation data)")
    else:
        print(
            f"  Rotation RMSE:     {result.rotation_rmse_rad:.6f} rad  "
            f"({math.degrees(result.rotation_rmse_rad):.4f} deg)"
        )

    total = result.inlier_mask.size
    print(
        f"  Inliers:           {result.inlier_count} / {total}  "
        f"({100.0 * result.inlier_count / total:.1f}%)"
    )

    # --- Quality diagnostics ---
    if result.quality:
        print(f"\n{thin}")
        print("  Solver Diagnostics")
        print(thin)
        q = result.quality
        if "cond_H" in q:
            cond = q["cond_H"]
            print(
                f"  Condition number:  {cond:.2f}"
                + ("  [WARN: ill-conditioned]" if cond > 1e3 else "")
            )
        if "planarity_ratio" in q:
            print(f"  Planarity ratio:   {q['planarity_ratio']:.4f}")
        if "linearity_ratio" in q:
            print(f"  Linearity ratio:   {q['linearity_ratio']:.4f}")
        if "singular_values" in q:
            sv = q["singular_values"]
            print(f"  Singular values:   [{sv[0]:.4f}, {sv[1]:.4f}, {sv[2]:.4f}]")

    # --- Ground-truth comparison ---
    if result.ground_truth is not None:
        gt = result.ground_truth
        print(f"\n{thin}")
        print("  Ground-Truth Comparison")
        print(thin)

        scale_err_pct = 100.0 * abs(tf.scale - gt.scale) / gt.scale if gt.scale != 0 else float("nan")
        print(f"  Scale error:       {scale_err_pct:.4f} %")

        rot_err_rad = _rotation_error(tf.rotation, gt.rotation)
        print(
            f"  Rotation error:    {rot_err_rad:.6f} rad  "
            f"({math.degrees(rot_err_rad):.4f} deg)"
        )

        t_err = np.linalg.norm(tf.translation - gt.translation)
        print(f"  Translation error: {t_err:.6f} m")

    # --- Warnings ---
    if result.warnings:
        print(f"\n{thin}")
        print("  Warnings")
        print(thin)
        for w in result.warnings:
            print(f"  [!] {w}")

    print(f"\n{sep}\n")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _rotation_error(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    """Geodesic angular distance between two rotation matrices (radians)."""
    R_rel = R_est.T @ R_gt
    cos_angle = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cos_angle))
