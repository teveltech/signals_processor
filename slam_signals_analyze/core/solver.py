"""Umeyama-based similarity transform solver with RANSAC robustification.

This module is intentionally side-effect-free: no print statements,
no file I/O, no matplotlib imports.  It is safe to import from any
context (tests, notebooks, workers).

Reference:
    S. Umeyama, "Least-squares estimation of transformation parameters
    between two point patterns", IEEE TPAMI 13(4), 1991.

Quaternion convention: [qw, qx, qy, qz] (scalar first / wxyz order).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import chi2

from slam_signals_analyze.core.types import (
    PoseSequence,
    SimilarityTransform,
    SolverResult,
)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class DegenerateInputError(ValueError):
    """Raised when the input point set is degenerate (collinear, planar,
    zero-range, etc.) and Umeyama cannot produce a unique solution."""


# ---------------------------------------------------------------------------
# Quaternion helpers
# ---------------------------------------------------------------------------

def quat_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert a unit quaternion to a 3x3 rotation matrix.

    Normalizes the quaternion in-place before conversion.

    Args:
        q: Quaternion as 1-D array [qw, qx, qy, qz] (scalar first).
            Must be convertible to shape (4,).

    Returns:
        3x3 float64 rotation matrix.

    Raises:
        ValueError: If quaternion shape is not (4,) or norm is below 1e-9.
    """
    q = np.asarray(q, dtype=np.float64).ravel()
    if q.shape != (4,):
        raise ValueError(f"Expected quaternion of shape (4,), got {q.shape}")

    norm = np.linalg.norm(q)
    if norm < 1e-9:
        raise ValueError(
            f"Quaternion norm {norm:.3e} is too small to normalise safely."
        )
    q = q / norm

    qw, qx, qy, qz = q[0], q[1], q[2], q[3]

    R = np.array([
        [1 - 2*(qy*qy + qz*qz),     2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [    2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz),     2*(qy*qz - qx*qw)],
        [    2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float64)

    return R


# ---------------------------------------------------------------------------
# Rotation distance
# ---------------------------------------------------------------------------

def rotation_geodesic_distance(R1: np.ndarray, R2: np.ndarray) -> float:
    """Compute the geodesic (angular) distance between two SO(3) matrices.

    The distance is the minimum rotation angle (in radians) needed to
    align R1 with R2. Use this metric to compare orientation accuracy.

    Args:
        R1: 3x3 rotation matrix.
        R2: 3x3 rotation matrix.

    Returns:
        Angle in radians, in the interval [0, pi].
    """
    R_rel = R1.T @ R2
    # Clamp to [-1, 1] to guard against floating-point rounding outside
    # the valid domain of arccos.
    cos_angle = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cos_angle))


# ---------------------------------------------------------------------------
# Core Umeyama solver
# ---------------------------------------------------------------------------

def umeyama(
    A: np.ndarray,
    B: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, Any], List[str]]:
    """Estimate the similarity transform mapping A to B using Umeyama 1991.

    Solves the least-squares problem: find scale s, rotation R, translation t
    that minimize the point-wise residuals ||B_i - (s*R*A_i + t)||^2.

    Args:
        A: Source points, shape (N, 3), float64.  Typically SLAM
            coordinates (unitless).
        B: Target points, shape (N, 3), float64.  Typically GPS
            coordinates (meters).

    Returns:
        Tuple of (s, R, t, quality, warnings) where:
            s: Positive scalar scale factor.
            R: 3x3 SO(3) rotation matrix (proper rotation, det(R)=+1).
            t: Translation vector, shape (3,).
            quality: Dict with diagnostic metrics including condition number,
                planarity/linearity ratios, singular values, input variance,
                and point count N.
            warnings: List of strings flagging under-constrained geometry
                (e.g., nearly-planar or nearly-linear point clouds).

    Raises:
        ValueError: If N < 4 or input shapes are inconsistent.
        DegenerateInputError: If spatial range or post-centering variance
            is below numerical threshold, preventing unique solution.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    if A.ndim != 2 or A.shape[1] != 3:
        raise ValueError(f"A must have shape (N, 3), got {A.shape}")
    if B.shape != A.shape:
        raise ValueError(f"A and B must have the same shape, got {A.shape} vs {B.shape}")

    N = A.shape[0]
    if N < 4:
        raise ValueError(f"Need at least 4 points, got {N}.")

    # Guard: check that A has meaningful spatial extent.
    point_range = np.max(A.max(axis=0) - A.min(axis=0))
    if point_range < 1e-9:
        raise DegenerateInputError(
            f"Input A has zero spatial range ({point_range:.3e}). "
            "Cannot estimate a unique transform."
        )

    # --- Centroid subtraction ---
    # Centering is mandatory for Umeyama: it decouples the rotation and scale
    # estimation from the translation, allowing R and s to be recovered
    # independently of where the point cloud sits in space.
    mu_A = A.mean(axis=0)
    mu_B = B.mean(axis=0)
    A_c = A - mu_A
    B_c = B - mu_B

    # var_A is computed on centered points only — this is the correct
    # Umeyama definition and ensures scale is independent of the centroid.
    var_A = np.mean(np.sum(A_c ** 2, axis=1))
    if var_A < 1e-9:
        raise DegenerateInputError(
            f"Centered variance of A is {var_A:.3e}. "
            "Points are effectively coincident."
        )

    # --- Cross-covariance matrix ---
    H = (A_c.T @ B_c) / N  # shape (3, 3)

    # --- SVD ---
    U, D_vec, Vt = np.linalg.svd(H)  # D_vec: (3,) singular values
    V = Vt.T

    # --- Reflection correction ---
    # SVD can produce a reflection (det = -1) instead of a rotation.
    # This correction ensures we always return SO(3) (proper rotation,
    # det = +1) by flipping the sign of the smallest singular value if needed.
    # Without this, a reflected solution could incorrectly mirror the geometry.
    det_val = np.linalg.det(V @ U.T)
    if abs(det_val) < 1e-9:
        det_sign = 1.0
    else:
        det_sign = float(np.sign(det_val))

    S_diag = np.array([1.0, 1.0, det_sign])

    # --- Rotation, scale, translation ---
    R = V @ np.diag(S_diag) @ U.T
    s = float(np.dot(S_diag, D_vec) / var_A)
    t = mu_B - s * (R @ mu_A)

    # --- Quality diagnostics ---
    cond_H = float(D_vec[0] / D_vec[2]) if D_vec[2] > 1e-9 else float("inf")
    planarity_ratio = float(D_vec[2] / D_vec[1]) if D_vec[1] > 1e-9 else 0.0
    linearity_ratio = float(D_vec[1] / D_vec[0]) if D_vec[0] > 1e-9 else 0.0

    quality: Dict[str, Any] = {
        "cond_H": cond_H,
        "planarity_ratio": planarity_ratio,
        "linearity_ratio": linearity_ratio,
        "singular_values": D_vec.tolist(),
        "var_A": float(var_A),
        "N": N,
    }

    warnings: List[str] = []
    if planarity_ratio < 0.05:
        warnings.append(
            f"Trajectory is nearly planar (planarity_ratio={planarity_ratio:.4f}). "
            "Scale along the normal direction is under-constrained."
        )
    if linearity_ratio < 0.05:
        warnings.append(
            f"Trajectory is nearly linear (linearity_ratio={linearity_ratio:.4f}). "
            "Two rotation axes are under-constrained."
        )

    return s, R, t, quality, warnings


# ---------------------------------------------------------------------------
# RANSAC wrapper
# ---------------------------------------------------------------------------

def solve_with_ransac(
    seq_A: PoseSequence,
    seq_B: PoseSequence,
    noise_sigma: float,
    p: float = 0.99,
    max_outlier_fraction: float = 0.5,
) -> SolverResult:
    """Robustly estimate a SimilarityTransform using RANSAC + Umeyama.

    Iteratively samples minimal sets (4 points) to fit Umeyama hypotheses,
    scores each against all points, and adaptively refines the iteration
    count. Upon convergence, refines the best inlier set and computes
    residuals. Falls back to relaxed threshold or full-set fitting if
    insufficient inliers are found.

    Args:
        seq_A: SLAM pose sequence (source, unitless).
        seq_B: GPS pose sequence (target, meters).
        noise_sigma: Expected 1-sigma position noise in B-frame units.
            Inlier threshold is set to 2*noise_sigma. Must be positive.
        p: Desired confidence that at least one sampled hypothesis is
            outlier-free (default 0.99). Higher values increase iterations.
        max_outlier_fraction: Initial outlier estimate for iteration count.
            Adaptively updated as inliers are discovered.

    Returns:
        SolverResult with estimated transform, boolean inlier mask, count,
        and residual metrics (position and rotation RMSE). Always returns
        a valid result, even if fitting failed (logs warnings in that case).
    """
    # Extract translation arrays.
    pts_A = np.array([pose.translation for pose in seq_A.poses], dtype=np.float64)
    pts_B = np.array([pose.translation for pose in seq_B.poses], dtype=np.float64)
    N = pts_A.shape[0]

    rng = np.random.default_rng(seed=0)  # deterministic for reproducibility

    best_inlier_mask: Optional[np.ndarray] = None
    best_inlier_count = 0
    best_s: Optional[float] = None
    best_R: Optional[np.ndarray] = None
    best_t: Optional[np.ndarray] = None

    # chi2(3) 95th percentile = 7.815, so sqrt(7.815) ≈ 2.795.
    # In 3D, residual magnitudes follow chi(3)*sigma — using 2*sigma would
    # only capture ~74% of true inliers; 2.795*sigma captures 95%.
    threshold = float(np.sqrt(chi2.ppf(0.95, df=3))) * noise_sigma
    e = max_outlier_fraction  # current outlier fraction estimate
    min_sample = 4

    def _num_iterations(p_success: float, e: float, m: int) -> int:
        """RANSAC iteration count for desired success probability p_success."""
        inlier_prob = (1.0 - e) ** m
        if inlier_prob >= 1.0:
            return 1
        if inlier_prob <= 0.0:
            return 10_000  # hard cap
        return math.ceil(math.log(1.0 - p_success) / math.log(1.0 - inlier_prob))

    k = _num_iterations(p, e, min_sample)

    for _ in range(min(k, 10_000)):
        idx = rng.choice(N, size=min_sample, replace=False)
        try:
            s_h, R_h, t_h, _, _ = umeyama(pts_A[idx], pts_B[idx])
        except (ValueError, DegenerateInputError):
            continue

        # Score hypothesis.
        B_pred = s_h * (pts_A @ R_h.T) + t_h
        residuals = np.linalg.norm(B_pred - pts_B, axis=1)
        mask = residuals < threshold
        count = int(mask.sum())

        if count > best_inlier_count:
            best_inlier_count = count
            best_inlier_mask = mask
            best_s = s_h
            best_R = R_h
            best_t = t_h

            # Adaptively update remaining iterations.
            e = max(1e-6, 1.0 - count / N)
            k = _num_iterations(p, e, min_sample)

    all_warnings: List[str] = []
    min_required = max(8, int(0.3 * N))

    def _refine_and_build(
        mask: np.ndarray,
        thr: float,
        stage_warnings: List[str],
    ) -> Optional[SolverResult]:
        """Fit Umeyama on the inlier subset and compute residuals."""
        inlier_idx = np.where(mask)[0]
        if inlier_idx.size < min_sample:
            return None
        try:
            s_r, R_r, t_r, quality, fit_warnings = umeyama(
                pts_A[inlier_idx], pts_B[inlier_idx]
            )
        except (ValueError, DegenerateInputError) as exc:
            stage_warnings.append(f"Refinement failed: {exc}")
            return None

        B_pred_all = s_r * (pts_A @ R_r.T) + t_r
        residuals_all = np.linalg.norm(B_pred_all - pts_B, axis=1)
        final_mask = residuals_all < thr
        inlier_final = np.where(final_mask)[0]

        # Position RMSE on final inliers.
        pos_rmse = float(np.sqrt(np.mean(residuals_all[inlier_final] ** 2))) if inlier_final.size > 0 else float("nan")

        # Rotation RMSE on final inliers (if quaternions available).
        rot_rmse = _rotation_rmse(seq_A, seq_B, R_r, inlier_final)

        combined = stage_warnings + fit_warnings
        return SolverResult(
            transform=SimilarityTransform(scale=s_r, rotation=R_r, translation=t_r),
            inlier_mask=final_mask,
            inlier_count=int(final_mask.sum()),
            position_rmse=pos_rmse,
            rotation_rmse_rad=rot_rmse,
            warnings=combined,
            quality=quality,
        )

    # --- Primary refinement on RANSAC best inliers ---
    result: Optional[SolverResult] = None
    if best_inlier_mask is not None and best_inlier_count >= min_required:
        # Pass a copy so that any warning appended inside _refine_and_build
        # (via the stage_warnings alias) does not mutate all_warnings in place.
        result = _refine_and_build(best_inlier_mask, threshold, list(all_warnings))

    # --- Fallback 1: relax threshold to 5 * noise_sigma ---
    if result is None or result.inlier_count < min_required:
        relaxed_threshold = 5.0 * noise_sigma
        all_warnings.append(
            f"Primary RANSAC found only {best_inlier_count} inliers "
            f"(need {min_required}). Retrying with threshold "
            f"{relaxed_threshold:.4f}."
        )
        if best_inlier_mask is not None:
            # Re-score with relaxed threshold.
            if best_s is not None and best_R is not None and best_t is not None:
                B_pred = best_s * (pts_A @ best_R.T) + best_t
                residuals = np.linalg.norm(B_pred - pts_B, axis=1)
                relaxed_mask = residuals < relaxed_threshold
                result = _refine_and_build(relaxed_mask, relaxed_threshold, list(all_warnings))

    # --- Fallback 2: full-set Umeyama (no RANSAC) ---
    if result is None or result.inlier_count < min_required:
        all_warnings.append(
            "Falling back to full-set Umeyama (no outlier rejection)."
        )
        try:
            s_f, R_f, t_f, quality_f, fit_warn_f = umeyama(pts_A, pts_B)
        except (ValueError, DegenerateInputError) as exc:
            all_warnings.append(f"Full-set Umeyama also failed: {exc}")
            # Return a degenerate result rather than crashing.
            identity = SimilarityTransform(
                scale=1.0,
                rotation=np.eye(3),
                translation=np.zeros(3),
            )
            return SolverResult(
                transform=identity,
                inlier_mask=np.ones(N, dtype=bool),
                inlier_count=N,
                position_rmse=float("nan"),
                rotation_rmse_rad=float("nan"),
                warnings=all_warnings,
                quality={},
            )

        B_pred_f = s_f * (pts_A @ R_f.T) + t_f
        residuals_f = np.linalg.norm(B_pred_f - pts_B, axis=1)
        full_mask = np.ones(N, dtype=bool)
        pos_rmse_f = float(np.sqrt(np.mean(residuals_f ** 2)))
        rot_rmse_f = _rotation_rmse(seq_A, seq_B, R_f, np.arange(N))
        result = SolverResult(
            transform=SimilarityTransform(scale=s_f, rotation=R_f, translation=t_f),
            inlier_mask=full_mask,
            inlier_count=N,
            position_rmse=pos_rmse_f,
            rotation_rmse_rad=rot_rmse_f,
            warnings=all_warnings + fit_warn_f,
            quality=quality_f,
        )

    # Fallback-2 either returns early (via the except branch) or sets result.
    # The assertion documents that invariant for mypy and guards against future
    # refactors accidentally introducing a None-return path.
    assert result is not None, (
        "solve_with_ransac: result is None after all fallback paths — "
        "this is a programming error."
    )
    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _rotation_rmse(
    seq_A: PoseSequence,
    seq_B: PoseSequence,
    R_est: np.ndarray,
    inlier_idx: np.ndarray,
) -> float:
    """Compute mean geodesic rotation error over inlier poses.

    Returns NaN when both sequences contain only identity rotations
    (i.e. no meaningful orientation data was provided).
    """
    if inlier_idx.size == 0:
        return float("nan")

    errors = []
    has_rotation_data = False

    for i in inlier_idx:
        R_a = seq_A.poses[i].rotation_matrix
        R_b = seq_B.poses[i].rotation_matrix

        # Detect all-identity rotations — treat as "no data".
        if np.allclose(R_a, np.eye(3)) and np.allclose(R_b, np.eye(3)):
            continue

        has_rotation_data = True
        # Predicted rotation in B frame: R_est @ R_a
        R_pred = R_est @ R_a
        errors.append(rotation_geodesic_distance(R_pred, R_b) ** 2)

    if not has_rotation_data or not errors:
        return float("nan")

    return float(np.sqrt(np.mean(errors)))
