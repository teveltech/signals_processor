"""Tests for slam_signals_analyze.core.solver.

Covers:
- umeyama() happy path and degenerate input paths
- RANSAC outlier rejection via solve_with_ransac()
- quat_to_rotation_matrix() correctness and edge cases
- rotation_geodesic_distance() correctness
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from slam_signals_analyze.core.solver import (
    DegenerateInputError,
    quat_to_rotation_matrix,
    rotation_geodesic_distance,
    solve_with_ransac,
    umeyama,
)
from slam_signals_analyze.core.types import SimilarityTransform

from tests.conftest import (
    make_point_cloud_with_transform,
    make_rotation_x,
    make_rotation_z,
    pose_sequence_from_arrays,
)


# ---------------------------------------------------------------------------
# Test 1 — Zero-noise sanity
# ---------------------------------------------------------------------------

def test_umeyama_zero_noise_recovers_exact_transform():
    """
    Arrange: 50 point pairs with a known s/R/t, no noise.
    Act:     Call umeyama().
    Assert:  Recovered s, R, t match ground truth within 1e-8.
    """
    rng = np.random.default_rng(seed=42)
    true_scale = 2.5
    true_R = make_rotation_x(math.radians(37))
    true_t = np.array([3.0, -1.5, 7.0])

    A, B = make_point_cloud_with_transform(50, true_scale, true_R, true_t, rng)

    s, R, t, _, _ = umeyama(A, B)

    assert abs(s - true_scale) < 1e-8, f"Scale error too large: |{s} - {true_scale}|"
    assert np.allclose(R, true_R, atol=1e-8), f"Rotation error too large"
    assert np.allclose(t, true_t, atol=1e-8), f"Translation error too large"


# ---------------------------------------------------------------------------
# Test 2 — Noisy recovery
# ---------------------------------------------------------------------------

def test_umeyama_noisy_input_recovers_transform_within_tolerance():
    """
    Arrange: 200 point pairs with Gaussian noise sigma=0.01 in B-frame.
    Act:     Call umeyama().
    Assert:  Scale error < 2%, translation error < 0.1 m, rotation < 2 deg.
    """
    rng = np.random.default_rng(seed=7)
    true_scale = 0.05
    true_R = Rotation.from_euler("xyz", [0.3, 0.8, 1.2]).as_matrix()
    true_t = np.array([10.0, -5.0, 3.0])

    A, B = make_point_cloud_with_transform(200, true_scale, true_R, true_t, rng, noise_sigma=0.01)

    s, R, t, _, _ = umeyama(A, B)

    scale_err_pct = 100.0 * abs(s - true_scale) / true_scale
    translation_err = float(np.linalg.norm(t - true_t))
    rotation_err_deg = math.degrees(rotation_geodesic_distance(R, true_R))

    assert scale_err_pct < 2.0, f"Scale error {scale_err_pct:.3f}% exceeds 2%"
    assert translation_err < 0.1, f"Translation error {translation_err:.4f} m exceeds 0.1 m"
    assert rotation_err_deg < 2.0, f"Rotation error {rotation_err_deg:.4f}° exceeds 2°"


# ---------------------------------------------------------------------------
# Test 3 — Scale stress test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("true_scale", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0])
def test_umeyama_scale_stress_recovers_within_5_percent(true_scale: float):
    """
    Arrange: 100 zero-noise point pairs for each scale value.
    Act:     Call umeyama().
    Assert:  Recovered scale within 5% of true scale.
    """
    rng = np.random.default_rng(seed=int(true_scale * 1000) % 2**31)
    true_R = make_rotation_z(math.radians(45))
    true_t = np.array([1.0, 2.0, 3.0])

    A, B = make_point_cloud_with_transform(100, true_scale, true_R, true_t, rng)

    s, _, _, _, _ = umeyama(A, B)

    scale_err_pct = 100.0 * abs(s - true_scale) / true_scale
    assert scale_err_pct < 5.0, (
        f"Scale stress test failed for true_scale={true_scale}: "
        f"error {scale_err_pct:.3f}%"
    )


# ---------------------------------------------------------------------------
# Test 4 — RANSAC outlier rejection
# ---------------------------------------------------------------------------

def test_solve_with_ransac_rejects_30_percent_outliers():
    """
    Arrange: 100 pairs with 30% random outliers injected into B.
    Act:     Call solve_with_ransac().
    Assert:  Recovered scale error < 3%.
    """
    rng = np.random.default_rng(seed=13)
    true_scale = 0.05
    true_R = Rotation.from_euler("xyz", [0.5, 0.3, 1.0]).as_matrix()
    true_t = np.array([5.0, -2.0, 1.0])

    A, B = make_point_cloud_with_transform(100, true_scale, true_R, true_t, rng, noise_sigma=0.001)

    # Inject 30% outliers
    n_outliers = 30
    outlier_idx = rng.choice(100, size=n_outliers, replace=False)
    B_corrupted = B.copy()
    B_corrupted[outlier_idx] = rng.uniform(-500, 500, size=(n_outliers, 3))

    seq_A = pose_sequence_from_arrays(A)
    seq_B = pose_sequence_from_arrays(B_corrupted)

    result = solve_with_ransac(seq_A, seq_B, noise_sigma=0.01)

    scale_err_pct = 100.0 * abs(result.transform.scale - true_scale) / true_scale
    assert scale_err_pct < 3.0, (
        f"RANSAC failed to reject outliers: scale error {scale_err_pct:.3f}%"
    )


# ---------------------------------------------------------------------------
# Test 5 — Reflection test
# ---------------------------------------------------------------------------

def test_umeyama_reflection_returns_proper_rotation():
    """
    Arrange: Mirror-reflected point cloud (det(H) < 0 case).
    Act:     Call umeyama().
    Assert:  det(R) ≈ +1.0, not -1.0 (proper rotation, not reflection).
    """
    rng = np.random.default_rng(seed=99)
    # Build a well-spread point cloud
    A = rng.normal(size=(50, 3)) * 5.0

    # Apply a reflection (flip x-axis) to guarantee det(H) < 0 is encountered
    # We construct B by reflecting A across the YZ-plane and adding small rotation
    reflect_x = np.diag([-1.0, 1.0, 1.0])
    # Compose with a small proper rotation to create a realistic scenario
    proper_R = make_rotation_z(math.radians(15))
    combined = proper_R @ reflect_x
    # B is NOT a valid SE(3) output — it's a reflection, forcing SVD sign correction
    B = (A @ combined.T) + np.array([1.0, 2.0, 3.0])

    s, R, t, _, _ = umeyama(A, B)

    det_R = np.linalg.det(R)
    assert abs(det_R - 1.0) < 1e-6, (
        f"Rotation matrix is not proper: det(R) = {det_R:.6f}"
    )


# ---------------------------------------------------------------------------
# Test 6 — Minimum N=4 succeeds
# ---------------------------------------------------------------------------

def test_umeyama_exactly_4_nondegenerate_points_returns_result():
    """
    Arrange: Exactly 4 non-degenerate, non-collinear points.
    Act:     Call umeyama().
    Assert:  Returns without error.
    """
    rng = np.random.default_rng(seed=1)
    true_scale = 1.5
    true_R = make_rotation_x(math.radians(20))
    true_t = np.array([0.5, -0.5, 1.0])

    A, B = make_point_cloud_with_transform(4, true_scale, true_R, true_t, rng)

    # Should not raise
    s, R, t, quality, warnings = umeyama(A, B)

    assert s > 0.0
    assert R.shape == (3, 3)
    assert t.shape == (3,)


# ---------------------------------------------------------------------------
# Test 7 — N=3 rejection
# ---------------------------------------------------------------------------

def test_umeyama_3_points_raises_value_error():
    """
    Arrange: 3 valid point pairs.
    Act:     Call umeyama().
    Assert:  ValueError is raised.
    """
    rng = np.random.default_rng(seed=2)
    A = rng.normal(size=(3, 3))
    B = rng.normal(size=(3, 3))

    with pytest.raises(ValueError, match="at least 4"):
        umeyama(A, B)


# ---------------------------------------------------------------------------
# Test 8 — Degenerate: all identical A points
# ---------------------------------------------------------------------------

def test_umeyama_all_identical_a_points_raises_degenerate_input_error():
    """
    Arrange: All A points are the same (zero spatial range).
    Act:     Call umeyama().
    Assert:  DegenerateInputError is raised (zero range guard fires).
    """
    A = np.ones((10, 3)) * 5.0  # all identical
    B = np.random.default_rng(seed=3).normal(size=(10, 3))

    with pytest.raises(DegenerateInputError):
        umeyama(A, B)


# ---------------------------------------------------------------------------
# Test 9 — Degenerate: zero variance after centering
# ---------------------------------------------------------------------------

def test_umeyama_zero_variance_after_centering_raises_degenerate_input_error():
    """
    Arrange: A points that pass the range check (not identical) but still
             have zero variance after centering.  This is pathological: range
             is driven by one outlier while the other N-1 points are coincident.

             We construct this as: N-1 points at origin, 1 far outlier.
             The range > 1e-9 (passes guard), but centering leaves N-1 points
             very close to the centroid — var_A collapses to near zero when
             the outlier dominates and all other points are coincident.

             Easier reliable construction: two distinct clusters where A is
             nearly-zero variance: use N points in {0, epsilon} pattern on
             a single axis so range passes but centered variance is tiny.
    """
    # Use a large number of nearly-identical points with one outlier far away
    # to keep range > 1e-9 but drive var_A to near-zero.
    n = 20
    # 19 points very tightly clustered, 1 at distance d
    A = np.zeros((n, 3))
    A[-1] = np.array([1.0, 0.0, 0.0])  # range = 1.0 (passes range check)
    # Centered: mu_A ≈ [1/n, 0, 0]; the 19 near-origin points have
    # squared distance ~(1/n)^2 each, and the outlier has ~((n-1)/n)^2.
    # var_A = (19*(1/20)^2 + 1*(19/20)^2) / 20 ≈ 0.045 — not zero.
    # To make var_A < 1e-9 we need ALL 20 points at exactly the same location
    # except for floating-point differences that are too small to matter.
    # The simplest truly zero-var construction after centering:
    # all points are exactly the same → range = 0 → range guard fires first.
    #
    # Re-read the implementation: the range guard checks max(A.max - A.min) < 1e-9.
    # The var_A guard checks mean(||A_c||^2) < 1e-9.
    # These are two SEPARATE guards. To hit the var_A guard specifically,
    # we need range > 1e-9 but var_A < 1e-9 after centering.
    # This is only achievable if points have non-zero range but are collinear
    # with extremely small spread.  We use 2 distinct points repeated many times:
    # A = [eps,0,0] and [-eps,0,0] alternating — range = 2*eps, var = eps^2
    eps = 1e-10  # range = 2e-10 > 1e-9? No: 2e-10 < 1e-9, range guard fires.
    # Use eps = 1e-8: range = 2e-8 > 1e-9 (passes), var = 1e-16 (fails var guard)
    eps = 5e-9  # range = 1e-8 > 1e-9 but var_A = eps^2 = 2.5e-17 < 1e-9
    A = np.zeros((n, 3))
    for i in range(n):
        A[i, 0] = eps if i % 2 == 0 else -eps
    B = np.random.default_rng(seed=4).normal(size=(n, 3))

    with pytest.raises(DegenerateInputError, match="[Vv]ariance|coincident"):
        umeyama(A, B)


# ---------------------------------------------------------------------------
# Test 10 — Near-planar trajectory warns but does not raise
# ---------------------------------------------------------------------------

def test_umeyama_near_planar_trajectory_returns_result_with_warning():
    """
    Arrange: 100 points in the z=0 plane (planar trajectory).
    Act:     Call umeyama().
    Assert:  Returns successfully and warnings list is non-empty.
    """
    rng = np.random.default_rng(seed=55)
    n = 100
    # All points in z=0 plane
    A = np.zeros((n, 3))
    A[:, :2] = rng.normal(size=(n, 2)) * 10.0  # spread in XY only

    true_scale = 0.1
    true_R = make_rotation_z(math.radians(30))
    true_t = np.array([1.0, 2.0, 0.5])
    B = true_scale * (A @ true_R.T) + true_t

    s, R, t, quality, warnings = umeyama(A, B)

    assert s > 0.0, "Solver returned non-positive scale"
    assert R.shape == (3, 3)
    assert len(warnings) > 0, "Expected a planarity warning but got none"


# ---------------------------------------------------------------------------
# Test 11 — var_A centering: translation-invariance of scale estimate
# ---------------------------------------------------------------------------

def test_umeyama_scale_invariant_to_centroid_offset():
    """
    Arrange: Two datasets — one centered at origin, one translated far from it.
             Both represent the same relative geometry.
    Act:     Call umeyama() on both.
    Assert:  Recovered scale s is identical within 1e-6 for both inputs.
    """
    rng = np.random.default_rng(seed=77)
    true_scale = 0.08
    true_R = make_rotation_x(math.radians(25))
    true_t = np.array([0.0, 0.0, 0.0])

    A_origin, B_origin = make_point_cloud_with_transform(80, true_scale, true_R, true_t, rng)

    # Translate A far from origin — this must not affect the recovered scale
    big_offset = np.array([1e6, 1e6, 1e6])
    A_far = A_origin + big_offset
    B_far = true_scale * (A_far @ true_R.T) + true_t

    s_origin, _, _, _, _ = umeyama(A_origin, B_origin)
    s_far, _, _, _, _ = umeyama(A_far, B_far)

    assert abs(s_origin - s_far) < 1e-6, (
        f"Scale changed with centroid offset: {s_origin:.8f} vs {s_far:.8f}"
    )


# ---------------------------------------------------------------------------
# Test 12 — Quaternion convention: identity and 180° Z rotation
# ---------------------------------------------------------------------------

def test_quat_to_rotation_matrix_identity_quaternion_returns_identity():
    """
    Arrange: Identity quaternion [1, 0, 0, 0] (wxyz).
    Act:     Call quat_to_rotation_matrix().
    Assert:  Returns 3x3 identity matrix.
    """
    q_identity = np.array([1.0, 0.0, 0.0, 0.0])

    R = quat_to_rotation_matrix(q_identity)

    assert np.allclose(R, np.eye(3), atol=1e-10), (
        f"Expected identity matrix, got:\n{R}"
    )


def test_quat_to_rotation_matrix_180_deg_z_rotation_returns_correct_matrix():
    """
    Arrange: 180° rotation about Z axis as quaternion [0, 0, 0, 1] (wxyz).
    Act:     Call quat_to_rotation_matrix().
    Assert:  Returns diag([-1, -1, 1]) approximately.
    """
    # 180° about Z: qw=cos(90°)=0, qz=sin(90°)=1, qx=qy=0
    q_180z = np.array([0.0, 0.0, 0.0, 1.0])
    expected = np.diag([-1.0, -1.0, 1.0])

    R = quat_to_rotation_matrix(q_180z)

    assert np.allclose(R, expected, atol=1e-10), (
        f"Expected diag(-1,-1,1) for 180° Z rotation, got:\n{R}"
    )


# ---------------------------------------------------------------------------
# Test 13 — Quaternion sign ambiguity: q and -q give the same rotation
# ---------------------------------------------------------------------------

def test_quat_to_rotation_matrix_sign_ambiguity_gives_same_result():
    """
    Arrange: An arbitrary unit quaternion q and its negation -q.
    Act:     Call quat_to_rotation_matrix() on both.
    Assert:  Both return identical rotation matrices.
    """
    rng = np.random.default_rng(seed=88)
    q_raw = rng.normal(size=4)
    q = q_raw / np.linalg.norm(q_raw)  # normalise to unit quaternion

    R_pos = quat_to_rotation_matrix(q)
    R_neg = quat_to_rotation_matrix(-q)

    assert np.allclose(R_pos, R_neg, atol=1e-12), (
        "q and -q should produce identical rotation matrices"
    )


# ---------------------------------------------------------------------------
# Test 14 — Geodesic distance
# ---------------------------------------------------------------------------

def test_rotation_geodesic_distance_identity_to_identity_is_zero():
    """
    Arrange: Two identity rotation matrices.
    Act:     Call rotation_geodesic_distance().
    Assert:  Distance is exactly 0.0.
    """
    I = np.eye(3)
    dist = rotation_geodesic_distance(I, I)
    assert dist == pytest.approx(0.0, abs=1e-12)


def test_rotation_geodesic_distance_90_degree_rotation():
    """
    Arrange: Identity and a 90° rotation about X.
    Act:     Call rotation_geodesic_distance().
    Assert:  Distance ≈ π/2 radians.
    """
    I = np.eye(3)
    R_90x = make_rotation_x(math.pi / 2.0)

    dist = rotation_geodesic_distance(I, R_90x)

    assert dist == pytest.approx(math.pi / 2.0, abs=1e-10), (
        f"Expected π/2 ≈ {math.pi/2:.6f}, got {dist:.6f}"
    )


def test_rotation_geodesic_distance_180_degree_rotation():
    """
    Arrange: Identity and a 180° rotation about Z.
    Act:     Call rotation_geodesic_distance().
    Assert:  Distance ≈ π radians.
    """
    I = np.eye(3)
    R_180z = make_rotation_z(math.pi)

    dist = rotation_geodesic_distance(I, R_180z)

    assert dist == pytest.approx(math.pi, abs=1e-10), (
        f"Expected π ≈ {math.pi:.6f}, got {dist:.6f}"
    )


# ---------------------------------------------------------------------------
# Additional edge cases for umeyama
# ---------------------------------------------------------------------------

def test_umeyama_wrong_input_shape_raises_value_error():
    """
    Arrange: A of wrong shape (N, 2) instead of (N, 3).
    Act:     Call umeyama().
    Assert:  ValueError is raised.
    """
    A = np.ones((10, 2))
    B = np.ones((10, 2))
    with pytest.raises(ValueError, match="shape"):
        umeyama(A, B)


def test_umeyama_mismatched_shapes_raises_value_error():
    """
    Arrange: A and B with different row counts.
    Act:     Call umeyama().
    Assert:  ValueError is raised.
    """
    A = np.ones((10, 3))
    B = np.ones((8, 3))
    with pytest.raises(ValueError):
        umeyama(A, B)


def test_quat_to_rotation_matrix_zero_norm_raises_value_error():
    """
    Arrange: Zero quaternion [0, 0, 0, 0].
    Act:     Call quat_to_rotation_matrix().
    Assert:  ValueError is raised with an informative message.
    """
    q_zero = np.array([0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="norm"):
        quat_to_rotation_matrix(q_zero)


def test_quat_to_rotation_matrix_wrong_shape_raises_value_error():
    """
    Arrange: Quaternion array of shape (3,) instead of (4,).
    Act:     Call quat_to_rotation_matrix().
    Assert:  ValueError is raised.
    """
    q_bad = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        quat_to_rotation_matrix(q_bad)


# ---------------------------------------------------------------------------
# RANSAC fallback paths
# ---------------------------------------------------------------------------

def test_solve_with_ransac_fallback2_full_umeyama_on_extreme_outlier_fraction():
    """
    Arrange: 20 inlier pairs plus 80% extreme outliers (70% corrupted).
             With such heavy corruption the primary RANSAC will fail to
             accumulate min_required inliers, triggering Fallback 1 and
             eventually Fallback 2 (full-set Umeyama).
    Act:     Call solve_with_ransac() with very small noise_sigma so the
             inlier threshold is tiny and primary RANSAC always fails.
    Assert:  Returns a SolverResult without raising; warnings list
             contains the fallback message.
    """
    rng = np.random.default_rng(seed=200)
    true_scale = 0.05
    true_R = make_rotation_z(math.radians(20))
    true_t = np.array([1.0, 0.0, 0.0])
    n = 20  # tiny dataset — min_required = max(8, 0.3*20) = 8

    A, B = make_point_cloud_with_transform(n, true_scale, true_R, true_t, rng)

    # Corrupt all but 2 points: guaranteed fewer than min_required inliers
    n_outliers = n - 2
    outlier_idx = rng.choice(n, size=n_outliers, replace=False)
    B_corrupted = B.copy()
    B_corrupted[outlier_idx] = rng.uniform(-1e4, 1e4, size=(n_outliers, 3))

    seq_A = pose_sequence_from_arrays(A)
    seq_B = pose_sequence_from_arrays(B_corrupted)

    # noise_sigma=1e-10 → threshold=2e-10, making most inliers fail
    result = solve_with_ransac(seq_A, seq_B, noise_sigma=1e-10)

    assert result is not None
    assert isinstance(result.transform.scale, float)
    # At least one fallback warning must have been emitted
    assert len(result.warnings) > 0, "Expected fallback warnings but got none"


def test_solve_with_ransac_degenerate_input_returns_identity_fallback():
    """
    Arrange: A degenerate point cloud where all points are identical
             so full-set Umeyama also fails (DegenerateInputError path
             in Fallback 2 that returns identity transform).
    Act:     Call solve_with_ransac() with noise_sigma so small the
             primary path is bypassed, then the fallback hits degenerate.
    Assert:  Returns a SolverResult with identity transform and NaN rmse.
    """
    # All A points identical → DegenerateInputError fires in all Umeyama calls
    n = 10
    A_degenerate = np.ones((n, 3)) * 3.0
    B_random = np.random.default_rng(seed=300).normal(size=(n, 3))

    seq_A = pose_sequence_from_arrays(A_degenerate)
    seq_B = pose_sequence_from_arrays(B_random)

    result = solve_with_ransac(seq_A, seq_B, noise_sigma=0.01)

    assert result is not None
    # Identity fallback: scale=1, rotation=I, translation=0
    assert result.transform.scale == pytest.approx(1.0)
    assert np.allclose(result.transform.rotation, np.eye(3))
    assert np.allclose(result.transform.translation, np.zeros(3))
    assert math.isnan(result.position_rmse)
    assert math.isnan(result.rotation_rmse_rad)


def test_solve_with_ransac_with_rotation_data_returns_finite_rotation_rmse():
    """
    Arrange: 100 clean pairs where poses carry non-identity rotations.
    Act:     Call solve_with_ransac().
    Assert:  rotation_rmse_rad is finite (not NaN) because orientation
             data is present in both sequences.
    """
    from slam_signals_analyze.core.simulation import SimulationConfig, generate_pose_pair

    config = SimulationConfig(
        n_poses=100,
        true_scale=0.05,
        noise_sigma=0.001,
        outlier_fraction=0.0,
        seed=77,
    )
    seq_A, seq_B, _ = generate_pose_pair(config)

    result = solve_with_ransac(seq_A, seq_B, noise_sigma=0.001)

    assert not math.isnan(result.rotation_rmse_rad), (
        "Expected finite rotation RMSE when orientation data is present"
    )
    assert result.rotation_rmse_rad >= 0.0


def test_solve_with_ransac_identity_rotation_sequences_returns_nan_rotation_rmse():
    """
    Arrange: 50 clean pairs where all rotations are identity matrices.
    Act:     Call solve_with_ransac().
    Assert:  rotation_rmse_rad is NaN (no orientation data detected).
    """
    rng = np.random.default_rng(seed=111)
    true_scale = 0.1
    true_R = make_rotation_x(math.radians(10))
    true_t = np.array([1.0, 2.0, 3.0])

    A, B = make_point_cloud_with_transform(50, true_scale, true_R, true_t, rng)

    # All rotations are identity — _rotation_rmse should return NaN
    seq_A = pose_sequence_from_arrays(A)  # identity rotations by default
    seq_B = pose_sequence_from_arrays(B)  # identity rotations by default

    result = solve_with_ransac(seq_A, seq_B, noise_sigma=0.001)

    assert math.isnan(result.rotation_rmse_rad), (
        "Expected NaN rotation RMSE when all rotation matrices are identity"
    )
