"""Tests for slam_signals_analyze.core.simulation.

Covers:
- Ground-truth recovery with zero noise
- Reproducibility with fixed seed
- Outlier injection count
- Config validation
"""
from __future__ import annotations

import numpy as np
import pytest

from slam_signals_analyze.core.simulation import SimulationConfig, generate_pose_pair
from slam_signals_analyze.core.types import PoseSequence, SimilarityTransform


# ---------------------------------------------------------------------------
# Test 15 — Ground truth recovery (zero noise, no outliers)
# ---------------------------------------------------------------------------

def test_generate_pose_pair_zero_noise_transform_maps_a_to_b_exactly():
    """
    Arrange: SimulationConfig with zero noise, no outliers, fixed seed.
    Act:     Call generate_pose_pair().
    Assert:  Applying true_transform.scale * R * a_i + t to each A translation
             reproduces the corresponding B translation within 1e-9.
    """
    config = SimulationConfig(
        n_poses=100,
        true_scale=0.05,
        noise_sigma=0.0,
        outlier_fraction=0.0,
        seed=0,
    )

    seq_A, seq_B, true_transform = generate_pose_pair(config)

    s = true_transform.scale
    R = true_transform.rotation
    t = true_transform.translation

    pts_A = np.array([p.translation for p in seq_A.poses])
    pts_B = np.array([p.translation for p in seq_B.poses])

    pts_B_reconstructed = s * (pts_A @ R.T) + t

    max_error = float(np.max(np.abs(pts_B_reconstructed - pts_B)))
    assert max_error < 1e-9, (
        f"Ground-truth transform does not reproduce B exactly. "
        f"Max position error: {max_error:.3e}"
    )


# ---------------------------------------------------------------------------
# Test 16 — Reproducibility: same seed → identical sequences
# ---------------------------------------------------------------------------

def test_generate_pose_pair_same_seed_produces_identical_sequences():
    """
    Arrange: Two calls with identical SimulationConfig and same seed.
    Act:     Call generate_pose_pair() twice.
    Assert:  Both seq_A and seq_B are byte-for-byte identical across calls.
    """
    config = SimulationConfig(
        n_poses=50,
        true_scale=0.1,
        noise_sigma=0.01,
        outlier_fraction=0.1,
        seed=42,
    )

    seq_A1, seq_B1, tf1 = generate_pose_pair(config)
    seq_A2, seq_B2, tf2 = generate_pose_pair(config)

    pts_A1 = np.array([p.translation for p in seq_A1.poses])
    pts_A2 = np.array([p.translation for p in seq_A2.poses])
    pts_B1 = np.array([p.translation for p in seq_B1.poses])
    pts_B2 = np.array([p.translation for p in seq_B2.poses])

    assert np.array_equal(pts_A1, pts_A2), "seq_A differs between runs with same seed"
    assert np.array_equal(pts_B1, pts_B2), "seq_B differs between runs with same seed"
    assert tf1.scale == tf2.scale
    assert np.array_equal(tf1.rotation, tf2.rotation)
    assert np.array_equal(tf1.translation, tf2.translation)


def test_generate_pose_pair_different_seeds_produce_different_sequences():
    """
    Arrange: Two calls with different seeds.
    Act:     Call generate_pose_pair() twice.
    Assert:  The resulting translations differ (the RNG is not ignored).
    """
    config_a = SimulationConfig(n_poses=50, seed=1)
    config_b = SimulationConfig(n_poses=50, seed=2)

    seq_A1, _, _ = generate_pose_pair(config_a)
    seq_A2, _, _ = generate_pose_pair(config_b)

    pts1 = np.array([p.translation for p in seq_A1.poses])
    pts2 = np.array([p.translation for p in seq_A2.poses])

    assert not np.array_equal(pts1, pts2), (
        "Different seeds produced identical sequences — seed is being ignored"
    )


# ---------------------------------------------------------------------------
# Test 17 — Outlier injection count
# ---------------------------------------------------------------------------

def test_generate_pose_pair_outlier_fraction_02_injects_correct_count():
    """
    Arrange: n_poses=100, outlier_fraction=0.2, zero noise, fixed seed.
    Act:     Call generate_pose_pair() and compute which B poses deviate
             from the noise-free prediction.
    Assert:  Exactly 20 outliers are injected (within ±1 for rounding).
    """
    config = SimulationConfig(
        n_poses=100,
        true_scale=0.05,
        noise_sigma=0.0,
        outlier_fraction=0.2,
        seed=5,
    )

    seq_A, seq_B, true_transform = generate_pose_pair(config)

    s = true_transform.scale
    R = true_transform.rotation
    t = true_transform.translation

    pts_A = np.array([p.translation for p in seq_A.poses])
    pts_B = np.array([p.translation for p in seq_B.poses])

    # Noiseless prediction
    pts_B_pred = s * (pts_A @ R.T) + t

    # Residuals — with zero noise, inliers should have near-zero residual
    residuals = np.linalg.norm(pts_B - pts_B_pred, axis=1)

    # Choose a threshold that distinguishes genuine outliers from inliers.
    # True inliers have residual = 0 (zero noise); outliers are at 10× scale.
    inlier_threshold = 1.0  # meters — more than enough separation
    n_corrupted = int(np.sum(residuals > inlier_threshold))

    expected_outliers = 20
    assert abs(n_corrupted - expected_outliers) <= 1, (
        f"Expected ~{expected_outliers} outliers, found {n_corrupted}"
    )


# ---------------------------------------------------------------------------
# Additional simulation tests
# ---------------------------------------------------------------------------

def test_generate_pose_pair_returns_equal_length_sequences():
    """
    Arrange: SimulationConfig with n_poses=30.
    Act:     Call generate_pose_pair().
    Assert:  seq_A and seq_B have exactly 30 poses and 30 timestamps.
    """
    config = SimulationConfig(n_poses=30, seed=0)

    seq_A, seq_B, _ = generate_pose_pair(config)

    assert len(seq_A.poses) == 30
    assert len(seq_B.poses) == 30
    assert seq_A.timestamps.shape == (30,)
    assert seq_B.timestamps.shape == (30,)


def test_generate_pose_pair_custom_rotation_and_translation():
    """
    Arrange: Explicit true_rotation and true_translation in config.
    Act:     Call generate_pose_pair() with zero noise.
    Assert:  Returned true_transform matches the provided values exactly.
    """
    custom_R = np.eye(3)  # identity rotation
    custom_t = np.array([1.0, 2.0, 3.0])
    config = SimulationConfig(
        n_poses=10,
        true_scale=2.0,
        true_rotation=custom_R,
        true_translation=custom_t,
        noise_sigma=0.0,
        seed=0,
    )

    _, _, true_transform = generate_pose_pair(config)

    assert np.allclose(true_transform.rotation, custom_R)
    assert np.allclose(true_transform.translation, custom_t)
    assert true_transform.scale == pytest.approx(2.0)


def test_generate_pose_pair_invalid_rotation_shape_raises_value_error():
    """
    Arrange: true_rotation with wrong shape (2x3).
    Act:     Call generate_pose_pair().
    Assert:  ValueError is raised.
    """
    config = SimulationConfig(
        n_poses=10,
        true_rotation=np.eye(2),
        seed=0,
    )
    with pytest.raises(ValueError, match="true_rotation"):
        generate_pose_pair(config)


def test_generate_pose_pair_invalid_translation_shape_raises_value_error():
    """
    Arrange: true_translation with wrong shape (4,).
    Act:     Call generate_pose_pair().
    Assert:  ValueError is raised.
    """
    config = SimulationConfig(
        n_poses=10,
        true_translation=np.zeros(4),
        seed=0,
    )
    with pytest.raises(ValueError, match="true_translation"):
        generate_pose_pair(config)


def test_generate_pose_pair_none_config_uses_defaults():
    """
    Arrange: No config (pass None).
    Act:     Call generate_pose_pair(None).
    Assert:  Returns successfully with default n_poses=200.
    """
    seq_A, seq_B, tf = generate_pose_pair(None)

    assert len(seq_A.poses) == 200
    assert len(seq_B.poses) == 200
    assert tf.scale > 0.0
