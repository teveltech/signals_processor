"""Synthetic pose-pair generator for algorithm validation.

Generates a pair of aligned PoseSequences related by a known
SimilarityTransform, with configurable noise and outlier injection.
This module is the primary tool for unit-testing and benchmarking the
solver without real sensor data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from slam_signals_analyze.core.types import (
    Pose,
    PoseSequence,
    SimilarityTransform,
)


@dataclass
class SimulationConfig:
    """Configuration for the synthetic pose-pair generator.

    Used by generate_pose_pair() to control the ground-truth transform,
    noise model, and outlier injection for benchmarking the solver.

    Attributes:
        n_poses: Number of poses in each sequence.
        true_scale: Scalar factor mapping A-units to B-units (positive).
        true_rotation: Ground-truth 3x3 SO(3) matrix. If None, a
            uniformly random rotation is drawn via Euler angles (not
            Haar-uniform on SO(3), but acceptable for testing).
        true_translation: Ground-truth translation in B-frame units,
            shape (3,). If None, drawn from N(0, 10).
        noise_sigma: 1-sigma position noise in B-frame units applied to
            Signal B. Signal A noise = noise_sigma / true_scale, so that
            both sequences have comparable metric noise magnitude.
        outlier_fraction: Fraction of B poses to replace with random
            positions uniformly distributed at 10× trajectory scale.
            Range [0.0, 1.0]; 0.0 means no outliers.
        seed: NumPy random seed for reproducibility. None gives
            non-deterministic behavior.
    """

    n_poses: int = 200
    true_scale: float = 0.05
    true_rotation: Optional[np.ndarray] = None
    true_translation: Optional[np.ndarray] = None
    noise_sigma: float = 0.01
    outlier_fraction: float = 0.0
    seed: Optional[int] = None


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Draw a pseudo-random SO(3) rotation matrix via XYZ Euler angles.

    Note: sampling each Euler angle uniformly in [0, 2π) does NOT produce
    a Haar-uniform distribution on SO(3) — the polar angle needs a sin-
    weighted distribution for that.  For solver testing this non-uniformity
    is acceptable; the solver makes no assumption about the prior on R.
    """
    random_angles = rng.uniform(0, 2 * np.pi, size=3)
    R = Rotation.from_euler("xyz", random_angles).as_matrix()
    return R.astype(np.float64)


def _random_walk_3d(n: int, step_sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Generate a 3-D random walk of length n.

    Args:
        n: Number of steps (poses).
        step_sigma: Standard deviation of each incremental step.
        rng: NumPy random Generator.

    Returns:
        Array of shape (n, 3) with cumulative positions.
    """
    steps = rng.normal(loc=0.0, scale=step_sigma, size=(n, 3))
    return np.cumsum(steps, axis=0)


def generate_pose_pair(
    config: Optional[SimulationConfig] = None,
) -> Tuple[PoseSequence, PoseSequence, SimilarityTransform]:
    """Generate a synthetic aligned pose-pair for solver validation.

    Creates two pose sequences with ground-truth alignment: Signal A
    (source) and Signal B (target), where B = s*R*A + t (plus noise).
    Both share identical timestamps and equal length N.

    Workflow:
    1. Generate Signal A: 3-D random walk (~100 A-units span) with random
       per-pose orientations (SO(3)).
    2. Apply true SimilarityTransform (s, R, t) to get noiseless Signal B.
    3. Add independent Gaussian noise to positions: sigma_A = noise_sigma
       / true_scale, sigma_B = noise_sigma.
    4. Inject outliers: replace outlier_fraction of B poses with random
       positions at 10× trajectory scale.

    Args:
        config: SimulationConfig object. Defaults to SimulationConfig()
            (200 poses, 0.05 scale, 0.01 noise, no outliers, no seed).

    Returns:
        Tuple of (seq_A, seq_B, true_transform):
            seq_A: PoseSequence with noisy poses in unitless frame.
            seq_B: PoseSequence with noisy transformed poses in metric frame.
            true_transform: The SimilarityTransform used to generate B.
                Use for error reporting in simulate mode.
    """
    if config is None:
        config = SimulationConfig()

    rng = np.random.default_rng(seed=config.seed)

    # --- Ground-truth transform ---
    if config.true_rotation is not None:
        R_true = np.asarray(config.true_rotation, dtype=np.float64)
        if R_true.shape != (3, 3):
            raise ValueError(
                f"true_rotation must be (3, 3), got {R_true.shape}"
            )
    else:
        R_true = _random_rotation(rng)

    if config.true_translation is not None:
        t_true = np.asarray(config.true_translation, dtype=np.float64).ravel()
        if t_true.shape != (3,):
            raise ValueError(
                f"true_translation must be (3,), got {t_true.shape}"
            )
    else:
        t_true = rng.normal(loc=0.0, scale=10.0, size=3)

    true_transform = SimilarityTransform(
        scale=config.true_scale,
        rotation=R_true,
        translation=t_true,
    )

    # --- Signal A: random 3-D walk ---
    # Scale step_sigma so Signal B spans ~50 m regardless of true_scale,
    # giving the solver a realistic, well-conditioned trajectory.
    target_b_spread_m = 50.0
    step_sigma_a = target_b_spread_m / (config.true_scale * np.sqrt(config.n_poses))
    positions_a = _random_walk_3d(config.n_poses, step_sigma_a, rng)

    # Random per-pose orientations for Signal A.
    rotations_a = [_random_rotation(rng) for _ in range(config.n_poses)]

    # --- Signal B: apply true similarity transform (noiseless) ---
    # B_noiseless = scale * R_true @ A + t_true
    positions_b_clean = (
        config.true_scale * (positions_a @ R_true.T) + t_true
    )

    # Orientations for Signal B: R_b = R_true @ R_a
    rotations_b = [R_true @ R_a for R_a in rotations_a]

    # --- Add Gaussian position noise ---
    # Noise in A is expressed in A-frame units; equivalent B noise is
    # noise_sigma (in B-frame units).
    sigma_a = config.noise_sigma / config.true_scale
    sigma_b = config.noise_sigma

    noise_a = rng.normal(loc=0.0, scale=sigma_a, size=(config.n_poses, 3))
    noise_b = rng.normal(loc=0.0, scale=sigma_b, size=(config.n_poses, 3))

    positions_a_noisy = positions_a + noise_a
    positions_b_noisy = positions_b_clean + noise_b

    # --- Inject outliers into Signal B ---
    if config.outlier_fraction > 0.0:
        n_outliers = max(1, int(round(config.outlier_fraction * config.n_poses)))
        outlier_idx = rng.choice(config.n_poses, size=n_outliers, replace=False)

        # Outliers are placed at 5× the trajectory spread from the centroid.
        # Using spread (not absolute RMS) avoids outlier_scale being inflated
        # by a large translation offset.
        b_centroid = positions_b_clean.mean(axis=0)
        b_spread = float(np.max(np.linalg.norm(positions_b_clean - b_centroid, axis=1)))
        outlier_scale = 5.0 * b_spread if b_spread > 1e-6 else 10.0

        positions_b_noisy[outlier_idx] = rng.uniform(
            low=-outlier_scale,
            high=outlier_scale,
            size=(n_outliers, 3),
        )

    # --- Timestamps (1 Hz, starting at 0) ---
    timestamps = np.arange(config.n_poses, dtype=np.float64)

    # --- Build PoseSequences ---
    poses_a = [
        Pose(translation=positions_a_noisy[i], rotation_matrix=rotations_a[i])
        for i in range(config.n_poses)
    ]
    poses_b = [
        Pose(translation=positions_b_noisy[i], rotation_matrix=rotations_b[i])
        for i in range(config.n_poses)
    ]

    seq_a = PoseSequence(poses=poses_a, timestamps=timestamps.copy())
    seq_b = PoseSequence(poses=poses_b, timestamps=timestamps.copy())

    return seq_a, seq_b, true_transform
