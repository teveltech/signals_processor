"""Shared data types for the SLAM trajectory alignment pipeline.

All public classes are plain dataclasses to keep them serialisable and
easy to inspect in a debugger.

Quaternion convention used throughout this package: [qw, qx, qy, qz]
(scalar component first, also called "wxyz" order).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class Pose:
    """Single camera pose.

    Attributes:
        translation: Position vector, shape (3,), float64.
        rotation_matrix: Orientation as SO(3) rotation matrix,
            shape (3, 3), float64.
    """

    translation: np.ndarray      # (3,) float64
    rotation_matrix: np.ndarray  # (3, 3) float64


@dataclass
class PoseSequence:
    """Ordered sequence of camera poses with associated timestamps.

    Attributes:
        poses: List of Pose objects of length N.
        timestamps: Monotonically increasing timestamps in seconds,
            shape (N,), float64.
    """

    poses: List[Pose]
    timestamps: np.ndarray  # (N,) float64, monotonically increasing


@dataclass
class SimilarityTransform:
    """Similarity (scaled rigid-body) transformation: B = s * R * A + t.

    Attributes:
        scale: Positive scalar — converts A-frame units to B-frame units.
        rotation: SO(3) rotation matrix, shape (3, 3).
        translation: Translation vector in B-frame units, shape (3,).
    """

    scale: float
    rotation: np.ndarray    # (3, 3) SO(3)
    translation: np.ndarray  # (3,)


@dataclass
class SolverResult:
    """Output of the trajectory alignment solver.

    Attributes:
        transform: Best-fit SimilarityTransform.
        inlier_mask: Boolean mask over all N input poses, shape (N,).
        inlier_count: Number of True entries in inlier_mask.
        position_rmse: Root-mean-square position residual (meters),
            computed on inliers only.
        rotation_rmse_rad: Root-mean-square rotation residual (radians),
            computed on inliers only.  NaN when no orientation data are
            available.
        warnings: Human-readable diagnostic messages raised during
            fitting.
        quality: Solver-internal diagnostics (condition number,
            planarity ratio, etc.).
        ground_truth: Optional reference transform for error reporting.
    """

    transform: SimilarityTransform
    inlier_mask: np.ndarray          # (N,) bool
    inlier_count: int
    position_rmse: float             # meters, inliers only
    rotation_rmse_rad: float         # radians (nan if no orientation data)
    warnings: List[str] = field(default_factory=list)
    quality: Dict[str, Any] = field(default_factory=dict)
    ground_truth: Optional[SimilarityTransform] = None
