"""Shared fixtures for the slam-signals-analyze test suite."""
from __future__ import annotations

import io
import textwrap
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from slam_signals_analyze.core.types import Pose, PoseSequence, SimilarityTransform


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

def make_rotation_x(angle_rad: float) -> np.ndarray:
    """Return 3x3 rotation matrix for rotation about the X axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def make_rotation_z(angle_rad: float) -> np.ndarray:
    """Return 3x3 rotation matrix for rotation about the Z axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Point-cloud factories used by multiple solver tests
# ---------------------------------------------------------------------------

def make_point_cloud_with_transform(
    n: int,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    rng: np.random.Generator,
    noise_sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate n 3-D source points and their transformed counterparts.

    Returns:
        (A, B) arrays of shape (n, 3) where B = scale * A @ R.T + t + noise.
    """
    A = rng.normal(size=(n, 3)) * 10.0
    B = scale * (A @ rotation.T) + translation
    if noise_sigma > 0.0:
        B = B + rng.normal(scale=noise_sigma, size=B.shape)
    return A, B


# ---------------------------------------------------------------------------
# PoseSequence factory
# ---------------------------------------------------------------------------

def pose_sequence_from_arrays(
    positions: np.ndarray,
    rotations: list[np.ndarray] | None = None,
) -> PoseSequence:
    """Build a PoseSequence from a (N, 3) position array."""
    n = positions.shape[0]
    if rotations is None:
        rotations = [np.eye(3) for _ in range(n)]
    poses = [
        Pose(translation=positions[i].copy(), rotation_matrix=rotations[i])
        for i in range(n)
    ]
    timestamps = np.arange(n, dtype=np.float64)
    return PoseSequence(poses=poses, timestamps=timestamps)


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

_CSV_HEADER = "timestamp,tx,ty,tz,qw,qx,qy,qz"


def write_csv(path: Path, rows: list[tuple]) -> None:
    """Write a pose CSV with the standard header."""
    lines = [_CSV_HEADER]
    for row in rows:
        lines.append(",".join(str(v) for v in row))
    path.write_text("\n".join(lines) + "\n")


def make_valid_csv_rows(n: int = 5, t_start: float = 0.0) -> list[tuple]:
    """Return n valid CSV rows with identity quaternion and unit spacing."""
    rows = []
    for i in range(n):
        t = t_start + float(i)
        rows.append((t, float(i), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))
    return rows
