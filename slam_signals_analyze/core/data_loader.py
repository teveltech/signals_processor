"""CSV loader for paired SLAM / GPS pose trajectories.

CSV schema (both files must use this exact format):

    timestamp,tx,ty,tz,qw,qx,qy,qz

Columns:
    timestamp : float, seconds since epoch (monotonically increasing)
    tx, ty, tz: position in the respective frame
    qw, qx, qy, qz: unit quaternion [scalar-first / wxyz order]

The loader validates data integrity, aligns the two sequences by
nearest-neighbour timestamp matching, and converts quaternions to
rotation matrices before returning PoseSequence objects.

Quaternion convention: [qw, qx, qy, qz] (scalar first).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from slam_signals_analyze.core.solver import quat_to_rotation_matrix
from slam_signals_analyze.core.types import Pose, PoseSequence

logger = logging.getLogger(__name__)

_REQUIRED_COLUMNS = ("timestamp", "tx", "ty", "tz", "qw", "qx", "qy", "qz")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_csv_pair(
    path_a: Path,
    path_b: Path,
    timestamp_tol: float = 0.01,
) -> Tuple[PoseSequence, PoseSequence]:
    """Load and temporally align two pose-trajectory CSV files.

    Each file must contain 8 columns in this order: timestamp, tx, ty, tz,
    qw, qx, qy, qz. Performs nearest-neighbor matching on timestamps,
    discards unmatched rows, and validates all numeric fields. Quaternions
    are converted to rotation matrices; timestamps are copied directly.

    Args:
        path_a: Path to the first CSV (e.g. SLAM output).
        path_b: Path to the second CSV (e.g. GPS reference).
        timestamp_tol: Maximum allowed time difference (seconds) for a
            pair to be considered matched. Default 0.01 s. Increase if
            your data is sampled at different rates.

    Returns:
        Tuple of (seq_a, seq_b) as PoseSequence objects of equal length
        N, where N is the number of matched pose pairs (using A's
        timestamps). Poses are guaranteed to be temporally aligned
        within timestamp_tol.

    Raises:
        FileNotFoundError: If either path does not exist.
        ValueError: If a required column is missing, any value is NaN/Inf,
            timestamps are not strictly monotonically increasing, no pairs
            match within tolerance, or quaternion norm is too small.
    """
    path_a = Path(path_a)
    path_b = Path(path_b)

    raw_a = _load_and_validate(path_a)
    raw_b = _load_and_validate(path_b)

    poses_a, poses_b, matched_timestamps = _align_timestamps(
        raw_a, raw_b, timestamp_tol
    )

    seq_a = PoseSequence(poses=poses_a, timestamps=matched_timestamps)
    seq_b = PoseSequence(poses=poses_b, timestamps=matched_timestamps)
    return seq_a, seq_b


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_and_validate(path: Path) -> np.ndarray:
    """Load a pose CSV and return a structured float array.

    Returns:
        Array of shape (M, 8): columns are
        [timestamp, tx, ty, tz, qw, qx, qy, qz].

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: On schema or data integrity violations.
    """
    if not path.exists():
        raise FileNotFoundError(f"Pose CSV not found: {path}")

    # Read header to validate columns.
    with path.open("r") as fh:
        header_line = fh.readline().strip()

    columns = [c.strip() for c in header_line.split(",")]
    for col in _REQUIRED_COLUMNS:
        if col not in columns:
            raise ValueError(
                f"{path.name}: Missing required column '{col}'. "
                f"Found columns: {columns}"
            )

    # Load numeric data (skip header row).
    try:
        col_indices = [columns.index(c) for c in _REQUIRED_COLUMNS]
        raw = np.loadtxt(str(path), delimiter=",", skiprows=1, usecols=col_indices)
    except Exception as exc:
        raise ValueError(f"{path.name}: Failed to parse CSV: {exc}") from exc

    # Handle single-row case where loadtxt returns 1-D.
    if raw.ndim == 1:
        raw = raw[np.newaxis, :]

    if raw.shape[1] != 8:
        raise ValueError(
            f"{path.name}: Expected 8 data columns after parsing, "
            f"got {raw.shape[1]}."
        )

    # NaN / Inf check.
    if not np.all(np.isfinite(raw)):
        bad_rows = np.where(~np.all(np.isfinite(raw), axis=1))[0] + 2  # 1-indexed + header
        raise ValueError(
            f"{path.name}: Found NaN or Inf values in rows (1-indexed): "
            f"{bad_rows[:10].tolist()}{'...' if len(bad_rows) > 10 else ''}."
        )

    # Monotonically increasing timestamps.
    timestamps = raw[:, 0]
    if not np.all(np.diff(timestamps) > 0):
        first_bad = int(np.argmax(np.diff(timestamps) <= 0)) + 2  # 1-indexed + header
        raise ValueError(
            f"{path.name}: Timestamps are not strictly monotonically "
            f"increasing.  First violation at data row {first_bad} "
            f"(t={timestamps[first_bad - 2]:.6f} -> {timestamps[first_bad - 1]:.6f})."
        )

    logger.debug("%s: loaded %d rows.", path.name, raw.shape[0])
    return raw


def _align_timestamps(
    raw_a: np.ndarray,
    raw_b: np.ndarray,
    tol: float,
) -> Tuple[list, list, np.ndarray]:
    """Match rows of raw_a to rows of raw_b by nearest timestamp.

    For each timestamp in A, finds the single nearest timestamp in B using
    binary search (O(M log K)).  Pairs where the gap exceeds ``tol`` are
    discarded.  Each B row is matched at most once — if two A timestamps
    map to the same B row the second one is skipped to avoid duplicated
    poses contaminating the Umeyama fit.

    Args:
        raw_a: (M, 8) array for sequence A.
        raw_b: (K, 8) array for sequence B.
        tol: Maximum time-gap tolerance in seconds.

    Returns:
        Tuple of (poses_a, poses_b, matched_timestamps) where
        poses_a and poses_b are lists of Pose and matched_timestamps
        is a (N,) float64 array (timestamps from A).

    Raises:
        ValueError: If no pairs could be matched within tolerance.
    """
    ts_a = raw_a[:, 0]
    ts_b = raw_b[:, 0]

    poses_a: list = []
    poses_b: list = []
    matched_ts: list = []
    unmatched_count = 0
    used_b_indices: set = set()

    for i, t_a in enumerate(ts_a):
        # Binary search for the insertion point, then check neighbours.
        # This is O(log K) per query instead of O(K) for argmin.
        ins = int(np.searchsorted(ts_b, t_a))

        # Candidate indices: the element just before and just after ins.
        candidates = [ins - 1, ins]
        best_j = -1
        best_gap = float("inf")
        for c in candidates:
            if 0 <= c < len(ts_b):
                gap_c = abs(ts_b[c] - t_a)
                if gap_c < best_gap:
                    best_gap = gap_c
                    best_j = c

        if best_gap > tol:
            unmatched_count += 1
            continue

        # Skip this A pose if the nearest B row was already consumed by an
        # earlier A timestamp. Duplicate usage of a single B row inflates its
        # influence in the Umeyama fit, biasing the scale and rotation estimates
        # toward that singular point. Each B row can be paired at most once.
        if best_j in used_b_indices:
            unmatched_count += 1
            continue

        used_b_indices.add(best_j)
        poses_a.append(_row_to_pose(raw_a[i]))
        poses_b.append(_row_to_pose(raw_b[best_j]))
        matched_ts.append(t_a)

    total = len(ts_a)
    match_count = len(poses_a)

    if match_count == 0:
        raise ValueError(
            f"No pose pairs matched within timestamp tolerance {tol:.4f} s. "
            f"Check that both files cover overlapping time ranges."
        )

    unmatched_frac = unmatched_count / total
    if unmatched_frac > 0.05:
        logger.warning(
            "%.1f%% of poses in sequence A (%d / %d) had no matching "
            "timestamp in sequence B within %.4f s.  Consider increasing "
            "timestamp_tol or checking the time alignment of the two files.",
            100.0 * unmatched_frac,
            unmatched_count,
            total,
            tol,
        )

    logger.info(
        "Timestamp alignment: %d / %d poses matched (%.1f%%).",
        match_count,
        total,
        100.0 * match_count / total,
    )

    return poses_a, poses_b, np.array(matched_ts, dtype=np.float64)


def _row_to_pose(row: np.ndarray) -> Pose:
    """Convert a single data row [ts, tx, ty, tz, qw, qx, qy, qz] to a Pose.

    Args:
        row: 1-D array of length 8.

    Returns:
        Pose with translation and rotation_matrix populated.

    Raises:
        ValueError: If quaternion is degenerate (norm < 1e-9).
    """
    translation = row[1:4].copy()
    q = row[4:8]  # [qw, qx, qy, qz]
    rotation_matrix = quat_to_rotation_matrix(q)
    return Pose(translation=translation, rotation_matrix=rotation_matrix)
