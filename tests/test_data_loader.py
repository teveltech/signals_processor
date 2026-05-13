"""Tests for slam_signals_analyze.core.data_loader.

Covers:
- Valid CSV round-trip (schema + data integrity)
- Missing column rejection
- Non-monotonic timestamp rejection
- Duplicate B-row deduplication
- NaN rejection
- FileNotFoundError for missing paths
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from slam_signals_analyze.core.data_loader import load_csv_pair
from slam_signals_analyze.core.types import PoseSequence

from tests.conftest import make_valid_csv_rows, write_csv


# ---------------------------------------------------------------------------
# Test 18 — Valid CSV round-trip
# ---------------------------------------------------------------------------

def test_load_csv_pair_valid_csv_returns_correct_poses(tmp_path: Path):
    """
    Arrange: Two temp CSVs with known translations and quaternion rotations.
    Act:     Call load_csv_pair().
    Assert:  Returned poses match the written values.
    """
    # Use 90° rotation about Z for a non-trivial quaternion: qw=cos45, qz=sin45
    c45 = float(np.cos(np.pi / 4))
    s45 = float(np.sin(np.pi / 4))

    rows_a = [
        (0.0,  1.0,  2.0,  3.0,  1.0, 0.0, 0.0, 0.0),
        (1.0,  4.0,  5.0,  6.0,  c45, 0.0, 0.0, s45),
        (2.0,  7.0,  8.0,  9.0,  1.0, 0.0, 0.0, 0.0),
    ]
    rows_b = [
        (0.0, 10.0, 11.0, 12.0, 1.0, 0.0, 0.0, 0.0),
        (1.0, 13.0, 14.0, 15.0, c45, 0.0, 0.0, s45),
        (2.0, 16.0, 17.0, 18.0, 1.0, 0.0, 0.0, 0.0),
    ]

    path_a = tmp_path / "traj_a.csv"
    path_b = tmp_path / "traj_b.csv"
    write_csv(path_a, rows_a)
    write_csv(path_b, rows_b)

    seq_a, seq_b = load_csv_pair(path_a, path_b)

    assert len(seq_a.poses) == 3
    assert len(seq_b.poses) == 3

    # Check translations
    assert np.allclose(seq_a.poses[0].translation, [1.0, 2.0, 3.0])
    assert np.allclose(seq_a.poses[1].translation, [4.0, 5.0, 6.0])
    assert np.allclose(seq_b.poses[2].translation, [16.0, 17.0, 18.0])

    # Check rotation matrix for a 90° Z rotation
    expected_R_90z = Rotation.from_quat([0.0, 0.0, s45, c45]).as_matrix()  # scipy xyzw
    assert np.allclose(seq_a.poses[1].rotation_matrix, expected_R_90z, atol=1e-6)


# ---------------------------------------------------------------------------
# Test 19 — Missing column rejection
# ---------------------------------------------------------------------------

def test_load_csv_pair_missing_qw_column_raises_value_error(tmp_path: Path):
    """
    Arrange: CSV A is missing the 'qw' column.
    Act:     Call load_csv_pair().
    Assert:  ValueError is raised mentioning the missing column.
    """
    # Write a CSV without qw
    path_a = tmp_path / "a_missing_col.csv"
    path_a.write_text(
        "timestamp,tx,ty,tz,qx,qy,qz\n"
        "0.0,1.0,2.0,3.0,0.0,0.0,0.0\n"
        "1.0,4.0,5.0,6.0,0.0,0.0,0.0\n"
    )

    rows_b = make_valid_csv_rows(2)
    path_b = tmp_path / "b_valid.csv"
    write_csv(path_b, rows_b)

    with pytest.raises(ValueError, match="qw"):
        load_csv_pair(path_a, path_b)


@pytest.mark.parametrize("missing_col", ["timestamp", "tx", "ty", "tz", "qw", "qx", "qy", "qz"])
def test_load_csv_pair_each_required_column_missing_raises_value_error(
    tmp_path: Path, missing_col: str
):
    """
    Arrange: CSV with each required column removed one at a time.
    Act:     Call load_csv_pair().
    Assert:  ValueError is raised for each missing column.
    """
    all_cols = ["timestamp", "tx", "ty", "tz", "qw", "qx", "qy", "qz"]
    present_cols = [c for c in all_cols if c != missing_col]

    # Write header + 2 rows with a value per present column
    lines = [",".join(present_cols)]
    for i in range(2):
        # identity quaternion values minus the removed col
        full_vals = {"timestamp": str(float(i)), "tx": "1.0", "ty": "2.0", "tz": "3.0",
                     "qw": "1.0", "qx": "0.0", "qy": "0.0", "qz": "0.0"}
        lines.append(",".join(full_vals[c] for c in present_cols))

    path_a = tmp_path / f"a_no_{missing_col}.csv"
    path_a.write_text("\n".join(lines) + "\n")

    rows_b = make_valid_csv_rows(2)
    path_b = tmp_path / "b_valid.csv"
    write_csv(path_b, rows_b)

    with pytest.raises(ValueError, match=missing_col):
        load_csv_pair(path_a, path_b)


# ---------------------------------------------------------------------------
# Test 20 — Non-monotonic timestamp rejection
# ---------------------------------------------------------------------------

def test_load_csv_pair_non_monotonic_timestamps_raises_value_error(tmp_path: Path):
    """
    Arrange: CSV A with timestamps that go backwards at row 3.
    Act:     Call load_csv_pair().
    Assert:  ValueError is raised.
    """
    rows_a = [
        (0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (0.5, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),  # non-monotonic
        (3.0, 4.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    ]
    path_a = tmp_path / "a_nonmono.csv"
    write_csv(path_a, rows_a)

    rows_b = make_valid_csv_rows(4)
    path_b = tmp_path / "b_valid.csv"
    write_csv(path_b, rows_b)

    with pytest.raises(ValueError, match="[Mm]onoton"):
        load_csv_pair(path_a, path_b)


def test_load_csv_pair_duplicate_timestamps_raises_value_error(tmp_path: Path):
    """
    Arrange: CSV A with two identical consecutive timestamps (not strictly increasing).
    Act:     Call load_csv_pair().
    Assert:  ValueError is raised.
    """
    rows_a = [
        (0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (1.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),  # duplicate timestamp
        (2.0, 4.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    ]
    path_a = tmp_path / "a_dup_ts.csv"
    write_csv(path_a, rows_a)

    rows_b = make_valid_csv_rows(4)
    path_b = tmp_path / "b_valid.csv"
    write_csv(path_b, rows_b)

    with pytest.raises(ValueError, match="[Mm]onoton"):
        load_csv_pair(path_a, path_b)


# ---------------------------------------------------------------------------
# Test 21 — Duplicate B-row deduplication
# ---------------------------------------------------------------------------

def test_load_csv_pair_duplicate_b_row_not_included_twice(tmp_path: Path):
    """
    Arrange: A has high frequency (0.1 s steps), B has low frequency (1.0 s steps).
             Multiple A timestamps will round to the same B row.
    Act:     Call load_csv_pair() with timestamp_tol=0.6 (large enough to match).
    Assert:  No B row appears twice in the output; output length <= len(B).
    """
    # A: 10 poses at 0.1 s intervals → [0.0, 0.1, ..., 0.9]
    rows_a = [
        (i * 0.1, float(i), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        for i in range(10)
    ]
    # B: 2 poses at 0.0 and 1.0 seconds
    rows_b = [
        (0.0, 100.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (1.0, 200.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    ]

    path_a = tmp_path / "a_highfreq.csv"
    path_b = tmp_path / "b_lowfreq.csv"
    write_csv(path_a, rows_a)
    write_csv(path_b, rows_b)

    seq_a, seq_b = load_csv_pair(path_a, path_b, timestamp_tol=0.6)

    # Output length must not exceed B length (no B row used twice)
    assert len(seq_b.poses) <= 2, (
        f"Expected at most 2 matched B poses, got {len(seq_b.poses)}"
    )
    assert len(seq_a.poses) == len(seq_b.poses), (
        "seq_a and seq_b must have equal length"
    )

    # Verify no duplicate B translations appear
    b_translations = [tuple(p.translation.tolist()) for p in seq_b.poses]
    assert len(b_translations) == len(set(b_translations)), (
        "Duplicate B row was included in output"
    )


# ---------------------------------------------------------------------------
# Test 22 — NaN rejection
# ---------------------------------------------------------------------------

def test_load_csv_pair_nan_in_tx_raises_value_error(tmp_path: Path):
    """
    Arrange: CSV A with a NaN value in the 'tx' column.
    Act:     Call load_csv_pair().
    Assert:  ValueError is raised mentioning NaN or Inf.
    """
    path_a = tmp_path / "a_nan.csv"
    path_a.write_text(
        "timestamp,tx,ty,tz,qw,qx,qy,qz\n"
        "0.0,nan,0.0,0.0,1.0,0.0,0.0,0.0\n"
        "1.0,1.0,0.0,0.0,1.0,0.0,0.0,0.0\n"
    )

    rows_b = make_valid_csv_rows(2)
    path_b = tmp_path / "b_valid.csv"
    write_csv(path_b, rows_b)

    with pytest.raises(ValueError, match="[Nn]a[Nn]|[Ii]nf"):
        load_csv_pair(path_a, path_b)


def test_load_csv_pair_inf_in_tz_raises_value_error(tmp_path: Path):
    """
    Arrange: CSV B with an Inf value in the 'tz' column.
    Act:     Call load_csv_pair().
    Assert:  ValueError is raised.
    """
    rows_a = make_valid_csv_rows(2)
    path_a = tmp_path / "a_valid.csv"
    write_csv(path_a, rows_a)

    path_b = tmp_path / "b_inf.csv"
    path_b.write_text(
        "timestamp,tx,ty,tz,qw,qx,qy,qz\n"
        "0.0,1.0,0.0,inf,1.0,0.0,0.0,0.0\n"
        "1.0,2.0,0.0,0.0,1.0,0.0,0.0,0.0\n"
    )

    with pytest.raises(ValueError, match="[Nn]a[Nn]|[Ii]nf"):
        load_csv_pair(path_a, path_b)


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------

def test_load_csv_pair_file_not_found_raises_file_not_found_error(tmp_path: Path):
    """
    Arrange: path_a does not exist.
    Act:     Call load_csv_pair().
    Assert:  FileNotFoundError is raised.
    """
    path_a = tmp_path / "nonexistent_a.csv"
    path_b = tmp_path / "nonexistent_b.csv"

    with pytest.raises(FileNotFoundError):
        load_csv_pair(path_a, path_b)


def test_load_csv_pair_no_matching_timestamps_raises_value_error(tmp_path: Path):
    """
    Arrange: A covers t=[0,1,2], B covers t=[100,101,102].
             No overlap within default tolerance.
    Act:     Call load_csv_pair().
    Assert:  ValueError is raised (no pairs matched).
    """
    rows_a = [(float(i), 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0) for i in range(3)]
    rows_b = [(100.0 + float(i), 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0) for i in range(3)]

    path_a = tmp_path / "a_early.csv"
    path_b = tmp_path / "b_late.csv"
    write_csv(path_a, rows_a)
    write_csv(path_b, rows_b)

    with pytest.raises(ValueError, match="[Nn]o.*[Pp]ose|[Nn]o.*pair"):
        load_csv_pair(path_a, path_b)


def test_load_csv_pair_returns_equal_length_pose_sequences(tmp_path: Path):
    """
    Arrange: Two valid CSVs with perfectly aligned timestamps.
    Act:     Call load_csv_pair().
    Assert:  seq_a and seq_b have equal length and matching timestamps.
    """
    n = 8
    rows_a = make_valid_csv_rows(n, t_start=0.0)
    rows_b = make_valid_csv_rows(n, t_start=0.0)

    path_a = tmp_path / "a.csv"
    path_b = tmp_path / "b.csv"
    write_csv(path_a, rows_a)
    write_csv(path_b, rows_b)

    seq_a, seq_b = load_csv_pair(path_a, path_b)

    assert len(seq_a.poses) == len(seq_b.poses)
    assert seq_a.timestamps.shape == seq_b.timestamps.shape
    assert np.allclose(seq_a.timestamps, seq_b.timestamps)


def test_load_csv_pair_single_row_csv_succeeds(tmp_path: Path):
    """
    Arrange: Both CSVs contain exactly one row.
    Act:     Call load_csv_pair().
    Assert:  Returns successfully with one matched pair.
    """
    rows_a = [(0.0, 1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0)]
    rows_b = [(0.0, 4.0, 5.0, 6.0, 1.0, 0.0, 0.0, 0.0)]

    path_a = tmp_path / "a_single.csv"
    path_b = tmp_path / "b_single.csv"
    write_csv(path_a, rows_a)
    write_csv(path_b, rows_b)

    seq_a, seq_b = load_csv_pair(path_a, path_b)

    assert len(seq_a.poses) == 1
    assert np.allclose(seq_a.poses[0].translation, [1.0, 2.0, 3.0])
    assert np.allclose(seq_b.poses[0].translation, [4.0, 5.0, 6.0])
