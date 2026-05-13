# SLAM Trajectory Alignment Tool

Estimates scale and rigid-body transform between two camera pose trajectories.

## Use Case

Align SLAM/VIO trajectories (unitless, scale-ambiguous) to ground truth from GPS, mocap, or other metric sources. Solves for scale *s*, rotation *R*, and translation *t* such that:

```
B ≈ s * R * A + t
```

Typical workflow: SLAM produces trajectory in local frame (A), GPS provides metric reference (B), solver recovers the similarity transform.

## Quick Start

### Requirements
- Python 3.9+
- NumPy, SciPy
- Matplotlib (optional, for plotting)

### Install
```bash
pip install -r requirements.txt
```

### Simulate Mode (No CSV needed)
```bash
python main.py --mode simulate --n-poses 200 --scale 0.05 --noise 0.01 --outlier-fraction 0.15 --seed 42
```

Generates synthetic data with known ground truth, solves, reports accuracy.

### Load Mode (Real Data)
```bash
python main.py --mode load --csv-a slam.csv --csv-b gps.csv --noise 0.01
```

CSV format (both files must match):
```
timestamp,tx,ty,tz,qw,qx,qy,qz
0.0,1.234,5.678,9.012,1.0,0.0,0.0,0.0
1.0,2.345,6.789,0.123,0.999,-0.001,-0.002,0.015
...
```

- **timestamp**: seconds since epoch, strictly increasing
- **tx, ty, tz**: position in respective frame
- **qw, qx, qy, qz**: unit quaternion, scalar-first order (wxyz)

Loader performs nearest-neighbor timestamp matching and validates all fields.

## Output

For each run:
- **Scale**: Estimated scale factor (unit conversion)
- **Rotation**: 3×3 rotation matrix
- **Translation**: Translation vector in target frame
- **Metrics**: Position RMSE (m), rotation RMSE (rad), inlier count
- **Diagnostics**: Condition number, planarity/linearity ratios, singular values
- **Plots** (unless `--no-plot`): 3-D trajectory overlay and residual histogram

## Module Structure

| Module | Responsibility |
|--------|---|
| `core/types.py` | Data classes: `Pose`, `PoseSequence`, `SimilarityTransform`, `SolverResult` |
| `core/solver.py` | Umeyama solver + RANSAC with outlier rejection |
| `core/simulation.py` | Synthetic pose-pair generator for benchmarking |
| `core/data_loader.py` | CSV loader with timestamp alignment |
| `reporting/reporter.py` | Formatted console output |
| `reporting/visualizer.py` | 3-D trajectory and residual plots |
| `main.py` | CLI entry point |

## Common Options

| Flag | Effect |
|------|--------|
| `--noise SIGMA` | Position noise 1-sigma in B-frame units (default 0.01) |
| `--outlier-fraction F` | Fraction of corrupted poses in simulation (0.0–1.0, default 0.0) |
| `--timestamp-tol SEC` | Max time gap for CSV matching (default 0.01 s) |
| `--no-plot` | Skip visualization (useful in headless environments) |
| `--seed N` | RNG seed for reproducibility |

## Notes

- The solver is side-effect-free: safe to import into tests, notebooks, or concurrent workers.
- Degenerate inputs (collinear points, zero-range) raise `DegenerateInputError`.
- When outlier count exceeds expected, solver falls back to relaxed threshold or full-set Umeyama.
- Rotation metric: geodesic distance on SO(3), returned in radians.
