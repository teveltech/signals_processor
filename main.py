"""CLI entry point for the SLAM trajectory alignment tool.

Usage examples:

    Simulate mode (generate synthetic data and solve):
        python main.py --mode simulate --n-poses 200 --scale 0.05 \\
            --noise 0.01 --outlier-fraction 0.15 --seed 42

    Load mode (solve from real CSV files):
        python main.py --mode load --csv-a slam.csv --csv-b gps.csv \\
            --noise 0.05

    Disable plotting (headless environments):
        python main.py --mode simulate --no-plot
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from slam_signals_analyze.core.simulation import SimulationConfig, generate_pose_pair
from slam_signals_analyze.core.solver import solve_with_ransac
from slam_signals_analyze.reporting.reporter import print_results


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s  %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Estimate scale and rigid-body transform between two pose trajectories.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["simulate", "load"],
        required=True,
        help="'simulate' generates synthetic data; 'load' reads CSV files.",
    )

    # Simulate-mode options.
    sim = parser.add_argument_group("Simulate mode")
    sim.add_argument(
        "--n-poses",
        type=int,
        default=200,
        metavar="N",
        help="Number of poses to generate (default: 200).",
    )
    sim.add_argument(
        "--scale",
        type=float,
        default=0.05,
        metavar="S",
        help="True scale factor A→B (default: 0.05).",
    )
    sim.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="SEED",
        help="Random seed for reproducibility.",
    )

    # Shared noise / outlier options.
    noise = parser.add_argument_group("Noise and outliers")
    noise.add_argument(
        "--noise",
        type=float,
        default=0.01,
        metavar="SIGMA",
        help="1-sigma position noise in B-frame units (default: 0.01).",
    )
    noise.add_argument(
        "--outlier-fraction",
        type=float,
        default=0.0,
        metavar="F",
        help="Fraction of poses to corrupt as outliers, 0.0–1.0 (default: 0.0).",
    )

    # Load-mode options.
    load = parser.add_argument_group("Load mode")
    load.add_argument(
        "--csv-a",
        type=Path,
        metavar="PATH",
        help="Path to first CSV (SLAM, source).",
    )
    load.add_argument(
        "--csv-b",
        type=Path,
        metavar="PATH",
        help="Path to second CSV (GPS, target).",
    )

    # Display.
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip trajectory and residual plots.",
    )

    return parser


def _run_simulate(args: argparse.Namespace) -> int:
    """Execute simulate mode: generate synthetic data, solve, report."""
    config = SimulationConfig(
        n_poses=args.n_poses,
        true_scale=args.scale,
        noise_sigma=args.noise,
        outlier_fraction=args.outlier_fraction,
        seed=args.seed,
    )

    logger.info(
        "Generating synthetic trajectory: n_poses=%d, scale=%.4f, "
        "noise_sigma=%.4f, outlier_fraction=%.2f, seed=%s",
        config.n_poses,
        config.true_scale,
        config.noise_sigma,
        config.outlier_fraction,
        str(config.seed),
    )

    seq_a, seq_b, true_transform = generate_pose_pair(config)

    logger.info(
        "Solving with RANSAC (noise_sigma=%.4f)...", args.noise
    )
    result = solve_with_ransac(seq_a, seq_b, noise_sigma=args.noise)
    result.ground_truth = true_transform

    print_results(result, mode="simulate")

    if not args.no_plot:
        _show_plots(seq_a, seq_b, result)

    return 0


def _run_load(args: argparse.Namespace) -> int:
    """Execute load mode: read CSV files, solve, report."""
    if args.csv_a is None or args.csv_b is None:
        print(
            "ERROR: --csv-a and --csv-b are required in load mode.",
            file=sys.stderr,
        )
        return 2

    from slam_signals_analyze.core.data_loader import load_csv_pair

    logger.info("Loading CSV pair: %s  +  %s", args.csv_a, args.csv_b)
    try:
        seq_a, seq_b = load_csv_pair(args.csv_a, args.csv_b)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR loading CSV: {exc}", file=sys.stderr)
        return 1

    logger.info(
        "Loaded %d matched pose pairs.  Solving...", len(seq_a.poses)
    )
    result = solve_with_ransac(seq_a, seq_b, noise_sigma=args.noise)

    print_results(result, mode="load")

    if not args.no_plot:
        _show_plots(seq_a, seq_b, result)

    return 0


def _show_plots(seq_a, seq_b, result) -> None:
    """Import visualiser and render both plots."""
    try:
        from slam_signals_analyze.reporting.visualizer import (
            plot_residuals,
            plot_trajectories,
            plot_axis_comparison,
        )
        plot_trajectories(seq_a, seq_b, result)
        plot_axis_comparison(seq_a, seq_b, result)
        plot_residuals(seq_a, seq_b, result)
    except ImportError as exc:
        logger.warning("Matplotlib unavailable — skipping plots: %s", exc)
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("Plotting failed (non-fatal): %s", exc)


def main() -> int:
    """Parse arguments and dispatch to the appropriate mode handler."""
    parser = _build_parser()
    args = parser.parse_args()

    if args.mode == "simulate":
        return _run_simulate(args)
    if args.mode == "load":
        return _run_load(args)

    # Should never reach here due to argparse choices validation.
    print(f"ERROR: Unknown mode '{args.mode}'", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
