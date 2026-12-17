"""Command-line entry point for voltage output QC."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import QCConfig
from .run import generate_qc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate reusable metrics and plots from experiment_summary.h5")
    parser.add_argument("input", type=Path, help="experiment_summary.h5 or a folder containing it")
    parser.add_argument("--output", type=Path, default=None, help="QC output directory; default is <summary>/qc")
    parser.add_argument("--max-trials", type=int, default=None, help="Limit per-trial plots; metrics still cover all trials")
    parser.add_argument("--spike-threshold-sigma", type=float, default=6.0)
    parser.add_argument("--step-threshold-sigma", type=float, default=8.0)
    parser.add_argument("--window-duration-s", type=float, default=120.0)
    parser.add_argument("--window-stride-s", type=float, default=60.0)
    parser.add_argument("--windows-per-category", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = QCConfig(
        spike_threshold_sigma=args.spike_threshold_sigma,
        step_threshold_sigma=args.step_threshold_sigma,
        window_duration_s=args.window_duration_s,
        window_stride_s=args.window_stride_s,
        windows_per_category=args.windows_per_category,
    )
    result = generate_qc(args.input, args.output, config=config, max_trials=args.max_trials)
    print(f"Voltage QC written to {result['output_dir']}")


if __name__ == "__main__":
    main()