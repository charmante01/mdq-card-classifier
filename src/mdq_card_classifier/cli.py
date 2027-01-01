"""Command-line interface for running the MDQ Card Classifier pipeline."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from .constants import (
    DEFAULT_BUSINESS_FILE,
    DEFAULT_CONSUMER_FILE,
    DEFAULT_MERCHANTS_FILE,
    N_BAGS,
    RANDOM_STATE,
    TARGET_HIDDEN_CARDS,
)
from .pipeline import run_pipeline
from .report import generate_report

_DEFAULT_REPORT_SENTINEL = "__DEFAULT_REPORT_PATH__"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mdq-classifier",
        description="Detect hidden business activity on consumer bank cards using PU Bagging Learning.",
    )
    parser.add_argument(
        "--business",
        default=DEFAULT_BUSINESS_FILE,
        help=f"Path to business transactions Parquet file (default: {DEFAULT_BUSINESS_FILE}).",
    )
    parser.add_argument(
        "--consumer",
        default=DEFAULT_CONSUMER_FILE,
        help=f"Path to consumer transactions Parquet file (default: {DEFAULT_CONSUMER_FILE}).",
    )
    parser.add_argument(
        "--merchants",
        default=DEFAULT_MERCHANTS_FILE,
        help=f"Path to merchants reference Parquet file (default: {DEFAULT_MERCHANTS_FILE}).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for exported candidates CSV, feature importances, and metrics.json.",
    )
    parser.add_argument(
        "--n-bags",
        type=int,
        default=N_BAGS,
        help=f"Number of PU Bagging iterations (default: {N_BAGS}).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=TARGET_HIDDEN_CARDS,
        help=f"Number of top consumer candidates to export (default: {TARGET_HIDDEN_CARDS}).",
    )
    parser.add_argument(
        "--pu-n-estimators",
        type=int,
        default=200,
        help="Trees per PU bag LightGBM estimator (default: 200).",
    )
    parser.add_argument(
        "--lgbm-n-estimators",
        type=int,
        default=1000,
        help="Max trees for Naive LightGBM with early stopping (default: 1000).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help=f"Random seed (default: {RANDOM_STATE}).",
    )
    parser.add_argument(
        "--report",
        nargs="?",
        const=_DEFAULT_REPORT_SENTINEL,
        default=None,
        metavar="HTML_PATH",
        help="Generate a standalone offline interactive HTML report (defaults to <output-dir>/report.html).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = run_pipeline(
        business_path=args.business,
        consumer_path=args.consumer,
        merchants_path=args.merchants,
        output_dir=args.output_dir,
        n_bags=args.n_bags,
        top_n=args.top_n,
        lgbm_n_estimators=args.lgbm_n_estimators,
        pu_n_estimators=args.pu_n_estimators,
        random_state=args.random_state,
    )
    if args.report is not None:
        target = None if args.report == _DEFAULT_REPORT_SENTINEL else args.report
        generate_report(result.output_dir, target)
    print(json.dumps(result.metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
