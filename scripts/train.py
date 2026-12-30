"""Train time-safe 90-day repeat purchase and net-spending models on CohortMint snapshots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.cohortmint.config import load_config
from source.cohortmint.modeling import train_and_evaluate_cohort_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate CohortMint 90-day forecast models")
    parser.add_argument("--duckdb", default=str(ROOT / "data" / "cohortmint.duckdb"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "artifacts" / "checkpoints"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()

    cfg = load_config()
    summary = train_and_evaluate_cohort_models(args.duckdb, cfg, args.checkpoint_dir, args.reports_dir)
    print("Snapshot counts:", summary["snapshot_counts"])
    print("Repeat purchase (90d):", summary["repeat_purchase_90d"])
    print("Net spend (90d GBP):", summary["net_spend_90d_gbp"])


if __name__ == "__main__":
    main()
