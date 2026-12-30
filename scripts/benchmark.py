"""Export Excel prioritization workbook and print CohortMint benchmark summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.cohortmint.exports import export_growth_excel_pack


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CohortMint Excel workbook from benchmark results")
    parser.add_argument("--duckdb", default=str(ROOT / "data" / "cohortmint.duckdb"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "artifacts" / "checkpoints"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--exports-dir", default=str(ROOT / "data" / "exports"))
    args = parser.parse_args()

    bench_path = Path(args.reports_dir) / "benchmark.json"
    summary = json.loads(bench_path.read_text(encoding="utf-8"))
    xlsx = export_growth_excel_pack(
        args.duckdb,
        Path(args.checkpoint_dir) / "test_scored_customers.parquet",
        summary,
        Path(args.exports_dir) / "CohortMint_Growth_Pack.xlsx",
    )
    print(f"Exported Excel analyst pack -> {xlsx}")


if __name__ == "__main__":
    main()
