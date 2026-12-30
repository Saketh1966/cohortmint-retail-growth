"""Ingest UCI Online Retail XLSX, build DuckDB star schema, reconcile totals, and emit data_card.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.cohortmint.config import load_config
from source.cohortmint.mart import build_retail_mart, write_data_card


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Online Retail and build DuckDB mart")
    parser.add_argument("--source", default=str(ROOT / "data" / "raw" / "Online Retail.xlsx"))
    parser.add_argument("--zip", default=str(ROOT / "data" / "raw" / "online_retail.zip"))
    parser.add_argument("--duckdb", default=str(ROOT / "data" / "cohortmint.duckdb"))
    parser.add_argument("--exports-dir", default=str(ROOT / "data" / "exports"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()

    cfg = load_config()
    recon = build_retail_mart(args.source, args.duckdb, args.exports_dir, cfg, zip_path=args.zip)
    rep_dir = Path(args.reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "reconciliation.json").write_text(json.dumps(recon, indent=2), encoding="utf-8")
    card = write_data_card(recon, cfg, rep_dir / "data_card.md")
    print(f"Mart built: {recon['fact_row_count']:,} rows, net={recon['net_revenue_gbp']:,.2f} GBP (diff={recon['revenue_reconciliation_diff_gbp']})")
    print(f"Data card written: {card}")


if __name__ == "__main__":
    main()
