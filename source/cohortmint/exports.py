"""Multi-sheet Excel retail prioritization and benchmark pack exporter for CohortMint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


def export_growth_excel_pack(
    duckdb_path: str | Path,
    scored_test_parquet: str | Path,
    benchmark_summary: dict[str, Any],
    out_xlsx: str | Path,
) -> Path:
    out = Path(out_xlsx)
    out.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        rfm_summary = con.execute(
            """
            SELECT rfm_segment, COUNT(*) AS customers, ROUND(AVG(recency_days), 1) AS avg_recency,
                   ROUND(AVG(frequency), 2) AS avg_freq, ROUND(SUM(monetary_gbp), 2) AS net_revenue_gbp
            FROM mart_rfm_segments GROUP BY 1 ORDER BY net_revenue_gbp DESC
            """
        ).df()
        abc_summary = con.execute(
            """
            SELECT abc_class, COUNT(*) AS skus, ROUND(SUM(net_revenue_gbp), 2) AS net_revenue_gbp
            FROM dim_sku GROUP BY 1 ORDER BY net_revenue_gbp DESC
            """
        ).df()
        affinities = con.execute("SELECT * FROM mart_basket_affinities LIMIT 100").df()
    finally:
        con.close()

    scored_df = pd.read_parquet(scored_test_parquet).sort_values("pred_spend_90d_gbp_lgbm", ascending=False).head(300)
    cls_df = pd.DataFrame([{"Model": k, **v} for k, v in benchmark_summary["repeat_purchase_90d"].items()])
    reg_df = pd.DataFrame([{"Model": k, **v} for k, v in benchmark_summary["net_spend_90d_gbp"].items()])

    with pd.ExcelWriter(out, engine="xlsxwriter") as writer:
        rfm_summary.to_excel(writer, sheet_name="RFM_Segments", index=False)
        abc_summary.to_excel(writer, sheet_name="SKU_ABC_Summary", index=False)
        affinities.to_excel(writer, sheet_name="Basket_Affinities", index=False)
        cls_df.to_excel(writer, sheet_name="Repeat_Benchmarks", index=False)
        reg_df.to_excel(writer, sheet_name="Spend_Benchmarks", index=False)
        scored_df.to_excel(writer, sheet_name="Customer_Priority_Top300", index=False)

    return out
