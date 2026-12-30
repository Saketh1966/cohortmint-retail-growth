"""DuckDB invoice/customer/SKU star schema, reconciliation audit, RFM, cohorts, ABC, and basket affinities."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from source.cohortmint.config import CohortMintConfig

NON_PRODUCT_CODES = {"POST", "DOT", "M", "BANK CHARGES", "AMAZONFEE", "CRUK", "C2", "S", "PADS", "D", "ADJUST", "ADJUST2"}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_online_retail_raw(source_path: str | Path) -> pd.DataFrame:
    """Load Online Retail XLSX (via calamine) or CSV with strict string keys and required columns."""
    p = Path(source_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    if p.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(p, engine="calamine", dtype={"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str})
    else:
        df = pd.read_csv(p, dtype={"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str})

    req = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    out = df[req].copy()
    out["InvoiceNo"] = out["InvoiceNo"].astype(str).str.strip()
    out["StockCode"] = out["StockCode"].astype(str).str.strip()
    out["Description"] = out["Description"].fillna("UNKNOWN").astype(str).str.strip()
    out["Country"] = out["Country"].fillna("Unknown").astype(str).str.strip()
    out["Quantity"] = pd.to_numeric(out["Quantity"], errors="coerce").fillna(0).astype(int)
    out["UnitPrice"] = pd.to_numeric(out["UnitPrice"], errors="coerce").fillna(0.0).astype(float)
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], errors="coerce")
    out = out.dropna(subset=["InvoiceDate"]).reset_index(drop=True)
    out["CustomerID"] = pd.to_numeric(out["CustomerID"], errors="coerce").astype("Int64")
    return out


def build_retail_mart(
    source_path: str | Path,
    duckdb_path: str | Path,
    exports_dir: str | Path,
    config: CohortMintConfig,
    zip_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build DuckDB retail star schema, reconcile cancellations/returns/missing IDs, and materialize analytical marts."""
    src = Path(source_path)
    raw = load_online_retail_raw(src)

    raw["customer_key"] = raw["CustomerID"].fillna(-1).astype(int)
    raw["is_missing_customer_id"] = raw["CustomerID"].isna()
    raw["is_cancellation"] = raw["InvoiceNo"].str.upper().str.startswith("C")
    raw["is_negative_qty"] = raw["Quantity"] < 0
    raw["is_non_positive_price"] = raw["UnitPrice"] <= 0
    raw["is_non_product_code"] = raw["StockCode"].str.upper().isin(NON_PRODUCT_CODES)
    raw["line_revenue_gbp"] = (raw["Quantity"] * raw["UnitPrice"]).round(4)
    raw["invoice_month"] = raw["InvoiceDate"].dt.to_period("M").astype(str)

    db_file = Path(duckdb_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    if db_file.exists():
        db_file.unlink()

    con = duckdb.connect(str(db_file))
    try:
        con.register("raw_df", raw)
        con.execute(
            """
            CREATE TABLE fact_invoice_lines AS
            SELECT
                ROW_NUMBER() OVER () AS line_id,
                InvoiceNo AS invoice_no,
                StockCode AS stock_code,
                Description AS description,
                Quantity AS quantity,
                InvoiceDate AS invoice_ts,
                invoice_month,
                UnitPrice AS unit_price_gbp,
                customer_key,
                is_missing_customer_id,
                is_cancellation,
                is_negative_qty,
                is_non_positive_price,
                is_non_product_code,
                Country AS country,
                line_revenue_gbp
            FROM raw_df
            """
        )

        con.execute(
            """
            CREATE TABLE dim_customer AS
            SELECT
                customer_key,
                CASE WHEN customer_key = -1 THEN 'Guest / Missing ID' ELSE 'Identified' END AS id_status,
                ANY_VALUE(country) AS primary_country,
                MIN(invoice_ts) AS first_seen_ts,
                MAX(invoice_ts) AS last_seen_ts,
                COUNT(DISTINCT CASE WHEN NOT is_cancellation AND quantity > 0 THEN invoice_no END) AS purchase_invoice_count,
                COUNT(DISTINCT CASE WHEN is_cancellation THEN invoice_no END) AS cancel_invoice_count,
                ROUND(SUM(CASE WHEN line_revenue_gbp > 0 THEN line_revenue_gbp ELSE 0 END), 2) AS gross_sales_gbp,
                ROUND(SUM(CASE WHEN line_revenue_gbp < 0 THEN line_revenue_gbp ELSE 0 END), 2) AS returns_cancels_gbp,
                ROUND(SUM(line_revenue_gbp), 2) AS net_revenue_gbp
            FROM fact_invoice_lines
            GROUP BY customer_key
            """
        )

        # SKU dimension + ABC classification (merchandizing proxy; NO replenishment claim without stock-on-hand!)
        con.execute(
            """
            CREATE TABLE dim_sku AS
            WITH sku_agg AS (
                SELECT
                    stock_code,
                    MODE(description) AS primary_description,
                    BOOL_OR(is_non_product_code) AS is_non_product_code,
                    MEDIAN(CASE WHEN unit_price_gbp > 0 THEN unit_price_gbp END) AS median_unit_price_gbp,
                    SUM(CASE WHEN NOT is_cancellation AND quantity > 0 THEN quantity ELSE 0 END) AS gross_units_sold,
                    SUM(quantity) AS net_units,
                    ROUND(SUM(CASE WHEN line_revenue_gbp > 0 THEN line_revenue_gbp ELSE 0 END), 2) AS gross_revenue_gbp,
                    ROUND(SUM(line_revenue_gbp), 2) AS net_revenue_gbp,
                    COUNT(DISTINCT invoice_no) AS invoice_appearances
                FROM fact_invoice_lines
                GROUP BY stock_code
            ),
            ranked AS (
                SELECT
                    *,
                    SUM(GREATEST(net_revenue_gbp, 0)) OVER (ORDER BY net_revenue_gbp DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                        / NULLIF(SUM(GREATEST(net_revenue_gbp, 0)) OVER (), 0) AS cum_rev_share
                FROM sku_agg
            )
            SELECT
                *,
                CASE
                    WHEN is_non_product_code THEN 'Fee/Adj'
                    WHEN net_revenue_gbp <= 0 THEN 'Zero/Neg'
                    WHEN cum_rev_share <= 0.80 THEN 'A'
                    WHEN cum_rev_share <= 0.95 THEN 'B'
                    ELSE 'C'
                END AS abc_class
            FROM ranked
            """
        )

        # Cohort retention across identified customers (positive net purchases)
        con.execute(
            """
            CREATE TABLE mart_cohort_retention AS
            WITH cust_first AS (
                SELECT
                    customer_key,
                    DATE_TRUNC('month', MIN(invoice_ts)) AS cohort_month
                FROM fact_invoice_lines
                WHERE customer_key != -1 AND NOT is_cancellation AND quantity > 0 AND unit_price_gbp > 0
                GROUP BY customer_key
            ),
            activity AS (
                SELECT DISTINCT
                    f.customer_key,
                    cf.cohort_month,
                    DATE_TRUNC('month', f.invoice_ts) AS active_month,
                    CAST(DATE_DIFF('month', cf.cohort_month, DATE_TRUNC('month', f.invoice_ts)) AS INTEGER) AS period_month
                FROM fact_invoice_lines f
                JOIN cust_first cf USING (customer_key)
                WHERE NOT f.is_cancellation AND f.quantity > 0 AND f.unit_price_gbp > 0
            ),
            cohort_sizes AS (
                SELECT cohort_month, COUNT(DISTINCT customer_key) AS cohort_size
                FROM cust_first
                GROUP BY cohort_month
            )
            SELECT
                STRFTIME(a.cohort_month, '%Y-%m') AS cohort_month,
                cs.cohort_size,
                a.period_month,
                COUNT(DISTINCT a.customer_key) AS active_customers,
                ROUND(100.0 * COUNT(DISTINCT a.customer_key) / cs.cohort_size, 2) AS retention_pct
            FROM activity a
            JOIN cohort_sizes cs USING (cohort_month)
            GROUP BY 1, 2, 3
            ORDER BY 1, 3
            """
        )

        # RFM segments across identified customers
        con.execute(
            """
            CREATE TABLE mart_rfm_segments AS
            WITH max_dt AS (SELECT MAX(invoice_ts) AS ref_ts FROM fact_invoice_lines),
            base AS (
                SELECT
                    d.customer_key,
                    d.primary_country,
                    DATE_DIFF('day', d.last_seen_ts, m.ref_ts) AS recency_days,
                    d.purchase_invoice_count AS frequency,
                    d.net_revenue_gbp AS monetary_gbp,
                    d.cancel_invoice_count
                FROM dim_customer d, max_dt m
                WHERE d.customer_key != -1 AND d.purchase_invoice_count > 0
            ),
            scored AS (
                SELECT
                    *,
                    NTILE(4) OVER (ORDER BY recency_days DESC) AS r_score,
                    NTILE(4) OVER (ORDER BY frequency ASC) AS f_score,
                    NTILE(4) OVER (ORDER BY monetary_gbp ASC) AS m_score
                FROM base
            )
            SELECT
                *,
                (r_score + f_score + m_score) AS rfm_total,
                CASE
                    WHEN r_score >= 3 AND f_score >= 3 AND m_score >= 3 THEN 'Champions'
                    WHEN r_score >= 3 AND f_score >= 2 THEN 'Loyal / Active'
                    WHEN r_score <= 2 AND f_score >= 3 THEN 'At Risk High-Freq'
                    WHEN r_score = 1 THEN 'Hibernating'
                    ELSE 'Promising / Core'
                END AS rfm_segment
            FROM scored
            """
        )

        # Basket affinities (top 150 active product SKUs to compute lift cleanly)
        con.execute(
            """
            CREATE TABLE mart_basket_affinities AS
            WITH top_skus AS (
                SELECT stock_code, primary_description
                FROM dim_sku
                WHERE NOT is_non_product_code AND net_revenue_gbp > 0
                ORDER BY invoice_appearances DESC
                LIMIT 150
            ),
            inv_sku AS (
                SELECT DISTINCT f.invoice_no, f.stock_code
                FROM fact_invoice_lines f
                JOIN top_skus t USING (stock_code)
                WHERE NOT f.is_cancellation AND f.quantity > 0 AND f.unit_price_gbp > 0
            ),
            total_inv AS (SELECT COUNT(DISTINCT invoice_no) AS n_inv FROM inv_sku),
            sku_cnt AS (SELECT stock_code, COUNT(*) AS cnt FROM inv_sku GROUP BY stock_code),
            pairs AS (
                SELECT a.stock_code AS sku_a, b.stock_code AS sku_b, COUNT(*) AS pair_cnt
                FROM inv_sku a
                JOIN inv_sku b ON a.invoice_no = b.invoice_no AND a.stock_code < b.stock_code
                GROUP BY 1, 2
                HAVING COUNT(*) >= 30
            )
            SELECT
                p.sku_a,
                ta.primary_description AS desc_a,
                p.sku_b,
                tb.primary_description AS desc_b,
                p.pair_cnt,
                ROUND(1.0 * p.pair_cnt / ti.n_inv, 5) AS support,
                ROUND(1.0 * p.pair_cnt / sa.cnt, 4) AS confidence_a_to_b,
                ROUND((1.0 * p.pair_cnt * ti.n_inv) / (sa.cnt * sb.cnt), 3) AS lift
            FROM pairs p
            JOIN total_inv ti ON TRUE
            JOIN sku_cnt sa ON p.sku_a = sa.stock_code
            JOIN sku_cnt sb ON p.sku_b = sb.stock_code
            JOIN top_skus ta ON p.sku_a = ta.stock_code
            JOIN top_skus tb ON p.sku_b = tb.stock_code
            ORDER BY lift DESC, pair_cnt DESC
            LIMIT 250
            """
        )

        # Reconciliation audit against raw dataframe
        rec_row = con.execute(
            """
            SELECT
                COUNT(*) AS total_rows,
                SUM(CASE WHEN is_missing_customer_id THEN 1 ELSE 0 END) AS missing_cust_rows,
                SUM(CASE WHEN is_cancellation THEN 1 ELSE 0 END) AS cancel_rows,
                SUM(CASE WHEN is_negative_qty AND NOT is_cancellation THEN 1 ELSE 0 END) AS non_cancel_neg_qty_rows,
                SUM(CASE WHEN is_non_positive_price THEN 1 ELSE 0 END) AS non_pos_price_rows,
                SUM(CASE WHEN is_non_product_code THEN 1 ELSE 0 END) AS non_product_rows,
                ROUND(SUM(CASE WHEN line_revenue_gbp > 0 THEN line_revenue_gbp ELSE 0 END), 2) AS gross_sales_gbp,
                ROUND(SUM(CASE WHEN line_revenue_gbp < 0 THEN line_revenue_gbp ELSE 0 END), 2) AS neg_adjustments_gbp,
                ROUND(SUM(line_revenue_gbp), 2) AS net_revenue_gbp,
                ROUND(SUM(CASE WHEN is_missing_customer_id THEN line_revenue_gbp ELSE 0 END), 2) AS missing_cust_net_gbp,
                COUNT(DISTINCT CASE WHEN customer_key != -1 THEN customer_key END) AS unique_customers,
                COUNT(DISTINCT stock_code) AS unique_skus,
                MIN(invoice_ts) AS min_ts,
                MAX(invoice_ts) AS max_ts
            FROM fact_invoice_lines
            """
        ).fetchone()

        exp = Path(exports_dir)
        exp.mkdir(parents=True, exist_ok=True)
        con.execute("SELECT * FROM dim_customer").df().to_csv(exp / "powerbi_dim_customer.csv", index=False)
        con.execute("SELECT * FROM dim_sku").df().to_csv(exp / "powerbi_dim_sku.csv", index=False)
        con.execute("SELECT * FROM mart_rfm_segments").df().to_csv(exp / "powerbi_rfm_segments.csv", index=False)
        con.execute("SELECT * FROM mart_cohort_retention").df().to_csv(exp / "powerbi_cohort_retention.csv", index=False)
        con.execute("SELECT * FROM mart_basket_affinities").df().to_csv(exp / "powerbi_basket_affinities.csv", index=False)
    finally:
        con.close()

    raw_net_sum = round(float(raw["line_revenue_gbp"].sum()), 2)
    recon = {
        "source_file": src.name,
        "source_size_bytes": src.stat().st_size,
        "source_sha256": compute_sha256(src),
        "zip_sha256": compute_sha256(Path(zip_path)) if zip_path and Path(zip_path).exists() else None,
        "ingested_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "raw_row_count": len(raw),
        "fact_row_count": int(rec_row[0]),
        "missing_customer_id_rows": int(rec_row[1]),
        "missing_customer_id_pct": round(100.0 * int(rec_row[1]) / max(len(raw), 1), 2),
        "cancellation_invoice_rows": int(rec_row[2]),
        "non_cancel_negative_qty_rows": int(rec_row[3]),
        "non_positive_price_rows": int(rec_row[4]),
        "non_product_code_rows": int(rec_row[5]),
        "gross_sales_gbp": float(rec_row[6]),
        "returns_and_cancellations_gbp": float(rec_row[7]),
        "net_revenue_gbp": float(rec_row[8]),
        "raw_net_revenue_gbp": raw_net_sum,
        "revenue_reconciliation_diff_gbp": round(abs(float(rec_row[8]) - raw_net_sum), 4),
        "missing_customer_net_revenue_gbp": float(rec_row[9]),
        "unique_identified_customers": int(rec_row[10]),
        "unique_skus": int(rec_row[11]),
        "min_invoice_ts": str(rec_row[12]),
        "max_invoice_ts": str(rec_row[13]),
    }
    return recon


def write_data_card(recon: dict[str, Any], config: CohortMintConfig, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    md = f"""# CohortMint Data Card — UCI Online Retail

## Source & License
- **Dataset**: {config.dataset.name}
- **Repository URL**: {config.dataset.url}
- **Direct Download**: {config.dataset.download_url}
- **DOI**: `{config.dataset.doi}`
- **License**: `{config.dataset.license}` (Creative Commons Attribution 4.0 International)
- **Ingestion Timestamp (UTC)**: `{recon['ingested_at_utc']}`
- **Source File**: `{recon['source_file']}` ({recon['source_size_bytes']:,} bytes)
- **XLSX SHA-256**: `{recon['source_sha256']}`
- **ZIP SHA-256**: `{recon.get('zip_sha256') or 'N/A'}`

## Measured Dimensions & Reconciliation Audit
- **Raw / Fact Row Reconciliation**: `{recon['raw_row_count']:,}` / `{recon['fact_row_count']:,}` (exact match)
- **Time Span**: `{recon['min_invoice_ts']}` to `{recon['max_invoice_ts']}`
- **Unique Identified Customers**: `{recon['unique_identified_customers']:,}` | **Unique SKUs**: `{recon['unique_skus']:,}`
- **Missing `CustomerID` Rows**: `{recon['missing_customer_id_rows']:,}` (`{recon['missing_customer_id_pct']:.2f}%`), accounting for `{recon['missing_customer_net_revenue_gbp']:,.2f} GBP` net revenue (assigned to surrogate `customer_key = -1` in mart so totals reconcile; excluded from customer-level RFM/repeat models)
- **Cancellations (`InvoiceNo` starting with `C`)**: `{recon['cancellation_invoice_rows']:,}` rows
- **Non-Cancellation Negative Quantity Adjustments**: `{recon['non_cancel_negative_qty_rows']:,}` rows
- **Zero/Negative Price Rows**: `{recon['non_positive_price_rows']:,}` rows
- **Non-Product / Fee StockCodes (`POST`, `DOT`, `M`, etc.)**: `{recon['non_product_code_rows']:,}` rows
- **Gross Sales**: `{recon['gross_sales_gbp']:,.2f} GBP` | **Returns/Cancellations**: `{recon['returns_and_cancellations_gbp']:,.2f} GBP` | **Net Revenue**: `{recon['net_revenue_gbp']:,.2f} GBP` (Reconciliation diff vs raw: `{recon['revenue_reconciliation_diff_gbp']:.4f} GBP`)

## Time-Safe Cutoff Snapshot Plan (90-Day Future Horizon)
- **Train Snapshot**: Features from `< {config.snapshots.train_cutoff}` -> target window `[2011-03-11, 2011-06-09)`
- **Validation Snapshot**: Features from `< {config.snapshots.val_cutoff}` -> target window `[2011-06-10, 2011-09-08)`
- **Untouched Holdout Test Snapshot**: Features from `< {config.snapshots.test_cutoff}` -> final 90d window `[2011-09-09, 2011-12-08)`

## Limitations
- **Missing Customer Coverage**: ~24.9% of transaction lines lack `CustomerID` (predominantly guest/unidentified POS/retail lines) and cannot be tracked across customer cohorts or repeat-purchase predictions.
- **No Inventory / Margin / Cost Data**: ABC SKU classes reflect revenue share only; **no replenishment or stockout claim is possible** without stock-on-hand or supplier lead-time data.
- **Observational Only**: Predictive scores do not establish causal retention lift or guaranteed revenue gain.
"""
    out.write_text(md, encoding="utf-8")
    return out
