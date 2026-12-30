"""Streamlit Retail Growth & Merchandising Workbench for CohortMint."""

from __future__ import annotations

import json
import mimetypes
import os
import sys
from pathlib import Path

if hasattr(mimetypes.MimeTypes, "read_windows_registry"):
    mimetypes.MimeTypes.read_windows_registry = lambda self, strict=True: None

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.cohortmint.storage import DecisionNotesStorage

st.set_page_config(page_title="CohortMint — Retail Growth & Merchandising", layout="wide")

DUCKDB_PATH = Path(os.getenv("COHORTMINT_MART_DB") or (ROOT / "data" / "cohortmint.duckdb"))
NOTES_DB_PATH = Path(os.getenv("COHORTMINT_STATE_DB") or (ROOT / "data" / "cohortmint_notes.db"))
REPORTS_DIR = ROOT / "reports"
EXPORTS_DIR = ROOT / "data" / "exports"
SCORED_PARQUET = ROOT / "artifacts" / "checkpoints" / "test_scored_customers.parquet"


@st.cache_data(ttl=60)
def load_mart_tables(db_path_str: str) -> dict[str, pd.DataFrame]:
    con = duckdb.connect(db_path_str, read_only=True)
    try:
        return {
            "cohort": con.execute("SELECT * FROM mart_cohort_retention").df(),
            "rfm": con.execute("SELECT * FROM mart_rfm_segments").df(),
            "sku": con.execute("SELECT * FROM dim_sku ORDER BY net_revenue_gbp DESC LIMIT 200").df(),
            "abc": con.execute(
                "SELECT abc_class, COUNT(*) AS skus, ROUND(SUM(net_revenue_gbp), 2) AS net_revenue_gbp FROM dim_sku GROUP BY 1 ORDER BY net_revenue_gbp DESC"
            ).df(),
            "affinities": con.execute("SELECT * FROM mart_basket_affinities LIMIT 100").df(),
            "monthly": con.execute(
                """
                SELECT invoice_month,
                       COUNT(*) AS line_items,
                       SUM(CASE WHEN is_cancellation THEN 1 ELSE 0 END) AS cancel_lines,
                       ROUND(SUM(line_revenue_gbp), 2) AS net_revenue_gbp
                FROM fact_invoice_lines
                GROUP BY 1 ORDER BY 1
                """
            ).df(),
        }
    finally:
        con.close()


st.warning(
    "**Observational Analytics Only:** CohortMint uses historical UCI Online Retail invoices (Dec 2010 – Dec 2011). "
    "No causal retention lift or inventory replenishment claims without stock-on-hand and supplier lead-time data."
)
st.title("CohortMint — Retail Growth, Cohort Retention & Merchandising Workbench")

if not DUCKDB_PATH.exists():
    st.error("DuckDB mart not found. Run `python scripts/ingest.py` first.")
    st.stop()

recon = json.loads((REPORTS_DIR / "reconciliation.json").read_text(encoding="utf-8")) if (REPORTS_DIR / "reconciliation.json").exists() else {}
bench = json.loads((REPORTS_DIR / "benchmark.json").read_text(encoding="utf-8")) if (REPORTS_DIR / "benchmark.json").exists() else {}
tables = load_mart_tables(str(DUCKDB_PATH))
notes_store = DecisionNotesStorage(NOTES_DB_PATH)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reconciled Invoice Lines", f"{recon.get('fact_row_count', 0):,}", f"Diff={recon.get('revenue_reconciliation_diff_gbp', 0)} GBP")
c2.metric("Net Revenue (GBP)", f"£{recon.get('net_revenue_gbp', 0):,.0f}", f"Cancels £{recon.get('returns_and_cancellations_gbp', 0):,.0f}")
c3.metric("Missing CustomerID Share", f"{recon.get('missing_customer_id_pct', 0):.2f}%", f"{recon.get('missing_customer_id_rows', 0):,} guest lines")
lgbm_cls = bench.get("repeat_purchase_90d", {}).get("lightgbm_clf", {})
c4.metric("90d Repeat PR-AUC (LightGBM)", f"{lgbm_cls.get('pr_auc', 0):.3f}", f"P@Top20%={lgbm_cls.get('precision_at_top20pct', 0):.3f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Cohorts & RFM",
    "SKU ABC & Affinities",
    "90-Day Forecast Workbench",
    "SQL Drilldown",
    "Decision Notes & Exports",
])

with tab1:
    col_a, col_b = st.columns([1.3, 1])
    with col_a:
        st.subheader("Monthly Cohort Retention Matrix (%)")
        coh = tables["cohort"]
        piv = coh.pivot(index="cohort_month", columns="period_month", values="retention_pct").fillna(0.0)
        fig_coh = px.imshow(piv, text_auto=".0f", aspect="auto", color_continuous_scale="Tealgrn", labels={"color": "Retention %"})
        fig_coh.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_coh, width="stretch")
    with col_b:
        st.subheader("RFM Segment Value Summary")
        rfm_agg = tables["rfm"].groupby("rfm_segment", as_index=False).agg(
            customers=("customer_key", "count"),
            avg_recency_d=("recency_days", "mean"),
            net_revenue_gbp=("monetary_gbp", "sum"),
        ).sort_values("net_revenue_gbp", ascending=False)
        fig_rfm = px.bar(rfm_agg, x="rfm_segment", y="net_revenue_gbp", color="customers", text_auto=".2s")
        fig_rfm.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_rfm, width="stretch")
        st.dataframe(rfm_agg, width="stretch", hide_index=True)

with tab2:
    col_c, col_d = st.columns([1, 1.4])
    with col_c:
        st.subheader("SKU ABC Net Revenue Concentration (No Inventory Data)")
        fig_abc = px.bar(tables["abc"], x="abc_class", y="net_revenue_gbp", color="skus", text_auto=".2s")
        fig_abc.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_abc, width="stretch")
        st.dataframe(tables["abc"], width="stretch", hide_index=True)
    with col_d:
        st.subheader("Top Co-Purchased SKU Basket Affinities (Lift >= 1)")
        st.dataframe(tables["affinities"].head(25), width="stretch", hide_index=True)

with tab3:
    st.subheader("Untouched Holdout Test Snapshot Benchmarks (90-Day Horizon)")
    if bench:
        bc1, bc2 = st.columns(2)
        with bc1:
            st.markdown("**90-Day Repeat Purchase Classification**")
            st.dataframe(pd.DataFrame([{"model": k, **v} for k, v in bench["repeat_purchase_90d"].items()]), hide_index=True, width="stretch")
        with bc2:
            st.markdown("**90-Day Net Spending Regression (GBP)**")
            st.dataframe(pd.DataFrame([{"model": k, **v} for k, v in bench["net_spend_90d_gbp"].items()]), hide_index=True, width="stretch")
        st.markdown("**Out-of-Time Performance by Historical RFM Segment (LightGBM)**")
        st.dataframe(pd.DataFrame(bench["out_of_time_by_segment"]), hide_index=True, width="stretch")
    if SCORED_PARQUET.exists():
        st.subheader("Customer Prioritization Queue (Top Predicted 90-Day Value)")
        scored = pd.read_parquet(SCORED_PARQUET).sort_values("pred_spend_90d_gbp_lgbm", ascending=False)
        top_df = scored[["customer_key", "primary_country", "hist_rfm_segment", "recency_days", "hist_frequency", "hist_net_spend_gbp", "pred_repeat_prob_lgbm", "pred_spend_90d_gbp_lgbm"]].head(100)
        st.dataframe(top_df, hide_index=True, width="stretch")
        st.download_button("Download Top 100 Prioritized Customers (CSV)", data=top_df.to_csv(index=False), file_name="cohortmint_prioritized_customers.csv", mime="text/csv")

with tab4:
    st.subheader("Read-Only DuckDB SQL Drilldown")
    preset_queries = {
        "Monthly Net Revenue & Cancellations": "SELECT invoice_month, COUNT(*) AS lines, SUM(CASE WHEN is_cancellation THEN 1 ELSE 0 END) AS cancels, ROUND(SUM(line_revenue_gbp), 2) AS net_gbp FROM fact_invoice_lines GROUP BY 1 ORDER BY 1",
        "Top 15 Countries by Net Revenue": "SELECT country, COUNT(DISTINCT customer_key) AS customers, ROUND(SUM(line_revenue_gbp), 2) AS net_gbp FROM fact_invoice_lines GROUP BY 1 ORDER BY net_gbp DESC LIMIT 15",
        "Top 20 Class-A SKUs": "SELECT stock_code, primary_description, gross_units_sold, net_revenue_gbp, abc_class FROM dim_sku WHERE abc_class = 'A' ORDER BY net_revenue_gbp DESC LIMIT 20",
    }
    choice = st.selectbox("Preset SQL Analytical Query", list(preset_queries.keys()))
    sql_text = st.text_area("Read-Only SELECT SQL", value=preset_queries[choice], height=90)
    if st.button("Execute Read-Only Query"):
        cleaned = sql_text.strip().upper()
        if not (cleaned.startswith("SELECT") or cleaned.startswith("WITH")):
            st.error("Only read-only SELECT / WITH queries are permitted.")
        else:
            con_ro = duckdb.connect(str(DUCKDB_PATH), read_only=True)
            try:
                res_df = con_ro.execute(sql_text).df()
                st.dataframe(res_df, width="stretch", hide_index=True)
            finally:
                con_ro.close()

with tab5:
    st.subheader("Merchandising & Retention Decision Notes")
    with st.form("note_form"):
        col_f1, col_f2, col_f3 = st.columns(3)
        ent_type = col_f1.selectbox("Entity Type", ["rfm_segment", "sku_bundle", "customer"])
        ent_id = col_f2.text_input("Entity ID", value="Champions")
        prio = col_f3.selectbox("Priority", ["high", "medium", "low"])
        action_tag = st.text_input("Proposed Action Tag", value="bundle_merchandising_review")
        note_body = st.text_area("Decision Note", value="Prioritize Class-A co-purchase bundles; verify stock manually outside CohortMint.")
        if st.form_submit_button("Save Decision Note"):
            notes_store.add_note(ent_type, ent_id, prio, action_tag, note_body, "analyst-ui")
            st.success("Decision note recorded to SQLite.")
    st.dataframe(pd.DataFrame(notes_store.list_notes()), width="stretch", hide_index=True)
    xlsx_path = EXPORTS_DIR / "CohortMint_Growth_Pack.xlsx"
    if xlsx_path.exists():
        st.download_button(
            "Download Multi-Sheet Analyst Excel Pack (.xlsx)",
            data=xlsx_path.read_bytes(),
            file_name="CohortMint_Growth_Pack.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
