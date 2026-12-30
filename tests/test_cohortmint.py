"""Unit, cancellation/missing-ID reconciliation, time-safe leakage, and Streamlit AppTest suite for CohortMint."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from source.cohortmint.config import load_config
from source.cohortmint.exports import export_growth_excel_pack
from source.cohortmint.mart import build_retail_mart
from source.cohortmint.modeling import build_time_safe_snapshot, train_and_evaluate_cohort_models
from source.cohortmint.storage import DecisionNotesStorage


def _make_sample_retail_csv(path: Path) -> Path:
    rows = []
    base = datetime(2011, 1, 5, 10, 0)
    # Create 40 customers across Jan..Nov 2011, including cancellations, negative qty, and missing CustomerID
    for cid in range(1001, 1041):
        # Train period purchase (< 2011-03-11)
        rows.append({
            "InvoiceNo": f"540{cid}",
            "StockCode": "85123A",
            "Description": "WHITE HANGING HEART",
            "Quantity": 4,
            "InvoiceDate": (base + timedelta(days=cid % 25)).strftime("%Y-%m-%d %H:%M:%S"),
            "UnitPrice": 5.0,
            "CustomerID": cid,
            "Country": "United Kingdom",
        })
        rows.append({
            "InvoiceNo": f"540{cid}",
            "StockCode": "22423",
            "Description": "REGENCY CAKESTAND",
            "Quantity": 2,
            "InvoiceDate": (base + timedelta(days=cid % 25)).strftime("%Y-%m-%d %H:%M:%S"),
            "UnitPrice": 12.0,
            "CustomerID": cid,
            "Country": "United Kingdom",
        })
        # Half of customers repeat in train target window (2011-03-15..2011-05-20)
        if cid % 2 == 0:
            rows.append({
                "InvoiceNo": f"550{cid}",
                "StockCode": "85123A",
                "Description": "WHITE HANGING HEART",
                "Quantity": 3,
                "InvoiceDate": "2011-04-15 11:00:00",
                "UnitPrice": 5.0,
                "CustomerID": cid,
                "Country": "United Kingdom",
            })
        # Cancellation on one customer
        if cid == 1002:
            rows.append({
                "InvoiceNo": f"C550{cid}",
                "StockCode": "85123A",
                "Description": "WHITE HANGING HEART",
                "Quantity": -1,
                "InvoiceDate": "2011-04-16 09:00:00",
                "UnitPrice": 5.0,
                "CustomerID": cid,
                "Country": "United Kingdom",
            })
        # Test target window (2011-09-15..2011-11-20)
        if cid % 3 == 0:
            rows.append({
                "InvoiceNo": f"570{cid}",
                "StockCode": "22423",
                "Description": "REGENCY CAKESTAND",
                "Quantity": 5,
                "InvoiceDate": "2011-10-12 14:00:00",
                "UnitPrice": 12.0,
                "CustomerID": cid,
                "Country": "United Kingdom",
            })

    # Missing CustomerID guest transaction + non-product POST fee
    rows.append({
        "InvoiceNo": "560999",
        "StockCode": "POST",
        "Description": "POSTAGE",
        "Quantity": 1,
        "InvoiceDate": "2011-07-01 12:00:00",
        "UnitPrice": 15.0,
        "CustomerID": None,
        "Country": "United Kingdom",
    })
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_mart_rejects_missing_columns(tmp_path: Path) -> None:
    cfg = load_config()
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"InvoiceNo": ["540001"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        build_retail_mart(bad, tmp_path / "cm.duckdb", tmp_path / "exp", cfg)


def test_cancellations_missing_ids_reconciliation_and_no_future_leakage(tmp_path: Path) -> None:
    cfg = load_config()
    csv_path = _make_sample_retail_csv(tmp_path / "retail.csv")
    duck_path = tmp_path / "cm.duckdb"
    recon = build_retail_mart(csv_path, duck_path, tmp_path / "exp", cfg)

    assert recon["cancellation_invoice_rows"] == 1
    assert recon["missing_customer_id_rows"] == 1
    assert recon["non_product_code_rows"] == 1
    assert recon["revenue_reconciliation_diff_gbp"] == 0.0

    # Time-safe snapshot before 2011-03-11 must NOT see cancellation on 2011-04-16 or target spend on 2011-04-15
    snap = build_time_safe_snapshot(duck_path, "2011-03-11T00:00:00", horizon_days=90)
    c1002 = snap[snap["customer_key"] == 1002].iloc[0]
    assert int(c1002["hist_cancel_count"]) == 0
    assert float(c1002["hist_net_spend_gbp"]) == pytest.approx(44.0)  # 4*5 + 2*12
    assert int(c1002["target_repeat_90d"]) == 1
    assert float(c1002["target_net_spend_90d"]) == pytest.approx(10.0)  # 3*5 - 1*5 cancel


def test_end_to_end_training_excel_notes_and_streamlit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config()
    csv_path = _make_sample_retail_csv(tmp_path / "retail_e2e.csv")
    duck_path = tmp_path / "cm.duckdb"
    exp_dir = tmp_path / "exports"
    ckpt_dir = tmp_path / "ckpt"
    rep_dir = tmp_path / "reports"
    notes_db = tmp_path / "notes.db"

    build_retail_mart(csv_path, duck_path, exp_dir, cfg)
    summary = train_and_evaluate_cohort_models(duck_path, cfg, ckpt_dir, rep_dir)
    assert "lightgbm_clf" in summary["repeat_purchase_90d"]
    assert "persistence_prior90d" in summary["net_spend_90d_gbp"]

    xlsx = export_growth_excel_pack(
        duck_path,
        ckpt_dir / "test_scored_customers.parquet",
        summary,
        exp_dir / "CohortMint_Growth_Pack.xlsx",
    )
    assert xlsx.exists() and xlsx.stat().st_size > 1000

    store = DecisionNotesStorage(notes_db)
    note = store.add_note("rfm_segment", "Champions", "high", "bundle_check", "Verify stock separately", "qa")
    assert note["entity_id"] == "Champions"
    assert len(store.list_notes()) == 1

    # Verify Streamlit dashboard script loads without error via AppTest
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("COHORTMINT_MART_DB", str(duck_path))
    monkeypatch.setenv("COHORTMINT_STATE_DB", str(notes_db))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py"), default_timeout=20)
    at.run()
    assert not at.exception
