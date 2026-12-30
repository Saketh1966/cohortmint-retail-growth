"""Time-safe customer snapshot builder, repeat-purchase classifiers, and 90-day net-spend regressors."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from source.cohortmint.config import CohortMintConfig

SNAPSHOT_FEATURES = [
    "recency_days",
    "tenure_days",
    "hist_frequency",
    "hist_cancel_count",
    "hist_net_spend_gbp",
    "hist_gross_spend_gbp",
    "hist_return_gbp",
    "hist_avg_order_value_gbp",
    "hist_unique_skus",
    "prior_90d_frequency",
    "prior_90d_net_spend_gbp",
    "prior_30d_net_spend_gbp",
    "return_rate_ratio",
]


def build_time_safe_snapshot(
    duckdb_path: str | Path,
    cutoff_iso: str,
    horizon_days: int = 90,
) -> pd.DataFrame:
    """Construct customer snapshot strictly from < cutoff_iso and targets from [cutoff_iso, cutoff_iso + horizon_days)."""
    cutoff_dt = datetime.fromisoformat(cutoff_iso)
    end_dt = cutoff_dt + timedelta(days=horizon_days)
    p90_dt = cutoff_dt - timedelta(days=90)
    p30_dt = cutoff_dt - timedelta(days=30)

    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        df = con.execute(
            """
            WITH hist AS (
                SELECT
                    customer_key,
                    ANY_VALUE(country) AS primary_country,
                    MIN(CASE WHEN NOT is_cancellation AND quantity > 0 THEN invoice_ts END) AS first_purchase_ts,
                    MAX(CASE WHEN NOT is_cancellation AND quantity > 0 THEN invoice_ts END) AS last_purchase_ts,
                    COUNT(DISTINCT CASE WHEN NOT is_cancellation AND quantity > 0 THEN invoice_no END) AS hist_frequency,
                    COUNT(DISTINCT CASE WHEN is_cancellation THEN invoice_no END) AS hist_cancel_count,
                    SUM(line_revenue_gbp) AS hist_net_spend_gbp,
                    SUM(CASE WHEN line_revenue_gbp > 0 THEN line_revenue_gbp ELSE 0 END) AS hist_gross_spend_gbp,
                    SUM(CASE WHEN line_revenue_gbp < 0 THEN ABS(line_revenue_gbp) ELSE 0 END) AS hist_return_gbp,
                    COUNT(DISTINCT CASE WHEN NOT is_cancellation AND quantity > 0 THEN stock_code END) AS hist_unique_skus,
                    COUNT(DISTINCT CASE WHEN invoice_ts >= ? AND NOT is_cancellation AND quantity > 0 THEN invoice_no END) AS prior_90d_frequency,
                    SUM(CASE WHEN invoice_ts >= ? THEN line_revenue_gbp ELSE 0 END) AS prior_90d_net_spend_gbp,
                    SUM(CASE WHEN invoice_ts >= ? THEN line_revenue_gbp ELSE 0 END) AS prior_30d_net_spend_gbp
                FROM fact_invoice_lines
                WHERE customer_key != -1 AND invoice_ts < ?
                GROUP BY customer_key
                HAVING COUNT(DISTINCT CASE WHEN NOT is_cancellation AND quantity > 0 THEN invoice_no END) >= 1
            ),
            fut AS (
                SELECT
                    customer_key,
                    MAX(CASE WHEN NOT is_cancellation AND quantity > 0 THEN 1 ELSE 0 END) AS target_repeat_90d,
                    SUM(line_revenue_gbp) AS target_net_spend_90d
                FROM fact_invoice_lines
                WHERE customer_key != -1 AND invoice_ts >= ? AND invoice_ts < ?
                GROUP BY customer_key
            ),
            ranked AS (
                SELECT
                    h.*,
                    CAST(DATE_DIFF('second', h.last_purchase_ts, ?) AS DOUBLE) / 86400.0 AS recency_days,
                    CAST(DATE_DIFF('second', h.first_purchase_ts, ?) AS DOUBLE) / 86400.0 AS tenure_days,
                    h.hist_gross_spend_gbp / GREATEST(h.hist_frequency, 1) AS hist_avg_order_value_gbp,
                    h.hist_return_gbp / GREATEST(h.hist_gross_spend_gbp, 1.0) AS return_rate_ratio,
                    NTILE(4) OVER (ORDER BY DATE_DIFF('second', h.last_purchase_ts, ?) DESC) AS r_q,
                    NTILE(4) OVER (ORDER BY h.hist_frequency ASC) AS f_q,
                    NTILE(4) OVER (ORDER BY h.hist_net_spend_gbp ASC) AS m_q,
                    COALESCE(f.target_repeat_90d, 0) AS target_repeat_90d,
                    COALESCE(f.target_net_spend_90d, 0.0) AS target_net_spend_90d
                FROM hist h
                LEFT JOIN fut f USING (customer_key)
            )
            SELECT
                *,
                CASE
                    WHEN r_q >= 3 AND f_q >= 3 AND m_q >= 3 THEN 'Champions'
                    WHEN r_q >= 3 AND f_q >= 2 THEN 'Loyal / Active'
                    WHEN r_q <= 2 AND f_q >= 3 THEN 'At Risk High-Freq'
                    WHEN r_q = 1 THEN 'Hibernating'
                    ELSE 'Promising / Core'
                END AS hist_rfm_segment
            FROM ranked
            ORDER BY customer_key
            """,
            [p90_dt, p90_dt, p30_dt, cutoff_dt, cutoff_dt, end_dt, cutoff_dt, cutoff_dt, cutoff_dt],
        ).df()
    finally:
        con.close()
    return df


def _precision_at_top_k(y_true: np.ndarray, scores: np.ndarray, frac: float = 0.20) -> float:
    k = max(round(len(y_true) * frac), 1)
    top_idx = np.argsort(scores)[::-1][:k]
    return round(float(np.mean(y_true[top_idx])), 4)


def _compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = max(float(np.sum(np.abs(y_true))), 1e-6)
    return round(100.0 * float(np.sum(np.abs(y_true - y_pred))) / denom, 2)


def train_and_evaluate_cohort_models(
    duckdb_path: str | Path,
    config: CohortMintConfig,
    checkpoint_dir: str | Path,
    reports_dir: str | Path,
) -> dict[str, Any]:
    """Train on train_cutoff snapshot, check val_cutoff, and evaluate untouched test_cutoff."""
    h = config.snapshots.horizon_days
    tr_df = build_time_safe_snapshot(duckdb_path, config.snapshots.train_cutoff, h)
    va_df = build_time_safe_snapshot(duckdb_path, config.snapshots.val_cutoff, h)
    te_df = build_time_safe_snapshot(duckdb_path, config.snapshots.test_cutoff, h)

    X_tr = tr_df[SNAPSHOT_FEATURES]
    y_tr_cls = tr_df["target_repeat_90d"].astype(int).to_numpy()
    y_tr_reg = tr_df["target_net_spend_90d"].astype(float).to_numpy()

    X_te = te_df[SNAPSHOT_FEATURES]
    y_te_cls = te_df["target_repeat_90d"].astype(int).to_numpy()
    y_te_reg = te_df["target_net_spend_90d"].astype(float).to_numpy()

    seed = config.seed
    clf_cfg = config.modeling.get("lgbm_clf", {})
    reg_cfg = config.modeling.get("lgbm_reg", {})
    top_frac = float(config.modeling.get("top_k_fraction", 0.20))

    # Classification models (90-day repeat purchase)
    cls_models = {
        "historical_rate": DummyClassifier(strategy="prior").fit(X_tr, y_tr_cls),
        "logistic": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]).fit(X_tr, y_tr_cls),
        "lightgbm_clf": LGBMClassifier(
            n_estimators=int(clf_cfg.get("n_estimators", 200)),
            learning_rate=float(clf_cfg.get("learning_rate", 0.05)),
            num_leaves=int(clf_cfg.get("num_leaves", 31)),
            subsample=float(clf_cfg.get("subsample", 0.85)),
            random_state=seed,
            verbose=-1,
        ).fit(X_tr, y_tr_cls),
    }

    # Regression models (90-day net spending GBP)
    reg_models = {
        "historical_mean": DummyRegressor(strategy="mean").fit(X_tr, y_tr_reg),
        "ridge": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=10.0, random_state=seed)),
        ]).fit(X_tr, y_tr_reg),
        "lightgbm_reg": LGBMRegressor(
            objective="regression_l1",
            n_estimators=int(reg_cfg.get("n_estimators", 200)),
            learning_rate=float(reg_cfg.get("learning_rate", 0.05)),
            num_leaves=int(reg_cfg.get("num_leaves", 31)),
            subsample=float(reg_cfg.get("subsample", 0.85)),
            random_state=seed,
            verbose=-1,
        ).fit(X_tr, y_tr_reg),
    }

    # Evaluate Repeat Purchase on untouched Test snapshot
    cls_scores: dict[str, np.ndarray] = {
        "recency_rule": (1.0 / (1.0 + te_df["recency_days"].clip(lower=0.0).to_numpy() / 30.0)),
    }
    for name, mod in cls_models.items():
        cls_scores[name] = mod.predict_proba(X_te)[:, 1]

    cls_results: dict[str, Any] = {}
    for name, probs in cls_scores.items():
        cls_results[name] = {
            "test_n": len(y_te_cls),
            "repeat_rate": round(float(np.mean(y_te_cls)), 4),
            "pr_auc": round(float(average_precision_score(y_te_cls, probs)), 4),
            "roc_auc": round(float(roc_auc_score(y_te_cls, probs)), 4),
            "precision_at_top20pct": _precision_at_top_k(y_te_cls, probs, top_frac),
            "brier": round(float(brier_score_loss(y_te_cls, probs)), 4),
        }

    # Evaluate Net Spend GBP on untouched Test snapshot
    reg_preds: dict[str, np.ndarray] = {
        "persistence_prior90d": te_df["prior_90d_net_spend_gbp"].to_numpy(dtype=float),
    }
    for name, mod in reg_models.items():
        reg_preds[name] = mod.predict(X_te)

    reg_results: dict[str, Any] = {}
    for name, preds in reg_preds.items():
        reg_results[name] = {
            "test_n": len(y_te_reg),
            "mean_actual_spend_gbp": round(float(np.mean(y_te_reg)), 2),
            "mae_gbp": round(float(mean_absolute_error(y_te_reg, preds)), 2),
            "wape_pct": _compute_wape(y_te_reg, preds),
        }

    # Out-of-time segment breakdown on untouched test snapshot (LightGBM)
    te_out = te_df.copy()
    te_out["pred_repeat_prob_lgbm"] = cls_scores["lightgbm_clf"]
    te_out["pred_spend_90d_gbp_lgbm"] = reg_preds["lightgbm_reg"]
    segment_eval = []
    for seg, grp in te_out.groupby("hist_rfm_segment", sort=True):
        yg = grp["target_repeat_90d"].astype(int).to_numpy()
        pg = grp["pred_repeat_prob_lgbm"].to_numpy()
        ys = grp["target_net_spend_90d"].astype(float).to_numpy()
        ps = grp["pred_spend_90d_gbp_lgbm"].to_numpy()
        segment_eval.append({
            "segment": str(seg),
            "n_customers": len(grp),
            "actual_repeat_rate": round(float(np.mean(yg)), 4),
            "pr_auc": round(float(average_precision_score(yg, pg)), 4) if yg.sum() > 0 else None,
            "actual_mean_spend_gbp": round(float(np.mean(ys)), 2),
            "pred_mean_spend_gbp": round(float(np.mean(ps)), 2),
            "mae_gbp": round(float(mean_absolute_error(ys, ps)), 2),
            "wape_pct": _compute_wape(ys, ps),
        })

    ckpt = Path(checkpoint_dir)
    ckpt.mkdir(parents=True, exist_ok=True)
    joblib.dump({"cls_models": cls_models, "reg_models": reg_models, "features": SNAPSHOT_FEATURES}, ckpt / "cohort_bundle.joblib")
    te_out.to_parquet(ckpt / "test_scored_customers.parquet", index=False)

    rep_dir = Path(reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "project": "CohortMint",
        "snapshot_counts": {
            "train": {"cutoff": config.snapshots.train_cutoff, "n": len(tr_df), "repeat_rate": round(float(np.mean(y_tr_cls)), 4)},
            "validation": {"cutoff": config.snapshots.val_cutoff, "n": len(va_df), "repeat_rate": round(float(va_df["target_repeat_90d"].mean()), 4)},
            "untouched_test": {"cutoff": config.snapshots.test_cutoff, "n": len(te_df), "repeat_rate": round(float(np.mean(y_te_cls)), 4)},
        },
        "repeat_purchase_90d": cls_results,
        "net_spend_90d_gbp": reg_results,
        "out_of_time_by_segment": segment_eval,
        "observational_disclaimer": "Out-of-time observational predictions only; no causal retention or inventory replenishment claim.",
    }
    (rep_dir / "benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    cls_rows = "\n".join(
        f"| `{k}` | {v['pr_auc']:.4f} | {v['roc_auc']:.4f} | {v['precision_at_top20pct']:.4f} | {v['brier']:.4f} |"
        for k, v in cls_results.items()
    )
    reg_rows = "\n".join(
        f"| `{k}` | {v['mae_gbp']:,.2f} GBP | {v['wape_pct']:.2f}% |"
        for k, v in reg_results.items()
    )
    seg_rows = "\n".join(
        f"| `{s['segment']}` | {s['n_customers']:,} | {s['actual_repeat_rate']*100:.1f}% | {s['pr_auc']} | {s['actual_mean_spend_gbp']:,.2f} GBP | {s['mae_gbp']:,.2f} GBP | {s['wape_pct']:.1f}% |"
        for s in segment_eval
    )
    md = f"""# CohortMint Out-of-Time Benchmark Report (90-Day Horizon)

- **Train Snapshot (`< {config.snapshots.train_cutoff}`)**: `N = {len(tr_df):,}` active customers (`{np.mean(y_tr_cls)*100:.2f}%` 90-day repeat)
- **Validation Snapshot (`< {config.snapshots.val_cutoff}`)**: `N = {len(va_df):,}` active customers (`{va_df['target_repeat_90d'].mean()*100:.2f}%` 90-day repeat)
- **Untouched Holdout Test (`< {config.snapshots.test_cutoff}`)**: `N = {len(te_df):,}` active customers (`{np.mean(y_te_cls)*100:.2f}%` 90-day repeat; future target `[2011-09-09, 2011-12-08)`)

## 90-Day Repeat Purchase Prediction (Untouched Test N={len(te_df):,})
| Model / Baseline | PR-AUC | ROC-AUC | Precision@Top20% | Brier |
| --- | ---: | ---: | ---: | ---: |
{cls_rows}

## 90-Day Net Spending Prediction (Untouched Test N={len(te_df):,})
| Model / Baseline | MAE (GBP) | WAPE (%) |
| --- | ---: | ---: |
{reg_rows}

## Out-of-Time Performance by Historical RFM Segment (LightGBM)
| Historical RFM Segment | Customers | Actual Repeat | PR-AUC | Mean Actual 90d Spend | MAE (GBP) | WAPE (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{seg_rows}

> [!NOTE]
> These scores measure observational out-of-time forecast performance across identified customers only (~75% of raw lines; 24.9% guest rows lack CustomerID). Do not infer causal marketing lift or inventory replenishment without cost/stock data.
"""
    (rep_dir / "benchmark.md").write_text(md, encoding="utf-8")
    return summary
