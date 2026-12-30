# CV Evidence Report — CohortMint

- **Project Title**: CohortMint — Retail Growth & Merchandising
- **Status**: `COMPLETE`
- **Repository URL**: `https://github.com/Saketh1966/cohortmint-retail-growth` (Private)
- **Implementation Commit Hash**: `b06523daaa0d346208553dd6389f1b3d342add8d`
- **Date**: `2026-12-30`

## 1. Title & One-Line Overview (For CV)
- **Title**: CohortMint — Retail Growth, Cohort Retention & Merchandising Workbench
- **Overview**: End-to-end DuckDB star schema, cancellation/missing-ID reconciliation, cohort retention, RFM segmentation, SKU ABC & basket affinities, time-safe 90-day repeat/spend forecasting, and Streamlit workbench on 541,909 UCI Online Retail rows.

## 2. Candidate One-Line CV Bullets (<= 115 chars each)
1. `Built CohortMint DuckDB star schema on 541,909 Online Retail rows (£9.75M net, £0 diff), RFM, cohorts & SKU ABC.` *(112 chars)*
2. `Evaluated time-safe 90d repeat & spend models (N=3,362): logistic hit 0.800 PR-AUC & 87.2% Top-20% precision.` *(110 chars)*
3. `Shipped Streamlit+Plotly workbench, SQL drilldown, SQLite notes, and Excel/Power BI pack; 3/3 pytest & UI pass.` *(111 chars)*

## 3. Dataset Provenance, License & Sample Counts
- **Dataset**: UCI Online Retail (`https://archive.ics.uci.edu/dataset/352/online+retail`, DOI `10.24432/C5BW33`)
- **License**: `CC BY 4.0` (Creative Commons Attribution 4.0 International)
- **File & Hash**: `Online Retail.xlsx` (`23,715,344` bytes, SHA-256 `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d`; ZIP SHA-256 `f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b`)
- **Actual Sample Counts & Reconciliation** (`reports/reconciliation.json`):
  - Raw / Fact Invoice Lines: `541,909` (`2010-12-01` to `2011-12-09`)
  - Unique Identified Customers: `4,372` | Unique SKUs: `4,070`
  - Missing `CustomerID` Rows: `135,080` (`24.93%`, `1,447,682.12 GBP` net)
  - Cancellations (`C*`): `9,288` rows | Non-cancel negative qty: `1,336` | Non-positive prices: `2,517` | Non-product fee codes: `2,913`
  - Gross Sales: `10,666,684.54 GBP` | Returns/Cancels: `-918,936.61 GBP` | Net Revenue: `9,747,747.93 GBP` (Diff vs raw: `0.0000 GBP`)
- **Observed vs Synthetic Distinction**: All DuckDB marts, cohort matrices, RFM/ABC/basket tables, 90-day forecasts, Excel exports, and Playwright UI verification ran on the **541,909 real UCI records**. Unit tests in `tests/test_cohortmint.py` use seeded synthetic CSV fixtures.

## 4. Human Contribution vs AI-Assisted Development
- **Development Mode**: AI-assisted implementation and verification via Antigravity under user specification (`Saketh1966` build contract). Reproducible locally via `scripts/ingest.py`, `scripts/train.py`, `scripts/benchmark.py`, and `scripts/smoke_e2e.py`.

## 5. Time-Safe Cutoffs & Leakage Controls
- **Train Snapshot (`< 2011-03-11T00:00:00`)**: `N = 1,847` active customers (`55.60%` 90-day repeat) — features computed strictly `< cutoff`, target `[2011-03-11, 2011-06-09)`.
- **Validation Snapshot (`< 2011-06-10T00:00:00`)**: `N = 2,800` active customers (`47.71%` 90-day repeat) — target `[2011-06-10, 2011-09-08)`.
- **Untouched Holdout Test (`< 2011-09-09T00:00:00`)**: `N = 3,362` active customers (`56.69%` 90-day repeat, mean net spend `758.19 GBP`) — final 90-day window `[2011-09-09, 2011-12-08)`.

## 6. Model Architecture, Training & Hardware
- **Hardware**: 16 logical CPUs, 16.42 GB RAM, Python `3.12.1`, DuckDB `2.0.1`, LightGBM `4.7.0`, scikit-learn `1.10.0`, `seed=42`.
- **Models (`source/cohortmint/modeling.py`)**:
  - Repeat Purchase: `recency_rule`, `historical_rate` (`DummyClassifier`), `logistic` (`SimpleImputer` + `StandardScaler` + `LogisticRegression`), `lightgbm_clf` (`200` trees, `lr=0.05`, `num_leaves=31`)
  - Net Spend (GBP): `persistence_prior90d`, `historical_mean` (`DummyRegressor`), `ridge` (`alpha=10.0`), `lightgbm_reg` (`objective="regression_l1"`, `200` trees)

## 7. Measured Holdout Metrics (`reports/benchmark.json`, Test N=3,362)
- **90-Day Repeat Purchase**:
  - `historical_rate`: PR-AUC `0.5669`, ROC-AUC `0.5000`, P@Top20% `0.5432`, Brier `0.2456`
  - `recency_rule`: PR-AUC `0.7129`, ROC-AUC `0.6842`, P@Top20% `0.7649`, Brier `0.2731`
  - `logistic`: PR-AUC `0.7999`, ROC-AUC `0.7361`, P@Top20% `0.8720`, Brier `0.2196`
  - `lightgbm_clf`: PR-AUC `0.7512`, ROC-AUC `0.6878`, P@Top20% `0.8348`, Brier `0.2334`
- **90-Day Net Spending (GBP, actual mean `758.19 GBP`)**:
  - `persistence_prior90d`: MAE `583.78 GBP`, WAPE `76.86%`
  - `lightgbm_reg`: MAE `587.99 GBP`, WAPE `77.41%`
  - `ridge`: MAE `681.35 GBP`, WAPE `89.70%`
  - `historical_mean`: MAE `860.42 GBP`, WAPE `113.28%`
- **Out-of-Time Segments (`LightGBM` on Test)**: `Champions` (`n=989`, `83.0%` repeat, PR-AUC `0.8741`, WAPE `68.4%`) vs `Hibernating` (`n=681`, `33.6%` repeat, PR-AUC `0.3538`, WAPE `107.2%`).

## 8. Tests & Verification Evidence (`reports/test_results.txt`)
- `.\.venv\Scripts\ruff.exe check source tests scripts app` -> exit `0`
- `.\.venv\Scripts\pytest.exe -v` -> exit `0`, **3/3 passed** in `8.65s`
- `.\.venv\Scripts\python.exe scripts\smoke_e2e.py` -> exit `0` (`12s`, `4` metrics, `3` Plotly charts, `reports/ui_dashboard.png`)

## 9. Key Decisions, Failures & Mitigations
- **Sandbox Registry `mimetypes` Fix**: Python `mimetypes.MimeTypes.read_windows_registry()` failed under Windows sandbox in `openpyxl` and `st.download_button`; switched Excel ingestion to `python-calamine` (`engine="calamine"`, ~3s for 541K rows) and guarded `read_windows_registry` in `app/dashboard.py#L6-L7`.
- **Honest Baseline Superiority**: Regularized `logistic` outperformed `lightgbm_clf` (`0.7999` vs `0.7512` PR-AUC) and `persistence_prior90d` edged `lightgbm_reg` (`583.78` vs `587.99 GBP` MAE) under Q4 seasonal shift. Reported transparently.

## 10. Traceable References
- DuckDB Mart & Reconciliation: `source/cohortmint/mart.py` (`build_retail_mart`, `write_data_card`)
- Time-Safe Snapshots & Models: `source/cohortmint/modeling.py` (`build_time_safe_snapshot`, `train_and_evaluate_cohort_models`)
- Excel Pack & Notes: `source/cohortmint/exports.py`, `source/cohortmint/storage.py`
- Streamlit Workbench: `app/dashboard.py`
- Evidence files: `reports/data_card.md`, `reports/reconciliation.json`, `reports/benchmark.md`, `reports/benchmark.json`, `reports/test_results.txt`, `reports/ui_dashboard.png`

## 11. Limitations & Remaining Tasks
- **Missing Customer Coverage**: 24.93% of invoice rows lack `CustomerID` and are excluded from cohort/repeat models.
- **No Inventory/Cost Data**: No replenishment, reorder, or margin-profit claims can be made.
- **Observational Only**: Forecasts do not prove causal retention uplift.
