# CohortMint — Retail Growth & Merchandising

> [!IMPORTANT]
> **Observational Analytics Prototype Only:** CohortMint analyzes historical **UCI Online Retail** invoices (`Dec 2010 – Dec 2011`). All repeat-purchase and 90-day net-spend predictions are observational out-of-time forecasts across identified customers (`~75.1%` of lines; `24.93%` guest lines lack `CustomerID`). **No causal retention lift or inventory replenishment claim is made** (no stock-on-hand or margin data).

## Overview
CohortMint builds an auditable DuckDB star schema (`fact_invoice_lines`, `dim_customer`, `dim_sku`) over `541,909` historical UK online-retail transactions, reconciles gross sales (`£10,666,684.54`), cancellations/returns (`-£918,936.61`), net revenue (`£9,747,747.93`, `0.0000 GBP` reconciliation diff), missing customer IDs (`135,080` rows), and non-product codes (`2,913` rows), materializes monthly cohort retention, RFM segments, SKU ABC classifications, and basket affinities (support/confidence/lift), trains time-safe 90-day repeat-purchase and net-spending models, and serves an interactive Streamlit + Plotly workbench with read-only SQL drilldown, SQLite decision notes, and Excel/Power BI exports.

## Architecture & Dataflow
```mermaid
flowchart LR
    XLSX["Online Retail XLSX<br/>(541,909 rows, calamine)"] --> MART["DuckDB Star Schema<br/>(fact_invoice_lines, dim_customer, dim_sku)"]
    MART --> RECON["Reconciliation Audit & Exports<br/>(0.0000 GBP diff, Power BI CSVs)"]
    MART --> SNAP["Time-Safe Customer Snapshots<br/>(Train < Mar 11 | Val < Jun 10 | Test < Sep 09)"]
    SNAP --> CLS["90d Repeat Classifiers<br/>(Recency Rule, Prior, Logistic, LightGBM)"]
    SNAP --> REG["90d Net Spend Regressors<br/>(Mean, Persistence, Ridge, LightGBM)"]
    CLS & REG --> APP["Streamlit + Plotly Workbench<br/>(Cohorts, RFM, ABC, SQL, Decision Notes, Excel)"]
```

## Quickstart & Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

1. **Place `Online Retail.xlsx`** in `data/raw/` from [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (`DOI: 10.24432/C5BW33`).
2. **Build DuckDB star schema, reconciliation & Power BI CSVs**:
   ```bash
   python scripts/ingest.py
   ```
3. **Train & evaluate time-safe 90-day repeat & spend models**:
   ```bash
   python scripts/train.py
   ```
4. **Export multi-sheet analyst Excel workbook (`CohortMint_Growth_Pack.xlsx`)**:
   ```bash
   python scripts/benchmark.py
   ```
5. **Launch Streamlit Workbench**:
   ```bash
   streamlit run app/dashboard.py
   ```

## Out-of-Time 90-Day Forecast Benchmarks (Untouched Test Cutoff `2011-09-09`, N=3,362)
### Repeat Purchase Classification (56.69% Actual Repeat Rate)
| Model / Baseline | PR-AUC | ROC-AUC | Precision@Top20% | Brier |
| --- | ---: | ---: | ---: | ---: |
| `recency_rule` | 0.7129 | 0.6842 | 0.7649 | 0.2731 |
| `historical_rate` | 0.5669 | 0.5000 | 0.5432 | 0.2456 |
| `logistic` | **0.7999** | **0.7361** | **0.8720** | **0.2196** |
| `lightgbm_clf` | 0.7512 | 0.6878 | 0.8348 | 0.2334 |

### 90-Day Net Spending Regression (Mean Actual `£758.19`)
| Model / Baseline | MAE (GBP) | WAPE (%) |
| --- | ---: | ---: |
| `persistence_prior90d` | **£583.78** | **76.86%** |
| `lightgbm_reg` | £587.99 | 77.41% |
| `ridge` | £681.35 | 89.70% |
| `historical_mean` | £860.42 | 113.28% |

- **Empirical Takeaway**: Regularized logistic regression outperforms 200-tree LightGBM on out-of-time repeat classification (`0.7999` vs `0.7512` PR-AUC) trained on the `N=1,847` early snapshot, while prior-90-day spend persistence slightly edges out `lightgbm_reg` (`£583.78` vs `£587.99` MAE) across Q4 seasonal growth.

## Dashboard Preview
![CohortMint Workbench](reports/ui_dashboard.png)

## Artifacts & Limitations
- Reports: [data_card.md](reports/data_card.md), [reconciliation.json](reports/reconciliation.json), [benchmark.md](reports/benchmark.md), [benchmark.json](reports/benchmark.json), [test_results.txt](reports/test_results.txt), [CV_EVIDENCE.md](reports/CV_EVIDENCE.md)
- **Limitations**: 24.93% missing `CustomerID` lines cannot enter cohort/repeat models; no inventory/COGS data prevents replenishment or margin-profit recommendations.
