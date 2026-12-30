# CohortMint Out-of-Time Benchmark Report (90-Day Horizon)

- **Train Snapshot (`< 2011-03-11T00:00:00`)**: `N = 1,847` active customers (`55.60%` 90-day repeat)
- **Validation Snapshot (`< 2011-06-10T00:00:00`)**: `N = 2,800` active customers (`47.71%` 90-day repeat)
- **Untouched Holdout Test (`< 2011-09-09T00:00:00`)**: `N = 3,362` active customers (`56.69%` 90-day repeat; future target `[2011-09-09, 2011-12-08)`)

## 90-Day Repeat Purchase Prediction (Untouched Test N=3,362)
| Model / Baseline | PR-AUC | ROC-AUC | Precision@Top20% | Brier |
| --- | ---: | ---: | ---: | ---: |
| `recency_rule` | 0.7129 | 0.6842 | 0.7649 | 0.2731 |
| `historical_rate` | 0.5669 | 0.5000 | 0.5432 | 0.2456 |
| `logistic` | 0.7999 | 0.7361 | 0.8720 | 0.2196 |
| `lightgbm_clf` | 0.7512 | 0.6878 | 0.8348 | 0.2334 |

## 90-Day Net Spending Prediction (Untouched Test N=3,362)
| Model / Baseline | MAE (GBP) | WAPE (%) |
| --- | ---: | ---: |
| `persistence_prior90d` | 583.78 GBP | 76.86% |
| `historical_mean` | 860.42 GBP | 113.28% |
| `ridge` | 681.35 GBP | 89.70% |
| `lightgbm_reg` | 587.99 GBP | 77.41% |

## Out-of-Time Performance by Historical RFM Segment (LightGBM)
| Historical RFM Segment | Customers | Actual Repeat | PR-AUC | Mean Actual 90d Spend | MAE (GBP) | WAPE (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `At Risk High-Freq` | 566 | 54.9% | 0.6132 | 409.00 GBP | 378.21 GBP | 92.1% |
| `Champions` | 989 | 83.0% | 0.8741 | 1,829.76 GBP | 1,252.06 GBP | 68.4% |
| `Hibernating` | 681 | 33.6% | 0.3538 | 196.21 GBP | 211.67 GBP | 107.2% |
| `Loyal / Active` | 360 | 60.0% | 0.5854 | 486.66 GBP | 474.19 GBP | 96.8% |
| `Promising / Core` | 766 | 43.0% | 0.4448 | 259.92 GBP | 273.67 GBP | 105.1% |

> [!NOTE]
> These scores measure observational out-of-time forecast performance across identified customers only (~75% of raw lines; 24.9% guest rows lack CustomerID). Do not infer causal marketing lift or inventory replenishment without cost/stock data.
