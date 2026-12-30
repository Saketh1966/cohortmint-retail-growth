# CohortMint Data Card — UCI Online Retail

## Source & License
- **Dataset**: UCI Online Retail
- **Repository URL**: https://archive.ics.uci.edu/dataset/352/online+retail
- **Direct Download**: https://archive.ics.uci.edu/static/public/352/online+retail.zip
- **DOI**: `10.24432/C5BW33`
- **License**: `CC BY 4.0` (Creative Commons Attribution 4.0 International)
- **Ingestion Timestamp (UTC)**: `2026-12-30T10:37:47+00:00`
- **Source File**: `Online Retail.xlsx` (23,715,344 bytes)
- **XLSX SHA-256**: `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d`
- **ZIP SHA-256**: `f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b`

## Measured Dimensions & Reconciliation Audit
- **Raw / Fact Row Reconciliation**: `541,909` / `541,909` (exact match)
- **Time Span**: `2010-12-01 08:26:00` to `2011-12-09 12:50:00`
- **Unique Identified Customers**: `4,372` | **Unique SKUs**: `4,070`
- **Missing `CustomerID` Rows**: `135,080` (`24.93%`), accounting for `1,447,682.12 GBP` net revenue (assigned to surrogate `customer_key = -1` in mart so totals reconcile; excluded from customer-level RFM/repeat models)
- **Cancellations (`InvoiceNo` starting with `C`)**: `9,288` rows
- **Non-Cancellation Negative Quantity Adjustments**: `1,336` rows
- **Zero/Negative Price Rows**: `2,517` rows
- **Non-Product / Fee StockCodes (`POST`, `DOT`, `M`, etc.)**: `2,913` rows
- **Gross Sales**: `10,666,684.54 GBP` | **Returns/Cancellations**: `-918,936.61 GBP` | **Net Revenue**: `9,747,747.93 GBP` (Reconciliation diff vs raw: `0.0000 GBP`)

## Time-Safe Cutoff Snapshot Plan (90-Day Future Horizon)
- **Train Snapshot**: Features from `< 2011-03-11T00:00:00` -> target window `[2011-03-11, 2011-06-09)`
- **Validation Snapshot**: Features from `< 2011-06-10T00:00:00` -> target window `[2011-06-10, 2011-09-08)`
- **Untouched Holdout Test Snapshot**: Features from `< 2011-09-09T00:00:00` -> final 90d window `[2011-09-09, 2011-12-08)`

## Limitations
- **Missing Customer Coverage**: ~24.9% of transaction lines lack `CustomerID` (predominantly guest/unidentified POS/retail lines) and cannot be tracked across customer cohorts or repeat-purchase predictions.
- **No Inventory / Margin / Cost Data**: ABC SKU classes reflect revenue share only; **no replenishment or stockout claim is possible** without stock-on-hand or supplier lead-time data.
- **Observational Only**: Predictive scores do not establish causal retention lift or guaranteed revenue gain.
