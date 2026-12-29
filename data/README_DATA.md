# Dataset Documentation — Checkout Flow A/B Test

> **Clear Labeling:** Both datasets in `data/raw/` are **100% SYNTHETIC**, generated deterministically by [src/generate_data.py](../src/generate_data.py) under the **MIT License** for portfolio demonstration and statistical testing validation. No real customer, merchant, or company data is used.

## Why Synthetic Instead of a Single-Column Public CSV?
Popular public A/B datasets (such as landing-page conversion CSVs with only `user_id`, `group`, and `converted`) lack the operational metrics required for a realistic checkout-flow experiment — specifically **revenue/order value, page load latency, payment errors, 14-day refunds, support tickets, user tenure (`new` vs. `returning`), device, country, and channel**. Using a clearly labelled, reproducible synthetic generator lets us model all real-world product trade-offs and planted telemetry bugs transparently.

*(You can still upload any public CSV with `variant` and `converted` columns in the Streamlit dashboard's **Analyze Your Own Test** tab.)*

## 1. Primary Dataset: `experiment_events.parquet`
- **Generator seed:** `42`
- **Experiment window:** `2026-10-01` to `2026-10-21` (21 days, 3 full weekly cycles)
- **Raw target volume:** `106,000` randomized users (plus injected duplicate & flicker rows; exact verified counts live in `raw/dataset_metadata.json` and `results/analysis_summary.json`)
- **Randomization:** 50/50 user-level assignment (`control` = 3-Step Legacy Checkout, `treatment` = 1-Page Express Checkout)

### Schema
| Column | Type | Description |
| --- | --- | --- |
| `event_id` | string | Unique event log identifier |
| `user_id` | string | Randomization & analysis unit |
| `timestamp` | timestamp | UTC event timestamp |
| `experiment_day` | int | Day index `1..21` |
| `variant` | string | `control` or `treatment` |
| `user_type` | string | `returning` (65%) or `new` (35%) |
| `device` | string | `mobile` (58%), `desktop` (34%), `tablet` (8%) |
| `country` | string | `US`, `UK`, `IN`, `DE`, `CA` (~0.3% NULL injected) |
| `channel` | string | `organic`, `paid_search`, `social`, `email` |
| `page_load_ms` | float | Checkout page load time in ms (~1.5% NULL, small negative glitches) |
| `payment_error` | int (0/1) | Whether a payment error occurred |
| `converted` | int (0/1) | Completed order flag (primary metric) |
| `order_value_usd` | float | Gross order amount in USD (`0.0` if not converted; small negative glitches) |
| `refunded` | int (0/1) | 14-day refund indicator among converted orders |
| `support_ticket` | int (0/1) | Post-checkout support contact flag |
| `is_internal` | int (0/1) | Internal employee / QA test account |
| `is_bot` | int (0/1) | Flagged automated bot traffic |

### Documented Planted Artifacts (Tested in Phase 4)
- Exact duplicate retry event rows (`1,280` rows)
- Cross-variant flicker users exposed to both variants (`460` users)
- Internal QA employee accounts & automated bot sessions
- Missing `page_load_ms` (client beacon drop) and missing `country` (geo-IP lookup failure)
- Corrupted negative `page_load_ms` (`85` rows) and negative `order_value_usd` (`45` rows)

## 2. Secondary Scenario: `srm_case_study.parquet`
- **Generator seed:** `123`
- **Raw volume before bug:** `20,000` randomized users across 14 days
- **Planted instrumentation bug:** Simulated mobile client logging regression drops ~11.5% of `treatment` + `mobile` events, creating a severe global Sample Ratio Mismatch (SRM) so the analyzer demonstrates blocking shipment and isolating the faulty slice.

## Regenerating Data
```bash
python -m src.run_pipeline
```
