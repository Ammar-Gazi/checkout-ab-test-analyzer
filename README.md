# Checkout Flow A/B Test Analyzer

[![Live Demo — Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://checkout-ab-test-analyzer-dhutmnwmsdat3oxemeuhge.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Live Dashboard:** [Open on Streamlit Community Cloud](https://checkout-ab-test-analyzer-dhutmnwmsdat3oxemeuhge.streamlit.app/)

An end-to-end, SQL-backed experimentation analysis pipeline and interactive **Streamlit** dashboard evaluating a **1-Page Express Checkout (`treatment`)** vs. a **3-Step Legacy Checkout (`control`)** across **104,592 cleaned synthetic users** over 21 days.

> **Dataset Transparency:** All datasets in `data/raw/` are **100% synthetic** (`seed=42` primary experiment; `seed=123` broken SRM case study), generated deterministically by [`src/generate_data.py`](src/generate_data.py) under the **MIT License**. No real company or customer data is used. See [`data/README_DATA.md`](data/README_DATA.md) for the schema, DGP assumptions, and planted telemetry artifacts.

---

## Executive Recommendation: `HOLD & ITERATE`

Do **not** roll out the 1-Page Express Checkout globally yet. Although full-window conversion lift is positive and statistically significant (`+0.51 pp`, `+4.00%` rel., `p = 0.0140`), driven strongly by **mobile** (`+0.95 pp`, BH-adjusted `q = 0.0053`), **two guardrail metrics breached tolerance** and Weeks 2–3 overall conversion lift attenuated (`+0.30 pp`, `p = 0.245`). Fix SDK latency and accidental mobile refunds first, then re-test.

---

## Verified Key Results (`results/analysis_summary.json`)

| Metric | Role | Control | Treatment | Abs. Diff | Rel. Lift | 95% CI (Analytic) | p-value | Effect Size | Status |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |
| Checkout Conversion Rate | Primary | 12.80% | 13.31% | **+0.51 pp** | +4.00% | `[+0.10, +0.92] pp` | `0.0140` | `h = +0.015` | Sig. (+) |
| Gross Revenue / User | Secondary | $10.72 | $10.98 | +$0.26 | +2.40% | `[-$0.14, +$0.66]` | `0.2063` | `d = +0.008` | Null |
| Avg. Order Value (Buyers) | Secondary | $83.97 | $82.68 | -$1.29 | -1.53% | `[-$2.90, +$0.32]` | `0.1162` | `d = -0.027` | Null* |
| Checkout Page Load Latency | Guardrail | 1,149.6 ms | 1,257.7 ms | **+108.0 ms** | +9.40% | `[+102.0, +114.0] ms` | `7.57e-270` | `d = +0.220` | **BREACH** |
| Payment Error Rate | Guardrail | 2.14% | 2.25% | +0.12 pp | +5.45% | `[-0.06, +0.29] pp` | `0.1987` | `h = +0.008` | **WATCH** |
| 14-Day Refund Rate (Buyers) | Guardrail | 4.25% | 5.25% | **+1.01 pp** | +23.65% | `[+0.29, +1.72] pp` | `0.0058` | `h = +0.047` | **BREACH** |
| Support Ticket Rate | Guardrail | 1.11% | 1.02% | -0.08 pp | -7.31% | `[-0.21, +0.04] pp` | `0.2034` | `h = -0.008` | **PASS** |

*\*Conditional AOV Welch t-test `p = 0.1162`; non-parametric Mann-Whitney U `p = 0.0109` (median dropped `$73.81` → `$71.70`). Bootstrap 95% CIs match Welch CIs closely across all continuous metrics (see `results/tables/metric_results.csv`).*

### Power, Data Quality & SRM
- **Power Plan (`α=0.05`, `80%` power, `12.0%` baseline, `+5%` rel. MDE):** `47,031` users/arm (`94,062` total; `47,036`/arm Wald) → ~`19` days at `4,981` clean users/day.
- **Actual Clean Sample:** `52,567` control / `52,025` treatment (`104,592` total) → **`86.6%` power** for `+5%` rel. MDE; sensitivity MDE at `80%` power is **`+4.56%` relative (`+0.58 pp`)**.
- **DuckDB SQL Cleaning Funnel:** `107,740` raw event rows (`106,000` unique users) → deduplicated `1,280` retry rows → excluded `460` cross-variant flicker users, `414` internal QA accounts, and `534` bot users → **`104,592` clean users**. Corrupted negative latency (`86` rows) and order values (`45` rows) were nulled rather than dropping valid conversion records.
- **Global SRM (Clean):** `50.26%` control / `49.74%` treatment (`χ² = 2.81`, `p = 0.094` → **PASS**). Among slice diagnostics, `desktop` showed a BH-adjusted warning (`49.18%`, `q = 0.031`), and two days swung in opposite directions (`Day 9`: `47.24%`, `q = 0.0018`; `Day 18`: `52.24%`, `q = 0.0102`), which we flag transparently.
- **Broken SRM Case Study (`seed=123`):** Simulated `11.5%` mobile treatment logging drop yields `51.43% / 48.57%` (`χ² = 15.90`, **`p = 6.69e-05` → `FAIL`**), pinpointed to `mobile` (`47.18%`, `p = 3.60e-09`, BH `q = 2.88e-08`), demonstrating automatic decision blocking.

### Experimentation Pitfalls Verified on Data + Simulations
- **Peeking (Optional Stopping):** A naive daily checker stopped on **Day 2** at `+1.48 pp` (`+11.6%` rel., `p = 0.0325`) — **2.9× larger** than Day 21's `+0.51 pp`. Across **4,000 simulated A/A tests** (21 daily looks under `H0`), daily peeking inflated Type I error to **`26.2%` (`5.2×` nominal 5%)** vs. `5.08%` fixed-horizon.
- **Multiple Testing (29 Segment Tests):** Raw `p < 0.05` flagged **`7` segments** (including `desktop | US` `-1.56 pp`, `p = 0.0116`, and `paid_search` `+0.83 pp`, `p = 0.0330`). After correction: **`3` survive Benjamini-Hochberg (FDR 5%)** (`mobile`, `returning`, `IN`) and **`2` survive Bonferroni / Holm-Bonferroni** (`mobile`, `returning`). Theoretical null FWER is `77.4%` (`1 - 0.95^29`); empirical 5,000-trial null simulation measured `76.6%` raw vs. `5.28%` Bonferroni.
- **Novelty Effect Check:** Overall Days 1–7 lift was **`+0.95 pp` (`p = 0.0088`)** vs. Days 8–21 **`+0.30 pp` (`p = 0.2446`)**. Returning users dropped from `+1.29 pp` (`p = 0.0054`) to `+0.69 pp` (`p = 0.0359`) — a `0.60 pp` drop — though the 21-day OLS trend slope (`-0.041 pp/day`, `p = 0.432`, HC3 SE) was not statistically significant.

---

## Tech Stack

- **Language:** Python 3.12
- **Stats & Data:** `scipy`, `statsmodels`, `numpy`, `pandas`, `pyarrow`
- **Database / SQL:** **DuckDB** (embedded analytics SQL over Parquet; CTEs, window dedup, views in [`sql/`](sql/))
- **Visualization & Dashboard:** **Plotly** + **Streamlit**
- **Testing:** `pytest`
- **Deployment Target:** Streamlit Community Cloud (one-click deploy from GitHub)

---

## Project Structure

```text
├── app.py                        # 7-page interactive Streamlit dashboard + CSV/calculator tool
├── data/
│   ├── README_DATA.md            # Explicit synthetic data documentation & DGP notes
│   └── raw/                      # Deterministic Parquet datasets + metadata JSON
├── sql/
│   ├── 01_schema_and_load.sql    # DuckDB ingestion & experiment metadata
│   ├── 02_data_quality_checks.sql# Duplicates, flicker, internal/bot, nulls, negative values
│   └── 03_experiment_metrics.sql # User-level clean mart + daily/cohort views
├── src/
│   ├── generate_data.py          # Synthetic checkout & broken-SRM dataset generator
│   ├── database.py               # DuckDB loader & query runner
│   ├── experiment_design.py      # Hypotheses, metrics, guardrail tolerances & decision rules
│   ├── power_analysis.py         # Arcsine/Wald sample size, MDE solver, power curves
│   ├── data_quality.py           # SQL QA audit, global/segment/daily SRM, covariate balance
│   ├── stats_tests.py            # Z-test, Newcombe-Wilson CI, Welch t-test, bootstrap, Cohen's h/d
│   ├── pitfalls.py               # Peeking, multiple testing (Bonf/Holm/BH), novelty analysis
│   ├── decision.py               # Rule-based Ship / Hold & Iterate / Do Not Ship engine
│   └── run_pipeline.py           # Reproducible end-to-end orchestrator
├── results/
│   ├── analysis_summary.json     # Single source of truth for all verified numbers
│   └── tables/                   # Exported CSV tables powering the dashboard
├── tests/
│   └── test_analyzer.py          # Unit & integration tests for stats, SRM, power, decision
├── INTERVIEW_GUIDE.md            # Phase-by-phase What → Why → Code → Interview Q&A
└── requirements.txt
```

---

## Quickstart (Run Locally)

```bash
git clone https://github.com/Ammar-Gazi/checkout-ab-test-analyzer.git
cd checkout-ab-test-analyzer
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt

# 1. Regenerate data, DuckDB mart, and all verified statistics
python -m src.run_pipeline

# 2. Run automated tests
pytest -v

# 3. Launch the interactive dashboard
streamlit run app.py
```

### Deploy Free on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Select repository `Ammar-Gazi/checkout-ab-test-analyzer`, branch `main`, main file `app.py`.
3. Click **Deploy** — all `results/` tables and Parquet files are committed, so the dashboard launches instantly with zero setup.

### Swapping in a Public Real-World CSV
Open the **Analyze Your Own Test** page in the dashboard and upload any CSV with `variant` and `converted` (0/1) columns (for example, public e-commerce landing-page or mobile game retention A/B CSVs) to run instant SRM, two-proportion z-tests, and Newcombe-Wilson confidence intervals.

---

## 3 Resume Bullets (Strictly Verified Results)

> *Note: Keep "(synthetic)" explicit when describing portfolio datasets so interviews stay 100% honest.*

- Built an end-to-end **A/B Test Analyzer** in **Python, DuckDB, SciPy/Statsmodels, Plotly, and Streamlit** evaluating a 21-day synthetic checkout experiment (**104,592** cleaned users after SQL deduplication of **1,280** duplicate events, **460** cross-variant users, and **948** bot/internal accounts), producing a data-backed **HOLD & ITERATE** decision.
- Implemented statistical rigor including power/MDE planning (**86.6%** power for `+5%` rel. lift; `+4.56%` sensitivity MDE), chi-square **SRM** validation (clean `p = 0.094` vs. broken mobile logging case study `p = 6.69e-05`), **Newcombe-Wilson** & **1,500-resample bootstrap CIs**, and guardrail tests flagging **`+108.0 ms`** latency (`p = 7.57e-270`) and **`+1.01 pp`** mobile-driven refund regression (`p = 0.0058`) against a **`+0.51 pp`** conversion lift (`p = 0.0140`).
- Quantified experimentation pitfalls via **Monte Carlo simulations** and cohort slicing: daily peeking inflated null Type I error to **`26.2%` (5.2× nominal 5%)**, **Benjamini-Hochberg / Holm** trimmed **7** raw segment hits across **29** slices to **3 / 2**, and early Week 1 lift (`+0.95 pp`, `p = 0.0088`) attenuated to `+0.30 pp` (`p = 0.245`) in Weeks 2–3.

---

## Phase-by-Phase Learning & Interview Prep

Read [`INTERVIEW_GUIDE.md`](INTERVIEW_GUIDE.md) for the complete **What → Why → Code → Interview Question (+ Senior DS Model Answer)** walkthrough across all phases.

## License

MIT License — see [`LICENSE`](LICENSE).
