# Interview Guide — Checkout Flow A/B Test Analyzer

Complete phase-by-phase breakdown following **What → Why → Code → Interview Question & Senior DS Answer**, grounded strictly in verified outputs from `results/analysis_summary.json`.

---

## Phase 1: Dataset & DuckDB Setup
- **What:** Generated a deterministic **synthetic** 21-day checkout-flow dataset (`107,740` raw event rows, `106,000` unique users, `seed=42`, MIT License) plus a separate intentionally broken SRM dataset (`19,377` rows, `seed=123`), loaded into **DuckDB** via SQL.
- **Why:** Popular single-table public A/B CSVs lack revenue, latency, payment errors, refunds, and user tenure. Using a clearly labelled synthetic generator keeps the scenario faithful to a real checkout experiment while remaining 100% reproducible and honest.
- **Code:** [`src/generate_data.py`](src/generate_data.py), [`src/database.py`](src/database.py), [`sql/01_schema_and_load.sql`](sql/01_schema_and_load.sql)
- **Interview Question:** *Why randomize and analyze at the `user_id` level rather than the `session_id` or `event_id` level?*
- **Strong Answer:** Repeated sessions from the same user are positively correlated (violating i.i.d. assumptions). Treating sessions as independent underestimates standard errors, inflates false positives (pseudoreplication), and risks showing the same user two different checkout experiences.

---

## Phase 2: Experiment Design
- **What:** Pre-committed null/alternative hypotheses (two-sided), randomization unit (`user_id`), exposure trigger, 21-day runtime, primary metric (**Checkout Conversion Rate**), secondary metrics (**Gross RPU**, **Conditional AOV**), 4 guardrails with tolerances (**Page Load Latency ≤ +50 ms**, **Payment Error Rate ≤ +0.15 pp**, **14-Day Refund Rate ≤ +0.50 pp**, **Support Ticket Rate ≤ +0.20 pp**), and explicit Ship / Hold & Iterate / Do Not Ship rules.
- **Why:** Pre-committing success criteria and guardrail budgets prevents post-hoc rationalization ("moving the goalposts") when a test produces mixed signals.
- **Code:** [`src/experiment_design.py`](src/experiment_design.py)
- **Interview Question:** *Why shouldn't you use Average Order Value (AOV among buyers) as your sole primary metric to evaluate a checkout change?*
- **Strong Answer:** Conditioning on `converted == 1` introduces selection/collider bias: treatment changes *who* buys. If express checkout converts extra small-basket buyers, AOV can drop even while total revenue per randomized user (**RPU**) rises. Always test revenue per randomized user alongside conditional AOV.

---

## Phase 3: Power, Sample Size & MDE
- **What:** Solved required sample size for `12.0%` baseline, `+5%` rel. MDE (`+0.60 pp`), `α = 0.05` (two-sided), `80%` power: **`47,031` users/arm** (`94,062` total, Cohen's `h = 0.0183`; Wald gives `47,036`/arm) → ~`19` days at `4,981` clean users/day. At actual clean `N` (`52,567` / `52,025`, control CVR `12.80%`), achieved power for `+5%` rel. MDE is **`86.6%`**, and sensitivity MDE at `80%` power is **`+4.56%` rel. (`+0.58 pp`)**.
- **Why:** Underpowered tests waste traffic and yield noisy, exaggerated "winner's curse" estimates. Reporting *sensitivity MDE* post-hoc is informative, whereas "observed power" is just a 1-to-1 transformation of the p-value and adds no new information.
- **Code:** [`src/power_analysis.py`](src/power_analysis.py)
- **Interview Question:** *If you halve the minimum detectable effect (MDE) you want to detect (say from +10% to +5%), how much does the required sample size change?*
- **Strong Answer:** Roughly **4× larger**, because sample size scales inversely with the square of the effect size ($n \propto 1/\Delta^2$).

---

## Phase 4: Data Quality & Sample Ratio Mismatch (SRM)
- **What:** SQL-audited raw events (`1,280` exact duplicates, `460` flicker users, `414` internal QA, `534` bots, `1,614` null latency, `324` null country, `86` negative latency, `45` negative order values), built `clean_users` (`104,592` users), checked covariate balance, and ran global, segment, and daily chi-square SRM checks.
  - Primary test global SRM: `50.26% / 49.74%`, `χ² = 2.81`, `p = 0.094` (**PASS**). Note: we transparently report `desktop` BH-adjusted `WARN` (`49.18%`, `q = 0.031`) and two opposite-direction daily swings (`Day 9` `47.24%`, `Day 18` `52.24%`).
  - Broken SRM case study: `51.43% / 48.57%`, `χ² = 15.90`, **`p = 6.69e-05` (FAIL)** — isolated to `mobile` (`47.18%`, `p = 3.60e-09`, BH `q = 2.88e-08`).
- **Why:** An SRM means randomization or logging is broken — even a seemingly tiny 50.5/49.5 split at large `N` indicates selection bias that invalidates downstream p-values.
- **Code:** [`sql/02_data_quality_checks.sql`](sql/02_data_quality_checks.sql), [`sql/03_experiment_metrics.sql`](sql/03_experiment_metrics.sql), [`src/data_quality.py`](src/data_quality.py)
- **Interview Question:** *You see a `50.4% / 49.6%` split with 100,000 users and a strong `+1.5 pp` conversion lift. Would you ship?*
- **Strong Answer:** **No.** For $N = 100{,}000$, `50,400` vs `49,600` gives $\chi^2 = 6.40$ ($p \approx 0.011$; if `50.5% / 49.5%`, $\chi^2 = 10.0$, $p = 0.0016$). I would halt shipping, slice SRM by device/browser/day/app version to pinpoint missing logs or redirects, fix the instrumentation bug, and re-run cleanly.

---

## Phase 5: Statistical Testing, CIs & Effect Sizes
- **What:**
  - Proportions: Pooled two-proportion z-test + **Newcombe-Wilson** 95% CI + delta-method relative CI + **Cohen's `h`**.
  - Continuous: **Welch's t-test** (unequal variances) + **1,500-resample percentile bootstrap CI** + **Cohen's `d`** + **Mann-Whitney U** + `p50/p95` for skewed latency/AOV.
  - Key findings: CVR **`+0.51 pp`** (`p = 0.0140`), Latency **`+108.0 ms`** (`p = 7.57e-270`, **BREACH**), Refund rate **`+1.01 pp`** (`p = 0.0058`, **BREACH**), Payment error **`+0.12 pp`** (`p = 0.199`, **WATCH**), RPU `+$0.26` (`p = 0.206`).
- **Why:** P-values alone hide magnitude, precision, and practical significance. Newcombe-Wilson CIs stay well-behaved for low rates (like 1–5% refunds/errors), and Welch + bootstrap handles skewed, zero-inflated revenue better than Student's t-test.
- **Code:** [`src/stats_tests.py`](src/stats_tests.py)
- **Interview Question:** *Why is a Mann-Whitney U test risky as the primary test for Revenue per User (RPU)?*
- **Strong Answer:** Mann-Whitney tests rank/stochastic dominance, not the difference in means. Revenue is zero-inflated and heavily right-skewed; stakeholders care about *expected dollars* (`mean`), so Welch's t-test (supported by large-sample CLT) paired with a bootstrap CI targets the actual business estimand.

---

## Phase 6: Experimentation Pitfalls
- **What:**
  1. **Peeking:** Naive daily checking stopped on **Day 2** (`+1.48 pp`, `p = 0.0325`) vs. Day 21 (`+0.51 pp`, `p = 0.0140`). In `4,000` simulated A/A tests across 21 daily looks, FPR jumped from `5.08%` to **`26.2%` (`5.2×`)**.
     - *Method note:* The dashboard's Lan-DeMets O'Brien-Fleming line uses an incremental-alpha Bonferroni approximation (`z_k = Φ⁻¹(1 − Δα_k / 2)`), which ignores cross-look correlation and is therefore conservative at Day 21 (`~2.81` vs. exact sequential `~2.04`).
  2. **Multiple Testing:** Across `29` segment hypotheses, raw `p < 0.05` gave **`7` hits** (including `desktop | US` `-1.56 pp`, `p = 0.0116`). **BH (FDR 5%)** kept **`3`** (`mobile`, `returning`, `IN`); **Bonferroni / Holm** kept **`2`** (`mobile`, `returning`).
  3. **Novelty Effect:** Early Days 1–7 overall lift (`+0.95 pp`, `p = 0.0088`) dropped to `+0.30 pp` (`p = 0.245`) in Days 8–21. Returning users moved from `+1.29 pp` to `+0.69 pp`, though the 21-day OLS trend (`-0.041 pp/day`, `p = 0.432`) was not statistically significant.
- **Why:** Most real-world false launches stem from optional stopping, post-hoc slice fishing, or extrapolating Week 1 curiosity spikes as permanent ROI.
- **Code:** [`src/pitfalls.py`](src/pitfalls.py)
- **Interview Question:** *When would you choose Benjamini-Hochberg (FDR) over Bonferroni (FWER)?*
- **Strong Answer:** Use **Bonferroni / Holm** when even *one* false positive is costly (e.g., confirmatory ship gates across a few co-primary metrics). Use **Benjamini-Hochberg (FDR)** for exploratory subgroup discovery (like 29 segments) where you can tolerate e.g. 5% expected false discoveries in exchange for much higher statistical power to detect real heterogeneity.

---

## Phase 7: Dashboard & Ship / Hold Decision
- **What:** Interactive 7-page Streamlit + Plotly dashboard culminating in a rule-driven **`HOLD & ITERATE`** verdict with next steps (lazy-load payment SDKs, add mobile one-tap confirmation/undo, audit payment errors, re-test v2) plus a built-in **Analyze Your Own Test** calculator & CSV uploader.
- **Why:** Recruiters and PMs rarely read raw notebooks; a live decision dashboard bridges statistical rigor to business action.
- **Code:** [`src/decision.py`](src/decision.py), [`app.py`](app.py)
- **Interview Question:** *Your treatment wins conversion on mobile (`+0.95 pp`, `q = 0.0053`) but is flat on desktop and breaches latency/refund guardrails. What do you recommend to the PM?*
- **Strong Answer:** Recommend **Hold & Iterate** — do not ship globally. Quantify the cost of `+1.01 pp` extra refunds (reverse logistics + support) and `+108 ms` latency (long-term conversion/SEO drag) against the uncertain RPU gain (`+$0.26`, CI includes `$0`). Partner with engineering to slim the JS bundle and add a frictionless undo/confirmation step on mobile one-tap, then re-test mobile-first with a clean v2 experiment.
