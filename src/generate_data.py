"""Deterministic synthetic dataset generator for the Checkout Flow A/B Test.

IMPORTANT:
All records generated here are SYNTHETIC and created solely for portfolio
demonstration and statistical workflow validation. No real customer or company
data is used.

Data Generating Process (DGP) summary — Primary Experiment (seed=42):
- Experiment: 1-Page Express Checkout (treatment) vs. 3-Step Legacy Checkout (control)
- Window: 21 days (2026-10-01 to 2026-10-21 UTC)
- Randomization: 50/50 user-level assignment (target ~106,000 raw users)
- True conversion lift: heterogeneous by device (stronger on mobile, near-flat
  on desktop) PLUS a decaying novelty effect among returning users during week 1
- True guardrail trade-offs: slightly higher page load latency (heavier JS SDK
  bundle), modest refund increase on mobile one-click orders, slight payment
  error drift, and slight conditional AOV shift
- Planted data quality artifacts: duplicate retry rows, internal/QA users, bot
  sessions, cross-variant flicker users, null latency/country values, and
  impossible negative glitch values

Secondary Scenario — SRM Case Study (seed=123):
- Separate broken experiment telemetry (~20,000 raw users) where a simulated
  mobile-client logging bug drops ~11% of treatment mobile records, producing a
  severe Sample Ratio Mismatch (SRM) for diagnostic demonstration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

PRIMARY_SEED = 42
SRM_CASE_SEED = 123
START_DATE = pd.Timestamp("2026-10-01 00:00:00")
EXPERIMENT_DAYS = 21


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_primary_experiment(
    n_users: int = 106_000,
    seed: int = PRIMARY_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate the primary 21-day checkout flow A/B test dataset."""
    rng = np.random.default_rng(seed)

    user_ids = np.array([f"u_{i:06d}" for i in range(1, n_users + 1)])

    # 50/50 randomized assignment
    variant = np.where(rng.random(n_users) < 0.5, "treatment", "control")

    # Pre-treatment covariates (balanced across variants by randomization)
    user_type = rng.choice(["returning", "new"], size=n_users, p=[0.65, 0.35])
    device = rng.choice(["mobile", "desktop", "tablet"], size=n_users, p=[0.58, 0.34, 0.08])
    country = rng.choice(["US", "UK", "IN", "DE", "CA"], size=n_users, p=[0.42, 0.20, 0.18, 0.12, 0.08])
    channel = rng.choice(
        ["organic", "paid_search", "social", "email"],
        size=n_users,
        p=[0.38, 0.28, 0.20, 0.14],
    )

    # Experiment day with realistic mild weekly seasonality (higher traffic Wed-Sun)
    day_weights = np.array(
        [
            0.96, 1.02, 1.06, 1.12, 1.08, 0.90, 0.92,
            0.97, 1.03, 1.07, 1.11, 1.09, 0.91, 0.93,
            0.98, 1.04, 1.05, 1.10, 1.07, 0.89, 0.91,
        ],
        dtype=float,
    )
    day_weights /= day_weights.sum()
    experiment_day = rng.choice(np.arange(1, EXPERIMENT_DAYS + 1), size=n_users, p=day_weights)

    seconds_in_day = rng.integers(0, 86_400, size=n_users)
    timestamps = START_DATE + pd.to_timedelta(experiment_day - 1, unit="D") + pd.to_timedelta(seconds_in_day, unit="s")

    # Baseline checkout conversion probability (control)
    base_rate = np.full(n_users, 0.120)
    base_rate += np.where(device == "desktop", 0.036, 0.0)
    base_rate += np.where(device == "tablet", 0.010, 0.0)
    base_rate += np.where(device == "mobile", -0.024, 0.0)
    base_rate += np.where(user_type == "returning", 0.018, -0.018)
    base_rate += np.where(country == "US", 0.012, 0.0)
    base_rate += np.where(country == "IN", -0.018, 0.0)
    base_rate += np.where(channel == "email", 0.025, 0.0)
    base_rate += np.where(channel == "social", -0.015, 0.0)
    # Mild weekend/weekday noise on baseline (shared by control and treatment)
    dow = (experiment_day - 1) % 7
    base_rate += np.where(dow >= 5, -0.004, 0.002)
    base_rate = np.clip(base_rate, 0.03, 0.35)

    # True treatment effect on conversion (additive probability scale)
    steady_lift = np.where(
        device == "mobile",
        0.0085,
        np.where(device == "tablet", 0.0025, 0.0010),
    )
    # Novelty effect: returning users react strongly to the new UI in days 1-7,
    # decaying exponentially toward steady state
    novelty_boost = np.where(
        user_type == "returning",
        0.0115 * np.exp(-(experiment_day - 1) / 3.5),
        0.0,
    )
    # Slight learning friction / negative tail on desktop IN? No, keep it clean & realistic.
    is_treat = variant == "treatment"
    conv_prob = np.clip(base_rate + np.where(is_treat, steady_lift + novelty_boost, 0.0), 0.01, 0.90)
    converted = rng.binomial(1, conv_prob).astype(int)

    # Guardrail 1: Checkout page load latency (ms) — log-normal distribution
    base_mu = np.log(
        np.where(device == "mobile", 1180.0, np.where(device == "tablet", 980.0, 820.0))
        * np.where(country == "IN", 1.25, 1.0)
    )
    treat_latency_mult = np.where(
        is_treat,
        np.where(device == "mobile", 1.11, np.where(device == "tablet", 1.07, 1.04)),
        1.0,
    )
    page_load_ms = rng.lognormal(mean=base_mu + np.log(treat_latency_mult), sigma=0.34)
    page_load_ms = np.round(page_load_ms, 1)

    # Guardrail 2: Payment error rate (per checkout session)
    err_prob = (
        0.017
        + np.where(device == "mobile", 0.005, 0.0)
        + np.where(country == "IN", 0.007, 0.0)
        + np.where(is_treat, 0.0022, 0.0)
    )
    err_prob = np.clip(err_prob, 0.002, 0.15)
    payment_error = rng.binomial(1, err_prob).astype(int)

    # Revenue / Order Value (conditional on conversion)
    aov_base = (
        82.0
        * np.where(device == "desktop", 1.18, np.where(device == "tablet", 1.02, 0.89))
        * np.where(country == "IN", 0.62, np.where(country == "US", 1.10, 0.96))
        * np.where(user_type == "returning", 1.08, 0.90)
    )
    # Express checkout enables slightly smaller quick impulse orders (-1.6% AOV)
    aov_mult = np.where(is_treat, 0.984, 1.0)
    raw_order_value = rng.lognormal(mean=np.log(aov_base * aov_mult) - 0.5 * 0.48**2, sigma=0.48)
    order_value_usd = np.where(converted == 1, np.round(raw_order_value, 2), 0.0)

    # Guardrail 3: 14-day refund rate (conditional on conversion)
    # One-click mobile checkout causes a modest rise in accidental purchases/refunds
    refund_prob = (
        0.041
        + np.where(device == "mobile", 0.006, 0.0)
        + np.where(is_treat & (device == "mobile"), 0.012, 0.0)
        + np.where(is_treat & (device != "mobile"), 0.002, 0.0)
    )
    refund_prob = np.clip(refund_prob, 0.005, 0.25)
    refunded = np.where(converted == 1, rng.binomial(1, refund_prob), 0).astype(int)

    # Guardrail 4: Support ticket rate (per randomized user)
    ticket_prob = (
        0.0085
        + np.where(payment_error == 1, 0.055, 0.0)
        + np.where(refunded == 1, 0.140, 0.0)
        + np.where(is_treat, 0.0005, 0.0)
    )
    ticket_prob = np.clip(ticket_prob, 0.001, 0.50)
    support_ticket = rng.binomial(1, ticket_prob).astype(int)

    # Plant internal/QA & bot flags BEFORE injecting log artifacts
    is_internal = (rng.random(n_users) < 0.004).astype(int)
    is_bot = ((is_internal == 0) & (rng.random(n_users) < 0.005)).astype(int)
    # Make bot records look visibly anomalous (tiny latency, zero conversion)
    page_load_ms = np.where(is_bot == 1, np.round(rng.uniform(12.0, 38.0, size=n_users), 1), page_load_ms)
    converted = np.where(is_bot == 1, 0, converted)
    order_value_usd = np.where(is_bot == 1, 0.0, order_value_usd)
    refunded = np.where(is_bot == 1, 0, refunded)

    df = pd.DataFrame(
        {
            "event_id": [f"evt_{i:07d}" for i in range(1, n_users + 1)],
            "user_id": user_ids,
            "timestamp": timestamps,
            "experiment_day": experiment_day.astype(int),
            "variant": variant,
            "user_type": user_type,
            "device": device,
            "country": country,
            "channel": channel,
            "page_load_ms": page_load_ms.astype(float),
            "payment_error": payment_error,
            "converted": converted,
            "order_value_usd": order_value_usd.astype(float),
            "refunded": refunded,
            "support_ticket": support_ticket,
            "is_internal": is_internal,
            "is_bot": is_bot,
        }
    )

    # --- Plant realistic raw telemetry quality issues ---
    # 1. Missing values: client beacon timeout (page_load_ms) & geo-IP lookup failure (country)
    null_lat_idx = rng.choice(df.index, size=int(0.015 * len(df)), replace=False)
    df.loc[null_lat_idx, "page_load_ms"] = np.nan

    null_cty_idx = rng.choice(df.index, size=int(0.003 * len(df)), replace=False)
    df.loc[null_cty_idx, "country"] = None

    # 2. Corrupted / impossible numeric values (negative latency or negative order value)
    non_null_lat = df.index[df["page_load_ms"].notna()]
    neg_lat_idx = rng.choice(non_null_lat, size=85, replace=False)
    df.loc[neg_lat_idx, "page_load_ms"] = -np.round(rng.uniform(5.0, 240.0, size=85), 1)

    conv_idx = df.index[df["converted"] == 1]
    neg_aov_idx = rng.choice(conv_idx, size=45, replace=False)
    df.loc[neg_aov_idx, "order_value_usd"] = -np.round(rng.uniform(10.0, 120.0, size=45), 2)

    # 3. Cross-variant contamination ("flicker": user saw both control and treatment)
    clean_candidates = df.index[(df["is_internal"] == 0) & (df["is_bot"] == 0)]
    flicker_idx = rng.choice(clean_candidates, size=460, replace=False)
    flicker_rows = df.loc[flicker_idx].copy()
    flicker_rows["event_id"] = [f"evt_flk_{i:05d}" for i in range(1, len(flicker_rows) + 1)]
    flicker_rows["variant"] = np.where(flicker_rows["variant"] == "control", "treatment", "control")
    flicker_rows["timestamp"] = flicker_rows["timestamp"] + pd.to_timedelta(
        rng.integers(30, 7200, size=len(flicker_rows)), unit="s"
    )

    # 4. Exact duplicate retry log rows (same event_id & payload)
    dup_idx = rng.choice(df.index, size=1_280, replace=False)
    dup_rows = df.loc[dup_idx].copy()

    raw_df = pd.concat([df, flicker_rows, dup_rows], ignore_index=True)
    raw_df = raw_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    metadata: dict[str, Any] = {
        "dataset_label": "SYNTHETIC — Generated for Portfolio Demonstration",
        "is_synthetic": True,
        "license": "MIT",
        "experiment_id": "exp_checkout_express_v1",
        "experiment_name": "1-Page Express Checkout vs. 3-Step Legacy Checkout",
        "seed": seed,
        "start_date": START_DATE.isoformat(),
        "duration_days": EXPERIMENT_DAYS,
        "expected_split": {"control": 0.5, "treatment": 0.5},
        "raw_row_count": int(len(raw_df)),
        "raw_unique_users": int(raw_df["user_id"].nunique()),
        "planted_artifacts": {
            "exact_duplicate_rows": int(len(dup_rows)),
            "cross_variant_flicker_users": int(len(flicker_rows)),
            "internal_users": int((df["is_internal"] == 1).sum()),
            "bot_users": int((df["is_bot"] == 1).sum()),
            "null_page_load_ms_rows": int(len(null_lat_idx)),
            "null_country_rows": int(len(null_cty_idx)),
            "negative_page_load_ms_rows": 85,
            "negative_order_value_rows": 45,
        },
        "dgp_notes": (
            "True conversion lift is heterogeneous (mobile +0.85 pp, tablet +0.25 pp, "
            "desktop +0.10 pp) with a decaying novelty effect on returning users "
            "(+1.15 pp * exp(-(day-1)/3.5)). Guardrails include heavier JS latency "
            "(+4% desktop to +11% mobile), +0.22 pp payment errors, +1.2 pp mobile "
            "refund rate among buyers, and -1.6% conditional AOV."
        ),
    }
    return raw_df, metadata


def generate_srm_case_study(
    n_users: int = 20_000,
    seed: int = SRM_CASE_SEED,
) -> pd.DataFrame:
    """Generate a secondary synthetic dataset with a severe mobile logging SRM bug."""
    rng = np.random.default_rng(seed)
    user_ids = np.array([f"srm_u_{i:06d}" for i in range(1, n_users + 1)])
    variant = np.where(rng.random(n_users) < 0.5, "treatment", "control")
    device = rng.choice(["mobile", "desktop", "tablet"], size=n_users, p=[0.58, 0.34, 0.08])
    country = rng.choice(["US", "UK", "IN", "DE", "CA"], size=n_users, p=[0.42, 0.20, 0.18, 0.12, 0.08])
    experiment_day = rng.integers(1, 15, size=n_users)

    # Naive conversion simulation before dropping records
    conv_prob = 0.12 + np.where(device == "desktop", 0.03, -0.02) + np.where(variant == "treatment", 0.005, 0.0)
    converted = rng.binomial(1, np.clip(conv_prob, 0.01, 0.9)).astype(int)

    df = pd.DataFrame(
        {
            "event_id": [f"srm_evt_{i:06d}" for i in range(1, n_users + 1)],
            "user_id": user_ids,
            "experiment_day": experiment_day.astype(int),
            "variant": variant,
            "device": device,
            "country": country,
            "converted": converted,
        }
    )

    # Simulated client-side SDK logging drop: 11% of treatment mobile sessions fail to log
    # (biasing observed treatment share downward AND artificially inflating conversion rate
    # if low-intent mobile users are preferentially dropped!)
    drop_mask = (df["variant"] == "treatment") & (df["device"] == "mobile") & (rng.random(len(df)) < 0.115)
    return df.loc[~drop_mask].reset_index(drop=True)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    primary_df, metadata = generate_primary_experiment()
    primary_path = RAW_DIR / "experiment_events.parquet"
    primary_df.to_parquet(primary_path, index=False)

    srm_df = generate_srm_case_study()
    srm_path = RAW_DIR / "srm_case_study.parquet"
    srm_df.to_parquet(srm_path, index=False)

    meta_path = RAW_DIR / "dataset_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Generated synthetic primary dataset: {primary_path} ({len(primary_df):,} rows)")
    print(f"Generated synthetic SRM case study:  {srm_path} ({len(srm_df):,} rows)")
    print(f"Saved metadata:                      {meta_path}")


if __name__ == "__main__":
    main()
