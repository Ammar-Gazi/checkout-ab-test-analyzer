"""Phase 6: Experimentation Pitfalls Lab.

Demonstrates three critical real-world pitfalls on the actual checkout dataset
plus reproducible Monte Carlo null simulations:
1. Peeking (optional stopping): cumulative daily z-test vs. Lan-DeMets
   O'Brien-Fleming sequential alpha-spending boundary + null A/A simulation.
2. Multiple testing: slice-by-slice conversion & guardrail testing across
   segments with raw vs. Bonferroni, Holm-Bonferroni, and Benjamini-Hochberg
   (FDR) corrections + null FWER simulation.
3. Novelty effect: early (Days 1-7) vs. steady-state (Days 8-21) conversion lift
   by user tenure (returning vs. new), plus OLS trend-slope regression.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from src.stats_tests import test_proportion_metric


def _obf_cumulative_alpha(info_frac: float, alpha: float = 0.05) -> float:
    """Lan-DeMets O'Brien-Fleming alpha-spending function."""
    t = max(min(info_frac, 1.0), 1e-6)
    z_half = norm.ppf(1.0 - alpha / 2.0)
    return float(2.0 * (1.0 - norm.cdf(z_half / math.sqrt(t))))


def analyze_peeking(df: pd.DataFrame, alpha: float = 0.05) -> dict[str, Any]:
    """Compute cumulative daily z-stats and compare naive vs O'Brien-Fleming stops."""
    max_day = int(df["experiment_day"].max())
    total_n = len(df)
    rows = []
    prev_spent = 0.0

    for day in range(1, max_day + 1):
        sub = df[df["experiment_day"] <= day]
        ctrl = sub[sub["variant"] == "control"]
        treat = sub[sub["variant"] == "treatment"]
        res = test_proportion_metric(
            int(ctrl["converted"].sum()), len(ctrl), int(treat["converted"].sum()), len(treat), alpha=alpha
        )
        info_frac = len(sub) / total_n
        cum_spent = _obf_cumulative_alpha(info_frac, alpha=alpha)
        inc_alpha = max(cum_spent - prev_spent, 1e-12)
        prev_spent = cum_spent

        # Conservative OBF critical z at this look (illustrative alpha-spending boundary)
        obf_z_crit = float(norm.ppf(1.0 - inc_alpha / 2.0))
        obf_z_crit = min(obf_z_crit, 8.0)

        rows.append(
            {
                "experiment_day": day,
                "cum_users": int(len(sub)),
                "info_fraction": float(info_frac),
                "control_rate": res["control_value"],
                "treatment_rate": res["treatment_value"],
                "abs_diff": res["abs_diff"],
                "rel_lift": res["rel_lift"],
                "ci_low": res["ci_low"],
                "ci_high": res["ci_high"],
                "z_stat": res["statistic"],
                "p_value": res["p_value"],
                "naive_z_crit": float(norm.ppf(1.0 - alpha / 2.0)),
                "obf_z_crit": obf_z_crit,
                "obf_incremental_alpha": float(inc_alpha),
                "naive_significant": bool(abs(res["statistic"]) >= norm.ppf(1.0 - alpha / 2.0)),
                "obf_significant": bool(abs(res["statistic"]) >= obf_z_crit),
            }
        )

    daily_df = pd.DataFrame(rows)
    naive_first_day = (
        int(daily_df.loc[daily_df["naive_significant"], "experiment_day"].iloc[0])
        if daily_df["naive_significant"].any()
        else None
    )
    obf_first_day = (
        int(daily_df.loc[daily_df["obf_significant"], "experiment_day"].iloc[0])
        if daily_df["obf_significant"].any()
        else None
    )

    # Empirical A/A peeking simulation (null p_c = p_t = 0.12, 21 daily looks, 4,000 experiments)
    sim = simulate_peeking_fpr(n_sims=4_000, looks=max_day, users_per_arm_per_look=2_400, p0=0.12, alpha=alpha, seed=7)

    return {
        "trajectory_df": daily_df,
        "naive_first_sig_day": naive_first_day,
        "obf_first_sig_day": obf_first_day,
        "day_3_snapshot": daily_df.loc[daily_df["experiment_day"] == 3].iloc[0].to_dict(),
        "final_day_snapshot": daily_df.iloc[-1].to_dict(),
        "aa_peeking_simulation": sim,
    }


def simulate_peeking_fpr(
    n_sims: int = 4_000,
    looks: int = 21,
    users_per_arm_per_look: int = 2_400,
    p0: float = 0.12,
    alpha: float = 0.05,
    seed: int = 7,
) -> dict[str, Any]:
    """Simulate empirical Type I error inflation from daily peeking under H0."""
    rng = np.random.default_rng(seed)
    c_daily = rng.binomial(users_per_arm_per_look, p0, size=(n_sims, looks))
    t_daily = rng.binomial(users_per_arm_per_look, p0, size=(n_sims, looks))

    c_cum = np.cumsum(c_daily, axis=1)
    t_cum = np.cumsum(t_daily, axis=1)
    n_cum = users_per_arm_per_look * np.arange(1, looks + 1)[None, :]

    p_c = c_cum / n_cum
    p_t = t_cum / n_cum
    p_pool = (c_cum + t_cum) / (2.0 * n_cum)
    se = np.sqrt(2.0 * p_pool * (1.0 - p_pool) / n_cum)
    z_scores = (p_t - p_c) / np.where(se > 0, se, 1.0)

    z_crit = norm.ppf(1.0 - alpha / 2.0)
    naive_fpr = float((np.abs(z_scores) >= z_crit).any(axis=1).mean())
    fixed_fpr = float((np.abs(z_scores[:, -1]) >= z_crit).mean())

    # Cumulative FPR curve by number of peeks
    curve = [
        {"peek_day": int(k + 1), "cumulative_fpr": float((np.abs(z_scores[:, : k + 1]) >= z_crit).any(axis=1).mean())}
        for k in range(looks)
    ]

    return {
        "n_simulations": n_sims,
        "looks": looks,
        "p0": p0,
        "nominal_alpha": alpha,
        "fixed_horizon_fpr": fixed_fpr,
        "daily_peeking_fpr": naive_fpr,
        "fpr_inflation_multiplier": float(naive_fpr / alpha) if alpha > 0 else float("nan"),
        "cumulative_fpr_curve": curve,
    }


def analyze_multiple_testing(df: pd.DataFrame, alpha: float = 0.05) -> dict[str, Any]:
    """Run subgroup conversion tests across granular segments and apply corrections."""
    rows = []

    # 1. Single-factor segments (excluding rare UNKNOWN geo for clean power)
    for col in ("device", "user_type", "country", "channel"):
        for level in sorted(df[col].dropna().unique()):
            if str(level) == "UNKNOWN":
                continue
            sub = df[df[col] == level]
            ctrl = sub[sub["variant"] == "control"]
            treat = sub[sub["variant"] == "treatment"]
            if len(ctrl) < 200 or len(treat) < 200:
                continue
            res = test_proportion_metric(
                int(ctrl["converted"].sum()), len(ctrl), int(treat["converted"].sum()), len(treat), alpha=alpha
            )
            rows.append(
                {
                    "family": "single_factor",
                    "dimension": col,
                    "segment": str(level),
                    "n_control": res["n_control"],
                    "n_treatment": res["n_treatment"],
                    "total_users": res["n_control"] + res["n_treatment"],
                    "control_rate": res["control_value"],
                    "treatment_rate": res["treatment_value"],
                    "abs_diff": res["abs_diff"],
                    "rel_lift": res["rel_lift"],
                    "ci_low": res["ci_low"],
                    "ci_high": res["ci_high"],
                    "p_raw": res["p_value"],
                }
            )

    # 2. Interaction grid: device x country (15 cells) — classic "slice fishing" trap
    valid_cty = df[df["country"] != "UNKNOWN"]
    for dev in sorted(valid_cty["device"].unique()):
        for cty in sorted(valid_cty["country"].unique()):
            sub = valid_cty[(valid_cty["device"] == dev) & (valid_cty["country"] == cty)]
            ctrl = sub[sub["variant"] == "control"]
            treat = sub[sub["variant"] == "treatment"]
            if len(ctrl) < 200 or len(treat) < 200:
                continue
            res = test_proportion_metric(
                int(ctrl["converted"].sum()), len(ctrl), int(treat["converted"].sum()), len(treat), alpha=alpha
            )
            rows.append(
                {
                    "family": "device_x_country",
                    "dimension": "device_x_country",
                    "segment": f"{dev} | {cty}",
                    "n_control": res["n_control"],
                    "n_treatment": res["n_treatment"],
                    "total_users": res["n_control"] + res["n_treatment"],
                    "control_rate": res["control_value"],
                    "treatment_rate": res["treatment_value"],
                    "abs_diff": res["abs_diff"],
                    "rel_lift": res["rel_lift"],
                    "ci_low": res["ci_low"],
                    "ci_high": res["ci_high"],
                    "p_raw": res["p_value"],
                }
            )

    seg_df = pd.DataFrame(rows)
    pvals = seg_df["p_raw"].values

    rej_raw = pvals < alpha
    rej_bonf, p_bonf, _, _ = multipletests(pvals, alpha=alpha, method="bonferroni")
    rej_holm, p_holm, _, _ = multipletests(pvals, alpha=alpha, method="holm")
    rej_bh, p_bh, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")

    seg_df["sig_raw"] = rej_raw
    seg_df["p_bonferroni"] = p_bonf
    seg_df["sig_bonferroni"] = rej_bonf
    seg_df["p_holm"] = p_holm
    seg_df["sig_holm"] = rej_holm
    seg_df["p_bh"] = p_bh
    seg_df["sig_bh"] = rej_bh
    seg_df = seg_df.sort_values("p_raw").reset_index(drop=True)

    # Also compute exact theoretical FWER across m independent null tests
    m = len(seg_df)
    theoretical_fwer = float(1.0 - (1.0 - alpha) ** m)

    # Empirical check with 20 independent null tests
    rng = np.random.default_rng(19)
    null_p = rng.uniform(0.0, 1.0, size=(5_000, m))
    emp_fwer_raw = float((null_p < alpha).any(axis=1).mean())
    emp_fwer_bonf = float((null_p < (alpha / m)).any(axis=1).mean())

    return {
        "segments_df": seg_df,
        "num_tests": int(m),
        "raw_significant_count": int(seg_df["sig_raw"].sum()),
        "bonferroni_significant_count": int(seg_df["sig_bonferroni"].sum()),
        "holm_significant_count": int(seg_df["sig_holm"].sum()),
        "bh_significant_count": int(seg_df["sig_bh"].sum()),
        "theoretical_fwer_if_all_null": theoretical_fwer,
        "empirical_fwer_raw_sim": emp_fwer_raw,
        "empirical_fwer_bonferroni_sim": emp_fwer_bonf,
        "sim_trials": 5_000,
    }


def analyze_novelty_effect(
    df: pd.DataFrame,
    cooldown_days: int = 7,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare early vs post-novelty windows across returning vs new users."""
    window_rows = []
    for cohort in ("all", "returning", "new"):
        c_df = df if cohort == "all" else df[df["user_type"] == cohort]
        for label, mask in (
            (f"Early (Days 1-{cooldown_days})", c_df["experiment_day"] <= cooldown_days),
            (f"Steady-State (Days {cooldown_days + 1}-21)", c_df["experiment_day"] > cooldown_days),
            ("Full Window (Days 1-21)", pd.Series(True, index=c_df.index)),
        ):
            sub = c_df.loc[mask]
            ctrl = sub[sub["variant"] == "control"]
            treat = sub[sub["variant"] == "treatment"]
            res = test_proportion_metric(
                int(ctrl["converted"].sum()), len(ctrl), int(treat["converted"].sum()), len(treat), alpha=alpha
            )
            window_rows.append(
                {
                    "cohort": cohort,
                    "window": label,
                    "n_control": res["n_control"],
                    "n_treatment": res["n_treatment"],
                    "control_rate": res["control_value"],
                    "treatment_rate": res["treatment_value"],
                    "abs_diff": res["abs_diff"],
                    "rel_lift": res["rel_lift"],
                    "ci_low": res["ci_low"],
                    "ci_high": res["ci_high"],
                    "p_value": res["p_value"],
                    "significant": res["significant"],
                }
            )
    windows_df = pd.DataFrame(window_rows)

    # Daily conversion lift time series split by cohort
    daily_rows = []
    for cohort in ("all", "returning", "new"):
        c_df = df if cohort == "all" else df[df["user_type"] == cohort]
        for day in sorted(c_df["experiment_day"].unique()):
            sub = c_df[c_df["experiment_day"] == day]
            ctrl = sub[sub["variant"] == "control"]
            treat = sub[sub["variant"] == "treatment"]
            res = test_proportion_metric(
                int(ctrl["converted"].sum()), len(ctrl), int(treat["converted"].sum()), len(treat), alpha=alpha
            )
            daily_rows.append(
                {
                    "cohort": cohort,
                    "experiment_day": int(day),
                    "control_rate": res["control_value"],
                    "treatment_rate": res["treatment_value"],
                    "abs_diff": res["abs_diff"],
                    "ci_low": res["ci_low"],
                    "ci_high": res["ci_high"],
                }
            )
    daily_lift_df = pd.DataFrame(daily_rows)

    # Formal OLS regression with HC3 robust SEs testing lift decay over time
    trend_results = {}
    for cohort in ("returning", "new", "all"):
        sub = daily_lift_df[daily_lift_df["cohort"] == cohort].copy()
        X = sm.add_constant(sub["experiment_day"].values)
        model = sm.OLS(sub["abs_diff"].values, X).fit(cov_type="HC3")
        trend_results[cohort] = {
            "slope_per_day_pp": float(model.params[1] * 100.0),
            "slope_se_pp": float(model.bse[1] * 100.0),
            "p_value": float(model.pvalues[1]),
            "significant_decay": bool(model.params[1] < 0 and model.pvalues[1] < alpha),
            "intercept_pp": float(model.params[0] * 100.0),
        }

    # Difference-in-differences test on early vs late lift within returning vs new users
    ret_early = windows_df.query("cohort == 'returning' and window.str.startswith('Early')").iloc[0]
    ret_late = windows_df.query("cohort == 'returning' and window.str.startswith('Steady')").iloc[0]
    new_early = windows_df.query("cohort == 'new' and window.str.startswith('Early')").iloc[0]
    new_late = windows_df.query("cohort == 'new' and window.str.startswith('Steady')").iloc[0]

    novelty_detected = bool(
        trend_results["returning"]["significant_decay"]
        and (ret_early["abs_diff"] - ret_late["abs_diff"]) > 0.003
    )

    return {
        "cooldown_days": cooldown_days,
        "windows_df": windows_df,
        "daily_lift_df": daily_lift_df,
        "trend_regression": trend_results,
        "returning_early_vs_late_drop_pp": float((ret_early["abs_diff"] - ret_late["abs_diff"]) * 100.0),
        "new_early_vs_late_drop_pp": float((new_early["abs_diff"] - new_late["abs_diff"]) * 100.0),
        "novelty_effect_detected": novelty_detected,
    }
