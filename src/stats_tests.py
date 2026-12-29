"""Phase 5: Statistical Hypothesis Testing, Confidence Intervals, and Effect Sizes.

Implements:
- Proportions: Two-proportion z-test, Newcombe-Wilson 95% CI, delta-method
  relative-lift CI, Cohen's h.
- Continuous: Welch's t-test, Welch-Satterthwaite 95% CI, Percentile Bootstrap
  95% CI (for skewed revenue/latency), Mann-Whitney U robustness check, Cohen's d,
  and p50/p95 quantiles for latency.
- Guardrail status evaluation against pre-specified tolerance thresholds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, t as student_t, ttest_ind
from statsmodels.stats.proportion import proportion_confint, proportion_effectsize, proportions_ztest

from src.experiment_design import METRICS, MetricSpec


def _cohens_h_label(h: float) -> str:
    ah = abs(h)
    if ah < 0.05:
        return "negligible"
    if ah < 0.20:
        return "very small"
    if ah < 0.50:
        return "small"
    if ah < 0.80:
        return "medium"
    return "large"


def _cohens_d_label(d: float) -> str:
    ad = abs(d)
    if ad < 0.10:
        return "negligible"
    if ad < 0.20:
        return "very small"
    if ad < 0.50:
        return "small"
    if ad < 0.80:
        return "medium"
    return "large"


def newcombe_wilson_diff_ci(
    k_treat: int,
    n_treat: int,
    k_ctrl: int,
    n_ctrl: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute Newcombe's hybrid score (Method 10) CI for p_treat - p_ctrl."""
    p_t = k_treat / n_treat
    p_c = k_ctrl / n_ctrl
    l_t, u_t = proportion_confint(k_treat, n_treat, alpha=alpha, method="wilson")
    l_c, u_c = proportion_confint(k_ctrl, n_ctrl, alpha=alpha, method="wilson")
    ci_low = (p_t - p_c) - math.sqrt((p_t - l_t) ** 2 + (u_c - p_c) ** 2)
    ci_high = (p_t - p_c) + math.sqrt((u_t - p_t) ** 2 + (p_c - l_c) ** 2)
    return float(ci_low), float(ci_high)


def test_proportion_metric(
    k_ctrl: int,
    n_ctrl: int,
    k_treat: int,
    n_treat: int,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run two-sided two-proportion z-test with Newcombe-Wilson CI and Cohen's h."""
    p_c = k_ctrl / n_ctrl
    p_t = k_treat / n_treat
    abs_diff = p_t - p_c
    rel_lift = (p_t / p_c - 1.0) if p_c > 0 else float("nan")

    z_stat, p_val = proportions_ztest([k_treat, k_ctrl], [n_treat, n_ctrl], alternative="two-sided")
    ci_low, ci_high = newcombe_wilson_diff_ci(k_treat, n_treat, k_ctrl, n_ctrl, alpha=alpha)

    # Also compute unpooled Wald CI for comparison
    z_crit = norm.ppf(1.0 - alpha / 2.0)
    se_unpooled = math.sqrt(p_c * (1.0 - p_c) / n_ctrl + p_t * (1.0 - p_t) / n_treat)
    wald_low = abs_diff - z_crit * se_unpooled
    wald_high = abs_diff + z_crit * se_unpooled

    # Delta-method CI for relative lift (p_t / p_c - 1)
    if p_c > 0 and p_t > 0:
        ratio = p_t / p_c
        se_ratio = ratio * math.sqrt((1.0 - p_t) / (n_treat * p_t) + (1.0 - p_c) / (n_ctrl * p_c))
        rel_ci_low = ratio - 1.0 - z_crit * se_ratio
        rel_ci_high = ratio - 1.0 + z_crit * se_ratio
    else:
        rel_ci_low = float("nan")
        rel_ci_high = float("nan")

    h = float(proportion_effectsize(p_t, p_c))

    return {
        "n_control": int(n_ctrl),
        "n_treatment": int(n_treat),
        "k_control": int(k_ctrl),
        "k_treatment": int(k_treat),
        "control_value": float(p_c),
        "treatment_value": float(p_t),
        "abs_diff": float(abs_diff),
        "rel_lift": float(rel_lift),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "wald_ci_low": float(wald_low),
        "wald_ci_high": float(wald_high),
        "rel_ci_low": float(rel_ci_low),
        "rel_ci_high": float(rel_ci_high),
        "test_name": "Two-proportion z-test (pooled) + Newcombe-Wilson CI",
        "statistic": float(z_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < alpha),
        "effect_size_name": "Cohen's h",
        "effect_size": h,
        "effect_size_label": _cohens_h_label(h),
    }


def _bootstrap_mean_diff_ci(
    x_ctrl: np.ndarray,
    x_treat: np.ndarray,
    n_boot: int = 2_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Memory-safe chunked percentile bootstrap CI for mean(treat) - mean(ctrl)."""
    rng = np.random.default_rng(seed)
    n_c = len(x_ctrl)
    n_t = len(x_treat)
    diffs = np.empty(n_boot, dtype=float)
    chunk = 250
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        m = end - start
        c_means = x_ctrl[rng.integers(0, n_c, size=(m, n_c))].mean(axis=1)
        t_means = x_treat[rng.integers(0, n_t, size=(m, n_t))].mean(axis=1)
        diffs[start:end] = t_means - c_means
    low, high = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def test_continuous_metric(
    ctrl: pd.Series | np.ndarray,
    treat: pd.Series | np.ndarray,
    alpha: float = 0.05,
    n_boot: int = 1_500,
    run_mann_whitney: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Welch's t-test, Welch CI, bootstrap CI, Cohen's d, and optional Mann-Whitney U."""
    x_c = np.asarray(pd.Series(ctrl).dropna(), dtype=float)
    x_t = np.asarray(pd.Series(treat).dropna(), dtype=float)
    n_c, n_t = len(x_c), len(x_t)

    mean_c = float(x_c.mean())
    mean_t = float(x_t.mean())
    var_c = float(x_c.var(ddof=1))
    var_t = float(x_t.var(ddof=1))
    diff = mean_t - mean_c
    rel_lift = (mean_t / mean_c - 1.0) if mean_c != 0 else float("nan")

    t_stat, p_val = ttest_ind(x_t, x_c, equal_var=False)

    se = math.sqrt(var_c / n_c + var_t / n_t)
    # Welch-Satterthwaite degrees of freedom
    df_num = (var_c / n_c + var_t / n_t) ** 2
    df_den = ((var_c / n_c) ** 2) / (n_c - 1) + ((var_t / n_t) ** 2) / (n_t - 1)
    df_welch = df_num / df_den if df_den > 0 else float(n_c + n_t - 2)
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df_welch))
    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se

    # Bootstrap CI for skewed robustness (use vectorized chunk size safe for memory)
    boot_low, boot_high = _bootstrap_mean_diff_ci(x_c, x_t, n_boot=n_boot, alpha=alpha, seed=seed)

    # Pooled Cohen's d
    sp = math.sqrt(((n_c - 1) * var_c + (n_t - 1) * var_t) / (n_c + n_t - 2))
    d = diff / sp if sp > 0 else 0.0

    # Relative CI via delta-method-style ratio approximation using Welch SE
    rel_ci_low = ci_low / abs(mean_c) if mean_c != 0 else float("nan")
    rel_ci_high = ci_high / abs(mean_c) if mean_c != 0 else float("nan")

    res: dict[str, Any] = {
        "n_control": int(n_c),
        "n_treatment": int(n_t),
        "control_value": mean_c,
        "treatment_value": mean_t,
        "control_p50": float(np.percentile(x_c, 50)),
        "treatment_p50": float(np.percentile(x_t, 50)),
        "control_p95": float(np.percentile(x_c, 95)),
        "treatment_p95": float(np.percentile(x_t, 95)),
        "abs_diff": float(diff),
        "rel_lift": float(rel_lift),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "bootstrap_ci_low": boot_low,
        "bootstrap_ci_high": boot_high,
        "rel_ci_low": float(rel_ci_low),
        "rel_ci_high": float(rel_ci_high),
        "welch_df": float(df_welch),
        "test_name": "Welch's t-test + Percentile Bootstrap CI",
        "statistic": float(t_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < alpha),
        "effect_size_name": "Cohen's d",
        "effect_size": float(d),
        "effect_size_label": _cohens_d_label(d),
    }

    if run_mann_whitney:
        u_stat, mw_p = mannwhitneyu(x_t, x_c, alternative="two-sided")
        res["mann_whitney_u"] = float(u_stat)
        res["mann_whitney_p"] = float(mw_p)

    return res


def _evaluate_guardrail(spec: MetricSpec, result: dict[str, Any]) -> str:
    """Classify guardrail outcome: PASS, WATCH, or BREACH."""
    if spec.role != "guardrail" or spec.max_acceptable_regression is None:
        return "N/A"
    # All guardrails here have direction_desired == "decrease" (higher is worse)
    diff = result["abs_diff"]
    sig = result["significant"]
    tol = spec.max_acceptable_regression
    if sig and diff > tol:
        return "BREACH"
    if (sig and diff > 0) or result["ci_high"] > tol:
        return "WATCH"
    return "PASS"


def run_all_metric_tests(
    df: pd.DataFrame,
    alpha: float = 0.05,
    n_boot: int = 1_000,
) -> list[dict[str, Any]]:
    """Run all primary, secondary, and guardrail tests defined in experiment_design."""
    ctrl = df[df["variant"] == "control"]
    treat = df[df["variant"] == "treatment"]
    buyers_ctrl = ctrl[ctrl["converted"] == 1]
    buyers_treat = treat[treat["converted"] == 1]

    results: list[dict[str, Any]] = []
    for idx, spec in enumerate(METRICS):
        if spec.key == "converted":
            res = test_proportion_metric(
                int(ctrl["converted"].sum()), len(ctrl), int(treat["converted"].sum()), len(treat), alpha=alpha
            )
        elif spec.key == "revenue_per_user":
            res = test_continuous_metric(
                ctrl["revenue_per_user"], treat["revenue_per_user"], alpha=alpha, n_boot=n_boot, seed=100 + idx
            )
        elif spec.key == "order_value_conditional":
            res = test_continuous_metric(
                buyers_ctrl["revenue_per_user"],
                buyers_treat["revenue_per_user"],
                alpha=alpha,
                n_boot=n_boot,
                run_mann_whitney=True,
                seed=100 + idx,
            )
        elif spec.key == "page_load_ms":
            res = test_continuous_metric(
                ctrl["page_load_ms"],
                treat["page_load_ms"],
                alpha=alpha,
                n_boot=n_boot,
                run_mann_whitney=True,
                seed=100 + idx,
            )
        elif spec.key == "payment_error":
            res = test_proportion_metric(
                int(ctrl["payment_error"].sum()),
                len(ctrl),
                int(treat["payment_error"].sum()),
                len(treat),
                alpha=alpha,
            )
        elif spec.key == "refunded_conditional":
            res = test_proportion_metric(
                int(buyers_ctrl["refunded"].sum()),
                len(buyers_ctrl),
                int(buyers_treat["refunded"].sum()),
                len(buyers_treat),
                alpha=alpha,
            )
        elif spec.key == "support_ticket":
            res = test_proportion_metric(
                int(ctrl["support_ticket"].sum()),
                len(ctrl),
                int(treat["support_ticket"].sum()),
                len(treat),
                alpha=alpha,
            )
        else:
            raise ValueError(f"Unsupported metric key: {spec.key}")

        res.update(
            {
                "key": spec.key,
                "name": spec.name,
                "role": spec.role,
                "metric_type": spec.metric_type,
                "unit": spec.unit,
                "direction_desired": spec.direction_desired,
                "practical_threshold_label": spec.practical_threshold_label,
                "max_acceptable_regression": spec.max_acceptable_regression,
                "guardrail_status": _evaluate_guardrail(spec, res),
                "rationale": spec.rationale,
            }
        )
        results.append(res)

    return results
