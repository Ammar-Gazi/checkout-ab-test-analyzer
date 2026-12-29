"""Phase 3: Statistical Power, Sample Size, MDE, and Runtime Analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


def sample_size_two_proportion(
    baseline_rate: float,
    mde_relative: float,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
) -> dict[str, Any]:
    """Compute required sample size per arm using Cohen's h (arcsine) and Wald formula.

    Parameters
    ----------
    baseline_rate : float
        Baseline conversion rate in control (0 < p0 < 1).
    mde_relative : float
        Minimum detectable relative lift (e.g. 0.05 for +5% relative lift).
    alpha : float
        Two-sided significance level (Type I error rate).
    power : float
        Desired statistical power (1 - beta).
    ratio : float
        Allocation ratio n_treatment / n_control (1.0 for 50/50 split).
    """
    p0 = baseline_rate
    p1 = baseline_rate * (1.0 + mde_relative)
    if not (0.0 < p0 < 1.0 and 0.0 < p1 < 1.0):
        raise ValueError("Both baseline and target rates must be strictly between 0 and 1.")

    effect_h = float(abs(proportion_effectsize(p1, p0)))
    analysis = NormalIndPower()
    n_control_arcsine = math.ceil(
        analysis.solve_power(effect_size=effect_h, power=power, alpha=alpha, ratio=ratio, alternative="two-sided")
    )
    n_treatment_arcsine = math.ceil(n_control_arcsine * ratio)

    # Classic pooled/unpooled Wald formula for comparison
    z_alpha = norm.ppf(1.0 - alpha / 2.0)
    z_beta = norm.ppf(power)
    p_bar = (p0 + ratio * p1) / (1.0 + ratio)
    num = (
        z_alpha * math.sqrt((1.0 + 1.0 / ratio) * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p0 * (1.0 - p0) + p1 * (1.0 - p1) / ratio)
    ) ** 2
    n_control_wald = math.ceil(num / (p1 - p0) ** 2)
    n_treatment_wald = math.ceil(n_control_wald * ratio)

    return {
        "baseline_rate": p0,
        "target_rate": p1,
        "mde_relative": mde_relative,
        "mde_absolute": p1 - p0,
        "alpha": alpha,
        "power": power,
        "allocation_ratio": ratio,
        "cohens_h": effect_h,
        "n_control_required": n_control_arcsine,
        "n_treatment_required": n_treatment_arcsine,
        "total_required": n_control_arcsine + n_treatment_arcsine,
        "n_control_wald": n_control_wald,
        "n_treatment_wald": n_treatment_wald,
        "total_wald": n_control_wald + n_treatment_wald,
    }


def compute_achieved_power(
    baseline_rate: float,
    mde_relative: float,
    n_control: int,
    n_treatment: int,
    alpha: float = 0.05,
) -> float:
    """Compute achieved two-sided power for a given sample size and relative MDE."""
    p1 = min(max(baseline_rate * (1.0 + mde_relative), 1e-6), 1.0 - 1e-6)
    h = float(abs(proportion_effectsize(p1, baseline_rate)))
    ratio = n_treatment / n_control
    return float(
        NormalIndPower().power(effect_size=h, nobs1=n_control, alpha=alpha, ratio=ratio, alternative="two-sided")
    )


def solve_mde(
    baseline_rate: float,
    n_control: int,
    n_treatment: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, float]:
    """Solve for the minimum detectable relative and absolute lift at actual sample sizes."""
    ratio = n_treatment / n_control
    h_req = float(
        NormalIndPower().solve_power(effect_size=None, nobs1=n_control, alpha=alpha, power=power, ratio=ratio, alternative="two-sided")
    )

    def objective(delta: float) -> float:
        p1 = baseline_rate + delta
        return float(abs(proportion_effectsize(p1, baseline_rate))) - h_req

    upper = min(0.99 - baseline_rate, 0.50)
    mde_abs = float(brentq(objective, 1e-7, upper))
    return {
        "mde_absolute": mde_abs,
        "mde_relative": mde_abs / baseline_rate,
        "target_rate": baseline_rate + mde_abs,
        "cohens_h": h_req,
    }


def build_power_curves(
    baseline_rate: float,
    alpha: float = 0.05,
    mde_rel_values: tuple[float, ...] = (0.03, 0.05, 0.08),
    n_min: int = 5_000,
    n_max: int = 120_000,
    steps: int = 24,
) -> pd.DataFrame:
    """Return a tidy DataFrame of statistical power across sample sizes and MDEs."""
    ns = np.linspace(n_min, n_max, steps, dtype=int)
    rows = []
    for mde_rel in mde_rel_values:
        for n in ns:
            pwr = compute_achieved_power(baseline_rate, mde_rel, int(n), int(n), alpha=alpha)
            rows.append(
                {
                    "n_per_arm": int(n),
                    "total_users": int(2 * n),
                    "mde_relative": mde_rel,
                    "mde_label": f"+{mde_rel * 100:.0f}% rel (+{baseline_rate * mde_rel * 100:.2f} pp)",
                    "power": pwr,
                }
            )
    return pd.DataFrame(rows)


def run_power_summary(
    observed_baseline_rate: float,
    n_control: int,
    n_treatment: int,
    daily_users: float,
    alpha: float = 0.05,
    target_power: float = 0.80,
    target_mde_relative: float = 0.05,
) -> dict[str, Any]:
    """Generate complete pre-test planning and post-hoc sensitivity summary."""
    # Pre-test plan using rounded 12.0% historical baseline (documented assumption)
    planned = sample_size_two_proportion(
        baseline_rate=0.120,
        mde_relative=target_mde_relative,
        alpha=alpha,
        power=target_power,
    )
    estimated_days_needed = math.ceil(planned["total_required"] / daily_users) if daily_users > 0 else None

    # Sensitivity MDE at actual clean sample size (valid post-hoc diagnostic, unlike observed power)
    actual_mde = solve_mde(
        baseline_rate=observed_baseline_rate,
        n_control=n_control,
        n_treatment=n_treatment,
        alpha=alpha,
        power=target_power,
    )
    achieved_power_at_target_mde = compute_achieved_power(
        baseline_rate=observed_baseline_rate,
        mde_relative=target_mde_relative,
        n_control=n_control,
        n_treatment=n_treatment,
        alpha=alpha,
    )

    # Also check how long a post-novelty steady-state read needs (2 full weekly cycles = 14 days)
    min_business_days = 14
    return {
        "planned_assumption_baseline": 0.120,
        "planned": planned,
        "daily_clean_users_observed": float(daily_users),
        "estimated_runtime_days_for_power": estimated_days_needed,
        "recommended_min_runtime_days": max(estimated_days_needed or 0, min_business_days),
        "actual_clean_sample": {
            "n_control": int(n_control),
            "n_treatment": int(n_treatment),
            "total": int(n_control + n_treatment),
            "observed_control_rate": float(observed_baseline_rate),
            "achieved_power_for_5pct_rel_mde": float(achieved_power_at_target_mde),
            "detectable_mde_at_80pct_power": actual_mde,
            "is_powered_for_target_mde": bool(achieved_power_at_target_mde >= target_power),
        },
        "mde_sensitivity_grid": [
            sample_size_two_proportion(observed_baseline_rate, mde_rel, alpha=alpha, power=target_power)
            for mde_rel in (0.02, 0.03, 0.05, 0.08, 0.10)
        ],
    }
