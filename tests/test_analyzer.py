"""Unit and integration tests for the Checkout Flow A/B Test Analyzer."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_quality import check_srm
from src.decision import make_recommendation
from src.pitfalls import simulate_peeking_fpr
from src.power_analysis import compute_achieved_power, sample_size_two_proportion, solve_mde
from src.stats_tests import (
    newcombe_wilson_diff_ci,
    test_continuous_metric as run_continuous_metric_test,
    test_proportion_metric as run_proportion_metric_test,
)


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_sample_size_matches_expected_range() -> None:
    res = sample_size_two_proportion(baseline_rate=0.12, mde_relative=0.05, alpha=0.05, power=0.80)
    # Textbook two-sided 12.0% -> 12.6% at 80% power is ~46.5k - 47.5k per arm
    assert 45_000 <= res["n_control_required"] <= 49_000
    assert abs(res["n_control_required"] - res["n_control_wald"]) < 150


def test_solve_mde_roundtrip_power() -> None:
    mde = solve_mde(baseline_rate=0.12, n_control=50_000, n_treatment=50_000, alpha=0.05, power=0.80)
    pwr = compute_achieved_power(0.12, mde["mde_relative"], 50_000, 50_000, alpha=0.05)
    assert math.isclose(pwr, 0.80, abs_tol=1e-3)


def test_srm_pass_and_fail() -> None:
    srm_ok = check_srm(50_100, 49_900, expected_control_share=0.50)
    assert srm_ok["status"] == "PASS"
    assert srm_ok["p_value"] > 0.05

    srm_bad = check_srm(10_400, 9_600, expected_control_share=0.50)
    assert srm_bad["status"] == "FAIL"
    assert srm_bad["p_value"] < 1e-6


def test_proportion_test_and_newcombe_ci() -> None:
    res = run_proportion_metric_test(k_ctrl=600, n_ctrl=5_000, k_treat=700, n_treat=5_000, alpha=0.05)
    assert math.isclose(res["abs_diff"], 0.02, abs_tol=1e-9)
    assert res["ci_low"] < res["abs_diff"] < res["ci_high"]
    assert res["significant"] is True
    nw_low, nw_high = newcombe_wilson_diff_ci(700, 5_000, 600, 5_000)
    assert math.isclose(nw_low, res["ci_low"], abs_tol=1e-12)
    assert math.isclose(nw_high, res["ci_high"], abs_tol=1e-12)


def test_continuous_test_detects_shift() -> None:
    rng = np.random.default_rng(0)
    ctrl = rng.normal(100.0, 20.0, size=2_000)
    treat = rng.normal(104.0, 20.0, size=2_000)
    res = run_continuous_metric_test(ctrl, treat, alpha=0.05, n_boot=400, run_mann_whitney=True, seed=0)
    assert res["significant"] is True
    assert res["ci_low"] > 0
    assert res["bootstrap_ci_low"] > 0
    assert res["mann_whitney_p"] < 0.01


def test_peeking_simulation_inflates_fpr() -> None:
    sim = simulate_peeking_fpr(n_sims=1_000, looks=15, users_per_arm_per_look=1_000, p0=0.12, alpha=0.05, seed=1)
    assert 0.025 <= sim["fixed_horizon_fpr"] <= 0.08
    assert sim["daily_peeking_fpr"] > 0.15


def test_decision_blocks_on_srm_failure() -> None:
    bad_srm = check_srm(5_500, 4_500)
    dummy_metrics = [
        {"key": "converted", "name": "CVR", "role": "primary", "abs_diff": 0.05, "significant": True, "guardrail_status": "N/A"},
        {"key": "revenue_per_user", "name": "RPU", "role": "secondary", "abs_diff": 2.0, "rel_lift": 0.1, "p_value": 0.001, "guardrail_status": "N/A"},
    ]
    dummy_novelty = {
        "cooldown_days": 7,
        "windows_df": pd.DataFrame(
            [
                {"cohort": "all", "window": "Early (Days 1-7)", "abs_diff": 0.05, "p_value": 0.001},
                {"cohort": "all", "window": "Steady-State (Days 8-21)", "abs_diff": 0.05, "p_value": 0.001},
            ]
        ),
        "novelty_effect_detected": False,
        "trend_regression": {"returning": {"p_value": 0.5}},
    }
    rec = make_recommendation(bad_srm, dummy_metrics, dummy_novelty, pd.DataFrame(columns=["dimension", "segment", "abs_diff", "sig_bh"]))
    assert rec["verdict"] == "INVALID — FIX INSTRUMENTATION"


def test_pipeline_outputs_exist_and_consistent() -> None:
    summary_path = ROOT_DIR / "results" / "analysis_summary.json"
    if not summary_path.exists():
        pytest.skip("Pipeline summary not yet generated")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["dataset_metadata"]["is_synthetic"] is True
    assert summary["data_quality"]["global_srm_clean"]["status"] == "PASS"
    assert summary["data_quality"]["srm_case_study_global"]["status"] == "FAIL"
    assert summary["recommendation"]["verdict"] in {"SHIP", "HOLD & ITERATE", "DO NOT SHIP", "INVALID — FIX INSTRUMENTATION"}
