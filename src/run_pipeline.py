"""End-to-end orchestrator running Phases 1 through 7 and persisting verified outputs.

Generates `results/analysis_summary.json` and tidy CSV tables in `results/tables/`
so that the README, interview guide, resume bullets, and dashboard all draw from
a single source of verified, actually-computed results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_quality import run_data_quality_audit
from src.database import DEFAULT_DB_PATH, RAW_DIR, ROOT_DIR, build_duckdb, query_df
from src.decision import make_recommendation
from src.experiment_design import EXPERIMENT_DESIGN, get_design_summary
from src.generate_data import main as generate_data_main
from src.pitfalls import analyze_multiple_testing, analyze_novelty_effect, analyze_peeking
from src.power_analysis import build_power_curves, run_power_summary
from src.stats_tests import run_all_metric_tests


RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, float):
        if pd.isna(obj):
            return None
        return obj
    if hasattr(obj, "item"):
        val = obj.item()
        return None if (isinstance(val, float) and pd.isna(val)) else val
    return obj


def run_full_pipeline(regenerate_data: bool = False) -> dict[str, Any]:
    """Execute the full A/B test analysis pipeline and save outputs."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    primary_pq = RAW_DIR / "experiment_events.parquet"
    if regenerate_data or not primary_pq.exists():
        generate_data_main()

    metadata = json.loads((RAW_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))

    # Phase 1: Load into DuckDB & build clean_users mart
    build_duckdb(db_path=DEFAULT_DB_PATH)

    # Phase 2: Design
    design = get_design_summary()

    # Phase 4: Data quality & SRM
    qa = run_data_quality_audit(db_path=DEFAULT_DB_PATH)

    # Load cleaned user-level dataset from DuckDB
    clean_df = query_df("SELECT * FROM clean_users", db_path=DEFAULT_DB_PATH)

    # Phase 3: Power analysis (planned + sensitivity at actual clean N)
    ctrl_df = clean_df[clean_df["variant"] == "control"]
    treat_df = clean_df[clean_df["variant"] == "treatment"]
    daily_clean_users = len(clean_df) / float(EXPERIMENT_DESIGN["duration_days"])
    power = run_power_summary(
        observed_baseline_rate=float(ctrl_df["converted"].mean()),
        n_control=len(ctrl_df),
        n_treatment=len(treat_df),
        daily_users=daily_clean_users,
        alpha=EXPERIMENT_DESIGN["alpha"],
        target_power=EXPERIMENT_DESIGN["power"],
        target_mde_relative=EXPERIMENT_DESIGN["target_mde_relative"],
    )
    power_curves_df = build_power_curves(
        baseline_rate=float(ctrl_df["converted"].mean()),
        alpha=EXPERIMENT_DESIGN["alpha"],
    )

    # Phase 5: Statistical hypothesis testing
    metric_results = run_all_metric_tests(clean_df, alpha=EXPERIMENT_DESIGN["alpha"], n_boot=1_500)

    # Phase 6: Pitfalls
    peeking = analyze_peeking(clean_df, alpha=EXPERIMENT_DESIGN["alpha"])
    multitest = analyze_multiple_testing(clean_df, alpha=EXPERIMENT_DESIGN["alpha"])
    novelty = analyze_novelty_effect(
        clean_df,
        cooldown_days=EXPERIMENT_DESIGN["novelty_cooldown_days"],
        alpha=EXPERIMENT_DESIGN["alpha"],
    )

    # Phase 7: Decision recommendation
    recommendation = make_recommendation(
        global_srm=qa["global_srm_clean"],
        metric_results=metric_results,
        novelty_summary=novelty,
        segments_df=multitest["segments_df"],
    )

    # Persist CSV tables for transparency and fast dashboard loading
    qa["checks_df"].to_csv(TABLES_DIR / "data_quality_checks.csv", index=False)
    qa["funnel_df"].to_csv(TABLES_DIR / "cleaning_funnel.csv", index=False)
    qa["segment_srm_df"].to_csv(TABLES_DIR / "segment_srm.csv", index=False)
    qa["daily_srm_df"].to_csv(TABLES_DIR / "daily_srm.csv", index=False)
    qa["covariate_balance_df"].to_csv(TABLES_DIR / "covariate_balance.csv", index=False)
    qa["srm_case_study"]["segment_srm_df"].to_csv(TABLES_DIR / "srm_case_study_segments.csv", index=False)
    power_curves_df.to_csv(TABLES_DIR / "power_curves.csv", index=False)
    pd.DataFrame(metric_results).to_csv(TABLES_DIR / "metric_results.csv", index=False)
    peeking["trajectory_df"].to_csv(TABLES_DIR / "peeking_daily.csv", index=False)
    multitest["segments_df"].to_csv(TABLES_DIR / "segment_tests_multitest.csv", index=False)
    novelty["windows_df"].to_csv(TABLES_DIR / "novelty_windows.csv", index=False)
    novelty["daily_lift_df"].to_csv(TABLES_DIR / "novelty_daily_lift.csv", index=False)

    summary = {
        "dataset_metadata": metadata,
        "design": design,
        "power": power,
        "data_quality": {
            "checks": qa["checks_df"].to_dict(orient="records"),
            "funnel": qa["funnel_df"].to_dict(orient="records"),
            "global_srm_raw": qa["global_srm_raw"],
            "global_srm_clean": qa["global_srm_clean"],
            "covariate_balance": qa["covariate_balance_df"].to_dict(orient="records"),
            "clean_null_page_load_ms": qa["clean_null_page_load_ms"],
            "clean_null_revenue_users": qa["clean_null_revenue_users"],
            "segment_srm_failures": int((qa["segment_srm_df"]["status"] == "FAIL").sum()),
            "segment_srm_warnings": int((qa["segment_srm_df"]["status"] == "WARN").sum()),
            "daily_srm_bh_failures": int((qa["daily_srm_df"]["p_adjusted_bh"] < 0.01).sum()),
            "srm_case_study_global": qa["srm_case_study"]["global_srm"],
        },
        "metrics": metric_results,
        "pitfalls": {
            "peeking": {
                "naive_first_sig_day": peeking["naive_first_sig_day"],
                "obf_first_sig_day": peeking["obf_first_sig_day"],
                "day_3_snapshot": peeking["day_3_snapshot"],
                "final_day_snapshot": peeking["final_day_snapshot"],
                "aa_peeking_simulation": peeking["aa_peeking_simulation"],
            },
            "multiple_testing": {
                k: v for k, v in multitest.items() if k != "segments_df"
            },
            "novelty": {
                "cooldown_days": novelty["cooldown_days"],
                "windows": novelty["windows_df"].to_dict(orient="records"),
                "trend_regression": novelty["trend_regression"],
                "returning_early_vs_late_drop_pp": novelty["returning_early_vs_late_drop_pp"],
                "new_early_vs_late_drop_pp": novelty["new_early_vs_late_drop_pp"],
                "novelty_effect_detected": novelty["novelty_effect_detected"],
            },
        },
        "recommendation": recommendation,
    }

    summary_path = RESULTS_DIR / "analysis_summary.json"
    summary_path.write_text(json.dumps(_to_json_safe(summary), indent=2), encoding="utf-8")
    print(f"Pipeline complete! Summary written to: {summary_path}")
    print(f"Final Recommendation: {recommendation['verdict']} — {recommendation['headline']}")
    return summary


if __name__ == "__main__":
    run_full_pipeline(regenerate_data=True)
