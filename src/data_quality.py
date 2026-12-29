"""Phase 4: Data Quality Audit, Covariate Balance, and Sample Ratio Mismatch (SRM)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import chi2_contingency, chisquare
from statsmodels.stats.multitest import multipletests

from src.database import DEFAULT_DB_PATH, SQL_DIR, query_df


SRM_ALPHA_FAIL = 0.01
SRM_ALPHA_WARN = 0.05


def check_srm(
    n_control: int,
    n_treatment: int,
    expected_control_share: float = 0.50,
    alpha_fail: float = SRM_ALPHA_FAIL,
    alpha_warn: float = SRM_ALPHA_WARN,
) -> dict[str, Any]:
    """Run a chi-square goodness-of-fit test for Sample Ratio Mismatch."""
    total = int(n_control + n_treatment)
    if total == 0:
        raise ValueError("Total sample size must be > 0 for SRM check.")

    exp_c = total * expected_control_share
    exp_t = total * (1.0 - expected_control_share)
    chi2_stat, p_value = chisquare(f_obs=[n_control, n_treatment], f_exp=[exp_c, exp_t])

    obs_t_share = n_treatment / total
    obs_c_share = n_control / total
    delta_pp = (obs_t_share - (1.0 - expected_control_share)) * 100.0

    if p_value < alpha_fail:
        status = "FAIL"
    elif p_value < alpha_warn:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "total_users": total,
        "expected_control_share": float(expected_control_share),
        "expected_treatment_share": float(1.0 - expected_control_share),
        "observed_control_share": float(obs_c_share),
        "observed_treatment_share": float(obs_t_share),
        "treatment_share_delta_pp": float(delta_pp),
        "chi2_stat": float(chi2_stat),
        "p_value": float(p_value),
        "status": status,
    }


def check_segment_srm(
    df: pd.DataFrame,
    segment_cols: tuple[str, ...] = ("device", "user_type", "country", "channel"),
    expected_control_share: float = 0.50,
) -> pd.DataFrame:
    """Run SRM checks across every level of specified segment columns with BH adjustment."""
    rows = []
    for col in segment_cols:
        if col not in df.columns:
            continue
        counts = df.groupby([col, "variant"]).size().unstack(fill_value=0)
        for level, row in counts.iterrows():
            nc = int(row.get("control", 0))
            nt = int(row.get("treatment", 0))
            if nc + nt < 50:
                continue
            res = check_srm(nc, nt, expected_control_share=expected_control_share)
            rows.append(
                {
                    "dimension": col,
                    "segment": str(level),
                    "n_control": res["n_control"],
                    "n_treatment": res["n_treatment"],
                    "total_users": res["total_users"],
                    "observed_treatment_share": res["observed_treatment_share"],
                    "chi2_stat": res["chi2_stat"],
                    "p_value": res["p_value"],
                    "raw_status": res["status"],
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        _, qvals, _, _ = multipletests(out["p_value"].values, alpha=SRM_ALPHA_WARN, method="fdr_bh")
        out["p_adjusted_bh"] = qvals
        out["status"] = out["p_adjusted_bh"].apply(
            lambda q: "FAIL" if q < SRM_ALPHA_FAIL else ("WARN" if q < SRM_ALPHA_WARN else "PASS")
        )
    return out


def check_daily_srm(df: pd.DataFrame, expected_control_share: float = 0.50) -> pd.DataFrame:
    """Check Sample Ratio Mismatch day-by-day to detect sudden telemetry outages."""
    counts = df.groupby(["experiment_day", "variant"]).size().unstack(fill_value=0)
    rows = []
    for day, row in counts.iterrows():
        nc = int(row.get("control", 0))
        nt = int(row.get("treatment", 0))
        res = check_srm(nc, nt, expected_control_share=expected_control_share)
        rows.append(
            {
                "experiment_day": int(day),
                "n_control": nc,
                "n_treatment": nt,
                "total_users": res["total_users"],
                "treatment_share": res["observed_treatment_share"],
                "chi2_stat": res["chi2_stat"],
                "p_value": res["p_value"],
                "status": res["status"],
            }
        )
    out = pd.DataFrame(rows).sort_values("experiment_day").reset_index(drop=True)
    if not out.empty:
        _, qvals, _, _ = multipletests(out["p_value"].values, alpha=SRM_ALPHA_WARN, method="fdr_bh")
        out["p_adjusted_bh"] = qvals
    return out


def check_covariate_balance(
    df: pd.DataFrame,
    cols: tuple[str, ...] = ("user_type", "device", "country", "channel"),
) -> pd.DataFrame:
    """Chi-square test of independence verifying pre-treatment covariates are balanced."""
    rows = []
    for col in cols:
        table = pd.crosstab(df["variant"], df[col])
        chi2, p_val, dof, _ = chi2_contingency(table)
        rows.append(
            {
                "covariate": col,
                "dof": int(dof),
                "chi2_stat": float(chi2),
                "p_value": float(p_val),
                "balanced": bool(p_val >= 0.05),
            }
        )
    return pd.DataFrame(rows)


def run_data_quality_audit(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Execute full QA, cleaning funnel, covariate balance, and SRM audit via DuckDB."""
    qa_sql = (SQL_DIR / "02_data_quality_checks.sql").read_text(encoding="utf-8")
    checks_df = query_df(qa_sql, db_path=db_path)

    funnel_df = query_df(
        """
        SELECT 'raw_events' AS stage, COUNT(*) AS row_count, COUNT(DISTINCT user_id) AS unique_users FROM raw_events
        UNION ALL
        SELECT 'after_event_dedup', COUNT(*), COUNT(DISTINCT user_id)
        FROM (SELECT DISTINCT event_id, user_id FROM raw_events)
        UNION ALL
        SELECT 'clean_users_mart', COUNT(*), COUNT(DISTINCT user_id) FROM clean_users
        """,
        db_path=db_path,
    )

    clean_df = query_df(
        "SELECT user_id, experiment_day, variant, user_type, device, country, channel, converted, page_load_ms, revenue_per_user FROM clean_users",
        db_path=db_path,
    )
    raw_counts = query_df(
        "SELECT variant, COUNT(DISTINCT user_id) AS n_users FROM raw_events GROUP BY variant",
        db_path=db_path,
    )
    raw_c = int(raw_counts.loc[raw_counts["variant"] == "control", "n_users"].iloc[0])
    raw_t = int(raw_counts.loc[raw_counts["variant"] == "treatment", "n_users"].iloc[0])

    clean_vc = clean_df["variant"].value_counts()
    clean_c = int(clean_vc.get("control", 0))
    clean_t = int(clean_vc.get("treatment", 0))

    global_srm_raw = check_srm(raw_c, raw_t)
    global_srm_clean = check_srm(clean_c, clean_t)
    segment_srm = check_segment_srm(clean_df)
    daily_srm = check_daily_srm(clean_df)
    cov_balance = check_covariate_balance(clean_df)

    # Secondary scenario: broken SRM case study
    srm_case_df = query_df("SELECT * FROM srm_case_study_raw", db_path=db_path)
    case_vc = srm_case_df["variant"].value_counts()
    case_global_srm = check_srm(int(case_vc.get("control", 0)), int(case_vc.get("treatment", 0)))
    case_seg_srm = check_segment_srm(srm_case_df, segment_cols=("device", "country"))

    # Note any excluded corrupted revenue rows in clean_users
    null_rev_count = int(clean_df["revenue_per_user"].isna().sum())
    null_lat_count = int(clean_df["page_load_ms"].isna().sum())

    return {
        "checks_df": checks_df,
        "funnel_df": funnel_df,
        "global_srm_raw": global_srm_raw,
        "global_srm_clean": global_srm_clean,
        "segment_srm_df": segment_srm,
        "daily_srm_df": daily_srm,
        "covariate_balance_df": cov_balance,
        "clean_null_page_load_ms": null_lat_count,
        "clean_null_revenue_users": null_rev_count,
        "srm_case_study": {
            "global_srm": case_global_srm,
            "segment_srm_df": case_seg_srm,
            "description": (
                "Simulated mobile-client logging regression dropping ~11.5% of "
                "treatment mobile events. Demonstrates how SRM immediately flags "
                "a biased dataset before trusting conversion lift."
            ),
        },
    }
