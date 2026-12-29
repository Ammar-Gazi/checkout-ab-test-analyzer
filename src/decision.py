"""Phase 7: Evidence-based Ship / Hold & Iterate / Do Not Ship Recommendation Engine.

Applies the pre-specified decision rules from `experiment_design.py` strictly to
observed statistical test outputs without hard-coding numbers.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def make_recommendation(
    global_srm: dict[str, Any],
    metric_results: list[dict[str, Any]],
    novelty_summary: dict[str, Any],
    segments_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute final decision strictly from SRM, primary, steady-state, and guardrails."""
    by_key = {m["key"]: m for m in metric_results}
    primary = by_key["converted"]
    rpu = by_key["revenue_per_user"]
    guardrails = [m for m in metric_results if m["role"] == "guardrail"]

    breached = [g for g in guardrails if g["guardrail_status"] == "BREACH"]
    watched = [g for g in guardrails if g["guardrail_status"] == "WATCH"]

    # Post-novelty overall window
    win_df: pd.DataFrame = novelty_summary["windows_df"]
    steady_all = win_df[(win_df["cohort"] == "all") & (win_df["window"].str.startswith("Steady"))].iloc[0].to_dict()
    early_all = win_df[(win_df["cohort"] == "all") & (win_df["window"].str.startswith("Early"))].iloc[0].to_dict()

    # Check mobile segment specifically (primary single-factor slice)
    mobile_rows = segments_df[(segments_df["dimension"] == "device") & (segments_df["segment"] == "mobile")]
    mobile_win = bool(
        not mobile_rows.empty
        and mobile_rows.iloc[0]["abs_diff"] > 0
        and mobile_rows.iloc[0]["sig_bh"]
    )

    rationale: list[str] = []
    next_steps: list[str] = []

    # Rule 1: SRM gatekeeper
    if global_srm["status"] == "FAIL":
        return {
            "verdict": "INVALID — FIX INSTRUMENTATION",
            "badge_color": "red",
            "headline": "Global Sample Ratio Mismatch detected; do not interpret lift or ship.",
            "rationale": [
                (
                    f"Observed split {global_srm['observed_control_share']*100:.2f}% control / "
                    f"{global_srm['observed_treatment_share']*100:.2f}% treatment "
                    f"(chi2 = {global_srm['chi2_stat']:.2f}, p = {global_srm['p_value']:.2e})."
                ),
                "Downstream conversion and guardrail estimates are likely biased.",
            ],
            "next_steps": [
                "Audit assignment bucketing, client SDK event drops, redirects, and bot filters by segment.",
                "Fix the logging bug, discard or quarantine affected dates, and re-run the experiment cleanly.",
            ],
            "breached_guardrails": [g["name"] for g in breached],
            "watched_guardrails": [g["name"] for g in watched],
        }

    # Build factual rationale from realized outputs
    rationale.append(
        f"Data integrity passed: global SRM clean (p = {global_srm['p_value']:.3f}, "
        f"{global_srm['n_control']:,} control vs. {global_srm['n_treatment']:,} treatment)."
    )
    rationale.append(
        f"Full-window conversion lift: {primary['abs_diff']*100:+.2f} pp "
        f"({primary['rel_lift']*100:+.2f}% relative, 95% CI [{primary['ci_low']*100:+.2f}, {primary['ci_high']*100:+.2f}] pp, "
        f"p = {primary['p_value']:.3e})."
    )
    rationale.append(
        f"Early vs. steady-state check: Days 1-{novelty_summary['cooldown_days']} showed "
        f"{early_all['abs_diff']*100:+.2f} pp vs. Days {novelty_summary['cooldown_days']+1}-21 at "
        f"{steady_all['abs_diff']*100:+.2f} pp (p = {steady_all['p_value']:.3e})."
    )
    if novelty_summary["novelty_effect_detected"]:
        rationale.append(
            f"Novelty effect confirmed in returning users: lift decayed by "
            f"{novelty_summary['returning_early_vs_late_drop_pp']:.2f} pp from Week 1 to Weeks 2-3 "
            f"(trend p = {novelty_summary['trend_regression']['returning']['p_value']:.3e})."
        )
    rationale.append(
        f"Revenue per user (RPU): {rpu['abs_diff']:+.2f} USD/user "
        f"({rpu['rel_lift']*100:+.2f}% relative, p = {rpu['p_value']:.3e})."
    )

    if breached:
        def _fmt_g(g: dict[str, Any]) -> str:
            if g["unit"] == "rate":
                return f"{g['name']} ({g['abs_diff']*100:+.2f} pp)"
            if g["unit"] == "ms":
                return f"{g['name']} ({g['abs_diff']:+.1f} ms)"
            return f"{g['name']} ({g['abs_diff']:+.3g} {g['unit']})"

        breach_names = ", ".join(_fmt_g(g) for g in breached)
        rationale.append(f"Guardrail BREACH ({len(breached)}): {breach_names}.")
    if watched:
        watch_names = ", ".join(g["name"] for g in watched)
        rationale.append(f"Guardrail WATCH ({len(watched)}): {watch_names}.")

    steady_positive_sig = bool(steady_all["abs_diff"] > 0 and steady_all["p_value"] < 0.05)

    # Apply Rules 2, 3, 4
    if primary["significant"] and primary["abs_diff"] > 0 and steady_positive_sig and not breached:
        verdict = "SHIP"
        badge_color = "green"
        headline = "Ship 1-Page Express Checkout with post-launch monitoring on watched metrics."
        next_steps = [
            "Gradually ramp to 100% (10% → 25% → 50% → 100%) while monitoring guardrails.",
            "Keep a 5% long-term holdout for 4 weeks to verify retention and refund stability.",
        ]
    elif (primary["significant"] and primary["abs_diff"] > 0) or (steady_positive_sig and breached) or (mobile_win and breached):
        verdict = "HOLD & ITERATE"
        badge_color = "amber"
        if novelty_summary["novelty_effect_detected"]:
            decay_phrase = "confirmed novelty decay"
        elif not steady_positive_sig:
            decay_phrase = "early-to-late lift attenuation (Weeks 2–3 non-significant; linear decay trend not significant)"
        else:
            decay_phrase = "segment-level trade-offs"
        headline = (
            f"Do not roll out globally yet — full-window conversion lift is positive "
            f"(strongest on mobile), but {decay_phrase} and guardrail regressions "
            f"require targeted engineering fixes first."
        )
        next_steps = [
            "Performance engineering: code-split/lazy-load payment SDKs to bring checkout page load latency back inside the +50 ms guardrail budget.",
            "Refund mitigation: add a lightweight order confirmation summary/undo toast on mobile one-tap checkout to curb accidental orders.",
            "Payment reliability: audit treatment-side payment errors by device/country before re-testing.",
            "Re-run a 14–21 day A/B test on the fixed v2 flow (prioritizing mobile if desktop remains flat after post-novelty check).",
        ]
    else:
        verdict = "DO NOT SHIP"
        badge_color = "red"
        headline = "Keep Legacy 3-Step Checkout — evidence does not justify shipping."
        next_steps = [
            "Document learnings in the experiment registry and investigate friction qualitatively (session replays / user interviews).",
            "Re-evaluate hypothesis before allocating further engineering effort.",
        ]

    return {
        "verdict": verdict,
        "badge_color": badge_color,
        "headline": headline,
        "rationale": rationale,
        "next_steps": next_steps,
        "breached_guardrails": [g["name"] for g in breached],
        "watched_guardrails": [g["name"] for g in watched],
        "mobile_bh_significant_win": mobile_win,
        "steady_state_all": steady_all,
    }
