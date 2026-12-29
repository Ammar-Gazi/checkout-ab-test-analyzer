"""Phase 2: Experiment Design specification.

Defines hypotheses, randomization unit, primary metric (OEC), guardrail metrics,
minimum practical thresholds, and the pre-committed decision matrix before any
statistical test is inspected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class MetricSpec:
    key: str
    name: str
    role: str  # "primary" | "secondary" | "guardrail"
    metric_type: str  # "proportion" | "continuous"
    unit: str
    direction_desired: str  # "increase" | "decrease" | "non_inferior"
    practical_threshold_label: str
    max_acceptable_regression: float | None  # absolute units; None for primary/secondary
    rationale: str


EXPERIMENT_DESIGN: dict[str, Any] = {
    "experiment_id": "exp_checkout_express_v1",
    "title": "1-Page Express Checkout vs. 3-Step Legacy Checkout",
    "product_change": (
        "Replace the multi-step shipping → payment → review checkout flow with a "
        "streamlined single-page express checkout that pre-fills saved addresses "
        "and surfaces one-tap payment options."
    ),
    "randomization_unit": "user_id (sticky 50/50 hash assignment across the 21-day window)",
    "analysis_unit": "user_id (avoids cluster correlation / pseudoreplication from multiple sessions)",
    "exposure_trigger": "User reaches the checkout entry step for the first time during the experiment",
    "duration_days": 21,
    "expected_split": {"control": 0.50, "treatment": 0.50},
    "alpha": 0.05,
    "power": 0.80,
    "target_mde_relative": 0.05,  # +5% relative lift over baseline conversion
    "null_hypothesis": "H0: p_treatment - p_control = 0 (express checkout does not change checkout conversion rate).",
    "alt_hypothesis": "H1: p_treatment - p_control ≠ 0 (two-sided test; express checkout changes conversion rate).",
    "novelty_cooldown_days": 7,
    "decision_rules": [
        "1. INVALIDATE & FIX INSTRUMENTATION if global Sample Ratio Mismatch fails (chi-square p < 0.01).",
        "2. SHIP if primary conversion lift is statistically significant (p < 0.05, two-sided), positive, confirmed post-novelty (Days 8-21) with no harmful guardrail breach.",
        "3. HOLD & ITERATE if primary conversion shows a real positive gain (overall or in a high-value segment such as mobile) OR novelty decays meaningfully, AND one or more guardrails show statistically significant regression exceeding tolerance.",
        "4. DO NOT SHIP if primary conversion lift is null/negative (CI includes 0 or favors control) or severe guardrail regressions outweigh upside.",
    ],
}

METRICS: list[MetricSpec] = [
    MetricSpec(
        key="converted",
        name="Checkout Conversion Rate",
        role="primary",
        metric_type="proportion",
        unit="rate",
        direction_desired="increase",
        practical_threshold_label="MDE >= +5.0% relative (~+0.60 pp)",
        max_acceptable_regression=None,
        rationale="Directly captures whether removing checkout friction increases completed orders.",
    ),
    MetricSpec(
        key="revenue_per_user",
        name="Gross Revenue per User (RPU)",
        role="secondary",
        metric_type="continuous",
        unit="USD",
        direction_desired="increase",
        practical_threshold_label="Positive incremental RPU",
        max_acceptable_regression=None,
        rationale="Ensures conversion lift isn't offset by smaller basket sizes (conditional AOV).",
    ),
    MetricSpec(
        key="order_value_conditional",
        name="Average Order Value (Buyers Only)",
        role="secondary",
        metric_type="continuous",
        unit="USD",
        direction_desired="non_inferior",
        practical_threshold_label="Monitor basket-size dilution",
        max_acceptable_regression=None,
        rationale="Detects whether one-click checkout shifts users toward smaller impulse purchases.",
    ),
    MetricSpec(
        key="page_load_ms",
        name="Checkout Page Load Latency",
        role="guardrail",
        metric_type="continuous",
        unit="ms",
        direction_desired="decrease",
        practical_threshold_label="No regression > +50 ms mean",
        max_acceptable_regression=50.0,
        rationale="Extra client-side payment SDKs can slow mobile checkout and hurt long-term SEO/UX.",
    ),
    MetricSpec(
        key="payment_error",
        name="Payment Error Rate",
        role="guardrail",
        metric_type="proportion",
        unit="rate",
        direction_desired="decrease",
        practical_threshold_label="No regression > +0.15 pp",
        max_acceptable_regression=0.0015,
        rationale="Protects payment reliability and prevents silent checkout failures.",
    ),
    MetricSpec(
        key="refunded_conditional",
        name="14-Day Refund Rate (Buyers Only)",
        role="guardrail",
        metric_type="proportion",
        unit="rate",
        direction_desired="decrease",
        practical_threshold_label="No regression > +0.50 pp",
        max_acceptable_regression=0.0050,
        rationale="Detects accidental one-tap purchases that inflate reverse-logistics and chargeback costs.",
    ),
    MetricSpec(
        key="support_ticket",
        name="Support Ticket Rate",
        role="guardrail",
        metric_type="proportion",
        unit="rate",
        direction_desired="decrease",
        practical_threshold_label="No regression > +0.20 pp",
        max_acceptable_regression=0.0020,
        rationale="Monitors customer confusion and post-checkout friction contacting support.",
    ),
]


def get_design_summary() -> dict[str, Any]:
    """Return a JSON-serializable summary of experiment design and metrics."""
    return {
        **EXPERIMENT_DESIGN,
        "metrics": [asdict(m) for m in METRICS],
    }
