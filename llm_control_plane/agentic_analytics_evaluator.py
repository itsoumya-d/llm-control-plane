"""Enterprise Agentic Analytics & Experimentation Workflow Evaluator."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ExperimentOutcome(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class AnalyticsInsight:
    insight_id: str
    metric_name: str
    claim: str
    baseline_value: float
    observed_value: float
    sample_size: int
    confidence_interval: Tuple[float, float]
    data_lineage: List[str] = field(default_factory=list)
    sql_query: Optional[str] = None


@dataclass(frozen=True)
class VerificationRule:
    min_sample_size: int = 30
    max_variance_ratio: float = 5.0
    required_lineage_prefix: str = "analytics."
    forbidden_terms: Tuple[str, ...] = ("drop ", "truncate ", "delete from", "grant all")


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    rejection_reasons: List[str] = field(default_factory=list)
    variance_ratio: float = 1.0


@dataclass(frozen=True)
class ExperimentUpliftReport:
    metric_name: str
    baseline_mean: float
    treatment_mean: float
    absolute_uplift: float
    relative_uplift_pct: float
    t_statistic: float
    p_value: float
    is_significant: bool
    outcome: ExperimentOutcome


@dataclass(frozen=True)
class TraceabilityAudit:
    trace_id: str
    approved: bool
    sources_detected: List[str]
    missing_sources: List[str]
    violations: List[str]


class AgenticAnalyticsWorkflowEvaluator:
    """Evaluates agent-generated insights, growth experiment uplifts, and SQL traceability."""

    def __init__(self, default_rule: Optional[VerificationRule] = None) -> None:
        self.rule = default_rule or VerificationRule()

    def validate_insight(
        self, insight: AnalyticsInsight, rule: Optional[VerificationRule] = None
    ) -> ValidationResult:
        active_rule = rule or self.rule
        reasons: List[str] = []
        if insight.sample_size < active_rule.min_sample_size:
            reasons.append(f"Sample size {insight.sample_size} below minimum {active_rule.min_sample_size}")
        ci_low, ci_high = insight.confidence_interval
        if ci_low > ci_high:
            reasons.append(f"Malformed confidence interval: lower bound {ci_low} exceeds {ci_high}")
        if not (ci_low <= insight.observed_value <= ci_high):
            reasons.append(f"Observed value {insight.observed_value} outside interval [{ci_low}, {ci_high}]")
        if not insight.data_lineage:
            reasons.append("Empty data lineage: insights must specify source tables")
        else:
            invalid = [s for s in insight.data_lineage if not s.startswith(active_rule.required_lineage_prefix)]
            if invalid:
                reasons.append(f"Untrusted data lineage sources: {invalid}")
        if insight.sql_query:
            q_lower = insight.sql_query.lower()
            bad = [term for term in active_rule.forbidden_terms if term in q_lower]
            if bad:
                reasons.append(f"Prohibited destructive clauses detected: {bad}")
        variance_ratio = 1.0
        if insight.baseline_value != 0:
            variance_ratio = abs(insight.observed_value - insight.baseline_value) / abs(insight.baseline_value)
            if variance_ratio > active_rule.max_variance_ratio:
                reasons.append(f"Variance ratio {variance_ratio:.2f} exceeds {active_rule.max_variance_ratio}")
        return ValidationResult(
            is_valid=len(reasons) == 0, rejection_reasons=reasons, variance_ratio=variance_ratio
        )

    def evaluate_experiment_uplift(
        self, metric_name: str, baseline_events: List[float], treatment_events: List[float], alpha: float = 0.05
    ) -> ExperimentUpliftReport:
        if not baseline_events or not treatment_events:
            raise ValueError("Experiment evaluation requires non-empty baseline and treatment event samples")
        n_b, n_t = len(baseline_events), len(treatment_events)
        if n_b < 2 or n_t < 2:
            raise ValueError("Minimum 2 samples required per experiment arm to compute sample variance")
        mean_b = sum(baseline_events) / n_b
        mean_t = sum(treatment_events) / n_t
        var_b = sum((x - mean_b) ** 2 for x in baseline_events) / (n_b - 1)
        var_t = sum((x - mean_t) ** 2 for x in treatment_events) / (n_t - 1)
        se_diff = math.sqrt((var_b / n_b) + (var_t / n_t))
        abs_uplift = mean_t - mean_b
        rel_uplift_pct = (abs_uplift / abs(mean_b) * 100.0) if mean_b != 0 else 0.0
        if se_diff == 0:
            t_stat, p_val = 0.0, 1.0
        else:
            t_stat = abs_uplift / se_diff
            p_val = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t_stat) / math.sqrt(2.0))))
        is_significant = p_val < alpha
        outcome = (
            (ExperimentOutcome.POSITIVE if abs_uplift > 0 else ExperimentOutcome.NEGATIVE)
            if is_significant
            else ExperimentOutcome.INCONCLUSIVE
        )
        return ExperimentUpliftReport(
            metric_name=metric_name,
            baseline_mean=mean_b,
            treatment_mean=mean_t,
            absolute_uplift=abs_uplift,
            relative_uplift_pct=rel_uplift_pct,
            t_statistic=t_stat,
            p_value=p_val,
            is_significant=is_significant,
            outcome=outcome,
        )

    def verify_lineage_traceability(
        self, trace_id: str, sql_query: str, approved_catalogs: List[str]
    ) -> TraceabilityAudit:
        if not sql_query or not sql_query.strip():
            raise ValueError("SQL query string cannot be empty for lineage audit")
        matches = re.findall(r"(?:from|join)\s+([a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*)", sql_query, re.IGNORECASE)
        detected = sorted(list(set(matches)))
        missing = [t for t in detected if (t.split(".")[0] if "." in t else "") not in approved_catalogs]
        violations = ["Multiple SQL statements detected"] if ";" in sql_query.rstrip(";") else []
        return TraceabilityAudit(
            trace_id=trace_id,
            approved=len(missing) == 0 and len(violations) == 0,
            sources_detected=detected,
            missing_sources=missing,
            violations=violations,
        )

    def detect_insight_hallucinations(
        self, insight: AnalyticsInsight, raw_events: List[Dict[str, Any]]
    ) -> bool:
        if not raw_events:
            return True
        vals = [
            float(r[insight.metric_name])
            for r in raw_events
            if insight.metric_name in r and isinstance(r[insight.metric_name], (int, float))
        ]
        if not vals:
            return True
        computed_mean = sum(vals) / len(vals)
        return (abs(computed_mean - insight.observed_value) / (abs(computed_mean) + 1e-9)) > 0.15
