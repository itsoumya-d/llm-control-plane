from __future__ import annotations

import pytest

from llm_control_plane.agentic_analytics_evaluator import (
    AgenticAnalyticsWorkflowEvaluator,
    AnalyticsInsight,
    ExperimentOutcome,
    VerificationRule,
)


def test_evaluate_experiment_uplift_normal_significant() -> None:
    evaluator = AgenticAnalyticsWorkflowEvaluator()
    baseline = [10.0, 10.5, 9.8, 10.2, 10.1, 9.9, 10.3, 10.0, 10.2, 9.8]
    treatment = [14.0, 14.5, 13.9, 14.2, 14.1, 13.8, 14.3, 14.0, 14.2, 13.9]
    rep = evaluator.evaluate_experiment_uplift("activation", baseline, treatment, alpha=0.01)
    assert rep.is_significant and rep.outcome == ExperimentOutcome.POSITIVE
    assert rep.absolute_uplift > 3.5 and rep.relative_uplift_pct > 30.0 and rep.p_value < 0.001


def test_evaluate_experiment_uplift_empty_input_raises() -> None:
    ev = AgenticAnalyticsWorkflowEvaluator()
    with pytest.raises(ValueError, match="non-empty baseline and treatment"):
        ev.evaluate_experiment_uplift("m", [], [1.0, 2.0])
    with pytest.raises(ValueError, match="non-empty baseline and treatment"):
        ev.evaluate_experiment_uplift("m", [1.0, 2.0], [])
    with pytest.raises(ValueError, match="Minimum 2 samples required"):
        ev.evaluate_experiment_uplift("m", [1.0], [2.0, 3.0])


def test_validate_insight_malformed_confidence_interval_rejects() -> None:
    ev = AgenticAnalyticsWorkflowEvaluator()
    inv = AnalyticsInsight("1", "m", "c", 0.2, 0.25, 100, (0.3, 0.2), ["analytics.t"])
    assert not ev.validate_insight(inv).is_valid
    out = AnalyticsInsight("2", "m", "c", 0.2, 0.45, 100, (0.2, 0.3), ["analytics.t"])
    assert not ev.validate_insight(out).is_valid


def test_validate_insight_boundary_sample_size_edge() -> None:
    ev = AgenticAnalyticsWorkflowEvaluator(VerificationRule(min_sample_size=30))
    low = AnalyticsInsight("1", "m", "c", 10.0, 11.0, 29, (10.0, 12.0), ["analytics.t"])
    assert not ev.validate_insight(low).is_valid
    edge = AnalyticsInsight("2", "m", "c", 10.0, 11.0, 30, (10.0, 12.0), ["analytics.t"])
    assert ev.validate_insight(edge).is_valid


def test_verify_lineage_traceability_missing_source_fails() -> None:
    ev = AgenticAnalyticsWorkflowEvaluator()
    sql = "SELECT id FROM analytics.events JOIN unvetted.raw_logs ON id=log_id"
    audit = ev.verify_lineage_traceability("tr-1", sql, ["analytics"])
    assert not audit.approved and "unvetted.raw_logs" in audit.missing_sources


def test_detect_insight_hallucinations_invalid_claim_detected() -> None:
    ev = AgenticAnalyticsWorkflowEvaluator()
    ins = AnalyticsInsight("1", "ctr", "c", 0.1, 0.45, 200, (0.4, 0.5), ["analytics.t"])
    assert ev.detect_insight_hallucinations(ins, [{"ctr": 0.12}, {"ctr": 0.11}]) is True
    assert ev.detect_insight_hallucinations(ins, [{"ctr": 0.44}, {"ctr": 0.46}]) is False
    assert ev.detect_insight_hallucinations(ins, []) is True
    assert ev.detect_insight_hallucinations(ins, [{"ctr": "invalid"}]) is True


def test_verify_uplift_invariance_property() -> None:
    ev = AgenticAnalyticsWorkflowEvaluator()
    a, b = [5.0, 6.0, 7.0, 8.0, 9.0], [12.0, 13.0, 14.0, 15.0, 16.0]
    ab, ba = ev.evaluate_experiment_uplift("m", a, b), ev.evaluate_experiment_uplift("m", b, a)
    assert abs(ab.absolute_uplift + ba.absolute_uplift) < 1e-9
    assert ab.outcome == ExperimentOutcome.POSITIVE and ba.outcome == ExperimentOutcome.NEGATIVE


def test_validate_insight_destructive_and_lineage_errors() -> None:
    ev = AgenticAnalyticsWorkflowEvaluator()
    no_lin = AnalyticsInsight("1", "m", "c", 1.0, 1.0, 50, (0.9, 1.1), [])
    assert not ev.validate_insight(no_lin).is_valid
    bad_prefix = AnalyticsInsight("1b", "m", "c", 1.0, 1.0, 50, (0.9, 1.1), ["raw.events"])
    assert not ev.validate_insight(bad_prefix).is_valid
    dest = AnalyticsInsight("2", "m", "c", 1.0, 10.0, 50, (9.0, 11.0), ["analytics.t"], "DROP TABLE x;")
    res = ev.validate_insight(dest)
    assert not res.is_valid and len(res.rejection_reasons) >= 2


def test_traceability_violations_and_empty_query_raises() -> None:
    ev = AgenticAnalyticsWorkflowEvaluator()
    with pytest.raises(ValueError, match="cannot be empty"):
        ev.verify_lineage_traceability("tr", "   ", ["analytics"])
    audit = ev.verify_lineage_traceability("tr", "SELECT 1 FROM analytics.t; DELETE FROM x;", ["analytics"])
    assert not audit.approved and len(audit.violations) > 0


def test_evaluate_experiment_uplift_inconclusive_and_zero_variance() -> None:
    ev = AgenticAnalyticsWorkflowEvaluator()
    rep_zero = ev.evaluate_experiment_uplift("z", [5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert rep_zero.t_statistic == 0.0 and rep_zero.outcome == ExperimentOutcome.INCONCLUSIVE
    rep_noisy = ev.evaluate_experiment_uplift("n", [10.0, 12.0, 8.0], [10.1, 11.9, 8.1], alpha=0.01)
    assert not rep_noisy.is_significant and rep_noisy.outcome == ExperimentOutcome.INCONCLUSIVE
