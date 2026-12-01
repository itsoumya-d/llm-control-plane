from __future__ import annotations

import pytest

from llm_control_plane import (
    EvalBackendTimeoutError,
    GroundTruthError,
    LabeledSample,
    PromptCandidateMetrics,
    RolloutGateConfig,
    audit_ground_truth_dataset,
    evaluate_prompt_rollout,
)


class _StubEvalRunner:
    def __init__(self, metrics: PromptCandidateMetrics | None = None, fail_timeout: bool = False) -> None:
        self._metrics = metrics
        self._fail_timeout = fail_timeout

    def evaluate(self, candidate_version: str, sample_ids: list[str]) -> PromptCandidateMetrics:
        if self._fail_timeout:
            raise EvalBackendTimeoutError(f"eval runner timed out for {candidate_version}")
        assert self._metrics is not None
        return self._metrics


def _valid_samples() -> list[LabeledSample]:
    return [
        LabeledSample(
            sample_id="s-001",
            prompt="Classify site safety defect in inspection frame 12.",
            annotator_labels={"ann_1": "hazard", "ann_2": "hazard", "ann_3": "hazard"},
            ontology_version="v2",
            ground_truth="hazard",
        ),
        LabeledSample(
            sample_id="s-002",
            prompt="Classify clean concrete pour frame 44.",
            annotator_labels={"ann_1": "compliant", "ann_2": "compliant", "ann_3": "compliant"},
            ontology_version="v2",
            ground_truth="compliant",
        ),
    ]


def test_normal_dataset_audit_and_prompt_rollout_approved() -> None:
    report = audit_ground_truth_dataset(
        _valid_samples(),
        expected_ontology_version="v2",
        allowed_labels={"hazard", "compliant"},
    )
    assert report.accepted_ids == ["s-001", "s-002"]
    assert report.quarantined_ids == {}
    assert report.mean_agreement == 1.0

    baseline = PromptCandidateMetrics(
        "v1.0", offline_accuracy=0.89, production_accuracy=0.88, latency_p95_ms=420.0, evaluated_samples=100
    )
    candidate = PromptCandidateMetrics(
        "v1.1", offline_accuracy=0.92, production_accuracy=0.90, latency_p95_ms=390.0, evaluated_samples=100
    )
    decision = evaluate_prompt_rollout("v1.1", baseline, report, _StubEvalRunner(metrics=candidate))
    assert decision.approved is True
    assert decision.reasons == []
    assert decision.measurement_drift == 0.02


def test_empty_dataset_and_prompt_errors() -> None:
    with pytest.raises(GroundTruthError, match="at least one labeled sample"):
        audit_ground_truth_dataset([], expected_ontology_version="v2", allowed_labels={"hazard"})

    bad_prompt = LabeledSample("s-empty", "   ", {"a1": "hazard"}, "v2")
    with pytest.raises(GroundTruthError, match="empty prompt"):
        audit_ground_truth_dataset([bad_prompt], expected_ontology_version="v2", allowed_labels={"hazard"})


def test_malformed_ontology_and_invalid_label_rejected() -> None:
    wrong_ontology = LabeledSample("s-1", "Inspect beam", {"a1": "hazard"}, "v1")
    with pytest.raises(GroundTruthError, match="ontology mismatch"):
        audit_ground_truth_dataset([wrong_ontology], expected_ontology_version="v2", allowed_labels={"hazard"})

    bad_label = LabeledSample("s-2", "Inspect beam", {"a1": "unknown_tag"}, "v2")
    with pytest.raises(GroundTruthError, match="invalid label"):
        audit_ground_truth_dataset([bad_label], expected_ontology_version="v2", allowed_labels={"hazard"})


def test_boundary_agreement_quarantine_and_min_samples() -> None:
    split_sample = LabeledSample(
        "s-split",
        "Ambiguous scaffold photo",
        {"a1": "hazard", "a2": "compliant", "a3": "hazard", "a4": "compliant"},
        "v2",
    )
    ok_sample = _valid_samples()[0]
    report = audit_ground_truth_dataset(
        [split_sample, ok_sample],
        expected_ontology_version="v2",
        allowed_labels={"hazard", "compliant"},
        min_agreement=0.80,
    )
    assert report.accepted_ids == ["s-001"]
    assert "s-split" in report.quarantined_ids

    baseline = PromptCandidateMetrics("v1.0", 0.90, 0.89, 500.0, 60)
    under_min = PromptCandidateMetrics("v1.2", 0.91, 0.90, 500.0, 49)
    decision = evaluate_prompt_rollout(
        "v1.2", baseline, report, _StubEvalRunner(metrics=under_min), RolloutGateConfig(min_samples=50)
    )
    assert decision.approved is False
    assert any("insufficient samples" in r for r in decision.reasons)


def test_failing_eval_backend_timeout_error() -> None:
    report = audit_ground_truth_dataset(
        _valid_samples(), expected_ontology_version="v2", allowed_labels={"hazard", "compliant"}
    )
    baseline = PromptCandidateMetrics("v1.0", 0.90, 0.89, 500.0, 60)
    with pytest.raises(EvalBackendTimeoutError, match="timed out"):
        evaluate_prompt_rollout("v1.3", baseline, report, _StubEvalRunner(fail_timeout=True))


def test_measurement_path_drift_rejected() -> None:
    report = audit_ground_truth_dataset(
        _valid_samples(), expected_ontology_version="v2", allowed_labels={"hazard", "compliant"}
    )
    baseline = PromptCandidateMetrics("v1.0", 0.90, 0.88, 500.0, 80)
    drifted = PromptCandidateMetrics(
        "v1.4", offline_accuracy=0.96, production_accuracy=0.80, latency_p95_ms=500.0, evaluated_samples=80
    )
    decision = evaluate_prompt_rollout("v1.4", baseline, report, _StubEvalRunner(metrics=drifted))
    assert decision.approved is False
    assert any("measurement-path drift" in r for r in decision.reasons)


def test_property_digest_deterministic_across_sample_ordering() -> None:
    samples = _valid_samples()
    report_a = audit_ground_truth_dataset(
        samples, expected_ontology_version="v2", allowed_labels={"hazard", "compliant"}
    )
    report_b = audit_ground_truth_dataset(
        list(reversed(samples)), expected_ontology_version="v2", allowed_labels={"hazard", "compliant"}
    )
    assert report_a.dataset_digest == report_b.dataset_digest
    assert report_a.accepted_ids == report_b.accepted_ids
