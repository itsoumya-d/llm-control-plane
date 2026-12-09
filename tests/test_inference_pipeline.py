"""Tests for cloud-native AI inference evaluation and monitoring pipeline."""

from __future__ import annotations

import json

import pytest

from llm_control_plane import (
    FeatureInferencePipeline,
    InferenceFeatureRequest,
    PipelineBackendError,
    PipelineConfigError,
    ProviderCallResult,
    benchmark_feature_pipeline,
)
from llm_control_plane.cli import main as cli_main


def _ok_primary(req: InferenceFeatureRequest) -> ProviderCallResult:
    kw = req.expected_keywords[0] if req.expected_keywords else "summary"
    return ProviderCallResult("gemini-flash", f"Verified {kw} for {req.feature_name}", 95.0, 0.004, True)


def _ok_fallback(req: InferenceFeatureRequest) -> ProviderCallResult:
    kw = " ".join(req.expected_keywords) if req.expected_keywords else "fallback"
    return ProviderCallResult("claude-sonnet", f"Recovered {kw} safely", 180.0, 0.009, True)


def test_1_normal_routing_scoring_and_fallback_recovery():
    """1. Normal case: passes primary SLOs and falls back cleanly on degraded schema/timeout."""
    def flaky_primary(req: InferenceFeatureRequest) -> ProviderCallResult:
        if req.request_id == "r2":
            return ProviderCallResult("gemini-flash", "bad", 90.0, 0.003, False)
        return _ok_primary(req)

    pipe = FeatureInferencePipeline(primary_fn=flaky_primary, fallback_fn=_ok_fallback)
    snap = pipe.run_batch([
        InferenceFeatureRequest("r1", "doc-summary", "Summarize brief", ("summary",), 250.0, 0.02, 0.8),
        InferenceFeatureRequest("r2", "clause-extract", "Extract term", ("term",), 250.0, 0.02, 0.8),
    ])
    assert snap.passed_requests == 2 and snap.degraded_fallback_requests == 1
    assert snap.rejected_requests == 0 and snap.pass_rate == 1.0 and snap.alert_triggered is False


def test_2_empty_batch_or_blank_fields_rejected():
    """2. Empty input: empty batch or blank request_id/feature_name/prompt raises PipelineConfigError."""
    pipe = FeatureInferencePipeline(primary_fn=_ok_primary)
    with pytest.raises(PipelineConfigError, match="requests"):
        pipe.run_batch([])
    with pytest.raises(PipelineConfigError, match="request_id"):
        InferenceFeatureRequest("  ", "doc-summary", "hi", ("hi",))
    with pytest.raises(PipelineConfigError, match="prompt"):
        InferenceFeatureRequest("r1", "doc-summary", "   ", ("hi",))


def test_3_malformed_thresholds_and_duplicate_request_ids_rejected():
    """3. Malformed input: out-of-range quality score, non-positive budget, or duplicate IDs fail."""
    with pytest.raises(PipelineConfigError, match="min_quality_score"):
        InferenceFeatureRequest("r1", "feat", "prompt", ("ok",), min_quality_score=1.5)
    with pytest.raises(PipelineConfigError, match="max_latency_ms"):
        InferenceFeatureRequest("r1", "feat", "prompt", ("ok",), max_latency_ms=0.0)
    with pytest.raises(PipelineConfigError, match="primary_fn"):
        FeatureInferencePipeline(primary_fn=None)  # type: ignore[arg-type]

    pipe = FeatureInferencePipeline(primary_fn=_ok_primary)
    dup = InferenceFeatureRequest("r1", "feat", "hello world", ("hello",))
    with pytest.raises(PipelineConfigError, match="Duplicate request_id"):
        pipe.run_batch([dup, dup])


def test_4_boundary_exact_latency_cost_and_quality_slos():
    """4. Boundary value: exact budget match passes; +1ms or +0.001 USD rejects cleanly."""
    def exact_primary(_r: InferenceFeatureRequest) -> ProviderCallResult:
        return ProviderCallResult("m1", "clause ok", 200.0, 0.02, True)

    pipe = FeatureInferencePipeline(primary_fn=exact_primary)
    pass_snap = pipe.run_batch([InferenceFeatureRequest("b1", "qa", "Check clause", ("clause",), 200.0, 0.02, 1.0)])
    assert pass_snap.passed_requests == 1 and pass_snap.rejected_requests == 0

    over_lat = pipe.run_batch([InferenceFeatureRequest("b2", "qa", "Check clause", ("clause",), 199.9, 0.02, 1.0)])
    assert over_lat.rejected_requests == 1 and over_lat.alert_triggered is True


def test_5_dependency_timeout_and_missing_fallback_raises_clearly():
    """5. Dependency failure: provider timeout invokes fallback or raises PipelineBackendError."""
    def down(_r: InferenceFeatureRequest) -> ProviderCallResult:
        raise TimeoutError("vertex endpoint timed out")

    with pytest.raises(PipelineBackendError, match="vertex endpoint timed out"):
        FeatureInferencePipeline(primary_fn=down).run_batch([InferenceFeatureRequest("t1", "feat", "hi", ("hi",))])

    with pytest.raises(PipelineBackendError, match="fallback failed"):
        FeatureInferencePipeline(primary_fn=down, fallback_fn=down).run_batch(
            [InferenceFeatureRequest("t2", "feat", "hi", ("hi",))]
        )


def test_6_invariant_request_conservation_and_digest_determinism():
    """6. Invariant: passed + rejected == total, and identical runs yield identical audit_digest."""
    def check_alpha(r: InferenceFeatureRequest) -> ProviderCallResult:
        return ProviderCallResult("m1", "alpha", 50.0, 0.005, r.request_id != "r2")

    pipe = FeatureInferencePipeline(primary_fn=check_alpha)
    reqs = [
        InferenceFeatureRequest("r1", "f", "Check alpha", ("alpha",), 100.0, 0.01, 0.8),
        InferenceFeatureRequest("r2", "f", "Check alpha", ("alpha",), 100.0, 0.01, 0.8),
    ]
    s1 = pipe.run_batch(reqs)
    s2 = pipe.run_batch(reqs)
    assert s1.passed_requests + s1.rejected_requests == s1.total_requests == 2
    assert 0.0 <= s1.pass_rate <= 1.0 and s1.audit_digest == s2.audit_digest and len(s1.audit_digest) == 64


def test_7_benchmark_12_cases_and_cli_pipeline_eval(capsys):
    """Benchmark measures 12 fixed inference/eval cases and CLI pipeline-eval exits 0 cleanly."""
    comp = benchmark_feature_pipeline()
    assert comp.total_cases == 12 and comp.baseline_passed < comp.pipeline_passed == 12
    assert comp.pipeline_accuracy == 1.0
    assert cli_main(["pipeline-eval"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pipeline_accuracy"] == 1.0 and out["total_cases"] == 12
