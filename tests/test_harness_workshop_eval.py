"""Tests for agent harness workshop best-practice evaluation and dogfood gating."""

from __future__ import annotations

import pytest

from llm_control_plane.harness_workshop_eval import (
    HarnessConfigError,
    HarnessDependencyError,
    HarnessStep,
    HarnessTrace,
    WorkshopPolicy,
    evaluate_harness_trace,
    run_harness_workshop_eval,
)


def _valid_trace() -> HarnessTrace:
    return HarnessTrace(
        case_id="wk-01",
        allowed_tools=["retrieve_docs", "verify_citation"],
        final_output="Approval requires manager sign-off and verified SHA-256 digest.",
        expected_substring="SHA-256 digest",
        steps=[
            HarnessStep("retrieve_docs", "retrieve_docs", 42.0, 0.002, "SHA-256 digest required"),
            HarnessStep("verification", "verify_citation", 18.0, 0.001, "verified"),
        ],
    )


def test_normal_harness_trace_passes_and_digests() -> None:
    res = evaluate_harness_trace(_valid_trace(), WorkshopPolicy())
    assert res.passed is True
    assert res.reasons == []
    assert len(res.trace_digest) == 64


def test_empty_input_rejected() -> None:
    one_step = [HarnessStep("tool_call", "a", 1.0, 0.0, "ok")]
    with pytest.raises(HarnessConfigError, match="case_id"):
        evaluate_harness_trace(HarnessTrace("  ", ["a"], "ok", "ok", one_step), WorkshopPolicy())
    with pytest.raises(HarnessConfigError, match="steps"):
        evaluate_harness_trace(HarnessTrace("wk-empty", ["a"], "ok", "ok", []), WorkshopPolicy())


def test_malformed_input_rejected_and_secrets_caught() -> None:
    with pytest.raises(HarnessConfigError, match="max_steps"):
        evaluate_harness_trace(_valid_trace(), WorkshopPolicy(max_steps=0))

    with pytest.raises(HarnessConfigError, match="finite"):
        bad_step = HarnessStep("tool_call", "retrieve_docs", -1.0, 0.0, "ok")
        evaluate_harness_trace(HarnessTrace("wk-neg", ["retrieve_docs"], "ok", "ok", [bad_step]), WorkshopPolicy())

    secret_trace = HarnessTrace(
        case_id="wk-sec",
        allowed_tools=["retrieve_docs"],
        final_output="token=sk-1234567890abcdef123456 OK",
        expected_substring="OK",
        steps=[HarnessStep("tool_call", "retrieve_docs", 10.0, 0.001, "ok")],
    )
    res = evaluate_harness_trace(secret_trace, WorkshopPolicy())
    assert res.passed is False
    assert "secret_leak" in res.reasons


def test_boundary_max_steps_and_latency_budget() -> None:
    policy = WorkshopPolicy(max_steps=2, max_latency_ms=100.0, max_cost_usd=0.05)
    assert evaluate_harness_trace(_valid_trace(), policy).passed is True

    over_steps = HarnessTrace(
        case_id="wk-3step",
        allowed_tools=["retrieve_docs", "verify_citation"],
        final_output="SHA-256 digest",
        expected_substring="SHA-256 digest",
        steps=[
            HarnessStep("tool_call", "retrieve_docs", 10.0, 0.001, "a"),
            HarnessStep("tool_call", "retrieve_docs", 10.0, 0.001, "b"),
            HarnessStep("verification", "verify_citation", 10.0, 0.001, "c"),
        ],
    )
    res = evaluate_harness_trace(over_steps, policy)
    assert res.passed is False
    assert "step_budget_exceeded" in res.reasons


def test_dependency_failure_wrapped_in_clear_error() -> None:
    def failing_fetcher(_case_id: str) -> HarnessTrace:
        raise TimeoutError("trace collector timed out after 5s")

    with pytest.raises(HarnessDependencyError, match="trace collector timed out"):
        run_harness_workshop_eval(trace_fetcher=failing_fetcher)


def test_invariant_digest_and_12_case_eval() -> None:
    r1 = evaluate_harness_trace(_valid_trace(), WorkshopPolicy())
    r2 = evaluate_harness_trace(_valid_trace(), WorkshopPolicy())
    assert r1.trace_digest == r2.trace_digest

    summary = run_harness_workshop_eval()
    assert summary["total_cases"] == 12
    assert summary["baseline_accuracy"] < summary["guarded_accuracy"]
    assert summary["guarded_matched"] == 12
    assert summary["guarded_accuracy"] == 1.0
