from __future__ import annotations

import pytest

from llm_control_plane.rollout_eval_harness import (
    CaseExecution,
    EvalCase,
    RolloutEvalError,
    RolloutThresholds,
    evaluate_rollout_gate,
    execute_rollout_with_runner,
    run_rollout_eval_suite,
)


def test_normal_rollout_promotes_improved_candidate() -> None:
    cases = [EvalCase("c1", critical=True), EvalCase("c2")]
    base = [CaseExecution("c1", True, 180.0, 0.02), CaseExecution("c2", False, 220.0, 0.02)]
    cand = [CaseExecution("c1", True, 140.0, 0.02), CaseExecution("c2", True, 160.0, 0.02)]
    report = evaluate_rollout_gate(cases, base, cand)
    assert report.decision == "PROMOTE"
    assert report.baseline_pass_rate == 0.5
    assert report.candidate_pass_rate == 1.0
    assert report.regressed_cases == ()
    assert len(report.decision_digest) == 64


def test_empty_cases_raises_clear_error() -> None:
    with pytest.raises(RolloutEvalError, match="non-empty"):
        evaluate_rollout_gate([], [], [])


def test_malformed_case_and_negative_latency_raise_error() -> None:
    cases = [EvalCase("c1")]
    with pytest.raises(RolloutEvalError, match="non-empty"):
        evaluate_rollout_gate([EvalCase(" ")], [], [])
    with pytest.raises(RolloutEvalError, match="duplicate"):
        evaluate_rollout_gate([EvalCase("c1"), EvalCase("c1")], [], [])
    with pytest.raises(RolloutEvalError, match="latency_ms"):
        evaluate_rollout_gate(cases, [CaseExecution("c1", True, -1.0)], [CaseExecution("c1", True, 10.0)])
    with pytest.raises(RolloutEvalError, match="cost_usd"):
        evaluate_rollout_gate(cases, [CaseExecution("c1", True, 10.0, -0.5)], [CaseExecution("c1", True, 10.0)])
    with pytest.raises(RolloutEvalError, match="missing"):
        evaluate_rollout_gate(cases, [], [CaseExecution("c1", True, 10.0)])
    with pytest.raises(RolloutEvalError, match="duplicate case_id"):
        evaluate_rollout_gate(
            cases,
            [CaseExecution("c1", True, 10.0), CaseExecution("c1", True, 10.0)],
            [CaseExecution("c1", True, 10.0)],
        )
    with pytest.raises(RolloutEvalError, match="blank case_id"):
        evaluate_rollout_gate(cases, [CaseExecution("", True, 10.0)], [CaseExecution("c1", True, 10.0)])


def test_exact_boundary_regression_and_latency_budget() -> None:
    cases = [EvalCase("c1", critical=True), EvalCase("c2")]
    base = [CaseExecution("c1", True, 500.0, 1.0), CaseExecution("c2", True, 500.0, 1.0)]
    at_limit = [CaseExecution("c1", True, 500.0, 1.2), CaseExecution("c2", True, 500.0, 1.2)]
    over_latency = [CaseExecution("c1", True, 500.1, 1.0), CaseExecution("c2", True, 500.0, 1.0)]
    over_cost = [CaseExecution("c1", True, 100.0, 1.21), CaseExecution("c2", True, 100.0, 1.21)]

    assert evaluate_rollout_gate(cases, base, at_limit).decision == "PROMOTE"
    assert evaluate_rollout_gate(cases, base, over_latency).decision == "HOLD_REVIEW"
    assert evaluate_rollout_gate(cases, base, over_cost).decision == "HOLD_REVIEW"

    # Non-critical regression with net-zero drop allowed by custom threshold holds for review
    non_crit_base = [CaseExecution("c1", True, 100.0, 0.0), CaseExecution("c2", True, 100.0, 0.0)]
    non_crit_cand = [CaseExecution("c1", True, 100.0, 0.0), CaseExecution("c2", False, 100.0, 0.0)]
    held = evaluate_rollout_gate(
        cases, non_crit_base, non_crit_cand, thresholds=RolloutThresholds(max_pass_rate_drop=0.6)
    )
    assert held.decision == "HOLD_REVIEW"
    assert held.regressed_cases == ("c2",)


def test_injected_runner_failure_is_wrapped_cleanly() -> None:
    cases = [EvalCase("c1")]

    def ok_runner(case: EvalCase) -> CaseExecution:
        return CaseExecution(case.case_id, True, 20.0, 0.01)

    def failing_runner(case: EvalCase) -> CaseExecution:
        raise TimeoutError(f"upstream timeout for {case.case_id}")

    ok = execute_rollout_with_runner(cases, ok_runner, ok_runner)
    assert ok.decision == "PROMOTE"

    with pytest.raises(RolloutEvalError, match="c1"):
        execute_rollout_with_runner(cases, ok_runner, failing_runner)


def test_decision_digest_is_order_invariant_and_deterministic() -> None:
    cases = [EvalCase("c1", critical=True), EvalCase("c2")]
    base = [CaseExecution("c1", True, 100.0, 0.01), CaseExecution("c2", True, 150.0, 0.01)]
    cand = [CaseExecution("c1", True, 120.0, 0.01), CaseExecution("c2", True, 140.0, 0.01)]
    r1 = evaluate_rollout_gate(cases, base, cand)
    r2 = evaluate_rollout_gate(list(reversed(cases)), list(reversed(base)), list(reversed(cand)))
    assert r1.decision_digest == r2.decision_digest
    assert r1 == r2


def test_suite_blocks_regressions_and_improves_match_rate() -> None:
    summary = run_rollout_eval_suite()
    assert summary["total"] == 4
    assert summary["baseline_matched"] == 1
    assert summary["gated_matched"] == 4
