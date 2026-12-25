"""Tests for hybrid deterministic-vs-LLM workflow routing and evaluation."""

from __future__ import annotations

import pytest

from llm_control_plane.hybrid_workflow_router import (
    DeterministicRule,
    RoutePolicy,
    WorkflowTask,
    evaluate_hybrid_router_suite,
    route_workflow_task,
)


def _rules() -> tuple[DeterministicRule, ...]:
    return (
        DeterministicRule(
            rule_id="invoice_lookup",
            intent="invoice_status",
            required_keys=("invoice_id",),
            handler=lambda payload: {"status": "paid", "invoice_id": payload["invoice_id"]},
        ),
        DeterministicRule(
            rule_id="tier_routing",
            intent="plan_lookup",
            required_keys=("account_tier",),
            handler=lambda payload: {"queue": f"tier-{payload['account_tier']}"},
        ),
    )


def _policy(**overrides: object) -> RoutePolicy:
    base: dict[str, object] = {
        "max_llm_cost_usd": 0.05,
        "max_tokens": 1200,
        "required_output_keys": ("summary", "confidence"),
    }
    base.update(overrides)
    return RoutePolicy(**base)  # type: ignore[arg-type]


def test_normal_case_deterministic_rule_beats_llm() -> None:
    calls = 0

    def spy_llm(_task: WorkflowTask) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {"summary": "unused", "confidence": 0.9}

    task = WorkflowTask(
        "t-1", "invoice_status", {"invoice_id": "INV-100"}, estimated_tokens=100, estimated_cost_usd=0.01
    )
    decision = route_workflow_task(task, _rules(), _policy(), llm_runner=spy_llm)

    assert decision.route == "deterministic"
    assert decision.rule_id == "invoice_lookup"
    assert decision.llm_called is False
    assert calls == 0
    assert decision.output == {"status": "paid", "invoice_id": "INV-100"}


def test_empty_input_rejected_with_clear_error() -> None:
    task = WorkflowTask("", "invoice_status", {}, estimated_tokens=10, estimated_cost_usd=0.001)
    decision = route_workflow_task(task, _rules(), _policy())

    assert decision.route == "rejected"
    assert "task_id" in decision.reason


def test_malformed_task_and_policy_rejected() -> None:
    bad_policy = _policy(max_llm_cost_usd=-1.0)
    task = WorkflowTask("t-2", "summarize_ticket", {"body": "Help"}, estimated_tokens=200, estimated_cost_usd=0.01)
    with pytest.raises(ValueError, match="max_llm_cost_usd"):
        route_workflow_task(task, _rules(), bad_policy)

    bad_task = WorkflowTask("t-3", "summarize_ticket", "not-a-mapping", estimated_tokens=100, estimated_cost_usd=0.01)  # type: ignore[arg-type]
    decision = route_workflow_task(bad_task, _rules(), _policy())
    assert decision.route == "rejected"
    assert "payload" in decision.reason


def test_boundary_budget_cap_blocks_llm_dispatch() -> None:
    at_limit = WorkflowTask("t-ok", "summarize_ticket", {"body": "a"}, estimated_tokens=1200, estimated_cost_usd=0.05)
    over_cost = WorkflowTask("t-hi", "summarize_ticket", {"body": "a"}, estimated_tokens=500, estimated_cost_usd=0.051)
    llm_ok = lambda _t: {"summary": "ok", "confidence": 0.85}  # noqa: E731

    assert route_workflow_task(at_limit, _rules(), _policy(), llm_runner=llm_ok).route == "llm"
    blocked = route_workflow_task(over_cost, _rules(), _policy(), llm_runner=llm_ok)
    assert blocked.route == "escalate_budget"
    assert blocked.llm_called is False


def test_llm_runner_failure_and_bad_schema_escalate_cleanly() -> None:
    task = WorkflowTask("t-err", "summarize_ticket", {"body": "Help"}, estimated_tokens=200, estimated_cost_usd=0.01)

    def broken_llm(_t: WorkflowTask) -> dict[str, object]:
        raise TimeoutError("provider timeout")

    failed = route_workflow_task(task, _rules(), _policy(), llm_runner=broken_llm)
    assert failed.route == "escalate_error"
    assert "provider timeout" in failed.reason

    incomplete = route_workflow_task(task, _rules(), _policy(), llm_runner=lambda _t: {"summary": "partial"})
    assert incomplete.route == "escalate_schema"
    assert "confidence" in incomplete.reason


def test_property_deterministic_tasks_never_call_llm() -> None:
    calls = 0

    def spy_llm(_t: WorkflowTask) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {"summary": "should not run", "confidence": 1.0}

    for idx in range(10):
        task = WorkflowTask(f"inv-{idx}", "invoice_status", {"invoice_id": f"INV-{idx}"}, 200, 0.02)
        dec = route_workflow_task(task, _rules(), _policy(), llm_runner=spy_llm)
        assert dec.route == "deterministic"
        assert dec.llm_called is False
    assert calls == 0


def test_eval_suite_scores_12_of_12_over_baseline() -> None:
    summary = evaluate_hybrid_router_suite()
    assert summary["cases_total"] == 12
    assert summary["baseline_score"] < summary["router_score"]
    assert summary["router_score"] == 12
    assert summary["avoidable_llm_calls"] == 0
    assert summary["unguarded_failures"] == 0
