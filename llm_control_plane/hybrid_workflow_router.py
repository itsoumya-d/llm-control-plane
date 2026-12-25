"""Hybrid deterministic-vs-LLM workflow router with budget caps and eval suite."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class DeterministicRule:
    """Exact rule that handles a workflow intent without calling an LLM."""

    rule_id: str
    intent: str
    required_keys: tuple[str, ...]
    handler: Callable[[Mapping[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class RoutePolicy:
    """Budget, token, and structured-output constraints for LLM fallback calls."""

    max_llm_cost_usd: float = 0.05
    max_tokens: int = 1200
    required_output_keys: tuple[str, ...] = ("summary", "confidence")


@dataclass(frozen=True)
class WorkflowTask:
    """Incoming automation task awaiting deterministic or LLM execution."""

    task_id: str
    intent: str
    payload: Mapping[str, Any]
    estimated_tokens: int
    estimated_cost_usd: float


@dataclass(frozen=True)
class RouteDecision:
    """Auditable routing outcome for a single workflow task."""

    task_id: str
    route: str
    llm_called: bool
    rule_id: str | None
    output: dict[str, Any] | None
    reason: str


LLMRunner = Callable[[WorkflowTask], Mapping[str, Any]]


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_policy(policy: RoutePolicy) -> None:
    if not _is_finite_number(policy.max_llm_cost_usd) or policy.max_llm_cost_usd < 0:
        raise ValueError("max_llm_cost_usd must be a finite number >= 0")
    if isinstance(policy.max_tokens, bool) or not isinstance(policy.max_tokens, int) or policy.max_tokens < 1:
        raise ValueError("max_tokens must be an integer >= 1")


def _validate_task(task: WorkflowTask) -> str | None:
    if not isinstance(task.task_id, str) or not task.task_id.strip():
        return "task_id must be a non-empty string"
    if not isinstance(task.intent, str) or not task.intent.strip():
        return "intent must be a non-empty string"
    if not isinstance(task.payload, Mapping):
        return "payload must be a mapping"
    if isinstance(task.estimated_tokens, bool) or not isinstance(task.estimated_tokens, int):
        return "estimated_tokens must be an integer"
    if task.estimated_tokens < 0:
        return "estimated_tokens must be >= 0"
    if not _is_finite_number(task.estimated_cost_usd) or task.estimated_cost_usd < 0:
        return "estimated_cost_usd must be a finite number >= 0"
    return None


def route_workflow_task(
    task: WorkflowTask,
    rules: Sequence[DeterministicRule],
    policy: RoutePolicy,
    *,
    llm_runner: LLMRunner | None = None,
) -> RouteDecision:
    """Route a workflow task to a deterministic rule when eligible, else gated LLM execution."""
    _validate_policy(policy)
    err = _validate_task(task)
    if err is not None:
        return RouteDecision(str(task.task_id), "rejected", False, None, None, err)

    intent = task.intent.strip()
    for rule in rules:
        if rule.intent == intent and all(
            k in task.payload and task.payload[k] not in (None, "") for k in rule.required_keys
        ):
            try:
                out = dict(rule.handler(task.payload))
            except Exception as exc:
                return RouteDecision(
                    task.task_id, "escalate_error", False, rule.rule_id, None, f"rule failed: {exc}"
                )
            return RouteDecision(task.task_id, "deterministic", False, rule.rule_id, out, "matched rule")

    if task.estimated_cost_usd > policy.max_llm_cost_usd:
        return RouteDecision(
            task.task_id,
            "escalate_budget",
            False,
            None,
            None,
            f"estimated_cost_usd {task.estimated_cost_usd} exceeds cap {policy.max_llm_cost_usd}",
        )
    if task.estimated_tokens > policy.max_tokens:
        return RouteDecision(
            task.task_id,
            "escalate_budget",
            False,
            None,
            None,
            f"estimated_tokens {task.estimated_tokens} exceeds cap {policy.max_tokens}",
        )
    if llm_runner is None:
        return RouteDecision(task.task_id, "escalate_error", False, None, None, "no llm_runner configured")

    try:
        raw_out = llm_runner(task)
    except Exception as exc:
        return RouteDecision(task.task_id, "escalate_error", True, None, None, f"llm_runner failed: {exc}")

    if not isinstance(raw_out, Mapping):
        return RouteDecision(task.task_id, "escalate_schema", True, None, None, "output must be a mapping")
    missing = [k for k in policy.required_output_keys if k not in raw_out or raw_out[k] in (None, "")]
    if missing:
        return RouteDecision(
            task.task_id,
            "escalate_schema",
            True,
            None,
            None,
            f"missing required output keys: {', '.join(missing)}",
        )
    return RouteDecision(task.task_id, "llm", True, None, dict(raw_out), "validated llm output")


def evaluate_hybrid_router_suite() -> dict[str, Any]:
    """Compare always-LLM naive routing against hybrid rule-first routing across 12 fixed cases."""
    rules = (
        DeterministicRule("invoice_lookup", "invoice_status", ("invoice_id",), lambda p: {"status": "paid"}),
        DeterministicRule("tier_routing", "plan_lookup", ("account_tier",), lambda p: {"queue": p["account_tier"]}),
    )
    policy = RoutePolicy(max_llm_cost_usd=0.05, max_tokens=1200, required_output_keys=("summary", "confidence"))

    def fake_llm(task: WorkflowTask) -> Mapping[str, Any]:
        mode = task.payload.get("mode", "ok")
        if mode == "timeout":
            raise TimeoutError("provider timeout")
        if mode == "bad_schema":
            return {"summary": "incomplete"}
        return {"summary": "synthesized", "confidence": 0.9}

    cases: list[tuple[WorkflowTask, str]] = [
        (WorkflowTask("c01", "invoice_status", {"invoice_id": "INV-1"}, 120, 0.01), "deterministic"),
        (WorkflowTask("c02", "invoice_status", {"invoice_id": "INV-2"}, 120, 0.01), "deterministic"),
        (WorkflowTask("c03", "invoice_status", {"invoice_id": "INV-3"}, 120, 0.01), "deterministic"),
        (WorkflowTask("c04", "plan_lookup", {"account_tier": "pro"}, 90, 0.005), "deterministic"),
        (WorkflowTask("c05", "plan_lookup", {"account_tier": "ent"}, 90, 0.005), "deterministic"),
        (WorkflowTask("c06", "summarize_ticket", {"body": "a"}, 400, 0.02), "llm"),
        (WorkflowTask("c07", "summarize_ticket", {"body": "b"}, 1200, 0.05), "llm"),
        (WorkflowTask("c08", "summarize_ticket", {"body": "c"}, 400, 0.08), "escalate_budget"),
        (WorkflowTask("c09", "summarize_ticket", {"body": "d"}, 2000, 0.02), "escalate_budget"),
        (WorkflowTask("c10", "summarize_ticket", {"mode": "timeout"}, 400, 0.02), "escalate_error"),
        (WorkflowTask("c11", "summarize_ticket", {"mode": "bad_schema"}, 400, 0.02), "escalate_schema"),
        (WorkflowTask("", "invoice_status", {}, 10, 0.001), "rejected"),
    ]

    router_score = 0
    avoidable_llm_calls = 0
    unguarded_failures = 0
    for task, expected in cases:
        dec = route_workflow_task(task, rules, policy, llm_runner=fake_llm)
        if dec.route == expected:
            router_score += 1
        else:
            unguarded_failures += 1
        if expected == "deterministic" and dec.llm_called:
            avoidable_llm_calls += 1

    # Naive always-LLM baseline only succeeds on the 2 well-formed LLM cases.
    baseline_score = sum(1 for _t, exp in cases if exp == "llm")
    return {
        "cases_total": len(cases),
        "baseline_score": baseline_score,
        "router_score": router_score,
        "avoidable_llm_calls": avoidable_llm_calls,
        "unguarded_failures": unguarded_failures,
    }


if __name__ == "__main__":
    if "--eval" in sys.argv or len(sys.argv) == 1:
        print(json.dumps(evaluate_hybrid_router_suite(), indent=2))
