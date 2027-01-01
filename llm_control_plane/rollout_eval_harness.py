"""Deterministic rollout evaluation harness comparing baseline vs candidate AI feature executions."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence


class RolloutEvalError(ValueError):
    """Raised when rollout eval inputs are malformed or an injected runner fails."""


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    critical: bool = False


@dataclass(frozen=True)
class CaseExecution:
    case_id: str
    passed: bool
    latency_ms: float
    cost_usd: float = 0.0
    error: Optional[str] = None


@dataclass(frozen=True)
class RolloutThresholds:
    max_p95_latency_ms: float = 500.0
    max_cost_increase_pct: float = 20.0
    max_pass_rate_drop: float = 0.0


@dataclass(frozen=True)
class RolloutGateReport:
    decision: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    candidate_p95_ms: float
    cost_delta_pct: float
    regressed_cases: tuple[str, ...]
    reasons: tuple[str, ...]
    decision_digest: str


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(float(ordered[idx]), 3)


def _validate_executions(
    case_ids: set[str], rows: Sequence[CaseExecution], label: str
) -> dict[str, CaseExecution]:
    mapping: dict[str, CaseExecution] = {}
    for row in rows:
        if not row.case_id or not row.case_id.strip():
            raise RolloutEvalError(f"{label} contains blank case_id")
        if row.case_id in mapping:
            raise RolloutEvalError(f"{label} contains duplicate case_id: {row.case_id}")
        if not math.isfinite(row.latency_ms) or row.latency_ms < 0:
            raise RolloutEvalError(f"{label} {row.case_id} has invalid latency_ms: {row.latency_ms}")
        if not math.isfinite(row.cost_usd) or row.cost_usd < 0:
            raise RolloutEvalError(f"{label} {row.case_id} has invalid cost_usd: {row.cost_usd}")
        mapping[row.case_id] = row
    missing = sorted(case_ids - set(mapping.keys()))
    if missing:
        raise RolloutEvalError(f"{label} missing execution results for: {', '.join(missing)}")
    return mapping


def _compute_digest(
    decision: str,
    regressed: Sequence[str],
    reasons: Sequence[str],
    baseline_rate: float,
    candidate_rate: float,
    p95_ms: float,
    cost_delta_pct: float,
) -> str:
    payload = json.dumps(
        {
            "decision": decision,
            "regressed": sorted(regressed),
            "reasons": sorted(reasons),
            "baseline_pass_rate": baseline_rate,
            "candidate_pass_rate": candidate_rate,
            "candidate_p95_ms": p95_ms,
            "cost_delta_pct": cost_delta_pct,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def evaluate_rollout_gate(
    cases: Sequence[EvalCase],
    baseline: Sequence[CaseExecution],
    candidate: Sequence[CaseExecution],
    thresholds: RolloutThresholds = RolloutThresholds(),
) -> RolloutGateReport:
    """Compare baseline vs candidate executions and emit PROMOTE, HOLD_REVIEW, or ROLLBACK."""
    if not cases:
        raise RolloutEvalError("cases must be non-empty")
    case_map: dict[str, EvalCase] = {}
    for case in cases:
        if not case.case_id or not case.case_id.strip():
            raise RolloutEvalError("EvalCase.case_id must be non-empty")
        if case.case_id in case_map:
            raise RolloutEvalError(f"duplicate EvalCase.case_id: {case.case_id}")
        case_map[case.case_id] = case

    case_ids = set(case_map.keys())
    base_map = _validate_executions(case_ids, baseline, "baseline")
    cand_map = _validate_executions(case_ids, candidate, "candidate")

    n = len(cases)
    base_rate = round(sum(1 for cid in case_ids if base_map[cid].passed) / n, 4)
    cand_rate = round(sum(1 for cid in case_ids if cand_map[cid].passed) / n, 4)
    cand_p95 = _p95([cand_map[cid].latency_ms for cid in case_ids])
    base_cost = sum(base_map[cid].cost_usd for cid in case_ids)
    cand_cost = sum(cand_map[cid].cost_usd for cid in case_ids)
    cost_delta_pct = (
        0.0
        if base_cost == 0.0 and cand_cost == 0.0
        else (100.0 if base_cost == 0.0 else round(((cand_cost - base_cost) / base_cost) * 100.0, 2))
    )

    regressed = sorted(cid for cid in case_ids if base_map[cid].passed and not cand_map[cid].passed)
    critical_regressed = [cid for cid in regressed if case_map[cid].critical]
    reasons: list[str] = []
    decision = "PROMOTE"

    if critical_regressed:
        decision = "ROLLBACK"
        reasons.append(f"critical regression in: {', '.join(critical_regressed)}")
    if base_rate - cand_rate > thresholds.max_pass_rate_drop:
        decision = "ROLLBACK"
        reasons.append(f"pass rate dropped {base_rate} -> {cand_rate}")
    elif regressed and decision == "PROMOTE":
        decision = "HOLD_REVIEW"
        reasons.append(f"non-critical regression in: {', '.join(regressed)}")

    if cand_p95 > thresholds.max_p95_latency_ms:
        if decision == "PROMOTE":
            decision = "HOLD_REVIEW"
        reasons.append(f"p95 latency {cand_p95}ms > budget {thresholds.max_p95_latency_ms}ms")
    if cost_delta_pct > thresholds.max_cost_increase_pct:
        if decision == "PROMOTE":
            decision = "HOLD_REVIEW"
        reasons.append(f"cost delta {cost_delta_pct}% > budget {thresholds.max_cost_increase_pct}%")

    digest = _compute_digest(decision, regressed, reasons, base_rate, cand_rate, cand_p95, cost_delta_pct)
    return RolloutGateReport(
        decision=decision,
        baseline_pass_rate=base_rate,
        candidate_pass_rate=cand_rate,
        candidate_p95_ms=cand_p95,
        cost_delta_pct=cost_delta_pct,
        regressed_cases=tuple(regressed),
        reasons=tuple(reasons),
        decision_digest=digest,
    )


def execute_rollout_with_runner(
    cases: Sequence[EvalCase],
    baseline_runner: Callable[[EvalCase], CaseExecution],
    candidate_runner: Callable[[EvalCase], CaseExecution],
    thresholds: RolloutThresholds = RolloutThresholds(),
) -> RolloutGateReport:
    """Run injected baseline/candidate callables and wrap failures clearly."""
    base_rows: list[CaseExecution] = []
    cand_rows: list[CaseExecution] = []
    for case in cases:
        try:
            base_rows.append(baseline_runner(case))
            cand_rows.append(candidate_runner(case))
        except Exception as exc:
            raise RolloutEvalError(f"runner failed on {case.case_id}: {exc}") from exc
    return evaluate_rollout_gate(cases, base_rows, cand_rows, thresholds)


def run_rollout_eval_suite() -> dict[str, object]:
    """Measure always-promote baseline vs evaluate_rollout_gate on 6 deterministic scenarios."""
    cases = [EvalCase("c1", critical=True), EvalCase("c2", critical=False)]
    scenarios = [
        (
            [CaseExecution("c1", True, 120, 0.01), CaseExecution("c2", False, 150, 0.01)],
            [CaseExecution("c1", True, 100, 0.01), CaseExecution("c2", True, 110, 0.01)],
            "PROMOTE",
        ),
        (
            [CaseExecution("c1", True, 120, 0.01), CaseExecution("c2", True, 120, 0.01)],
            [CaseExecution("c1", False, 110, 0.01), CaseExecution("c2", True, 110, 0.01)],
            "ROLLBACK",
        ),
        (
            [CaseExecution("c1", True, 120, 0.01), CaseExecution("c2", True, 120, 0.01)],
            [CaseExecution("c1", True, 650, 0.01), CaseExecution("c2", True, 110, 0.01)],
            "HOLD_REVIEW",
        ),
        (
            [CaseExecution("c1", True, 120, 0.01), CaseExecution("c2", True, 120, 0.01)],
            [CaseExecution("c1", True, 120, 0.05), CaseExecution("c2", True, 120, 0.05)],
            "HOLD_REVIEW",
        ),
    ]
    baseline_matched = sum(1 for _, _, exp in scenarios if exp == "PROMOTE")
    gated_matched = sum(1 for b, c, exp in scenarios if evaluate_rollout_gate(cases, b, c).decision == exp)
    return {
        "total": len(scenarios),
        "baseline_matched": baseline_matched,
        "gated_matched": gated_matched,
    }


if __name__ == "__main__":
    print(json.dumps(run_rollout_eval_suite(), indent=2))
