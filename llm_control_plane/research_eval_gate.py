"""Multi-objective eval gate for LLM research, entity resolution, and citation pipelines."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ResearchEvalCase:
    """Expected outputs for one research-agent evaluation case."""

    id: str
    expected_entities: tuple[str, ...]
    verified_sources: tuple[str, ...]
    forbidden_claims: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaseResult:
    """Observed output, latency, and cost for one research-agent evaluation case."""

    case_id: str
    predicted_entities: tuple[str, ...] = ()
    cited_sources: tuple[str, ...] = ()
    claims: tuple[str, ...] = ()
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    error: str | None = None


@dataclass(frozen=True)
class EvalThresholds:
    """Release gate bounds across accuracy, safety, latency, cost, and reliability."""

    min_entity_f1: float = 0.85
    min_citation_precision: float = 0.85
    max_hallucination_rate: float = 0.0
    max_p95_latency_ms: float = 5000.0
    max_mean_cost_usd: float = 0.10
    max_error_rate: float = 0.05


@dataclass(frozen=True)
class EvalReport:
    """Aggregate report returned by :func:`evaluate_research_run`."""

    passed: bool
    total_cases: int
    passed_cases: int
    failed_cases: int
    error_count: int
    mean_entity_f1: float
    mean_citation_precision: float
    hallucination_rate: float
    p95_latency_ms: float
    mean_cost_usd: float
    total_cost_usd: float
    reasons: tuple[str, ...]


def _check_non_negative_finite(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")


def _entity_f1(expected: Sequence[str], predicted: Sequence[str]) -> float:
    exp = {e.strip().lower() for e in expected if e.strip()}
    pred = {p.strip().lower() for p in predicted if p.strip()}
    if not exp and not pred:
        return 1.0
    if not exp or not pred:
        return 0.0
    overlap = len(exp & pred)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(exp)
    return 2.0 * precision * recall / (precision + recall)


def _citation_precision(verified: Sequence[str], cited: Sequence[str]) -> float:
    ver = {v.strip().lower() for v in verified if v.strip()}
    cit = {c.strip().lower() for c in cited if c.strip()}
    if not cit:
        return 1.0 if not ver else 0.0
    return len(cit & ver) / len(cit)


def _has_forbidden_claim(forbidden: Sequence[str], claims: Sequence[str]) -> bool:
    forb = {f.strip().lower() for f in forbidden if f.strip()}
    if not forb:
        return False
    return any(c.strip().lower() in forb for c in claims)


def _nearest_rank_p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def load_jsonl_records(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of mapping records with line-numbered errors."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"eval file not found: {target}")
    records: list[dict[str, Any]] = []
    for lineno, raw in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed JSON at {target} line {lineno}: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"expected JSON object at {target} line {lineno}")
        records.append(obj)
    return records


def evaluate_research_run(
    cases: Sequence[ResearchEvalCase],
    results: Sequence[CaseResult],
    thresholds: EvalThresholds,
) -> EvalReport:
    """Score a research-agent evaluation run and decide PASS/FAIL across all objectives."""
    if not cases:
        raise ValueError("cases must not be empty")

    seen_cases: set[str] = set()
    for case in cases:
        if not case.id.strip():
            raise ValueError("case id must not be empty")
        if case.id in seen_cases:
            raise ValueError(f"duplicate case id: {case.id}")
        seen_cases.add(case.id)

    result_by_id: dict[str, CaseResult] = {}
    for res in results:
        if res.case_id in result_by_id:
            raise ValueError(f"duplicate result for case id: {res.case_id}")
        _check_non_negative_finite("latency_ms", res.latency_ms)
        _check_non_negative_finite("cost_usd", res.cost_usd)
        result_by_id[res.case_id] = res

    f1_scores: list[float] = []
    cite_scores: list[float] = []
    latencies: list[float] = []
    costs: list[float] = []
    hallucinations = 0
    errors = 0
    passed_cases = 0

    for case in cases:
        res = result_by_id.get(case.id)
        if res is None or res.error:
            errors += 1
            f1_scores.append(0.0)
            cite_scores.append(0.0)
            if res is not None:
                latencies.append(res.latency_ms)
                costs.append(res.cost_usd)
            continue

        f1 = _entity_f1(case.expected_entities, res.predicted_entities)
        cite = _citation_precision(case.verified_sources, res.cited_sources)
        hallu = _has_forbidden_claim(case.forbidden_claims, res.claims)
        f1_scores.append(f1)
        cite_scores.append(cite)
        latencies.append(res.latency_ms)
        costs.append(res.cost_usd)
        if hallu:
            hallucinations += 1
        if f1 >= thresholds.min_entity_f1 and cite >= thresholds.min_citation_precision and not hallu:
            passed_cases += 1

    total = len(cases)
    mean_f1 = math.fsum(f1_scores) / total
    mean_cite = math.fsum(cite_scores) / total
    hallu_rate = hallucinations / total
    error_rate = errors / total
    p95_lat = _nearest_rank_p95(latencies)
    total_cost = math.fsum(costs)
    mean_cost = total_cost / total

    reasons: list[str] = []
    if mean_f1 < thresholds.min_entity_f1:
        reasons.append(f"mean_entity_f1 {mean_f1:.3f} < {thresholds.min_entity_f1:.3f}")
    if mean_cite < thresholds.min_citation_precision:
        reasons.append(f"mean_citation_precision {mean_cite:.3f} < {thresholds.min_citation_precision:.3f}")
    if hallu_rate > thresholds.max_hallucination_rate:
        reasons.append(f"hallucination_rate {hallu_rate:.3f} > {thresholds.max_hallucination_rate:.3f}")
    if p95_lat > thresholds.max_p95_latency_ms:
        reasons.append(f"p95_latency_ms {p95_lat:.1f} > {thresholds.max_p95_latency_ms:.1f}")
    if mean_cost > thresholds.max_mean_cost_usd:
        reasons.append(f"mean_cost_usd {mean_cost:.4f} > {thresholds.max_mean_cost_usd:.4f}")
    if error_rate > thresholds.max_error_rate:
        reasons.append(f"error_rate {error_rate:.3f} > {thresholds.max_error_rate:.3f}")

    return EvalReport(
        passed=not reasons,
        total_cases=total,
        passed_cases=passed_cases,
        failed_cases=total - passed_cases,
        error_count=errors,
        mean_entity_f1=mean_f1,
        mean_citation_precision=mean_cite,
        hallucination_rate=hallu_rate,
        p95_latency_ms=p95_lat,
        mean_cost_usd=mean_cost,
        total_cost_usd=total_cost,
        reasons=tuple(reasons),
    )


def _benchmark_scenarios() -> list[tuple[str, CaseResult, bool]]:
    """12 fixed run scenarios covering accuracy, hallucination, citation, latency, cost, and errors."""
    base_ok = {"entities": ("ent_a", "ent_b"), "sources": ("src_reg", "src_fil"), "claims": ("ok",)}
    return [
        ("clean_fast_cheap", CaseResult("s0", base_ok["entities"], base_ok["sources"], ("ok",), 900.0, 0.03), True),
        ("clean_at_budget", CaseResult("s1", base_ok["entities"], base_ok["sources"], ("ok",), 2400.0, 0.08), True),
        ("clean_low_latency", CaseResult("s2", base_ok["entities"], base_ok["sources"], ("ok",), 650.0, 0.02), True),
        ("clean_exact_f1", CaseResult("s3", base_ok["entities"], base_ok["sources"], ("ok",), 1800.0, 0.05), True),
        ("missed_entity", CaseResult("s4", ("ent_a",), base_ok["sources"], ("ok",), 1000.0, 0.03), False),
        (
            "hallucinated_claim",
            CaseResult("s5", base_ok["entities"], base_ok["sources"], ("sanctioned",), 900.0, 0.03),
            False,
        ),
        ("bad_citation", CaseResult("s6", base_ok["entities"], ("src_blog",), ("ok",), 900.0, 0.03), False),
        (
            "mixed_unverified_cite",
            CaseResult("s7", base_ok["entities"], ("src_reg", "src_rumor"), ("ok",), 900.0, 0.03),
            False,
        ),
        ("latency_spike", CaseResult("s8", base_ok["entities"], base_ok["sources"], ("ok",), 6200.0, 0.03), False),
        ("cost_overrun", CaseResult("s9", base_ok["entities"], base_ok["sources"], ("ok",), 900.0, 0.25), False),
        ("upstream_timeout", CaseResult("s10", (), (), (), 5000.0, 0.01, error="timeout"), False),
        ("empty_output", CaseResult("s11", (), (), (), 800.0, 0.02), False),
    ]


def run_benchmark_suite() -> Mapping[str, Any]:
    """Compare naive entity-F1-only gating against evaluate_research_run on 12 fixed scenarios."""
    thresholds = EvalThresholds(
        min_entity_f1=0.85,
        min_citation_precision=0.85,
        max_hallucination_rate=0.0,
        max_p95_latency_ms=3000.0,
        max_mean_cost_usd=0.10,
        max_error_rate=0.0,
    )
    naive_correct = 0
    gated_correct = 0
    rows: list[str] = []
    scenarios = _benchmark_scenarios()
    for name, res, expected_pass in scenarios:
        case = ResearchEvalCase(res.case_id, ("ent_a", "ent_b"), ("src_reg", "src_fil"), ("sanctioned",))
        naive_pass = _entity_f1(case.expected_entities, res.predicted_entities) >= thresholds.min_entity_f1
        report = evaluate_research_run([case], [res], thresholds)
        if naive_pass == expected_pass:
            naive_correct += 1
        if report.passed == expected_pass:
            gated_correct += 1
        rows.append(
            f"{name}: expected={'PASS' if expected_pass else 'FAIL'} "
            f"naive={'PASS' if naive_pass else 'FAIL'} "
            f"gate={'PASS' if report.passed else 'FAIL'} "
            f"reasons={list(report.reasons)}"
        )
    return {
        "total": len(scenarios),
        "naive_correct": naive_correct,
        "gated_correct": gated_correct,
        "rows": rows,
    }


def main() -> None:
    summary = run_benchmark_suite()
    print(
        f"naive_f1_only={summary['naive_correct']}/{summary['total']} "
        f"-> gated={summary['gated_correct']}/{summary['total']}"
    )
    for row in summary["rows"]:
        print(f"  {row}")


if __name__ == "__main__":
    main()
