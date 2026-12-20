"""Unit tests for the multi-objective research pipeline eval gate."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from llm_control_plane.research_eval_gate import (
    CaseResult,
    EvalThresholds,
    ResearchEvalCase,
    evaluate_research_run,
    load_jsonl_records,
    run_benchmark_suite,
)


def _sample_case(case_id: str = "c1") -> ResearchEvalCase:
    return ResearchEvalCase(
        id=case_id,
        expected_entities=("ent_acme", "ent_holdings"),
        verified_sources=("src_registry", "src_filing"),
        forbidden_claims=("sanctioned_individual",),
    )


def _sample_result(
    case_id: str = "c1",
    *,
    entities: tuple[str, ...] = ("ent_acme", "ent_holdings"),
    sources: tuple[str, ...] = ("src_registry", "src_filing"),
    claims: tuple[str, ...] = ("clean_record",),
    latency_ms: float = 1200.0,
    cost_usd: float = 0.04,
    error: str | None = None,
) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        predicted_entities=entities,
        cited_sources=sources,
        claims=claims,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        error=error,
    )


def test_normal_case_passes_all_gates() -> None:
    report = evaluate_research_run(
        cases=[_sample_case("c1"), _sample_case("c2")],
        results=[_sample_result("c1", latency_ms=900.0), _sample_result("c2", latency_ms=1100.0)],
        thresholds=EvalThresholds(
            min_entity_f1=0.9,
            min_citation_precision=0.9,
            max_hallucination_rate=0.0,
            max_p95_latency_ms=1500.0,
            max_mean_cost_usd=0.05,
        ),
    )
    assert report.passed is True
    assert report.total_cases == 2
    assert report.passed_cases == 2
    assert report.failed_cases == 0
    assert report.mean_entity_f1 == pytest.approx(1.0)
    assert report.mean_citation_precision == pytest.approx(1.0)
    assert report.hallucination_rate == pytest.approx(0.0)
    assert report.reasons == ()


def test_empty_input_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="cases must not be empty"):
        evaluate_research_run(cases=[], results=[], thresholds=EvalThresholds())


def test_malformed_input_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        evaluate_research_run(
            cases=[_sample_case("c1")],
            results=[_sample_result("c1", cost_usd=-0.01)],
            thresholds=EvalThresholds(),
        )
    with pytest.raises(ValueError, match="finite and non-negative"):
        evaluate_research_run(
            cases=[_sample_case("c1")],
            results=[_sample_result("c1", latency_ms=math.nan)],
            thresholds=EvalThresholds(),
        )
    with pytest.raises(ValueError, match="duplicate case id"):
        evaluate_research_run(
            cases=[_sample_case("c1"), _sample_case("c1")],
            results=[_sample_result("c1")],
            thresholds=EvalThresholds(),
        )


def test_boundary_value_exact_thresholds_and_p95_index() -> None:
    cases = [_sample_case(f"c{i}") for i in range(20)]
    results = [_sample_result(f"c{i}", latency_ms=float((i + 1) * 100), cost_usd=0.05) for i in range(20)]
    # Nearest-rank p95 of [100..2000] (n=20) is index ceil(19) - 1 = 18 -> 1900.0 ms.
    exact = evaluate_research_run(
        cases=cases,
        results=results,
        thresholds=EvalThresholds(max_p95_latency_ms=1900.0, max_mean_cost_usd=0.05),
    )
    assert exact.p95_latency_ms == pytest.approx(1900.0)
    assert exact.passed is True

    just_below = evaluate_research_run(
        cases=cases,
        results=results,
        thresholds=EvalThresholds(max_p95_latency_ms=1899.9, max_mean_cost_usd=0.05),
    )
    assert just_below.passed is False
    assert any("p95_latency_ms" in r for r in just_below.reasons)


def test_dependency_failure_missing_file_bad_json_and_timeout_result(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.jsonl"
    with pytest.raises(FileNotFoundError, match="does_not_exist"):
        load_jsonl_records(missing)

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "c1"}\n{not-json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_jsonl_records(bad)

    report = evaluate_research_run(
        cases=[_sample_case("c1"), _sample_case("c2")],
        results=[_sample_result("c1", error="upstream_timeout")],
        thresholds=EvalThresholds(max_error_rate=0.0),
    )
    assert report.passed is False
    assert report.failed_cases == 2
    assert report.error_count == 2
    assert any("error_rate" in r for r in report.reasons)


def test_property_accounting_bounds_and_monotonic_thresholds() -> None:
    cases = [_sample_case("c1"), _sample_case("c2"), _sample_case("c3")]
    results = [
        _sample_result("c1", entities=("ent_acme",), sources=("src_registry", "src_blog"), latency_ms=800.0),
        _sample_result("c2", entities=("ent_acme", "ent_holdings"), sources=("src_filing",), latency_ms=1400.0),
        _sample_result("c3", entities=(), sources=(), claims=("Sanctioned_Individual",), latency_ms=2200.0),
    ]
    loose = evaluate_research_run(
        cases=cases,
        results=results,
        thresholds=EvalThresholds(
            min_entity_f1=0.0,
            min_citation_precision=0.0,
            max_hallucination_rate=1.0,
            max_p95_latency_ms=5000.0,
            max_mean_cost_usd=1.0,
            max_error_rate=1.0,
        ),
    )
    assert loose.total_cases == loose.passed_cases + loose.failed_cases
    assert 0.0 <= loose.mean_entity_f1 <= 1.0
    assert 0.0 <= loose.mean_citation_precision <= 1.0
    assert loose.hallucination_rate == pytest.approx(1.0 / 3.0)

    strict = evaluate_research_run(
        cases=cases,
        results=results,
        thresholds=EvalThresholds(min_entity_f1=0.95, max_p95_latency_ms=1000.0, max_hallucination_rate=0.0),
    )
    assert strict.passed is False
    # Tightening a failing gate must remain failing.
    stricter = evaluate_research_run(
        cases=cases,
        results=results,
        thresholds=EvalThresholds(min_entity_f1=0.99, max_p95_latency_ms=500.0, max_hallucination_rate=0.0),
    )
    assert stricter.passed is False


def test_benchmark_suite_improves_over_naive_gate() -> None:
    summary = run_benchmark_suite()
    assert summary["total"] == 12
    assert summary["naive_correct"] < summary["gated_correct"]
    assert summary["gated_correct"] == 12
