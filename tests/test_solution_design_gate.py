"""Tests for solution architecture & prototyping readiness gate."""

from __future__ import annotations

import pytest

from llm_control_plane.audit import AuditLog
from llm_control_plane.solution_design_gate import (
    ArchitectureProbeError,
    DeliveryPolicy,
    PrototypeMetrics,
    SolutionSpec,
    SolutionSpecError,
    evaluate_solution_design,
    run_solution_design_eval,
)


def _valid_spec(*, regulated: bool = True) -> SolutionSpec:
    return SolutionSpec(
        spec_id="SOL-101",
        solution_name="Clinical Triage Node Gateway",
        stack=("node.js", "typescript", "postgresql", "llm-gateway"),
        requirements=(
            {"id": "REQ-1", "title": "Deterministic intake routing", "implemented_by": "tests/test_intake.ts"},
            {"id": "REQ-2", "title": "Audit hash chain export", "implemented_by": "src/audit_exporter.ts"},
        ),
        prototype=PrototypeMetrics(p95_latency_ms=280.0, error_rate=0.01, test_coverage_pct=88.0),
        regulated=regulated,
        compliance_controls=("pii_redaction", "rbac", "audit_chain") if regulated else (),
        deliverables=("src/audit_exporter.ts", "tests/test_intake.ts"),
    )


def test_normal_regulated_solution_passes_and_records_audit() -> None:
    audit = AuditLog()
    report = evaluate_solution_design(
        _valid_spec(regulated=True),
        DeliveryPolicy(),
        architecture_probe=lambda sid, stack: sid == "SOL-101" and "node.js" in stack,
        audit_log=audit,
    )
    assert report.approved is True
    assert report.readiness_score == 100.0
    assert report.blocking_findings == ()
    assert report.traceability_map == {"REQ-1": "tests/test_intake.ts", "REQ-2": "src/audit_exporter.ts"}
    assert len(audit.events()) == 1
    assert audit.events()[0].event_type == "solution.design.gate"


def test_empty_inputs_raise_solution_spec_error() -> None:
    b = _valid_spec()
    with pytest.raises(SolutionSpecError, match="spec_id"):
        evaluate_solution_design(
            SolutionSpec("   ", "Gateway", ("node.js",), b.requirements, b.prototype, deliverables=b.deliverables)
        )
    with pytest.raises(SolutionSpecError, match="requirements"):
        evaluate_solution_design(SolutionSpec("SOL-2", "Empty", ("node.js",), (), b.prototype))


def test_malformed_inputs_and_policy_raise_clear_errors() -> None:
    b = _valid_spec()
    bad_req = SolutionSpec("SOL-3", "Malformed", ("node.js",), ("not-a-dict",), b.prototype)  # type: ignore[arg-type]
    with pytest.raises(SolutionSpecError, match="dict"):
        evaluate_solution_design(bad_req)
    with pytest.raises(SolutionSpecError, match="p95_latency_ms"):
        evaluate_solution_design(
            SolutionSpec("SOL-4", "NegLat", ("node.js",), b.requirements, PrototypeMetrics(-1.0, 0.0, 90.0))
        )
    with pytest.raises(SolutionSpecError, match="min_score"):
        evaluate_solution_design(b, DeliveryPolicy(min_score=150.0))


def test_boundary_values_for_latency_and_error_rate() -> None:
    policy = DeliveryPolicy(max_p95_latency_ms=500.0, max_error_rate=0.02, min_coverage_pct=80.0)
    reqs = ({"id": "REQ-1", "title": "Route", "implemented_by": "a.ts"},)
    edge = SolutionSpec("E1", "Edge", ("node.js",), reqs, PrototypeMetrics(500.0, 0.02, 80.0), deliverables=("a.ts",))
    over = SolutionSpec("E2", "Over", ("node.js",), reqs, PrototypeMetrics(500.1, 0.02, 80.0), deliverables=("a.ts",))
    assert evaluate_solution_design(edge, policy).approved is True
    res = evaluate_solution_design(over, policy)
    assert res.approved is False
    assert "LATENCY_BUDGET_EXCEEDED" in res.blocking_findings


def test_architecture_probe_failure_and_bad_response_raise() -> None:
    def broken_probe(_spec_id: str, _stack: tuple[str, ...]) -> bool:
        raise TimeoutError("schema registry unreachable")

    with pytest.raises(ArchitectureProbeError, match="unreachable"):
        evaluate_solution_design(_valid_spec(), architecture_probe=broken_probe)

    with pytest.raises(ArchitectureProbeError, match="boolean"):
        evaluate_solution_design(
            _valid_spec(),
            architecture_probe=lambda _sid, _st: "yes",  # type: ignore[return-value]
        )


def test_invariants_and_regulated_controls_always_hold() -> None:
    untraced = SolutionSpec(
        spec_id="SOL-UNTRACED",
        solution_name="Healthcare Workflow",
        stack=("node.js",),
        requirements=({"id": "REQ-9", "title": "PHI logging", "implemented_by": "missing/file.ts"},),
        prototype=PrototypeMetrics(p95_latency_ms=120.0, error_rate=0.0, test_coverage_pct=95.0),
        regulated=True,
        compliance_controls=(),
        deliverables=("src/other.ts",),
    )
    report = evaluate_solution_design(untraced)
    assert 0.0 <= report.readiness_score <= 100.0
    assert report.approved is False
    assert "ORPHAN_REQUIREMENTS" in report.blocking_findings
    assert "MISSING_REGULATED_CONTROLS" in report.blocking_findings


def test_solution_design_eval_beats_naive_baseline() -> None:
    baseline_pass, gate_pass, total = run_solution_design_eval()
    assert total == 12
    assert baseline_pass == 4
    assert gate_pass == 12
