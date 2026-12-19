"""Tests for deterministic human-governed QE release gating."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from llm_control_plane.api import create_app
from llm_control_plane.governed_qe_release_gate import (
    AutomationSuiteMetrics,
    FunctionalSuiteMetrics,
    GovernanceSignOff,
    PerformanceRunMetrics,
    QEGateConfigError,
    QEReleaseContract,
    QEReleasePolicy,
    QEStageProbeError,
    evaluate_qe_release_gate,
    run_qe_governance_eval_suite,
)


def _healthy_contract(
    *,
    domain: str = "banking",
    stack: str = "erp",
    signoff: GovernanceSignOff | None = None,
    policy: QEReleasePolicy | None = None,
) -> QEReleaseContract:
    return QEReleaseContract(
        release_id="rel-2026.12.19-01",
        domain=domain,
        application_stack=stack,
        functional=FunctionalSuiteMetrics("suite-core", 100, 99, 250, 250, 0),
        automation=AutomationSuiteMetrics("playwright", 120, 1, 2, 2, 72.5),
        performance=PerformanceRunMetrics(185.0, 340.0, 0.08, 300.0, "peak-load"),
        signoff=signoff,
        policy=policy,
    )


def test_qe_gate_approves_with_human_signoff() -> None:
    signoff = GovernanceSignOff(
        reviewer_id="qa-lead-01",
        role="Principal QE",
        approved=True,
        rationale="Functional, Playwright, and load SLOs verified",
        reviewed_at_iso="2026-12-19T01:15:00Z",
    )
    decision = evaluate_qe_release_gate(_healthy_contract(signoff=signoff))
    assert decision.decision == "APPROVE"
    assert decision.workflow_verdicts == {
        "functional": "PASS",
        "automation": "PASS",
        "performance": "PASS",
        "reporting": "PASS",
    }
    assert decision.blocking_reasons == []
    assert len(decision.audit_digest) == 64


def test_qe_gate_holds_when_human_signoff_missing_or_blocks_on_rejection() -> None:
    held = evaluate_qe_release_gate(_healthy_contract(signoff=None))
    assert held.decision == "HOLD_FOR_HUMAN_REVIEW"
    assert held.workflow_verdicts["reporting"] == "PENDING_SIGNOFF"
    assert any("human governance sign-off" in r for r in held.blocking_reasons)

    rejected = evaluate_qe_release_gate(
        _healthy_contract(
            signoff=GovernanceSignOff("qa-lead-02", "QE Lead", False, "UAT data drift", "2026-12-19T01:20:00Z")
        )
    )
    assert rejected.decision == "BLOCK"
    assert rejected.workflow_verdicts["reporting"] == "REJECTED"


def test_qe_gate_blocks_across_all_technical_workflows_and_supports_autonomous_policy() -> None:
    contract = QEReleaseContract(
        release_id="rel-fail-all",
        domain="utilities",
        application_stack="saas",
        functional=FunctionalSuiteMetrics("suite-u", 100, 90, 100, 98, 2),
        automation=AutomationSuiteMetrics("playwright", 100, 5, 4, 1, 90.0),
        performance=PerformanceRunMetrics(350.0, 680.0, 0.50, 120.0),
        signoff=None,
    )
    res = evaluate_qe_release_gate(contract)
    assert res.decision == "BLOCK"
    assert res.workflow_verdicts["functional"] == "FAIL"
    assert res.workflow_verdicts["automation"] == "FAIL"
    assert res.workflow_verdicts["performance"] == "FAIL"
    assert len(res.blocking_reasons) == 8

    auto_ok = evaluate_qe_release_gate(
        _healthy_contract(policy=QEReleasePolicy(require_human_signoff=False))
    )
    assert auto_ok.decision == "APPROVE"
    assert auto_ok.workflow_verdicts["reporting"] == "PASS"


def test_qe_gate_probe_enrichment_and_errors() -> None:
    class _OkProbe:
        def collect_performance(self, release_id: str, domain: str) -> tuple[float, float, float]:
            return (195.0, 380.0, 0.12)

    class _BadShapeProbe:
        def collect_performance(self, release_id: str, domain: str) -> tuple[float, float]:  # type: ignore[override]
            return (100.0, 200.0)

    class _NonNumericProbe:
        def collect_performance(self, release_id: str, domain: str) -> tuple[bool, float, float]:  # type: ignore[override]
            return (True, 200.0, 0.1)

    res = evaluate_qe_release_gate(
        _healthy_contract(
            signoff=GovernanceSignOff("qa-1", "Lead", True, "Verified", "2026-12-19T01:30:00Z")
        ),
        probe=_OkProbe(),
    )
    assert res.decision == "APPROVE"

    with pytest.raises(QEStageProbeError, match="3-tuple|must return"):
        evaluate_qe_release_gate(_healthy_contract(), probe=_BadShapeProbe())  # type: ignore[arg-type]

    with pytest.raises(QEStageProbeError, match="finite numeric"):
        evaluate_qe_release_gate(_healthy_contract(), probe=_NonNumericProbe())  # type: ignore[arg-type]


def test_qe_gate_validation_errors() -> None:
    with pytest.raises(QEGateConfigError, match="suite_id"):
        FunctionalSuiteMetrics(" ", 10, 10, 10, 10)
    with pytest.raises(QEGateConfigError, match="positive"):
        FunctionalSuiteMetrics("s1", 0, 0, 10, 10)
    with pytest.raises(QEGateConfigError, match="requirements_covered"):
        FunctionalSuiteMetrics("s1", 10, 11, 10, 10)
    with pytest.raises(QEGateConfigError, match="passed_cases"):
        FunctionalSuiteMetrics("s1", 10, 9, 10, 11)
    with pytest.raises(QEGateConfigError, match="non-negative integer"):
        FunctionalSuiteMetrics("s1", -1, 0, 10, 10)

    with pytest.raises(QEGateConfigError, match="total_specs"):
        AutomationSuiteMetrics("playwright", 0, 0)
    with pytest.raises(QEGateConfigError, match="flaky_specs"):
        AutomationSuiteMetrics("playwright", 10, 11)
    with pytest.raises(QEGateConfigError, match="self_healed_verified"):
        AutomationSuiteMetrics("playwright", 10, 1, 2, 3)

    with pytest.raises(QEGateConfigError, match="p99_latency_ms"):
        PerformanceRunMetrics(200.0, 150.0, 0.1)
    with pytest.raises(QEGateConfigError, match="error_rate_pct"):
        PerformanceRunMetrics(100.0, 200.0, 101.0)
    with pytest.raises(QEGateConfigError, match="finite non-negative"):
        PerformanceRunMetrics(math.nan, 200.0, 0.1)

    with pytest.raises(QEGateConfigError, match="approved"):
        GovernanceSignOff("r1", "Lead", "yes", "ok", "2026-12-19T00:00:00Z")  # type: ignore[arg-type]

    with pytest.raises(QEGateConfigError, match="max_p99_ms"):
        QEReleasePolicy(max_p95_ms=500.0, max_p99_ms=400.0)
    with pytest.raises(QEGateConfigError, match="100.0"):
        QEReleasePolicy(min_requirement_coverage_pct=101.0)
    with pytest.raises(QEGateConfigError, match="require_human_signoff"):
        QEReleasePolicy(require_human_signoff="true")  # type: ignore[arg-type]
    with pytest.raises(QEGateConfigError, match="unsupported domain"):
        QEReleasePolicy.for_domain("gaming")

    func = FunctionalSuiteMetrics("s1", 10, 10, 10, 10)
    auto = AutomationSuiteMetrics("pytest", 10, 0)
    perf = PerformanceRunMetrics(100.0, 200.0, 0.0)
    with pytest.raises(QEGateConfigError, match="unsupported domain"):
        QEReleaseContract("r1", "unknown", "saas", func, auto, perf)
    with pytest.raises(QEGateConfigError, match="unsupported application_stack"):
        QEReleaseContract("r1", "banking", "mainframe", func, auto, perf)


def test_qe_gate_eval_benchmark_and_api_endpoint() -> None:
    baseline_pass, governed_pass, elapsed_ms, total = run_qe_governance_eval_suite()
    assert total == 10
    assert baseline_pass == 2
    assert governed_pass == 10
    assert elapsed_ms < 250.0

    client = TestClient(create_app())
    ok_resp = client.post(
        "/v1/qe/release-gate",
        json={
            "release_id": "rel-api-1",
            "domain": "education",
            "application_stack": "saas",
            "functional": {
                "suite_id": "s-api",
                "requirements_total": 50,
                "requirements_covered": 48,
                "executed_cases": 80,
                "passed_cases": 80,
            },
            "automation": {"runner": "playwright", "total_specs": 50, "flaky_specs": 1},
            "performance": {"p95_latency_ms": 200.0, "p99_latency_ms": 420.0, "error_rate_pct": 0.1},
            "signoff": {
                "reviewer_id": "qa-api",
                "role": "QE Lead",
                "approved": True,
                "rationale": "Green",
                "reviewed_at_iso": "2026-12-19T02:00:00Z",
            },
        },
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["decision"] == "APPROVE"

    bad_resp = client.post(
        "/v1/qe/release-gate",
        json={
            "release_id": "rel-api-bad",
            "domain": "invalid-domain",
            "application_stack": "saas",
            "functional": {
                "suite_id": "s-api",
                "requirements_total": 50,
                "requirements_covered": 48,
                "executed_cases": 80,
                "passed_cases": 80,
            },
            "automation": {"runner": "playwright", "total_specs": 50, "flaky_specs": 1},
            "performance": {"p95_latency_ms": 200.0, "p99_latency_ms": 420.0, "error_rate_pct": 0.1},
        },
    )
    assert bad_resp.status_code == 400
    assert "error" in bad_resp.json()
