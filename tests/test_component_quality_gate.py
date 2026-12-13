from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from llm_control_plane import (
    ComponentGateError,
    ComponentProbeTimeoutError,
    ComponentSpec,
    QualityStandardPolicy,
    evaluate_component_batch,
    evaluate_component_gate,
    run_quality_eval,
)
from llm_control_plane.api import create_app
from llm_control_plane.demo import build_demo_gateway


class _StubProbe:
    def __init__(self, fail_timeout: bool = False, unhealthy: bool = False) -> None:
        self.fail_timeout, self.unhealthy = fail_timeout, unhealthy

    def check(self, component_id: str, timeout_ms: int) -> bool:
        if self.fail_timeout:
            raise ComponentProbeTimeoutError(f"probe timed out for {component_id} after {timeout_ms}ms")
        return not self.unhealthy


def _spec(**overrides: object) -> ComponentSpec:
    base: dict = dict(
        component_id="rag-summarizer", version="1.4.0", owner_team="platform-ai",
        output_schema={"summary": "str", "confidence": "float", "citations": "list"},
        sample_payload={"summary": "ok", "confidence": 0.94, "citations": ["doc-1"]},
        p95_latency_ms=320.0, cost_per_1k_usd=1.25, unit_coverage_pct=92.5,
        integration_tests=4, e2e_smoke_passed=True, pr_approvals=2,
    )
    base.update(overrides)
    return ComponentSpec(**base)


def test_normal_component_and_fastapi_gate_approved() -> None:
    report = evaluate_component_gate(_spec(), QualityStandardPolicy(), probe=_StubProbe())
    assert report.approved is True and report.score == 100
    assert report.failed_checks == [] and len(report.contract_digest) == 64

    client = TestClient(create_app(build_demo_gateway()))
    payload = _spec().__dict__
    assert client.post("/v1/quality/gate", json={"component": payload}).json()["approved"] is True
    assert client.post("/v1/quality/gate", json={"component": {**payload, "version": "nope"}}).status_code == 400


def test_empty_input_and_policy_errors_rejected() -> None:
    with pytest.raises(ComponentGateError, match="at least one component"):
        evaluate_component_batch([])
    for kwargs, msg in [
        ({"component_id": "  "}, "component_id"),
        ({"owner_team": ""}, "owner_team"),
        ({"output_schema": {}}, "output_schema"),
    ]:
        with pytest.raises(ComponentGateError, match=msg):
            evaluate_component_gate(_spec(**kwargs))
    with pytest.raises(ComponentGateError, match="invalid policy"):
        evaluate_component_gate(_spec(), QualityStandardPolicy(max_p95_latency_ms=-1.0))


def test_malformed_version_and_schema_rejected() -> None:
    with pytest.raises(ComponentGateError, match="semver"):
        evaluate_component_gate(_spec(version="latest"))
    with pytest.raises(ComponentGateError, match="unsupported schema type"):
        evaluate_component_gate(_spec(output_schema={"answer": "tensor4d"}))


def test_boundary_latency_coverage_and_type_variants() -> None:
    policy = QualityStandardPolicy(max_p95_latency_ms=500.0, min_unit_coverage_pct=90.0)
    assert evaluate_component_gate(_spec(p95_latency_ms=500.0), policy).approved is True
    over = evaluate_component_gate(_spec(p95_latency_ms=500.1), policy)
    assert over.approved is False and "latency_sla" in over.failed_checks and over.score < 100

    multi = evaluate_component_gate(_spec(
        output_schema={"meta": "dict", "n": "int", "f": "float", "ok": "bool"},
        sample_payload={"meta": {"a": 1}, "n": 2, "f": 1.5, "ok": True},
    ))
    assert multi.approved is True
    bool_as_int = evaluate_component_gate(_spec(output_schema={"n": "int"}, sample_payload={"n": True}))
    assert bool_as_int.approved is False and "schema_contract" in bool_as_int.failed_checks


def test_dependency_probe_failure_and_batch_summary() -> None:
    with pytest.raises(ComponentProbeTimeoutError, match="probe timed out"):
        evaluate_component_gate(_spec(), probe=_StubProbe(fail_timeout=True))
    unhealthy = evaluate_component_gate(_spec(), probe=_StubProbe(unhealthy=True))
    assert unhealthy.approved is False and "health_probe" in unhealthy.failed_checks

    summary = evaluate_component_batch([_spec(), _spec(component_id="slow", p95_latency_ms=800.0)])
    assert summary.total == 2 and summary.approved_count == 1 and summary.rejected_ids == ["slow"]


def test_property_digest_deterministic_and_eval_score_improves() -> None:
    r1, r2 = evaluate_component_gate(_spec()), evaluate_component_gate(_spec())
    assert r1.contract_digest == r2.contract_digest and 0 <= r1.score <= 100
    before, after, total = run_quality_eval()
    assert total == 12 and after == 1.0 and after > before
