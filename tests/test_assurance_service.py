"""Tests for the AI assurance evaluation and Kubernetes readiness service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from llm_control_plane import (
    AssurancePolicy,
    AssuranceProbeError,
    AssuranceServiceError,
    AssuranceSpec,
    AssuranceSuiteResult,
    OrchestrationSpec,
    evaluate_assurance_deployment,
    run_assurance_eval,
)
from llm_control_plane.api import create_app


class _HealthyProbe:
    def check_cluster(self, namespace: str, replicas: int, isolate_egress: bool) -> dict[str, object]:
        return {"ready": bool(namespace and replicas >= 2 and isolate_egress)}


class _TimeoutProbe:
    def check_cluster(self, namespace: str, replicas: int, isolate_egress: bool) -> dict[str, object]:
        raise TimeoutError("apiserver timed out")


class _UnreadyProbe:
    def check_cluster(self, namespace: str, replicas: int, isolate_egress: bool) -> dict[str, object]:
        return {"ready": False}


def _spec(
    pass_rate: float = 0.92,
    robustness: float = 0.88,
    latency: float = 240.0,
    replicas: int = 3,
    run_as_non_root: bool = True,
) -> AssuranceSpec:
    orch = OrchestrationSpec(
        "assurance-prod",
        replicas=replicas,
        memory_mb=1024,
        run_as_non_root=run_as_non_root,
    )
    return AssuranceSpec(
        evaluation_id="eval-1",
        model_id="vision-v2",
        suites=[AssuranceSuiteResult("robustness", "llm", pass_rate, robustness, latency)],
        orchestration=orch,
    )


def test_normal_assurance_deployment_and_api_endpoint() -> None:
    report = evaluate_assurance_deployment(_spec(), cluster_probe=_HealthyProbe())
    assert report.approved is True
    assert report.failed_checks == ()
    assert report.ui_telemetry["suite_series"][0]["suite_id"] == "robustness"

    client = TestClient(create_app())
    suite_payload = {
        "suite_id": "safety",
        "domain": "llm",
        "pass_rate": 0.94,
        "robustness_score": 0.9,
        "p95_latency_ms": 210.0,
    }
    resp = client.post(
        "/v1/assurance/evaluate",
        json={
            "evaluation_id": "eval-api-1",
            "model_id": "gen-v1",
            "suites": [suite_payload],
            "orchestration": {"namespace": "assurance-prod", "replicas": 3, "memory_mb": 1024},
        },
    )
    assert resp.status_code == 200
    assert resp.json()["approved"] is True


def test_empty_suites_or_blank_ids_rejected() -> None:
    with pytest.raises(AssuranceServiceError):
        evaluate_assurance_deployment(AssuranceSpec("", "m1", [_spec().suites[0]], _spec().orchestration))
    with pytest.raises(AssuranceServiceError):
        evaluate_assurance_deployment(AssuranceSpec("e1", "m1", [], _spec().orchestration))


def test_malformed_metrics_duplicate_suite_and_bad_api_payload() -> None:
    bad_suite = AssuranceSuiteResult("dup", "llm", 1.2, 0.9, 100.0)
    with pytest.raises(AssuranceServiceError):
        evaluate_assurance_deployment(AssuranceSpec("e1", "m1", [bad_suite], _spec().orchestration))
    dup = _spec().suites[0]
    with pytest.raises(AssuranceServiceError):
        evaluate_assurance_deployment(AssuranceSpec("e1", "m1", [dup, dup], _spec().orchestration))

    client = TestClient(create_app())
    resp = client.post(
        "/v1/assurance/evaluate",
        json={
            "evaluation_id": "e1",
            "model_id": "m1",
            "suites": [],
            "orchestration": {"namespace": "ns", "replicas": 2, "memory_mb": 512},
        },
    )
    assert resp.status_code == 400


def test_boundary_thresholds_and_security_posture_failures() -> None:
    boundary = evaluate_assurance_deployment(
        AssuranceSpec(
            "e-bound",
            "m1",
            [AssuranceSuiteResult("edge", "llm", 0.85, 0.80, 450.0)],
            OrchestrationSpec("prod", replicas=2, memory_mb=512, run_as_non_root=True, isolate_egress=True),
        )
    )
    assert boundary.approved is True

    root_fail = evaluate_assurance_deployment(
        _spec(pass_rate=0.70, robustness=0.50, latency=600.0, replicas=1, run_as_non_root=False)
    )
    assert root_fail.approved is False
    expected = {"run_as_non_root_required", "replicas<2", "pass_rate<0.85", "robustness<0.8", "p95_latency_ms>450.0"}
    assert expected <= set(root_fail.failed_checks)


def test_cluster_probe_timeout_and_unready_failure() -> None:
    with pytest.raises(AssuranceProbeError, match="timed out"):
        evaluate_assurance_deployment(_spec(), cluster_probe=_TimeoutProbe())
    with pytest.raises(AssuranceProbeError, match="unready"):
        evaluate_assurance_deployment(_spec(), cluster_probe=_UnreadyProbe())


def test_property_monotonic_eval_benchmark_and_policy_invariants() -> None:
    report = run_assurance_eval()
    assert report["total"] == 12
    assert report["naive_correct"] < report["gated_correct"]
    assert report["gated_correct"] == 12
    base_suites, base_orch = _spec().suites, _spec().orchestration
    with pytest.raises(AssuranceServiceError):
        evaluate_assurance_deployment(
            AssuranceSpec("e-bad", "m1", base_suites, base_orch, policy=AssurancePolicy(min_pass_rate=1.5))
        )
    with pytest.raises(AssuranceServiceError):
        evaluate_assurance_deployment(
            AssuranceSpec("e-bad2", "m1", base_suites, base_orch, policy=AssurancePolicy(max_p95_latency_ms=0.0))
        )
    with pytest.raises(AssuranceServiceError):
        evaluate_assurance_deployment(AssuranceSpec("e-bad3", "m1", base_suites, OrchestrationSpec("  ", 2, 1024)))
    with pytest.raises(AssuranceServiceError):
        evaluate_assurance_deployment(
            AssuranceSpec("e-bad4", "m1", [AssuranceSuiteResult("s1", "llm", 0.9, 0.9, -1.0)], base_orch)
        )
