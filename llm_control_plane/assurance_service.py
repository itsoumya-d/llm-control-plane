"""AI assurance evaluation, Kubernetes workload verification, and UI telemetry service."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple


class AssuranceServiceError(ValueError):
    """Raised when an assurance request or policy threshold is invalid."""


class AssuranceProbeError(RuntimeError):
    """Raised when a cluster or runtime health probe fails or times out."""


class AssuranceClusterProbeProtocol(Protocol):
    """Synchronous probe interface verifying cluster deployment readiness."""

    def check_cluster(self, namespace: str, replicas: int, isolate_egress: bool) -> Dict[str, Any]:
        """Return readiness status for the target namespace and worker replicas."""


@dataclass(frozen=True)
class AssuranceSuiteResult:
    suite_id: str
    domain: str
    pass_rate: float
    robustness_score: float
    p95_latency_ms: float


@dataclass(frozen=True)
class OrchestrationSpec:
    namespace: str
    replicas: int
    memory_mb: int
    run_as_non_root: bool = True
    isolate_egress: bool = True


@dataclass(frozen=True)
class AssurancePolicy:
    min_pass_rate: float = 0.85
    min_robustness: float = 0.80
    max_p95_latency_ms: float = 450.0
    min_replicas: int = 2
    min_memory_mb: int = 512
    require_non_root: bool = True
    require_egress_isolation: bool = True


@dataclass(frozen=True)
class AssuranceSpec:
    evaluation_id: str
    model_id: str
    suites: Sequence[AssuranceSuiteResult]
    orchestration: OrchestrationSpec
    policy: Optional[AssurancePolicy] = None


@dataclass(frozen=True)
class AssuranceReport:
    evaluation_id: str
    model_id: str
    approved: bool
    aggregate_pass_rate: float
    min_robustness: float
    max_p95_latency_ms: float
    failed_checks: Tuple[str, ...]
    ui_telemetry: Dict[str, Any] = field(default_factory=dict)


def _validate_policy(policy: AssurancePolicy) -> None:
    if not (0.0 < policy.min_pass_rate <= 1.0) or not (0.0 < policy.min_robustness <= 1.0):
        raise AssuranceServiceError("Policy thresholds must lie in (0, 1].")
    if policy.max_p95_latency_ms <= 0.0 or policy.min_replicas < 1 or policy.min_memory_mb < 128:
        raise AssuranceServiceError("Latency, replica, and memory thresholds must be positive.")


def evaluate_assurance_deployment(
    spec: AssuranceSpec,
    cluster_probe: Optional[AssuranceClusterProbeProtocol] = None,
) -> AssuranceReport:
    """Validate AI evaluation suites, Kubernetes workload posture, and UI telemetry summary."""
    if not spec.evaluation_id.strip() or not spec.model_id.strip():
        raise AssuranceServiceError("evaluation_id and model_id must be non-empty.")
    if not spec.suites:
        raise AssuranceServiceError("At least one assurance suite result is required.")
    if not spec.orchestration.namespace.strip():
        raise AssuranceServiceError("orchestration.namespace must be non-empty.")

    policy = spec.policy or AssurancePolicy()
    _validate_policy(policy)

    failed: List[str] = []
    seen_suites = set()
    for s in spec.suites:
        if not s.suite_id.strip() or not s.domain.strip():
            raise AssuranceServiceError("Each suite requires non-empty suite_id and domain.")
        if s.suite_id in seen_suites:
            raise AssuranceServiceError(f"Duplicate suite_id: {s.suite_id}")
        seen_suites.add(s.suite_id)
        for name, val in (("pass_rate", s.pass_rate), ("robustness_score", s.robustness_score)):
            if math.isnan(val) or not (0.0 <= val <= 1.0):
                raise AssuranceServiceError(f"Suite {s.suite_id} {name} must be in [0, 1].")
        if math.isnan(s.p95_latency_ms) or s.p95_latency_ms < 0.0:
            raise AssuranceServiceError(f"Suite {s.suite_id} p95_latency_ms must be non-negative.")

    agg_pass = round(sum(s.pass_rate for s in spec.suites) / len(spec.suites), 4)
    min_robust = round(min(s.robustness_score for s in spec.suites), 4)
    max_lat = round(max(s.p95_latency_ms for s in spec.suites), 3)

    if agg_pass < policy.min_pass_rate:
        failed.append(f"pass_rate<{policy.min_pass_rate}")
    if min_robust < policy.min_robustness:
        failed.append(f"robustness<{policy.min_robustness}")
    if max_lat > policy.max_p95_latency_ms:
        failed.append(f"p95_latency_ms>{policy.max_p95_latency_ms}")

    orch = spec.orchestration
    if orch.replicas < policy.min_replicas:
        failed.append(f"replicas<{policy.min_replicas}")
    if orch.memory_mb < policy.min_memory_mb:
        failed.append(f"memory_mb<{policy.min_memory_mb}")
    if policy.require_non_root and not orch.run_as_non_root:
        failed.append("run_as_non_root_required")
    if policy.require_egress_isolation and not orch.isolate_egress:
        failed.append("egress_isolation_required")

    if cluster_probe is not None:
        try:
            probe_out = cluster_probe.check_cluster(orch.namespace, orch.replicas, orch.isolate_egress)
        except TimeoutError as exc:
            raise AssuranceProbeError(f"Cluster probe timed out for {orch.namespace}: {exc}") from exc
        except Exception as exc:
            raise AssuranceProbeError(f"Cluster probe failed for {orch.namespace}: {exc}") from exc
        if not isinstance(probe_out, dict) or not probe_out.get("ready"):
            raise AssuranceProbeError(f"Cluster probe reported unready namespace {orch.namespace}.")

    telemetry = {
        "namespace": orch.namespace,
        "replicas": orch.replicas,
        "suite_series": [
            {
                "suite_id": s.suite_id,
                "domain": s.domain,
                "pass_rate": round(s.pass_rate, 4),
                "robustness_score": round(s.robustness_score, 4),
                "p95_latency_ms": round(s.p95_latency_ms, 3),
            }
            for s in spec.suites
        ],
    }
    return AssuranceReport(
        evaluation_id=spec.evaluation_id,
        model_id=spec.model_id,
        approved=not failed,
        aggregate_pass_rate=agg_pass,
        min_robustness=min_robust,
        max_p95_latency_ms=max_lat,
        failed_checks=tuple(failed),
        ui_telemetry=telemetry,
    )


def run_assurance_eval() -> Dict[str, Any]:
    """Compare naive mean pass-rate baseline against full multi-gate assurance checks across 12 cases."""
    ok_orch = OrchestrationSpec("assurance-prod", replicas=3, memory_mb=2048)
    s_good = AssuranceSuiteResult("safety", "llm", 0.94, 0.91, 210.0)
    s_robust = AssuranceSuiteResult("adversarial", "llm", 0.92, 0.88, 240.0)
    s_weak_rob = AssuranceSuiteResult("robust-gap", "llm", 0.95, 0.45, 220.0)
    s_slow = AssuranceSuiteResult("slow", "vision", 0.93, 0.89, 890.0)
    cases = [
        (AssuranceSpec("c1", "m1", (s_good, s_robust), ok_orch), True),
        (AssuranceSpec("c2", "m1", (s_good, s_weak_rob), ok_orch), False),
        (AssuranceSpec("c3", "m1", (s_good, s_slow), ok_orch), False),
        (AssuranceSpec("c4", "m1", (s_good,), OrchestrationSpec("p", 1, 2048)), False),
        (AssuranceSpec("c5", "m1", (s_good,), OrchestrationSpec("p", 3, 256)), False),
        (AssuranceSpec("c6", "m1", (s_good,), OrchestrationSpec("p", 3, 2048, run_as_non_root=False)), False),
        (AssuranceSpec("c7", "m1", (s_good,), OrchestrationSpec("p", 3, 2048, isolate_egress=False)), False),
        (AssuranceSpec("c8", "m1", (AssuranceSuiteResult("low", "llm", 0.72, 0.89, 200.0),), ok_orch), False),
        (AssuranceSpec("c9", "m2", (s_good, AssuranceSuiteResult("edge", "llm", 0.85, 0.80, 450.0)), ok_orch), True),
        (AssuranceSpec("c10", "m2", (AssuranceSuiteResult("cv", "cv", 0.90, 0.85, 300.0),), ok_orch), True),
        (AssuranceSpec("c11", "m2", (AssuranceSuiteResult("gap2", "llm", 0.96, 0.60, 190.0),), ok_orch), False),
        (AssuranceSpec("c12", "m2", (AssuranceSuiteResult("ok2", "llm", 0.91, 0.87, 350.0),), ok_orch), True),
    ]
    naive_hits = 0
    gated_hits = 0
    for spec, expected in cases:
        naive = (sum(s.pass_rate for s in spec.suites) / len(spec.suites)) >= 0.85
        gated = evaluate_assurance_deployment(spec).approved
        naive_hits += int(naive == expected)
        gated_hits += int(gated == expected)
    return {"total": len(cases), "naive_correct": naive_hits, "gated_correct": gated_hits}


if __name__ == "__main__":
    print(json.dumps(run_assurance_eval(), indent=2))
