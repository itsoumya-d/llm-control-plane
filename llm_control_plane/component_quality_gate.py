"""Technical quality standard and schema contract gate for GenAI service components."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from .audit import canonical_json, sha256_hex

_SEMVER_RE = re.compile(r"^v?\d+\.\d+\.\d+$")
_SCHEMA_TYPES = {"str", "int", "float", "bool", "list", "dict"}


class ComponentGateError(ValueError):
    """Raised when a component specification or quality policy is malformed."""


class ComponentProbeTimeoutError(RuntimeError):
    """Raised when an external component health probe times out or errors."""


@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    version: str
    owner_team: str
    output_schema: Dict[str, str]
    sample_payload: Dict[str, Any]
    p95_latency_ms: float
    cost_per_1k_usd: float
    unit_coverage_pct: float
    integration_tests: int = 1
    e2e_smoke_passed: bool = True
    pr_approvals: int = 2
    pii_redaction_enabled: bool = True
    audit_trail_enabled: bool = True


@dataclass(frozen=True)
class QualityStandardPolicy:
    max_p95_latency_ms: float = 500.0
    max_cost_per_1k_usd: float = 5.0
    min_unit_coverage_pct: float = 90.0
    min_integration_tests: int = 1
    min_pr_approvals: int = 2
    probe_timeout_ms: int = 1000


@dataclass(frozen=True)
class ComponentGateReport:
    approved: bool
    component_id: str
    version: str
    score: int
    failed_checks: List[str] = field(default_factory=list)
    contract_digest: str = ""


@dataclass(frozen=True)
class BatchGateSummary:
    total: int
    approved_count: int
    rejected_ids: List[str]
    reports: List[ComponentGateReport]


class ComponentProbeProtocol(Protocol):
    def check(self, component_id: str, timeout_ms: int) -> bool: ...


def _matches_type(value: Any, declared: str) -> bool:
    if declared == "bool":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    type_map: Dict[str, Any] = {"str": str, "int": int, "float": (int, float), "list": list, "dict": dict}
    return isinstance(value, type_map[declared])


def _validate_inputs(spec: ComponentSpec, policy: QualityStandardPolicy) -> None:
    if not spec.component_id.strip():
        raise ComponentGateError("component_id must be non-empty")
    if not _SEMVER_RE.match(spec.version.strip()):
        raise ComponentGateError(f"invalid semver '{spec.version}'; expected X.Y.Z")
    if not spec.owner_team.strip():
        raise ComponentGateError("owner_team must be non-empty")
    if not spec.output_schema:
        raise ComponentGateError("output_schema must define at least one field")
    for field_name, declared in spec.output_schema.items():
        if declared not in _SCHEMA_TYPES:
            raise ComponentGateError(f"unsupported schema type '{declared}' for '{field_name}'")
    if policy.max_p95_latency_ms <= 0 or not (0.0 <= policy.min_unit_coverage_pct <= 100.0):
        raise ComponentGateError("invalid policy latency or coverage threshold")


def evaluate_component_gate(
    spec: ComponentSpec,
    policy: Optional[QualityStandardPolicy] = None,
    probe: Optional[ComponentProbeProtocol] = None,
) -> ComponentGateReport:
    """Evaluate a component against schema, latency, cost, test, and security gates."""
    active = policy or QualityStandardPolicy()
    _validate_inputs(spec, active)
    failed: List[str] = []
    score = 100
    schema_ok = all(
        k in spec.sample_payload and _matches_type(spec.sample_payload[k], t)
        for k, t in spec.output_schema.items()
    )
    test_ok = (
        spec.unit_coverage_pct >= active.min_unit_coverage_pct
        and spec.integration_tests >= active.min_integration_tests
        and spec.e2e_smoke_passed
    )
    sec_ok = (
        spec.pii_redaction_enabled
        and spec.audit_trail_enabled
        and spec.pr_approvals >= active.min_pr_approvals
    )
    checks = [
        ("schema_contract", 25, schema_ok),
        ("latency_sla", 20, 0 < spec.p95_latency_ms <= active.max_p95_latency_ms),
        ("cost_budget", 15, 0 <= spec.cost_per_1k_usd <= active.max_cost_per_1k_usd),
        ("testing_quality", 25, test_ok),
        ("security_governance", 15, sec_ok),
    ]
    for name, weight, passed in checks:
        if not passed:
            failed.append(name)
            score -= weight
    if probe is not None and not probe.check(spec.component_id.strip(), active.probe_timeout_ms):
        failed.append("health_probe")
        score = max(0, score - 25)
    digest = sha256_hex(canonical_json({
        "component_id": spec.component_id.strip(), "version": spec.version.strip(), "schema": spec.output_schema,
    }))
    return ComponentGateReport(
        approved=not failed, component_id=spec.component_id.strip(),
        version=spec.version.strip(), score=max(0, score), failed_checks=failed, contract_digest=digest,
    )


def evaluate_component_batch(
    components: Sequence[ComponentSpec],
    policy: Optional[QualityStandardPolicy] = None,
    probe: Optional[ComponentProbeProtocol] = None,
) -> BatchGateSummary:
    """Validate a non-empty batch of components and summarize approvals."""
    if not components:
        raise ComponentGateError("batch must contain at least one component")
    reports = [evaluate_component_gate(c, policy, probe) for c in components]
    rejected = [r.component_id for r in reports if not r.approved]
    return BatchGateSummary(
        total=len(reports), approved_count=len(reports) - len(rejected), rejected_ids=rejected, reports=reports
    )


def run_quality_eval() -> Tuple[float, float, int]:
    """Compare naive presence triage against full quality gate across 12 fixed cases."""
    base: Dict[str, Any] = dict(
        version="1.0.0", owner_team="core-ai", output_schema={"ok": "bool", "n": "int"},
        sample_payload={"ok": True, "n": 3}, p95_latency_ms=250.0, cost_per_1k_usd=1.0,
        unit_coverage_pct=93.0, integration_tests=2, e2e_smoke_passed=True, pr_approvals=2,
    )
    rows: List[Tuple[Dict[str, Any], bool]] = [
        ({"component_id": "ok-1"}, True), ({"component_id": "ok-2", "p95_latency_ms": 480.0}, True),
        ({"component_id": "ok-3", "cost_per_1k_usd": 4.9}, True), ({"component_id": "ok-4", "pr_approvals": 3}, True),
        ({"component_id": "bad-schema-key", "sample_payload": {"ok": True}}, False),
        ({"component_id": "bad-schema-type", "sample_payload": {"ok": True, "n": True}}, False),
        ({"component_id": "bad-latency", "p95_latency_ms": 920.0}, False),
        ({"component_id": "bad-cost", "cost_per_1k_usd": 8.5}, False),
        ({"component_id": "bad-cov", "unit_coverage_pct": 72.0}, False),
        ({"component_id": "bad-smoke", "e2e_smoke_passed": False}, False),
        ({"component_id": "bad-pii", "pii_redaction_enabled": False}, False),
        ({"component_id": "bad-pr", "pr_approvals": 0}, False),
    ]
    cases = [(ComponentSpec(**{**base, **p}), exp) for p, exp in rows]
    naive_hits = sum(
        (bool(s.component_id.strip()) and s.unit_coverage_pct > 0 and s.p95_latency_ms > 0) == exp
        for s, exp in cases
    )
    gate_hits = sum(evaluate_component_gate(s).approved == exp for s, exp in cases)
    return round(naive_hits / len(cases), 4), round(gate_hits / len(cases), 4), len(cases)


if __name__ == "__main__":  # pragma: no cover
    before, after, n = run_quality_eval()
    print(f"component_quality_eval cases={n} before={before:.4f} after={after:.4f}")
