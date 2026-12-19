"""Solution architecture, requirement traceability, and prototyping readiness gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

from .audit import AuditLog

_MANDATORY_REGULATED_CONTROLS = frozenset({"pii_redaction", "rbac", "audit_chain"})


class SolutionSpecError(ValueError):
    """Raised when a solution design spec or delivery policy is empty or malformed."""


class ArchitectureProbeError(RuntimeError):
    """Raised when an external architecture/environment probe fails or returns an invalid type."""


@dataclass(frozen=True)
class PrototypeMetrics:
    p95_latency_ms: float
    error_rate: float
    test_coverage_pct: float


@dataclass(frozen=True)
class DeliveryPolicy:
    max_p95_latency_ms: float = 500.0
    max_error_rate: float = 0.02
    min_coverage_pct: float = 80.0
    min_score: float = 85.0
    require_regulated_controls: bool = True


@dataclass(frozen=True)
class SolutionSpec:
    spec_id: str
    solution_name: str
    stack: tuple[str, ...]
    requirements: tuple[dict[str, Any], ...]
    prototype: PrototypeMetrics
    regulated: bool = False
    compliance_controls: tuple[str, ...] = ()
    deliverables: tuple[str, ...] = ()


@dataclass(frozen=True)
class SolutionReadinessReport:
    spec_id: str
    approved: bool
    readiness_score: float
    blocking_findings: tuple[str, ...]
    traceability_map: dict[str, str]
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_inputs(spec: SolutionSpec, policy: DeliveryPolicy) -> tuple[dict[str, str], list[str]]:
    if not isinstance(spec, SolutionSpec) or not isinstance(policy, DeliveryPolicy):
        raise SolutionSpecError("spec must be SolutionSpec and policy must be DeliveryPolicy")
    if not isinstance(spec.spec_id, str) or not spec.spec_id.strip():
        raise SolutionSpecError("spec_id must be a non-empty string")
    if not isinstance(spec.solution_name, str) or not spec.solution_name.strip():
        raise SolutionSpecError("solution_name must be a non-empty string")
    if not spec.stack or any(not isinstance(s, str) or not s.strip() for s in spec.stack):
        raise SolutionSpecError("stack must define at least one non-empty technology")
    if not spec.requirements:
        raise SolutionSpecError("requirements must contain at least one requirement dict")

    if spec.prototype.p95_latency_ms < 0:
        raise SolutionSpecError("prototype p95_latency_ms must be >= 0")
    if not (0.0 <= spec.prototype.error_rate <= 1.0):
        raise SolutionSpecError("prototype error_rate must be in [0, 1]")
    if not (0.0 <= spec.prototype.test_coverage_pct <= 100.0):
        raise SolutionSpecError("prototype test_coverage_pct must be in [0, 100]")
    if policy.max_p95_latency_ms <= 0 or not (0.0 <= policy.max_error_rate <= 1.0):
        raise SolutionSpecError("policy max_p95_latency_ms > 0 and max_error_rate in [0, 1] required")
    if not (0.0 < policy.min_score <= 100.0):
        raise SolutionSpecError("policy min_score must be in (0, 100]")

    trace_map: dict[str, str] = {}
    orphans: list[str] = []
    known_deliverables = {d.strip() for d in spec.deliverables if isinstance(d, str) and d.strip()}
    for item in spec.requirements:
        if not isinstance(item, dict):
            raise SolutionSpecError("each requirement entry must be a dict")
        req_id = str(item.get("id", "")).strip()
        title = str(item.get("title", "")).strip()
        impl = str(item.get("implemented_by", "")).strip()
        if not req_id or not title or not impl:
            raise SolutionSpecError("each requirement dict must define non-empty 'id', 'title', and 'implemented_by'")
        trace_map[req_id] = impl
        if impl not in known_deliverables:
            orphans.append(req_id)
    return trace_map, orphans


def evaluate_solution_design(
    spec: SolutionSpec,
    policy: Optional[DeliveryPolicy] = None,
    *,
    architecture_probe: Optional[Callable[[str, tuple[str, ...]], bool]] = None,
    audit_log: Optional[AuditLog] = None,
) -> SolutionReadinessReport:
    """Evaluate requirement traceability, prototype metrics, regulated controls, and architecture probe."""
    active_policy = policy if policy is not None else DeliveryPolicy()
    trace_map, orphans = _validate_inputs(spec, active_policy)

    if architecture_probe is not None:
        try:
            probe_ok = architecture_probe(spec.spec_id, spec.stack)
        except Exception as exc:
            raise ArchitectureProbeError(f"architecture probe failed: {exc}") from exc
        if not isinstance(probe_ok, bool):
            raise ArchitectureProbeError("architecture probe must return a boolean result")
    else:
        probe_ok = True

    score = 100.0
    findings: list[str] = []
    if orphans:
        score -= 25.0
        findings.append("ORPHAN_REQUIREMENTS")
    if spec.regulated and active_policy.require_regulated_controls:
        controls = {c.strip().lower() for c in spec.compliance_controls if isinstance(c, str) and c.strip()}
        if not _MANDATORY_REGULATED_CONTROLS.issubset(controls):
            score -= 30.0
            findings.append("MISSING_REGULATED_CONTROLS")
    if spec.prototype.p95_latency_ms > active_policy.max_p95_latency_ms:
        score -= 20.0
        findings.append("LATENCY_BUDGET_EXCEEDED")
    if spec.prototype.error_rate > active_policy.max_error_rate:
        score -= 20.0
        findings.append("ERROR_RATE_EXCEEDED")
    if spec.prototype.test_coverage_pct < active_policy.min_coverage_pct:
        score -= 15.0
        findings.append("INSUFFICIENT_COVERAGE")
    if not probe_ok:
        score -= 25.0
        findings.append("ARCHITECTURE_PROBE_FAILED")

    bounded_score = max(0.0, min(100.0, round(score, 2)))
    approved = not findings and bounded_score >= active_policy.min_score
    recommendation = "promote" if approved else f"block: {', '.join(findings)}"
    report = SolutionReadinessReport(
        spec_id=spec.spec_id.strip(),
        approved=approved,
        readiness_score=bounded_score,
        blocking_findings=tuple(findings),
        traceability_map=trace_map,
        recommendation=recommendation,
    )
    if audit_log is not None:
        audit_log.append("solution.design.gate", report.to_dict())
    return report


def _case(
    sid: str,
    name: str,
    stack: tuple[str, ...],
    impl: str,
    deliverables: tuple[str, ...],
    metrics: PrototypeMetrics,
    regulated: bool = False,
    controls: tuple[str, ...] = (),
) -> SolutionSpec:
    return SolutionSpec(
        spec_id=sid,
        solution_name=name,
        stack=stack,
        requirements=({"id": "R1", "title": name, "implemented_by": impl},),
        prototype=metrics,
        regulated=regulated,
        compliance_controls=controls,
        deliverables=deliverables,
    )


def run_solution_design_eval() -> tuple[int, int, int]:
    """Run fixed 12-case readiness evaluation comparing naive spec presence vs gated checks."""
    policy = DeliveryPolicy()
    full = ("pii_redaction", "rbac", "audit_chain")
    part = ("pii_redaction", "rbac")
    pm = PrototypeMetrics
    cases: list[tuple[SolutionSpec, bool]] = [
        (_case("S1", "GoodReg", ("node.js",), "a.ts", ("a.ts",), pm(200, 0.0, 90), True, full), True),
        (_case("S2", "GoodStd", ("node.js",), "b.ts", ("b.ts",), pm(350, 0.01, 85)), True),
        (_case("S3", "EdgeOK", ("node.js",), "c.ts", ("c.ts",), pm(500, 0.02, 80)), True),
        (_case("S4", "LowLat", ("python",), "d.py", ("d.py",), pm(50, 0.0, 95), True, full), True),
        (_case("S5", "Orphan", ("node.js",), "x.ts", ("y.ts",), pm(120, 0.0, 90)), False),
        (_case("S6", "NoRegCtrl", ("node.js",), "e.ts", ("e.ts",), pm(120, 0.0, 90), True, ("rbac",)), False),
        (_case("S7", "SlowProto", ("node.js",), "f.ts", ("f.ts",), pm(950, 0.0, 90)), False),
        (_case("S8", "HighErr", ("node.js",), "g.ts", ("g.ts",), pm(100, 0.08, 90)), False),
        (_case("S9", "LowCov", ("node.js",), "h.ts", ("h.ts",), pm(100, 0.0, 45)), False),
        (_case("S10", "RegNoChain", ("node.js",), "i.ts", ("i.ts",), pm(180, 0.01, 88), True, part), False),
        (_case("S11", "MultiFail", ("node.js",), "miss.ts", ("j.ts",), pm(620, 0.05, 60), True), False),
        (_case("S12", "Cov79", ("node.js",), "k.ts", ("k.ts",), pm(200, 0.01, 79.9)), False),
    ]
    naive_pass = sum(int(bool(spec.requirements) is expected) for spec, expected in cases)
    gate_pass = sum(int(evaluate_solution_design(spec, policy).approved is expected) for spec, expected in cases)
    return naive_pass, gate_pass, len(cases)


if __name__ == "__main__":
    base, gated, n = run_solution_design_eval()
    print(f"solution_design_eval: baseline={base}/{n} ({base / n:.4f}) -> gated={gated}/{n} ({gated / n:.4f})")
