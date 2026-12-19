"""Deterministic, human-governed Quality Engineering (QE) release gate."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from .audit import canonical_json, sha256_hex

SUPPORTED_DOMAINS: Dict[str, Dict[str, float]] = {
    "banking": {
        "min_req_cov": 98.0,
        "max_p95_ms": 220.0,
        "max_p99_ms": 400.0,
        "max_err_pct": 0.15,
        "max_flaky_pct": 1.5,
    },
    "utilities": {
        "min_req_cov": 95.0,
        "max_p95_ms": 300.0,
        "max_p99_ms": 600.0,
        "max_err_pct": 0.30,
        "max_flaky_pct": 2.0,
    },
    "education": {
        "min_req_cov": 90.0,
        "max_p95_ms": 350.0,
        "max_p99_ms": 750.0,
        "max_err_pct": 0.50,
        "max_flaky_pct": 3.0,
    },
    "local_government": {
        "min_req_cov": 92.0,
        "max_p95_ms": 350.0,
        "max_p99_ms": 700.0,
        "max_err_pct": 0.40,
        "max_flaky_pct": 2.5,
    },
    "agriculture": {
        "min_req_cov": 90.0,
        "max_p95_ms": 400.0,
        "max_p99_ms": 800.0,
        "max_err_pct": 0.50,
        "max_flaky_pct": 3.0,
    },
}

SUPPORTED_STACKS = frozenset({"saas", "erp", "crm", "api", "mobile"})
WORKFLOW_STAGES = ("functional", "automation", "performance", "reporting")


class QEGateConfigError(ValueError):
    """Raised when a QE release contract, metric, or policy violates structural bounds."""


class QEStageProbeError(RuntimeError):
    """Raised when an environment telemetry probe fails or returns invalid data."""


class QEEnvironmentProbeProtocol(Protocol):
    """Optional external probe that enriches performance metrics prior to gating."""

    def collect_performance(self, release_id: str, domain: str) -> tuple[float, float, float]:
        """Return (p95_latency_ms, p99_latency_ms, error_rate_pct)."""


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise QEGateConfigError(f"{field_name} must be a non-empty string")
    return value.strip()


def _require_finite_non_negative(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise QEGateConfigError(f"{field_name} must be a finite non-negative number")
    return float(value)


def _require_non_negative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise QEGateConfigError(f"{field_name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class FunctionalSuiteMetrics:
    suite_id: str
    requirements_total: int
    requirements_covered: int
    executed_cases: int
    passed_cases: int
    critical_defects_open: int = 0

    def __post_init__(self) -> None:
        _require_non_empty(self.suite_id, "suite_id")
        _require_non_negative_int(self.requirements_total, "requirements_total")
        _require_non_negative_int(self.requirements_covered, "requirements_covered")
        _require_non_negative_int(self.executed_cases, "executed_cases")
        _require_non_negative_int(self.passed_cases, "passed_cases")
        _require_non_negative_int(self.critical_defects_open, "critical_defects_open")
        if self.requirements_total == 0 or self.executed_cases == 0:
            raise QEGateConfigError("requirements_total and executed_cases must be positive")
        if self.requirements_covered > self.requirements_total:
            raise QEGateConfigError("requirements_covered cannot exceed requirements_total")
        if self.passed_cases > self.executed_cases:
            raise QEGateConfigError("passed_cases cannot exceed executed_cases")

    @property
    def requirement_coverage_pct(self) -> float:
        return round((self.requirements_covered / self.requirements_total) * 100.0, 2)

    @property
    def pass_rate_pct(self) -> float:
        return round((self.passed_cases / self.executed_cases) * 100.0, 2)


@dataclass(frozen=True)
class AutomationSuiteMetrics:
    runner: str
    total_specs: int
    flaky_specs: int
    selector_drift_count: int = 0
    self_healed_verified: int = 0
    median_duration_s: float = 0.0

    def __post_init__(self) -> None:
        _require_non_empty(self.runner, "runner")
        _require_non_negative_int(self.total_specs, "total_specs")
        _require_non_negative_int(self.flaky_specs, "flaky_specs")
        _require_non_negative_int(self.selector_drift_count, "selector_drift_count")
        _require_non_negative_int(self.self_healed_verified, "self_healed_verified")
        _require_finite_non_negative(self.median_duration_s, "median_duration_s")
        if self.total_specs == 0:
            raise QEGateConfigError("total_specs must be positive")
        if self.flaky_specs > self.total_specs:
            raise QEGateConfigError("flaky_specs cannot exceed total_specs")
        if self.self_healed_verified > self.selector_drift_count:
            raise QEGateConfigError("self_healed_verified cannot exceed selector_drift_count")

    @property
    def flakiness_pct(self) -> float:
        return round((self.flaky_specs / self.total_specs) * 100.0, 2)

    @property
    def unverified_drift_count(self) -> int:
        return self.selector_drift_count - self.self_healed_verified


@dataclass(frozen=True)
class PerformanceRunMetrics:
    p95_latency_ms: float
    p99_latency_ms: float
    error_rate_pct: float
    throughput_rps: float = 1.0
    load_profile: str = "steady-state"

    def __post_init__(self) -> None:
        _require_finite_non_negative(self.p95_latency_ms, "p95_latency_ms")
        _require_finite_non_negative(self.p99_latency_ms, "p99_latency_ms")
        _require_finite_non_negative(self.error_rate_pct, "error_rate_pct")
        _require_finite_non_negative(self.throughput_rps, "throughput_rps")
        _require_non_empty(self.load_profile, "load_profile")
        if self.p99_latency_ms < self.p95_latency_ms:
            raise QEGateConfigError("p99_latency_ms cannot be below p95_latency_ms")
        if self.error_rate_pct > 100.0:
            raise QEGateConfigError("error_rate_pct cannot exceed 100.0")


@dataclass(frozen=True)
class GovernanceSignOff:
    reviewer_id: str
    role: str
    approved: bool
    rationale: str
    reviewed_at_iso: str

    def __post_init__(self) -> None:
        _require_non_empty(self.reviewer_id, "reviewer_id")
        _require_non_empty(self.role, "role")
        _require_non_empty(self.rationale, "rationale")
        _require_non_empty(self.reviewed_at_iso, "reviewed_at_iso")
        if not isinstance(self.approved, bool):
            raise QEGateConfigError("approved must be a boolean")


@dataclass(frozen=True)
class QEReleasePolicy:
    max_open_critical_defects: int = 0
    min_requirement_coverage_pct: float = 95.0
    min_pass_rate_pct: float = 100.0
    max_flakiness_pct: float = 2.0
    max_unverified_selector_drift: int = 0
    max_p95_ms: float = 300.0
    max_p99_ms: float = 600.0
    max_error_rate_pct: float = 0.25
    require_human_signoff: bool = True

    def __post_init__(self) -> None:
        _require_non_negative_int(self.max_open_critical_defects, "max_open_critical_defects")
        _require_finite_non_negative(self.min_requirement_coverage_pct, "min_requirement_coverage_pct")
        _require_finite_non_negative(self.min_pass_rate_pct, "min_pass_rate_pct")
        _require_finite_non_negative(self.max_flakiness_pct, "max_flakiness_pct")
        _require_non_negative_int(self.max_unverified_selector_drift, "max_unverified_selector_drift")
        _require_finite_non_negative(self.max_p95_ms, "max_p95_ms")
        _require_finite_non_negative(self.max_p99_ms, "max_p99_ms")
        _require_finite_non_negative(self.max_error_rate_pct, "max_error_rate_pct")
        if self.max_p99_ms < self.max_p95_ms:
            raise QEGateConfigError("policy max_p99_ms cannot be below max_p95_ms")
        if self.min_requirement_coverage_pct > 100.0 or self.min_pass_rate_pct > 100.0:
            raise QEGateConfigError("percentage thresholds cannot exceed 100.0")
        if not isinstance(self.require_human_signoff, bool):
            raise QEGateConfigError("require_human_signoff must be a boolean")

    @classmethod
    def for_domain(cls, domain: str) -> QEReleasePolicy:
        key = _require_non_empty(domain, "domain").lower()
        if key not in SUPPORTED_DOMAINS:
            raise QEGateConfigError(f"unsupported domain: {domain}")
        prof = SUPPORTED_DOMAINS[key]
        return cls(
            max_open_critical_defects=0,
            min_requirement_coverage_pct=prof["min_req_cov"],
            min_pass_rate_pct=100.0,
            max_flakiness_pct=prof["max_flaky_pct"],
            max_unverified_selector_drift=0,
            max_p95_ms=prof["max_p95_ms"],
            max_p99_ms=prof["max_p99_ms"],
            max_error_rate_pct=prof["max_err_pct"],
            require_human_signoff=True,
        )


@dataclass(frozen=True)
class QEReleaseContract:
    release_id: str
    domain: str
    application_stack: str
    functional: FunctionalSuiteMetrics
    automation: AutomationSuiteMetrics
    performance: PerformanceRunMetrics
    signoff: Optional[GovernanceSignOff] = None
    policy: Optional[QEReleasePolicy] = None

    def __post_init__(self) -> None:
        _require_non_empty(self.release_id, "release_id")
        dom = _require_non_empty(self.domain, "domain").lower()
        if dom not in SUPPORTED_DOMAINS:
            raise QEGateConfigError(f"unsupported domain: {self.domain}")
        stk = _require_non_empty(self.application_stack, "application_stack").lower()
        if stk not in SUPPORTED_STACKS:
            raise QEGateConfigError(f"unsupported application_stack: {self.application_stack}")
        object.__setattr__(self, "domain", dom)
        object.__setattr__(self, "application_stack", stk)
        if self.policy is None:
            object.__setattr__(self, "policy", QEReleasePolicy.for_domain(dom))


@dataclass(frozen=True)
class QEReleaseDecision:
    release_id: str
    domain: str
    application_stack: str
    decision: str
    workflow_verdicts: Dict[str, str]
    blocking_reasons: List[str] = field(default_factory=list)
    risk_score: float = 0.0
    audit_digest: str = ""


def _resolve_performance(
    contract: QEReleaseContract,
    probe: Optional[QEEnvironmentProbeProtocol],
) -> PerformanceRunMetrics:
    if probe is None:
        return contract.performance
    try:
        raw = probe.collect_performance(contract.release_id, contract.domain)
    except Exception as exc:  # pragma: no cover - wrapped cleanly
        raise QEStageProbeError(f"environment probe failed for {contract.release_id}: {exc}") from exc
    if not isinstance(raw, tuple) or len(raw) != 3:
        raise QEStageProbeError("environment probe must return (p95_ms, p99_ms, error_pct)")
    p95, p99, err = raw
    for label, val in (("p95", p95), ("p99", p99), ("err", err)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise QEStageProbeError(f"probe {label} must be finite numeric")
    return PerformanceRunMetrics(
        p95_latency_ms=float(p95),
        p99_latency_ms=float(p99),
        error_rate_pct=float(err),
        throughput_rps=contract.performance.throughput_rps,
        load_profile=contract.performance.load_profile,
    )


def evaluate_qe_release_gate(
    contract: QEReleaseContract,
    *,
    probe: Optional[QEEnvironmentProbeProtocol] = None,
) -> QEReleaseDecision:
    """Evaluate all four QE workflows and enforce the 'AI generates, humans govern' gate."""
    policy = contract.policy or QEReleasePolicy.for_domain(contract.domain)
    perf = _resolve_performance(contract, probe)

    blocking: List[str] = []
    verdicts: Dict[str, str] = {}

    func = contract.functional
    func_ok = True
    if func.critical_defects_open > policy.max_open_critical_defects:
        func_ok = False
        blocking.append(
            f"functional: {func.critical_defects_open} open critical defects > {policy.max_open_critical_defects}"
        )
    if func.requirement_coverage_pct < policy.min_requirement_coverage_pct:
        func_ok = False
        blocking.append(
            f"functional: requirement coverage {func.requirement_coverage_pct}% < "
            f"{policy.min_requirement_coverage_pct}%"
        )
    if func.pass_rate_pct < policy.min_pass_rate_pct:
        func_ok = False
        blocking.append(f"functional: pass rate {func.pass_rate_pct}% < {policy.min_pass_rate_pct}%")
    verdicts["functional"] = "PASS" if func_ok else "FAIL"

    auto = contract.automation
    auto_ok = True
    if auto.flakiness_pct > policy.max_flakiness_pct:
        auto_ok = False
        blocking.append(f"automation: flakiness {auto.flakiness_pct}% > {policy.max_flakiness_pct}%")
    if auto.unverified_drift_count > policy.max_unverified_selector_drift:
        auto_ok = False
        blocking.append(
            f"automation: unverified selector drift {auto.unverified_drift_count} > "
            f"{policy.max_unverified_selector_drift}"
        )
    verdicts["automation"] = "PASS" if auto_ok else "FAIL"

    perf_ok = True
    if perf.p95_latency_ms > policy.max_p95_ms:
        perf_ok = False
        blocking.append(f"performance: p95 {perf.p95_latency_ms}ms > {policy.max_p95_ms}ms")
    if perf.p99_latency_ms > policy.max_p99_ms:
        perf_ok = False
        blocking.append(f"performance: p99 {perf.p99_latency_ms}ms > {policy.max_p99_ms}ms")
    if perf.error_rate_pct > policy.max_error_rate_pct:
        perf_ok = False
        blocking.append(f"performance: error rate {perf.error_rate_pct}% > {policy.max_error_rate_pct}%")
    verdicts["performance"] = "PASS" if perf_ok else "FAIL"

    technical_ok = func_ok and auto_ok and perf_ok
    if policy.require_human_signoff:
        if contract.signoff is None:
            verdicts["reporting"] = "PENDING_SIGNOFF"
            if technical_ok:
                blocking.append("reporting: human governance sign-off required before promotion")
        elif not contract.signoff.approved:
            verdicts["reporting"] = "REJECTED"
            blocking.append(f"reporting: governance sign-off rejected by {contract.signoff.reviewer_id}")
        else:
            verdicts["reporting"] = "PASS"
    else:
        verdicts["reporting"] = "PASS"

    if not technical_ok or verdicts["reporting"] == "REJECTED":
        decision_str = "BLOCK"
    elif verdicts["reporting"] == "PENDING_SIGNOFF":
        decision_str = "HOLD_FOR_HUMAN_REVIEW"
    else:
        decision_str = "APPROVE"

    risk_raw = (
        func.critical_defects_open * 30.0
        + max(0.0, 100.0 - func.requirement_coverage_pct) * 1.5
        + max(0.0, 100.0 - func.pass_rate_pct) * 2.0
        + auto.flakiness_pct * 3.0
        + auto.unverified_drift_count * 10.0
        + max(0.0, perf.p99_latency_ms - policy.max_p99_ms) * 0.05
        + perf.error_rate_pct * 15.0
    )
    risk_score = round(min(100.0, risk_raw), 2)

    audit_payload: Dict[str, Any] = {
        "release_id": contract.release_id,
        "domain": contract.domain,
        "application_stack": contract.application_stack,
        "decision": decision_str,
        "workflow_verdicts": verdicts,
        "blocking_reasons": blocking,
        "risk_score": risk_score,
        "signoff_reviewer": contract.signoff.reviewer_id if contract.signoff else None,
    }
    digest = sha256_hex(canonical_json(audit_payload))
    return QEReleaseDecision(
        release_id=contract.release_id,
        domain=contract.domain,
        application_stack=contract.application_stack,
        decision=decision_str,
        workflow_verdicts=verdicts,
        blocking_reasons=blocking,
        risk_score=risk_score,
        audit_digest=digest,
    )


def run_qe_governance_eval_suite() -> tuple[int, int, float, int]:
    """Compare un-gated auto-approve baseline vs governed QE gate across 10 benchmark cases."""
    start = time.perf_counter()
    cases: List[tuple[QEReleaseContract, str]] = [
        (
            QEReleaseContract(
                "rel-bnk-01",
                "banking",
                "erp",
                FunctionalSuiteMetrics("s1", 100, 99, 200, 200, 0),
                AutomationSuiteMetrics("playwright", 120, 1, 2, 2, 85.0),
                PerformanceRunMetrics(180.0, 320.0, 0.05, 250.0),
                GovernanceSignOff(
                    "lead-qa-1",
                    "Principal QE",
                    True,
                    "Verified core ledger & PCI audit",
                    "2026-12-19T00:00:00Z",
                ),
            ),
            "APPROVE",
        ),
        (
            QEReleaseContract(
                "rel-bnk-02",
                "banking",
                "saas",
                FunctionalSuiteMetrics("s2", 100, 99, 200, 200, 0),
                AutomationSuiteMetrics("playwright", 100, 1, 0, 0, 70.0),
                PerformanceRunMetrics(170.0, 310.0, 0.05),
                None,
            ),
            "HOLD_FOR_HUMAN_REVIEW",
        ),
        (
            QEReleaseContract(
                "rel-utl-03",
                "utilities",
                "crm",
                FunctionalSuiteMetrics("s3", 100, 96, 150, 150, 1),
                AutomationSuiteMetrics("playwright", 90, 1, 0, 0, 60.0),
                PerformanceRunMetrics(210.0, 410.0, 0.10),
                GovernanceSignOff("qa-2", "QE Lead", True, "Accepted", "2026-12-19T00:00:00Z"),
            ),
            "BLOCK",
        ),
        (
            QEReleaseContract(
                "rel-edu-04",
                "education",
                "saas",
                FunctionalSuiteMetrics("s4", 50, 47, 80, 80, 0),
                AutomationSuiteMetrics("pytest", 80, 4, 0, 0, 45.0),
                PerformanceRunMetrics(240.0, 500.0, 0.20),
                GovernanceSignOff("qa-3", "QE Lead", True, "Signoff", "2026-12-19T00:00:00Z"),
            ),
            "BLOCK",
        ),
        (
            QEReleaseContract(
                "rel-gov-05",
                "local_government",
                "erp",
                FunctionalSuiteMetrics("s5", 100, 94, 120, 120, 0),
                AutomationSuiteMetrics("playwright", 100, 1, 3, 2, 95.0),
                PerformanceRunMetrics(220.0, 450.0, 0.10),
                GovernanceSignOff("qa-4", "QE Lead", True, "Signoff", "2026-12-19T00:00:00Z"),
            ),
            "BLOCK",
        ),
        (
            QEReleaseContract(
                "rel-agr-06",
                "agriculture",
                "mobile",
                FunctionalSuiteMetrics("s6", 100, 92, 100, 100, 0),
                AutomationSuiteMetrics("playwright", 100, 2, 1, 1, 55.0),
                PerformanceRunMetrics(410.0, 790.0, 0.20),
                GovernanceSignOff("qa-5", "QE Lead", True, "Signoff", "2026-12-19T00:00:00Z"),
            ),
            "BLOCK",
        ),
        (
            QEReleaseContract(
                "rel-utl-07",
                "utilities",
                "api",
                FunctionalSuiteMetrics("s7", 100, 95, 100, 99, 0),
                AutomationSuiteMetrics("pytest", 50, 0, 0, 0, 25.0),
                PerformanceRunMetrics(200.0, 400.0, 0.10),
                GovernanceSignOff("qa-6", "QE Lead", True, "Signoff", "2026-12-19T00:00:00Z"),
            ),
            "BLOCK",
        ),
        (
            QEReleaseContract(
                "rel-edu-08",
                "education",
                "crm",
                FunctionalSuiteMetrics("s8", 100, 91, 100, 100, 0),
                AutomationSuiteMetrics("jest", 100, 2, 0, 0, 40.0),
                PerformanceRunMetrics(250.0, 600.0, 0.60),
                GovernanceSignOff("qa-7", "QE Lead", True, "Signoff", "2026-12-19T00:00:00Z"),
            ),
            "BLOCK",
        ),
        (
            QEReleaseContract(
                "rel-gov-09",
                "local_government",
                "saas",
                FunctionalSuiteMetrics("s9", 100, 93, 140, 140, 0),
                AutomationSuiteMetrics("playwright", 100, 2, 1, 1, 65.0),
                PerformanceRunMetrics(300.0, 580.0, 0.25),
                GovernanceSignOff("qa-8", "QE Lead", False, "Accessibility findings open", "2026-12-19T00:00:00Z"),
            ),
            "BLOCK",
        ),
        (
            QEReleaseContract(
                "rel-agr-10",
                "agriculture",
                "saas",
                FunctionalSuiteMetrics("s10", 80, 76, 120, 120, 0),
                AutomationSuiteMetrics("playwright", 100, 3, 2, 2, 50.0),
                PerformanceRunMetrics(310.0, 650.0, 0.30, 180.0),
                GovernanceSignOff("qa-9", "Principal QE", True, "Telemetry SLO green", "2026-12-19T00:00:00Z"),
            ),
            "APPROVE",
        ),
    ]

    naive_auto_approve_pass = 0
    governed_pass = 0
    for contract, expected in cases:
        # Naive un-governed AI runner blindly outputs "APPROVE" for every build
        if expected == "APPROVE":
            naive_auto_approve_pass += 1
        decision = evaluate_qe_release_gate(contract)
        if decision.decision == expected:
            governed_pass += 1
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
    return naive_auto_approve_pass, governed_pass, elapsed_ms, len(cases)
