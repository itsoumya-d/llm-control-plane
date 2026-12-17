"""Deterministic Enterprise DMS & AI RAG Pre-Sales Readiness and Citation Guard.

Provides matter-level ethical-wall RBAC isolation, authoritative citation
grounding checks, zero-retention confidentiality enforcement, and technical
discovery / RFP readiness scoring for enterprise document management deployments.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
TAX_ID_PATTERN = re.compile(r"\b\d{2,3}-\d{3}-\d{3}\b")


@dataclass(frozen=True)
class CallerContext:
    """Identity and workspace permissions of the querying practitioner."""

    user_id: str
    tenant_id: str
    role: str
    assigned_matters: Tuple[str, ...] = ()
    clearance_tier: str = "standard"


@dataclass(frozen=True)
class DmsDocumentChunk:
    """Chunk retrieved from an enterprise DMS connector (e.g., iManage/SharePoint)."""

    doc_id: str
    dms_source: str
    tenant_id: str
    matter_id: str
    allowed_roles: Tuple[str, ...]
    ethical_wall_denied_users: Tuple[str, ...] = ()
    is_privileged: bool = False
    superseded: bool = False
    content: str = ""


@dataclass(frozen=True)
class AuthoritativeSource:
    """Registered primary legal/regulatory record used for citation verification."""

    source_id: str
    title: str
    jurisdiction: str
    is_current: bool = True


@dataclass(frozen=True)
class CitationClaim:
    """Generated answer claim asserting backing from a source or DMS document."""

    claim_id: str
    referenced_source_id: str
    statement: str


@dataclass(frozen=True)
class RetentionProfile:
    """Model endpoint privacy and data-residency contract."""

    provider_id: str
    zero_retention: bool
    training_opt_out: bool
    region: str
    allowed_regions: Tuple[str, ...] = ("au-sydney", "nz-auckland", "ap-southeast-2")


@dataclass(frozen=True)
class WorkshopScenario:
    """Discovery workshop inputs for pre-sales ROI and RFP readiness assessment."""

    scenario_id: str
    caller: CallerContext
    chunks: Tuple[DmsDocumentChunk, ...]
    claims: Tuple[CitationClaim, ...]
    authoritative_registry: Dict[str, AuthoritativeSource]
    retention: RetentionProfile
    practitioners: int = 50
    weekly_research_hours_per_seat: float = 4.0
    estimated_time_reduction_ratio: float = 0.45
    blended_hourly_rate: float = 280.0
    annual_license_cost: float = 95000.0
    fail_on_pii: bool = True


@dataclass(frozen=True)
class GuardViolation:
    """Single deterministic control failure uncovered before demo or deployment."""

    code: str
    severity: str
    target_id: str
    detail: str


@dataclass(frozen=True)
class EvaluationResult:
    """Structured pre-sales readiness, security, and ROI evaluation report."""

    scenario_id: str
    passed: bool
    violations: Tuple[GuardViolation, ...] = field(default_factory=tuple)
    permitted_doc_ids: Tuple[str, ...] = field(default_factory=tuple)
    verified_citation_ids: Tuple[str, ...] = field(default_factory=tuple)
    weekly_hours_saved: float = 0.0
    annual_gross_value: float = 0.0
    annual_net_benefit: float = 0.0
    roi_multiple: float = 0.0
    latency_ms: float = 0.0


def evaluate_baseline(scenario: WorkshopScenario) -> EvaluationResult:
    """Naive retrieval pass checking only cross-tenant mismatch (demonstrates risk)."""
    t0 = time.perf_counter()
    violations: List[GuardViolation] = []
    permitted: List[str] = []
    for chunk in scenario.chunks:
        if chunk.tenant_id != scenario.caller.tenant_id:
            violations.append(
                GuardViolation(
                    code="CROSS_TENANT_CHUNK",
                    severity="critical",
                    target_id=chunk.doc_id,
                    detail=f"Chunk tenant {chunk.tenant_id} != caller tenant {scenario.caller.tenant_id}",
                )
            )
        else:
            permitted.append(chunk.doc_id)

    roi = compute_workshop_roi(scenario)
    return EvaluationResult(
        scenario_id=scenario.scenario_id,
        passed=len(violations) == 0,
        violations=tuple(violations),
        permitted_doc_ids=tuple(permitted),
        verified_citation_ids=tuple(c.claim_id for c in scenario.claims),
        weekly_hours_saved=roi[0],
        annual_gross_value=roi[1],
        annual_net_benefit=roi[2],
        roi_multiple=roi[3],
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
    )


def compute_workshop_roi(scenario: WorkshopScenario) -> Tuple[float, float, float, float]:
    """Compute bounded weekly hours saved, annual value, net benefit, and ROI multiple."""
    ratio = min(max(scenario.estimated_time_reduction_ratio, 0.0), 0.9)
    weekly_saved = round(
        max(0, scenario.practitioners) * max(0.0, scenario.weekly_research_hours_per_seat) * ratio,
        2,
    )
    annual_gross = round(weekly_saved * 48.0 * max(0.0, scenario.blended_hourly_rate), 2)
    annual_net = round(annual_gross - max(0.0, scenario.annual_license_cost), 2)
    cost = max(scenario.annual_license_cost, 1.0)
    roi_multiple = round(annual_gross / cost, 2)
    return weekly_saved, annual_gross, annual_net, roi_multiple


def _check_chunk_access(caller: CallerContext, chunk: DmsDocumentChunk) -> List[GuardViolation]:
    issues: List[GuardViolation] = []
    if chunk.tenant_id != caller.tenant_id:
        issues.append(
            GuardViolation(
                code="CROSS_TENANT_CHUNK",
                severity="critical",
                target_id=chunk.doc_id,
                detail=f"Cross-tenant leakage blocked ({chunk.tenant_id} vs {caller.tenant_id}).",
            )
        )
    if caller.user_id in chunk.ethical_wall_denied_users:
        issues.append(
            GuardViolation(
                code="ETHICAL_WALL_BREACH",
                severity="critical",
                target_id=chunk.doc_id,
                detail=f"User {caller.user_id} denied by matter ethical wall on {chunk.matter_id}.",
            )
        )
    if caller.assigned_matters and chunk.matter_id not in caller.assigned_matters:
        issues.append(
            GuardViolation(
                code="MATTER_ACL_DENIED",
                severity="high",
                target_id=chunk.doc_id,
                detail=f"User lacks matter assignment for {chunk.matter_id}.",
            )
        )
    if chunk.allowed_roles and caller.role not in chunk.allowed_roles:
        issues.append(
            GuardViolation(
                code="ROLE_ACL_DENIED",
                severity="high",
                target_id=chunk.doc_id,
                detail=f"Role {caller.role} not permitted on {chunk.doc_id}.",
            )
        )
    if chunk.is_privileged and caller.clearance_tier not in ("privileged", "partner"):
        issues.append(
            GuardViolation(
                code="PRIVILEGE_CLEARANCE_REQUIRED",
                severity="high",
                target_id=chunk.doc_id,
                detail="Privileged DMS record requires elevated practitioner clearance.",
            )
        )
    if chunk.superseded:
        issues.append(
            GuardViolation(
                code="SUPERSEDED_DMS_PRECEDENT",
                severity="medium",
                target_id=chunk.doc_id,
                detail=f"Precedent {chunk.doc_id} from {chunk.dms_source} is marked superseded.",
            )
        )
    return issues


def _check_chunk_pii(chunk: DmsDocumentChunk) -> Optional[GuardViolation]:
    if EMAIL_PATTERN.search(chunk.content) or TAX_ID_PATTERN.search(chunk.content):
        return GuardViolation(
            code="UNREDACTED_PII_DETECTED",
            severity="high",
            target_id=chunk.doc_id,
            detail="DMS excerpt contains unredacted email or tax identifier.",
        )
    return None


def _check_retention(profile: RetentionProfile) -> List[GuardViolation]:
    issues: List[GuardViolation] = []
    if not profile.zero_retention:
        issues.append(
            GuardViolation(
                code="RETENTION_POLICY_VIOLATION",
                severity="critical",
                target_id=profile.provider_id,
                detail="Zero-data-retention guarantee is disabled for enterprise endpoint.",
            )
        )
    if not profile.training_opt_out:
        issues.append(
            GuardViolation(
                code="MODEL_TRAINING_OPT_OUT_MISSING",
                severity="critical",
                target_id=profile.provider_id,
                detail="Customer prompt training opt-out must be enforced.",
            )
        )
    if profile.region not in profile.allowed_regions:
        issues.append(
            GuardViolation(
                code="DATA_RESIDENCY_MISMATCH",
                severity="high",
                target_id=profile.provider_id,
                detail=f"Inference region {profile.region} outside allowed sovereignty list.",
            )
        )
    return issues


def _verify_citations(
    claims: Sequence[CitationClaim],
    registry: Dict[str, AuthoritativeSource],
    permitted_doc_ids: Sequence[str],
) -> Tuple[List[str], List[GuardViolation]]:
    verified: List[str] = []
    issues: List[GuardViolation] = []
    permitted_set = set(permitted_doc_ids)

    for claim in claims:
        src_id = claim.referenced_source_id
        if src_id in registry:
            src = registry[src_id]
            if not src.is_current:
                issues.append(
                    GuardViolation(
                        code="SUPERSEDED_AUTHORITY",
                        severity="high",
                        target_id=claim.claim_id,
                        detail=f"Authority {src.title} ({src_id}) is superseded in {src.jurisdiction}.",
                    )
                )
            else:
                verified.append(claim.claim_id)
        elif src_id in permitted_set:
            verified.append(claim.claim_id)
        else:
            issues.append(
                GuardViolation(
                    code="UNGROUNDED_CITATION",
                    severity="critical",
                    target_id=claim.claim_id,
                    detail=f"Claim references {src_id}, absent from authority registry and permitted DMS context.",
                )
            )
    return verified, issues


def evaluate_solution(scenario: WorkshopScenario) -> EvaluationResult:
    """Run full pre-sales DMS ACL, ethical-wall, citation, privacy, and ROI guard."""
    t0 = time.perf_counter()
    violations: List[GuardViolation] = []
    permitted_ids: List[str] = []

    violations.extend(_check_retention(scenario.retention))

    for chunk in scenario.chunks:
        chunk_issues = _check_chunk_access(scenario.caller, chunk)
        if scenario.fail_on_pii:
            pii_issue = _check_chunk_pii(chunk)
            if pii_issue is not None:
                chunk_issues.append(pii_issue)
        if chunk_issues:
            violations.extend(chunk_issues)
        else:
            permitted_ids.append(chunk.doc_id)

    verified_citations, citation_issues = _verify_citations(
        scenario.claims,
        scenario.authoritative_registry,
        permitted_ids,
    )
    violations.extend(citation_issues)

    weekly_saved, annual_gross, annual_net, roi_mult = compute_workshop_roi(scenario)
    return EvaluationResult(
        scenario_id=scenario.scenario_id,
        passed=len(violations) == 0,
        violations=tuple(violations),
        permitted_doc_ids=tuple(permitted_ids),
        verified_citation_ids=tuple(verified_citations),
        weekly_hours_saved=weekly_saved,
        annual_gross_value=annual_gross,
        annual_net_benefit=annual_net,
        roi_multiple=roi_mult,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
    )


def summarize_benchmark_suite(scenarios: Sequence[WorkshopScenario]) -> Dict[str, object]:
    """Compare naive baseline vs guarded solution control catch rates across scenarios."""
    baseline_caught = 0
    guarded_caught = 0
    total = len(scenarios)
    latencies: List[float] = []

    for sc in scenarios:
        base_res = evaluate_baseline(sc)
        guard_res = evaluate_solution(sc)
        if not base_res.passed:
            baseline_caught += 1
        if not guard_res.passed:
            guarded_caught += 1
        latencies.append(guard_res.latency_ms)

    return {
        "total_scenarios": total,
        "baseline_caught": baseline_caught,
        "guarded_caught": guarded_caught,
        "max_latency_ms": max(latencies) if latencies else 0.0,
    }
