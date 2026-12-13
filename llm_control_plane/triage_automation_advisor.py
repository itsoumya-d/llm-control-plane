"""Triage pattern mining, automation prioritization, and fixture verification."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from .audit import canonical_json, sha256_hex

_VALID_CATEGORIES = {"file_integration", "api_sync", "data_discrepancy", "portal_access", "config_change"}
_SEVERITY_WEIGHT = {"low": 5, "medium": 10, "high": 18, "critical": 25}


class TriageAutomationError(ValueError):
    """Raised when triage tickets, fixtures, or automation policies are invalid."""


class FixtureRunnerError(RuntimeError):
    """Raised when an automation runner fails, times out, or returns malformed data."""


@dataclass(frozen=True)
class TriageTicket:
    ticket_id: str
    pattern_key: str
    category: str
    severity: str
    resolution_minutes: float
    escalated_to_engineering: bool = False
    deterministic_fix: bool = True
    requires_audit_trail: bool = False
    reproducible_payload: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class AutomationPolicy:
    min_recurrence: int = 2
    min_avg_minutes: float = 15.0
    max_escalation_rate: float = 0.6
    allow_audit_mutation: bool = False
    runner_timeout_ms: int = 1000


@dataclass(frozen=True)
class AutomationCandidate:
    pattern_key: str
    category: str
    ticket_count: int
    avg_resolution_minutes: float
    escalation_rate: float
    priority_score: int
    automatable: bool
    blocked_reasons: List[str] = field(default_factory=list)
    recommended_action: str = "automate_with_fixtures"
    spec_digest: str = ""


@dataclass(frozen=True)
class AutomationBacklogPlan:
    total_tickets: int
    automatable_count: int
    top_pattern: Optional[str]
    candidates: List[AutomationCandidate]


@dataclass(frozen=True)
class FixtureCase:
    case_id: str
    payload: Dict[str, Any]
    expected_status: str
    expected_keys: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class AutomationVerificationReport:
    pattern_key: str
    passed: bool
    passed_cases: int
    total_cases: int
    failed_case_ids: List[str]
    pass_rate: float
    evidence_digest: str


class AutomationRunnerProtocol(Protocol):
    def execute(self, pattern_key: str, payload: Dict[str, Any], timeout_ms: int) -> Dict[str, Any]: ...


def _validate_policy(p: AutomationPolicy) -> None:
    bad_rate = not (0.0 <= p.max_escalation_rate <= 1.0)
    if p.min_recurrence < 1 or p.min_avg_minutes < 0 or bad_rate or p.runner_timeout_ms <= 0:
        raise TriageAutomationError("invalid policy threshold or timeout")


def _validate_ticket(t: TriageTicket) -> None:
    if not t.ticket_id.strip() or not t.pattern_key.strip():
        raise TriageAutomationError("ticket_id and pattern_key must be non-empty")
    if t.category not in _VALID_CATEGORIES or t.severity not in _SEVERITY_WEIGHT:
        raise TriageAutomationError(f"unsupported category '{t.category}' or severity '{t.severity}'")
    if t.resolution_minutes < 0:
        raise TriageAutomationError("resolution_minutes must be non-negative")


def _score_candidate(pattern: str, group: List[TriageTicket], policy: AutomationPolicy) -> AutomationCandidate:
    count = len(group)
    avg_min = round(sum(t.resolution_minutes for t in group) / count, 2)
    esc_rate = round(sum(1 for t in group if t.escalated_to_engineering) / count, 4)
    rules = [
        (count < policy.min_recurrence, "below_min_recurrence"),
        (avg_min < policy.min_avg_minutes, "below_min_avg_minutes"),
        (esc_rate > policy.max_escalation_rate, "high_escalation_rate"),
        (any(not t.deterministic_fix for t in group), "non_deterministic_fix"),
        (any(t.requires_audit_trail for t in group) and not policy.allow_audit_mutation, "audit_approval_required"),
    ]
    blocked = [reason for cond, reason in rules if cond]
    raw_pts = max(_SEVERITY_WEIGHT[t.severity] for t in group) + min(40, count * 10) + min(35, int(avg_min))
    score = max(0, min(100, raw_pts - len(blocked) * 20))
    ok = not blocked
    spec = {"pattern": pattern, "category": group[0].category, "ids": sorted(t.ticket_id.strip() for t in group)}
    digest = sha256_hex(canonical_json(spec))
    return AutomationCandidate(
        pattern, group[0].category, count, avg_min, esc_rate, score, ok, blocked,
        "automate_with_fixtures" if ok else f"hold:{blocked[0]}", digest,
    )


def recommend_automation_candidates(
    tickets: Sequence[TriageTicket], policy: Optional[AutomationPolicy] = None,
) -> AutomationBacklogPlan:
    """Group repeat tickets by pattern and rank safe candidates for automation."""
    active = policy or AutomationPolicy()
    _validate_policy(active)
    if not tickets:
        raise TriageAutomationError("tickets batch must contain at least one ticket")
    grouped: Dict[Tuple[str, str], List[TriageTicket]] = defaultdict(list)
    for t in tickets:
        _validate_ticket(t)
        grouped[(t.pattern_key.strip(), t.category)].append(t)
    candidates = sorted(
        [_score_candidate(pattern, grp, active) for (pattern, _), grp in grouped.items()],
        key=lambda c: (-int(c.automatable), -c.priority_score, -c.ticket_count, c.pattern_key),
    )
    ok_count = sum(1 for c in candidates if c.automatable)
    return AutomationBacklogPlan(
        total_tickets=len(tickets), automatable_count=ok_count,
        top_pattern=candidates[0].pattern_key if ok_count else None, candidates=candidates,
    )


def verify_automation_build(
    pattern_key: str, fixtures: Sequence[FixtureCase], runner: AutomationRunnerProtocol,
    policy: Optional[AutomationPolicy] = None,
) -> AutomationVerificationReport:
    """Run regression fixtures against an automation runner and audit pass rates."""
    active = policy or AutomationPolicy()
    _validate_policy(active)
    if not pattern_key.strip():
        raise TriageAutomationError("pattern_key must be non-empty")
    if not fixtures:
        raise TriageAutomationError("fixtures must contain at least one fixture case")
    failed_ids: List[str] = []
    for case in fixtures:
        if not case.case_id.strip() or not case.expected_status.strip():
            raise TriageAutomationError("fixture case_id and expected_status must be non-empty")
        try:
            res = runner.execute(pattern_key.strip(), case.payload, active.runner_timeout_ms)
        except FixtureRunnerError:
            raise
        except Exception as exc:
            raise FixtureRunnerError(f"runner crashed on '{case.case_id}': {exc}") from exc
        if not isinstance(res, dict):
            raise FixtureRunnerError(f"malformed runner response for '{case.case_id}': expected dict")
        if res.get("status") != case.expected_status or not all(k in res for k in case.expected_keys):
            failed_ids.append(case.case_id)
    total = len(fixtures)
    passed_count = total - len(failed_ids)
    digest = sha256_hex(canonical_json({"pattern": pattern_key.strip(), "total": total, "failed": failed_ids}))
    return AutomationVerificationReport(
        pattern_key=pattern_key.strip(), passed=not failed_ids, passed_cases=passed_count,
        total_cases=total, failed_case_ids=failed_ids, pass_rate=round(passed_count / total, 4),
        evidence_digest=digest,
    )


def _row(prefix: str, pattern: str, count: int = 2, **kw: Any) -> List[TriageTicket]:
    base: Dict[str, Any] = dict(category="file_integration", severity="medium", resolution_minutes=25.0)
    base.update(kw)
    return [TriageTicket(f"{prefix}{i}", pattern, **base) for i in range(1, count + 1)]


def run_triage_automation_eval() -> Tuple[float, float, int]:
    """Compare naive volume-only automation selection against policy-gated ranking."""
    cases: List[Tuple[List[TriageTicket], bool]] = [
        (_row("A", "p-ok-1"), True), (_row("B", "p-ok-2", category="api_sync", severity="high"), True),
        (_row("C", "p-ok-3", category="portal_access", resolution_minutes=15.0), True),
        ([*_row("D", "p-ok-4", count=1, escalated_to_engineering=True), *_row("DX", "p-ok-4", count=1)], True),
        (_row("E", "p-oneoff", count=1), False), (_row("F", "p-fast", resolution_minutes=5.0), False),
        (_row("G", "p-esc", escalated_to_engineering=True), False),
        ([*_row("H", "p-nd", count=1, deterministic_fix=False), *_row("HX", "p-nd", count=1)], False),
        (_row("I", "p-aud", requires_audit_trail=True), False),
        ([*_row("J", "p-aud2", count=1, requires_audit_trail=True), *_row("JX", "p-aud2", count=1)], False),
        ([*_row("K", "p-esc2", escalated_to_engineering=True), *_row("KX", "p-esc2", count=1)], False),
        (_row("L", "p-ok-5", category="config_change", resolution_minutes=18.0), True),
    ]
    naive_hits = sum((len(grp) >= 2) == exp for grp, exp in cases)
    gated_hits = sum((recommend_automation_candidates(grp).automatable_count > 0) == exp for grp, exp in cases)
    return round(naive_hits / len(cases), 4), round(gated_hits / len(cases), 4), len(cases)


if __name__ == "__main__":  # pragma: no cover
    before, after, n = run_triage_automation_eval()
    print(f"triage_automation_eval cases={n} before={before:.4f} after={after:.4f}")
