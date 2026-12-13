from __future__ import annotations

from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from llm_control_plane import (
    AutomationPolicy,
    FixtureCase,
    FixtureRunnerError,
    TriageAutomationError,
    TriageTicket,
    recommend_automation_candidates,
    run_triage_automation_eval,
    verify_automation_build,
)
from llm_control_plane.api import create_app
from llm_control_plane.demo import build_demo_gateway


class _StubRunner:
    def __init__(self, fail_timeout: bool = False, bad_response: bool = False) -> None:
        self.fail_timeout, self.bad_response = fail_timeout, bad_response

    def execute(self, pattern_key: str, payload: Dict[str, Any], timeout_ms: int) -> Dict[str, Any]:
        if self.fail_timeout:
            raise FixtureRunnerError(f"automation runner timed out for {pattern_key} after {timeout_ms}ms")
        if self.bad_response:
            return "not-a-dict"  # type: ignore[return-value]
        if payload.get("force_fail"):
            return {"status": "error"}
        return {"status": "resolved", "ticket_id": payload.get("ticket_id", ""), "trace_id": f"tr-{pattern_key}"}


def _ticket(**overrides: Any) -> TriageTicket:
    base: Dict[str, Any] = dict(
        ticket_id="INC-101", pattern_key="sftp_csv_header_drift", category="file_integration",
        severity="high", resolution_minutes=35.0, reproducible_payload={"file": "providers.csv"},
    )
    base.update(overrides)
    return TriageTicket(**base)


def test_normal_automation_backlog_ranking_and_fastapi_plan() -> None:
    tickets = [_ticket(ticket_id="INC-1"), _ticket(ticket_id="INC-2"), _ticket(pattern_key="x")]
    plan = recommend_automation_candidates(tickets, AutomationPolicy())
    assert plan.total_tickets == 3 and plan.top_pattern == "sftp_csv_header_drift" and plan.candidates[0].automatable
    assert "below_min_recurrence" in plan.candidates[1].blocked_reasons
    client = TestClient(create_app(build_demo_gateway()))
    res = client.post("/v1/triage/automation-plan", json={"tickets": [t.__dict__ for t in tickets]})
    assert res.status_code == 200 and res.json()["top_pattern"] == "sftp_csv_header_drift"
    assert client.post("/v1/triage/automation-plan", json={"tickets": []}).status_code == 400


def test_empty_input_and_invalid_policy_rejected() -> None:
    with pytest.raises(TriageAutomationError, match="at least one ticket"):
        recommend_automation_candidates([])
    with pytest.raises(TriageAutomationError, match="at least one fixture"):
        verify_automation_build("sftp_csv_header_drift", [], _StubRunner())
    for kwargs, msg in [({"ticket_id": " "}, "ticket_id"), ({"pattern_key": ""}, "pattern_key")]:
        with pytest.raises(TriageAutomationError, match=msg):
            recommend_automation_candidates([_ticket(**kwargs)])
    with pytest.raises(TriageAutomationError, match="policy"):
        recommend_automation_candidates([_ticket()], AutomationPolicy(min_recurrence=0))


def test_malformed_ticket_fields_rejected() -> None:
    bad = [({"category": "x"}, "category"), ({"severity": "x"}, "severity"), ({"resolution_minutes": -1.0}, "negative")]
    for kwargs, msg in bad:
        with pytest.raises(TriageAutomationError, match=msg):
            recommend_automation_candidates([_ticket(**kwargs)])


def test_boundary_recurrence_escalation_and_audit_gates() -> None:
    policy = AutomationPolicy(min_recurrence=2, min_avg_minutes=15.0, max_escalation_rate=0.5)
    b1 = _ticket(ticket_id="T1", resolution_minutes=15.0, escalated_to_engineering=True)
    b2 = _ticket(ticket_id="T2", resolution_minutes=15.0)
    ok_plan = recommend_automation_candidates([b1, b2], policy)
    assert ok_plan.candidates[0].automatable is True and ok_plan.candidates[0].escalation_rate == 0.5
    a1, a2 = _ticket(ticket_id="A1", requires_audit_trail=True), _ticket(ticket_id="A2", requires_audit_trail=True)
    blocked = recommend_automation_candidates([a1, a2], policy)
    assert not blocked.candidates[0].automatable and "audit_approval_required" in blocked.candidates[0].blocked_reasons


def test_dependency_runner_timeout_bad_response_and_verification() -> None:
    fx = [FixtureCase("FX-1", {"ticket_id": "INC-1"}, "resolved", ["ticket_id", "trace_id"])]
    with pytest.raises(FixtureRunnerError, match="timed out"):
        verify_automation_build("sftp_csv_header_drift", fx, _StubRunner(fail_timeout=True))
    with pytest.raises(FixtureRunnerError, match="malformed runner response"):
        verify_automation_build("sftp_csv_header_drift", fx, _StubRunner(bad_response=True))
    fail_fx = [FixtureCase("FX-FAIL", {"force_fail": True}, "resolved", ["trace_id"])]
    failing = verify_automation_build("sftp_csv_header_drift", fail_fx, _StubRunner())
    assert failing.passed is False and failing.failed_case_ids == ["FX-FAIL"]


def test_property_deterministic_digest_and_eval_improvement() -> None:
    t1, t2 = _ticket(ticket_id="INC-1"), _ticket(ticket_id="INC-2", resolution_minutes=25.0)
    p1, p2 = recommend_automation_candidates([t1, t2]), recommend_automation_candidates([t2, t1])
    assert p1.candidates[0].spec_digest == p2.candidates[0].spec_digest and len(p1.candidates[0].spec_digest) == 64
    assert 0 <= p1.candidates[0].priority_score <= 100
    before, after, total = run_triage_automation_eval()
    assert total == 12 and after == 1.0 and after > before
