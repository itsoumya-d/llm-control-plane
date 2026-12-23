"""Tests for governed strategy-change and intraday-control approval gate."""

from __future__ import annotations

import pytest

from llm_control_plane.change_approval_gate import (
    ApprovalPolicy,
    ChangeApprovalGate,
    ChangeDecisionStatus,
    ChangeRequest,
    PolicyConfigError,
    evaluate_change_approval_suite,
    verify_receipt_chain,
)


def _req(**overrides: object) -> ChangeRequest:
    defaults: dict[str, object] = {
        "change_id": "CHG-001",
        "author": "alice",
        "approver": "bob",
        "clause_id": "MAS-TRM-8.1",
        "source_ref": "MAS TRM Guidelines 8.1",
        "notional_bps": 100,
        "ttl_seconds": 300,
        "elapsed_seconds": 10,
        "intraday_halt": False,
        "summary": "Adjust intraday throttle cap from 120 to 100 bps.",
    }
    defaults.update(overrides)
    return ChangeRequest(**defaults)  # type: ignore[arg-type]


def test_normal_dual_approved_change_emits_verified_receipt() -> None:
    gate = ChangeApprovalGate(ApprovalPolicy(max_notional_bps=200, require_dual_control=True))
    decision = gate.evaluate(_req())
    assert decision.status is ChangeDecisionStatus.APPROVED
    assert decision.clause_id == "MAS-TRM-8.1"
    assert verify_receipt_chain(gate.receipts()) is True
    assert gate.stats()["conservation_ok"] is True


def test_self_approval_and_missing_approver_are_denied() -> None:
    gate = ChangeApprovalGate(ApprovalPolicy(max_notional_bps=200, require_dual_control=True))
    self_app = gate.evaluate(_req(change_id="CHG-002", author="alice", approver="alice"))
    missing = gate.evaluate(_req(change_id="CHG-003", author="alice", approver=""))
    assert self_app.status is ChangeDecisionStatus.REJECTED
    assert self_app.code == "SELF_APPROVAL_DENIED"
    assert missing.status is ChangeDecisionStatus.REJECTED
    assert missing.code == "APPROVER_REQUIRED"
    assert bool(self_app.next_action) and bool(missing.next_action)


def test_empty_and_malformed_requests_are_rejected() -> None:
    gate = ChangeApprovalGate(ApprovalPolicy(max_notional_bps=200))
    r1 = gate.evaluate(_req(change_id="   "))
    r2 = gate.evaluate(_req(change_id="CHG-004", clause_id="", source_ref=""))
    r3 = gate.evaluate(_req(change_id="CHG-005", summary=""))
    r4 = gate.evaluate(_req(change_id="CHG-006", notional_bps=-5))
    assert all(r.status is ChangeDecisionStatus.REJECTED for r in (r1, r2, r3, r4))
    assert r1.code == "MALFORMED_REQUEST"
    assert r2.code == "MISSING_CLAUSE_REF"


def test_exact_notional_and_ttl_boundaries() -> None:
    gate = ChangeApprovalGate(ApprovalPolicy(max_notional_bps=200))
    assert gate.evaluate(_req(change_id="CHG-B1", notional_bps=200, ttl_seconds=60, elapsed_seconds=60)).status is (
        ChangeDecisionStatus.APPROVED
    )
    over = gate.evaluate(_req(change_id="CHG-B2", notional_bps=201))
    expired = gate.evaluate(_req(change_id="CHG-B3", ttl_seconds=60, elapsed_seconds=61))
    assert over.status is ChangeDecisionStatus.PAUSED
    assert over.code == "RISK_LIMIT_EXCEEDED"
    assert expired.status is ChangeDecisionStatus.REJECTED
    assert expired.code == "CHANGE_EXPIRED"


def test_intraday_halt_and_policy_source_failure_pause_safely() -> None:
    def failing_probe(_clause: str) -> bool:
        raise TimeoutError("compliance store timeout")

    gate = ChangeApprovalGate(ApprovalPolicy(max_notional_bps=200), policy_probe=failing_probe)
    halted = gate.evaluate(_req(change_id="CHG-H1", intraday_halt=True))
    probed = gate.evaluate(_req(change_id="CHG-H2", intraday_halt=False))
    assert halted.status is ChangeDecisionStatus.PAUSED
    assert halted.code == "INTRADAY_HALT_ACTIVE"
    assert probed.status is ChangeDecisionStatus.PAUSED
    assert probed.code == "POLICY_SOURCE_ERROR"
    assert "TimeoutError" in probed.reason

    with pytest.raises(PolicyConfigError):
        ApprovalPolicy(max_notional_bps=0)


def test_policy_probe_denial_rejects_change() -> None:
    gate = ChangeApprovalGate(ApprovalPolicy(max_notional_bps=200), policy_probe=lambda _c: False)
    denied = gate.evaluate(_req(change_id="CHG-P1"))
    assert denied.status is ChangeDecisionStatus.REJECTED
    assert denied.code == "CLAUSE_BLOCKED"


def test_property_eval_suite_conservation_and_tamper_detection() -> None:
    report = evaluate_change_approval_suite()
    assert report["total_controls"] == 12
    assert report["baseline_checked"] == 0
    assert report["gate_checked"] == 12
    assert report["conservation_ok"] is True

    gate = ChangeApprovalGate(ApprovalPolicy(max_notional_bps=200))
    gate.evaluate(_req(change_id="CHG-T1"))
    gate.evaluate(_req(change_id="CHG-T2", approver="carol"))
    chain = gate.receipts()
    assert verify_receipt_chain(chain) is True
    tampered = [chain[0], chain[1].__class__(**{**chain[1].__dict__, "status": "REJECTED"})]
    assert verify_receipt_chain(tampered) is False
