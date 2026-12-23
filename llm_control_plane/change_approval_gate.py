"""Governed strategy-change and intraday-control approval gate with hash-chained receipts."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional


class PolicyConfigError(ValueError):
    """Raised when ApprovalPolicy contains invalid limits."""


class ChangeDecisionStatus(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    PAUSED = "PAUSED"


@dataclass(frozen=True)
class ApprovalPolicy:
    max_notional_bps: int
    require_dual_control: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.max_notional_bps, bool) or self.max_notional_bps < 1:
            raise PolicyConfigError("max_notional_bps must be an integer >= 1")


@dataclass(frozen=True)
class ChangeRequest:
    change_id: str
    author: str
    approver: str
    clause_id: str
    source_ref: str
    notional_bps: int
    ttl_seconds: int
    elapsed_seconds: int
    intraday_halt: bool
    summary: str


@dataclass(frozen=True)
class ChangeDecision:
    change_id: str
    status: ChangeDecisionStatus
    code: str
    clause_id: str
    source_ref: str
    reason: str
    next_action: str
    receipt_hash: str


@dataclass(frozen=True)
class AuditReceipt:
    seq: int
    change_id: str
    status: str
    code: str
    clause_id: str
    prev_hash: str
    entry_hash: str


def _digest(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _receipt_hash(seq: int, change_id: str, status: str, code: str, clause_id: str, prev_hash: str) -> str:
    return _digest(f"{seq}|{change_id}|{status}|{code}|{clause_id}|{prev_hash}")


def verify_receipt_chain(receipts: list[AuditReceipt]) -> bool:
    prev = "0" * 64
    for expected_seq, item in enumerate(receipts, start=1):
        if item.seq != expected_seq or item.prev_hash != prev:
            return False
        recomputed = _receipt_hash(item.seq, item.change_id, item.status, item.code, item.clause_id, item.prev_hash)
        if item.entry_hash != recomputed:
            return False
        prev = item.entry_hash
    return True


class ChangeApprovalGate:
    """Enforces dual control, clause attribution, intraday halts, and tamper-evident receipts."""

    def __init__(
        self,
        policy: ApprovalPolicy,
        policy_probe: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.policy = policy
        self._policy_probe = policy_probe
        self._receipts: list[AuditReceipt] = []
        self._approved = self._rejected = self._paused = 0

    def _emit(
        self,
        req: ChangeRequest,
        status: ChangeDecisionStatus,
        code: str,
        reason: str,
        next_action: str,
    ) -> ChangeDecision:
        if status is ChangeDecisionStatus.APPROVED:
            self._approved += 1
        elif status is ChangeDecisionStatus.REJECTED:
            self._rejected += 1
        else:
            self._paused += 1
        prev = self._receipts[-1].entry_hash if self._receipts else "0" * 64
        seq = len(self._receipts) + 1
        entry_hash = _receipt_hash(seq, req.change_id, status.value, code, req.clause_id, prev)
        self._receipts.append(AuditReceipt(seq, req.change_id, status.value, code, req.clause_id, prev, entry_hash))
        return ChangeDecision(
            req.change_id, status, code, req.clause_id, req.source_ref, reason, next_action, entry_hash
        )

    def evaluate(self, req: ChangeRequest) -> ChangeDecision:
        if not req.change_id.strip() or not req.author.strip() or not req.summary.strip():
            return self._emit(req, ChangeDecisionStatus.REJECTED, "MALFORMED_REQUEST",
                              "change_id, author, and summary are required.", "Populate required fields.")
        if not req.clause_id.strip() or not req.source_ref.strip():
            return self._emit(req, ChangeDecisionStatus.REJECTED, "MISSING_CLAUSE_REF",
                              "Control change must map to clause_id and source_ref.", "Attach governing clause.")
        if isinstance(req.notional_bps, bool) or req.notional_bps < 0:
            return self._emit(req, ChangeDecisionStatus.REJECTED, "MALFORMED_REQUEST",
                              "notional_bps must be a non-negative integer.", "Provide integer bps >= 0.")
        if req.intraday_halt:
            return self._emit(req, ChangeDecisionStatus.PAUSED, "INTRADAY_HALT_ACTIVE",
                              "Intraday halt flag is active.", "Hold release until operator clears halt.")
        if req.elapsed_seconds > req.ttl_seconds:
            return self._emit(req, ChangeDecisionStatus.REJECTED, "CHANGE_EXPIRED",
                              f"elapsed_seconds={req.elapsed_seconds} > ttl_seconds={req.ttl_seconds}.",
                              "Open a fresh change request.")
        if req.notional_bps > self.policy.max_notional_bps:
            return self._emit(req, ChangeDecisionStatus.PAUSED, "RISK_LIMIT_EXCEEDED",
                              f"notional_bps={req.notional_bps} > limit={self.policy.max_notional_bps}.",
                              "Escalate to senior risk approver.")
        if self.policy.require_dual_control:
            if not req.approver.strip():
                return self._emit(req, ChangeDecisionStatus.REJECTED, "APPROVER_REQUIRED",
                                  "Dual-control policy requires an approver.", "Assign an independent reviewer.")
            if req.approver.strip().lower() == req.author.strip().lower():
                return self._emit(req, ChangeDecisionStatus.REJECTED, "SELF_APPROVAL_DENIED",
                                  "Author cannot approve their own change.", "Assign a different stakeholder.")
        if self._policy_probe is not None:
            try:
                allowed = bool(self._policy_probe(req.clause_id))
            except Exception as exc:
                return self._emit(req, ChangeDecisionStatus.PAUSED, "POLICY_SOURCE_ERROR",
                                  f"Compliance probe failed ({type(exc).__name__}: {exc}).",
                                  "Restore compliance store and retry.")
            if not allowed:
                return self._emit(req, ChangeDecisionStatus.REJECTED, "CLAUSE_BLOCKED",
                                  f"Clause '{req.clause_id}' blocked by policy probe.", "Resolve compliance finding.")
        return self._emit(req, ChangeDecisionStatus.APPROVED, "OK",
                          "All governance and intraday controls passed.", "Proceed with controlled release.")

    def receipts(self) -> list[AuditReceipt]:
        return list(self._receipts)

    def stats(self) -> dict[str, object]:
        total = len(self._receipts)
        return {
            "total": total,
            "approved": self._approved,
            "rejected": self._rejected,
            "paused": self._paused,
            "conservation_ok": total == self._approved + self._rejected + self._paused,
        }


def evaluate_change_approval_suite() -> dict[str, object]:
    """Measure auto-approve baseline (0/12) vs ChangeApprovalGate on 12 control checks."""
    t0 = time.perf_counter()
    base = dict(
        change_id="C", author="a", approver="b", clause_id="CL-1", source_ref="MAS-TRM",
        notional_bps=50, ttl_seconds=60, elapsed_seconds=10, intraday_halt=False, summary="ok",
    )

    def mk(**kw: object) -> ChangeRequest:
        return ChangeRequest(**{**base, **kw})  # type: ignore[arg-type]

    def _boom(_c: str) -> bool:
        raise TimeoutError("store down")

    g = ChangeApprovalGate(ApprovalPolicy(100, True))
    g_fail = ChangeApprovalGate(ApprovalPolicy(100, True), policy_probe=_boom)
    g_deny = ChangeApprovalGate(ApprovalPolicy(100, True), policy_probe=lambda _c: False)
    checks = [
        g.evaluate(mk(change_id="")).code == "MALFORMED_REQUEST",
        g.evaluate(mk(author="")).code == "MALFORMED_REQUEST",
        g.evaluate(mk(summary="")).code == "MALFORMED_REQUEST",
        g.evaluate(mk(clause_id="")).code == "MISSING_CLAUSE_REF",
        g.evaluate(mk(notional_bps=-1)).code == "MALFORMED_REQUEST",
        g.evaluate(mk(intraday_halt=True)).code == "INTRADAY_HALT_ACTIVE",
        g.evaluate(mk(elapsed_seconds=61)).code == "CHANGE_EXPIRED",
        g.evaluate(mk(notional_bps=101)).code == "RISK_LIMIT_EXCEEDED",
        g.evaluate(mk(approver="")).code == "APPROVER_REQUIRED",
        g.evaluate(mk(approver="a")).code == "SELF_APPROVAL_DENIED",
        g_fail.evaluate(mk()).code == "POLICY_SOURCE_ERROR",
        g_deny.evaluate(mk()).code == "CLAUSE_BLOCKED",
    ]
    return {
        "total_controls": len(checks),
        "baseline_checked": 0,
        "gate_checked": sum(checks),
        "conservation_ok": bool(g.stats()["conservation_ok"]) and verify_receipt_chain(g.receipts()),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


if __name__ == "__main__" and "--eval" in sys.argv:
    print(json.dumps(evaluate_change_approval_suite(), indent=2))
