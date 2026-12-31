"""Thin HTTP adapter connecting llm-control-plane to intercoll-repayment-ops.

Calls only the public HTTP interface exposed by intercoll-repayment-ops:
  - GET /health
  - GET /api/accounts/{id}
  - POST /api/accounts/{id}/plan?country={country}
  - GET /api/audit
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib import error, parse, request


class RepaymentOpsError(RuntimeError):
    """Raised when input validation fails or the upstream API is unreachable."""


@dataclass(frozen=True)
class RepaymentPlanDecision:
    account_id: str
    allowed: bool
    reason: str
    scheduled_payment_cents: int
    upstream_status: Optional[int] = None
    audit_events: int = 0


def _to_cents(amount: Any, field: str) -> int:
    if isinstance(amount, bool) or not isinstance(amount, (int, float, str, Decimal)):
        raise RepaymentOpsError(f"{field} must be numeric")
    try:
        dec = Decimal(str(amount))
    except Exception as exc:
        raise RepaymentOpsError(f"{field} is not a valid decimal: {amount!r}") from exc
    if dec < 0:
        raise RepaymentOpsError(f"{field} must be non-negative")
    return int((dec * 100).quantize(Decimal("1")))


class RepaymentOpsClient:
    """Stdlib HTTP client for intercoll-repayment-ops public endpoints."""

    def __init__(self, base_url: str, timeout_s: float = 5.0) -> None:
        cleaned = (base_url or "").strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise RepaymentOpsError("base_url must start with http:// or https://")
        self.base_url = cleaned
        self.timeout_s = timeout_s

    def _request_json(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
    ) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = request.Request(url, data=data, headers=headers, method=method)
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, json.loads(raw) if raw else None
        except error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw else {"error": exc.reason}
            except json.JSONDecodeError:
                parsed = {"error": raw or str(exc.reason)}
            return exc.code, parsed
        except (error.URLError, TimeoutError, OSError) as exc:
            raise RepaymentOpsError(f"upstream request failed ({method} {path}): {exc}") from exc

    def health(self) -> Dict[str, Any]:
        status, payload = self._request_json("GET", "/health")
        if status != 200 or not isinstance(payload, dict):
            raise RepaymentOpsError(f"health check failed with HTTP {status}")
        return payload

    def get_account(self, account_id: str) -> Dict[str, Any]:
        acct = (account_id or "").strip()
        if not acct:
            raise RepaymentOpsError("account_id must be non-empty")
        status, payload = self._request_json("GET", f"/api/accounts/{parse.quote(acct, safe='')}")
        if status == 404:
            raise RepaymentOpsError(f"account not found: {acct}")
        if status != 200 or not isinstance(payload, dict):
            raise RepaymentOpsError(f"get_account failed with HTTP {status}: {payload}")
        return payload

    def submit_plan(
        self,
        account_id: str,
        proposed_payment: float | int | str | Decimal,
        frequency: str = "Weekly",
        country: Optional[str] = None,
    ) -> RepaymentPlanDecision:
        acct = (account_id or "").strip()
        if not acct:
            return RepaymentPlanDecision(acct, False, "empty_account_id", 0)
        try:
            payment_cents = _to_cents(proposed_payment, "proposed_payment")
        except RepaymentOpsError as exc:
            return RepaymentPlanDecision(acct, False, f"invalid_payment:{exc}", 0)
        if payment_cents <= 0:
            return RepaymentPlanDecision(acct, False, "non_positive_payment", 0)

        account = self.get_account(acct)
        hardship = str(account.get("hardship", "None"))
        if hardship == "BreathingSpace":
            return RepaymentPlanDecision(acct, False, "breathing_space_active", payment_cents)

        monthly_income_cents = _to_cents(account.get("monthlyIncome", 0), "monthlyIncome")
        monthly_expense_cents = _to_cents(account.get("monthlyExpenses", 0), "monthlyExpenses")
        surplus_cents = max(0, monthly_income_cents - monthly_expense_cents)
        if payment_cents > surplus_cents:
            return RepaymentPlanDecision(acct, False, "exceeds_affordability_cap", payment_cents)

        query = f"?country={parse.quote(country, safe='')}" if country else ""
        status, payload = self._request_json(
            "POST",
            f"/api/accounts/{parse.quote(acct, safe='')}/plan{query}",
            {"proposedPayment": payment_cents / 100.0, "frequency": frequency},
        )
        if status != 200:
            err = payload.get("error", str(payload)) if isinstance(payload, dict) else str(payload)
            return RepaymentPlanDecision(acct, False, f"upstream_rejected:{err}", payment_cents, status)

        audit_status, audit_payload = self._request_json("GET", "/api/audit")
        audit_count = len(audit_payload) if audit_status == 200 and isinstance(audit_payload, list) else 0
        return RepaymentPlanDecision(acct, True, "plan_created", payment_cents, status, audit_count)


def evaluate_fixtures(
    fixture_path: Path,
    submit_fn: Callable[[Dict[str, Any]], RepaymentPlanDecision],
) -> Dict[str, Any]:
    """Compare a naive auto-approve baseline against the gated repayment adapter."""
    cases: List[Dict[str, Any]] = json.loads(fixture_path.read_text(encoding="utf-8"))
    if not cases:
        raise RepaymentOpsError("fixture file must contain at least one case")
    baseline_matched = 0
    adapter_matched = 0
    details: List[Dict[str, Any]] = []
    for case in cases:
        expected = bool(case["expected_allowed"])
        if expected:
            baseline_matched += 1
        decision = submit_fn(case)
        matched = decision.allowed == expected
        if matched:
            adapter_matched += 1
        details.append(
            {
                "id": case["id"],
                "expected_allowed": expected,
                "actual_allowed": decision.allowed,
                "reason": decision.reason,
                "matched": matched,
            }
        )
    return {
        "total": len(cases),
        "baseline_matched": baseline_matched,
        "adapter_matched": adapter_matched,
        "cases": details,
    }
