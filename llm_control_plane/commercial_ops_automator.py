"""Commercial Operations AI Workflow Automator & Agent Dispatcher.

Automates administrative and commercial operations workflows such as insertion order review,
budget discrepancy triage, creative compliance audit, and campaign flighting approvals
with policy guardrails, automated risk scoring, human escalation gates, and cryptographic audit hashing.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class WorkflowCategory(str, Enum):
    INSERTION_ORDER_REVIEW = "INSERTION_ORDER_REVIEW"
    BUDGET_DISCREPANCY_TRIAGE = "BUDGET_DISCREPANCY_TRIAGE"
    CREATIVE_COMPLIANCE_AUDIT = "CREATIVE_COMPLIANCE_AUDIT"
    CAMPAIGN_FLIGHTING_APPROVAL = "CAMPAIGN_FLIGHTING_APPROVAL"


class WorkflowStatus(str, Enum):
    APPROVED_AUTOMATIC = "APPROVED_AUTOMATIC"
    ESCALATED_HUMAN_REVIEW = "ESCALATED_HUMAN_REVIEW"
    REJECTED_POLICY_VIOLATION = "REJECTED_POLICY_VIOLATION"


@dataclass
class OperationalTask:
    task_id: str
    tenant_id: str
    category: WorkflowCategory
    account_name: str
    amount_usd: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    requested_by: str = "system"


@dataclass
class StepExecutionTrace:
    step_name: str
    passed: bool
    details: str
    duration_ms: float


@dataclass
class WorkflowExecutionReport:
    task_id: str
    category: WorkflowCategory
    status: WorkflowStatus
    auto_resolved: bool
    risk_score: float  # 0.0 to 1.0
    decision_reason: str
    steps: List[StepExecutionTrace] = field(default_factory=list)
    audit_hash: str = ""


class CommercialOpsWorkflowAutomator:
    """Orchestrates commercial operations workflows with automated policy gates and risk routing."""

    def __init__(
        self,
        max_auto_approval_usd: float = 25000.0,
        max_acceptable_risk: float = 0.35,
        prohibited_terms: Optional[List[str]] = None,
    ) -> None:
        if max_auto_approval_usd < 0:
            raise ValueError(f"max_auto_approval_usd must be non-negative, got {max_auto_approval_usd}")
        if not (0.0 <= max_acceptable_risk <= 1.0):
            raise ValueError(f"max_acceptable_risk must be between 0.0 and 1.0, got {max_acceptable_risk}")

        self.max_auto_approval_usd = max_auto_approval_usd
        self.max_acceptable_risk = max_acceptable_risk
        self.prohibited_terms = [t.lower() for t in (prohibited_terms or ["unauthorized", "embargoed", "unverified"])]

    def evaluate_policy(self, task: OperationalTask) -> Tuple[bool, List[str]]:
        """Validate operational policies, compliance rules, and threshold boundaries."""
        violations: List[str] = []

        # 1. Budget validation
        if task.amount_usd > self.max_auto_approval_usd:
            violations.append(
                f"Amount USD {task.amount_usd} exceeds auto-approval ceiling of {self.max_auto_approval_usd}"
            )

        # 2. Compliance prohibited terms check in metadata
        text_corpus = (
            f"{task.account_name} "
            + " ".join(f"{k} {v}" for k, v in task.metadata.items())
        ).lower()

        for term in self.prohibited_terms:
            if term in text_corpus:
                violations.append(f"Prohibited compliance keyword '{term}' identified in task payload")

        # 3. Category-specific required fields
        if task.category == WorkflowCategory.INSERTION_ORDER_REVIEW:
            if "io_number" not in task.metadata:
                violations.append("Missing required 'io_number' in insertion order metadata")
        elif task.category == WorkflowCategory.CAMPAIGN_FLIGHTING_APPROVAL:
            if "flight_dates" not in task.metadata:
                violations.append("Missing required 'flight_dates' in campaign flighting metadata")

        return len(violations) == 0, violations

    def calculate_risk(self, task: OperationalTask) -> float:
        """Compute continuous risk score from 0.0 (minimal risk) to 1.0 (extreme risk)."""
        score = 0.05  # Base baseline risk

        # Amount weighting
        if self.max_auto_approval_usd > 0:
            amount_ratio = min(1.0, task.amount_usd / (self.max_auto_approval_usd * 1.5))
            score += amount_ratio * 0.40

        # Variance or anomaly flags in metadata
        if task.metadata.get("is_new_advertiser", False):
            score += 0.25
        if task.metadata.get("discrepancy_percentage", 0.0) > 10.0:
            score += 0.30

        return max(0.0, min(1.0, round(score, 3)))

    def process_task(self, task: OperationalTask) -> WorkflowExecutionReport:
        """Run end-to-end commercial operations workflow: intake, policy, risk scoring, and audit hashing."""
        if not task.task_id or not task.task_id.strip():
            raise ValueError("task_id cannot be empty")
        if not task.tenant_id or not task.tenant_id.strip():
            raise ValueError("tenant_id cannot be empty")
        if not task.account_name or not task.account_name.strip():
            raise ValueError("account_name cannot be empty")
        if task.amount_usd < 0:
            raise ValueError(f"amount_usd cannot be negative, got {task.amount_usd}")

        steps: List[StepExecutionTrace] = []

        # Step 1: Intake & validation
        t0 = time.perf_counter()
        steps.append(
            StepExecutionTrace(
                step_name="intake_validation",
                passed=True,
                details=f"Task {task.task_id} registered for category {task.category.value}",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        )

        # Step 2: Policy evaluation
        t1 = time.perf_counter()
        policy_ok, violations = self.evaluate_policy(task)
        steps.append(
            StepExecutionTrace(
                step_name="policy_compliance_evaluation",
                passed=policy_ok,
                details="Policy check passed" if policy_ok else f"Violations: {'; '.join(violations)}",
                duration_ms=round((time.perf_counter() - t1) * 1000.0, 2),
            )
        )

        # Step 3: Risk assessment
        t2 = time.perf_counter()
        risk_score = self.calculate_risk(task)
        risk_ok = risk_score <= self.max_acceptable_risk
        steps.append(
            StepExecutionTrace(
                step_name="risk_assessment",
                passed=risk_ok,
                details=f"Calculated risk score: {risk_score} (threshold: {self.max_acceptable_risk})",
                duration_ms=round((time.perf_counter() - t2) * 1000.0, 2),
            )
        )

        # Step 4: Decision classification
        has_compliance_violation = any("prohibited compliance keyword" in v.lower() for v in violations)

        if has_compliance_violation:
            status = WorkflowStatus.REJECTED_POLICY_VIOLATION
            auto_resolved = False
            reason = f"Workflow rejected due to compliance violation: {'; '.join(violations)}"
        elif not policy_ok or not risk_ok:
            status = WorkflowStatus.ESCALATED_HUMAN_REVIEW
            auto_resolved = False
            reasons = []
            if not policy_ok:
                reasons.extend(violations)
            if not risk_ok:
                reasons.append(f"Risk score {risk_score} exceeds acceptable limit {self.max_acceptable_risk}")
            reason = f"Escalated to human review: {'; '.join(reasons)}"
        else:
            status = WorkflowStatus.APPROVED_AUTOMATIC
            auto_resolved = True
            reason = "Auto-approved: meets operational policy thresholds and risk tolerance."

        # Step 5: Cryptographic audit hashing
        audit_payload = {
            "task_id": task.task_id,
            "tenant_id": task.tenant_id,
            "category": task.category.value,
            "account": task.account_name,
            "amount": task.amount_usd,
            "status": status.value,
            "risk_score": risk_score,
            "reason": reason,
        }
        digest = hashlib.sha256(json.dumps(audit_payload, sort_keys=True).encode("utf-8")).hexdigest()

        return WorkflowExecutionReport(
            task_id=task.task_id,
            category=task.category,
            status=status,
            auto_resolved=auto_resolved,
            risk_score=risk_score,
            decision_reason=reason,
            steps=steps,
            audit_hash=digest,
        )
