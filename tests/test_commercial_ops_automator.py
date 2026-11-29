import pytest

from llm_control_plane.commercial_ops_automator import (
    CommercialOpsWorkflowAutomator,
    OperationalTask,
    WorkflowCategory,
    WorkflowStatus,
)


def test_commercial_ops_normal_case():
    """1. Normal case: Valid operational task is auto-approved with low risk and valid SHA-256 audit digest."""
    automator = CommercialOpsWorkflowAutomator(max_auto_approval_usd=30000.0, max_acceptable_risk=0.40)

    task = OperationalTask(
        task_id="task-io-101",
        tenant_id="tenant-commercial-1",
        category=WorkflowCategory.INSERTION_ORDER_REVIEW,
        account_name="Acme Health Pharma",
        amount_usd=15000.0,
        metadata={"io_number": "IO-2026-994", "line_items": 3},
    )

    report = automator.process_task(task)
    assert report.task_id == "task-io-101"
    assert report.category == WorkflowCategory.INSERTION_ORDER_REVIEW
    assert report.status == WorkflowStatus.APPROVED_AUTOMATIC
    assert report.auto_resolved is True
    assert report.risk_score <= 0.40
    assert len(report.steps) == 3
    assert len(report.audit_hash) == 64
    assert all(c in "0123456789abcdef" for c in report.audit_hash)


def test_commercial_ops_empty_input_validation():
    """2. Empty input validation: Rejects empty task IDs, tenant IDs, or account names."""
    automator = CommercialOpsWorkflowAutomator()

    with pytest.raises(ValueError, match="task_id cannot be empty"):
        automator.process_task(
            OperationalTask(
                task_id="",
                tenant_id="t1",
                category=WorkflowCategory.INSERTION_ORDER_REVIEW,
                account_name="Acme",
                amount_usd=100.0,
            )
        )

    with pytest.raises(ValueError, match="tenant_id cannot be empty"):
        automator.process_task(
            OperationalTask(
                task_id="t1",
                tenant_id="   ",
                category=WorkflowCategory.INSERTION_ORDER_REVIEW,
                account_name="Acme",
                amount_usd=100.0,
            )
        )

    with pytest.raises(ValueError, match="account_name cannot be empty"):
        automator.process_task(
            OperationalTask(
                task_id="t1",
                tenant_id="t1",
                category=WorkflowCategory.INSERTION_ORDER_REVIEW,
                account_name="",
                amount_usd=100.0,
            )
        )


def test_commercial_ops_malformed_input():
    """3. Malformed input: Rejects negative amounts and out-of-range risk limits."""
    with pytest.raises(ValueError, match="max_auto_approval_usd must be non-negative"):
        CommercialOpsWorkflowAutomator(max_auto_approval_usd=-500.0)

    with pytest.raises(ValueError, match="max_acceptable_risk must be between 0.0 and 1.0"):
        CommercialOpsWorkflowAutomator(max_acceptable_risk=1.5)

    automator = CommercialOpsWorkflowAutomator()
    with pytest.raises(ValueError, match="amount_usd cannot be negative"):
        automator.process_task(
            OperationalTask(
                task_id="t1",
                tenant_id="t1",
                category=WorkflowCategory.BUDGET_DISCREPANCY_TRIAGE,
                account_name="Acme",
                amount_usd=-250.0,
            )
        )


def test_commercial_ops_boundary_values():
    """4. Boundary values: 0 USD amount task and exact auto-approval ceiling."""
    automator = CommercialOpsWorkflowAutomator(max_auto_approval_usd=25000.0, max_acceptable_risk=0.50)

    # 0 USD task
    task_zero = OperationalTask(
        task_id="task-zero",
        tenant_id="t1",
        category=WorkflowCategory.CAMPAIGN_FLIGHTING_APPROVAL,
        account_name="Zero Account",
        amount_usd=0.0,
        metadata={"flight_dates": "2026-12-01 to 2026-12-31"},
    )
    report_zero = automator.process_task(task_zero)
    assert report_zero.status == WorkflowStatus.APPROVED_AUTOMATIC
    assert report_zero.risk_score == 0.05  # baseline

    # Exact threshold boundary ($25,000)
    task_boundary = OperationalTask(
        task_id="task-exact",
        tenant_id="t1",
        category=WorkflowCategory.INSERTION_ORDER_REVIEW,
        account_name="Exact Corp",
        amount_usd=25000.0,
        metadata={"io_number": "IO-EXACT-01"},
    )
    policy_ok, violations = automator.evaluate_policy(task_boundary)
    assert policy_ok is True
    assert len(violations) == 0


def test_commercial_ops_policy_escalation_and_rejection():
    """5. Dependency failure / policy escalation: Flags prohibited terms and ceiling breaches."""
    automator = CommercialOpsWorkflowAutomator(
        max_auto_approval_usd=10000.0,
        max_acceptable_risk=0.30,
        prohibited_terms=["embargoed"],
    )

    # Ceiling exceeded -> Escalated
    task_high = OperationalTask(
        task_id="task-high",
        tenant_id="t1",
        category=WorkflowCategory.INSERTION_ORDER_REVIEW,
        account_name="Big Spender LLC",
        amount_usd=50000.0,
        metadata={"io_number": "IO-500"},
    )
    report_high = automator.process_task(task_high)
    assert report_high.status == WorkflowStatus.ESCALATED_HUMAN_REVIEW
    assert report_high.auto_resolved is False
    assert "exceeds auto-approval ceiling" in report_high.decision_reason

    # Prohibited compliance keyword -> Rejected
    task_prohibited = OperationalTask(
        task_id="task-prohibited",
        tenant_id="t1",
        category=WorkflowCategory.CREATIVE_COMPLIANCE_AUDIT,
        account_name="Embargoed Region Entity",
        amount_usd=1000.0,
    )
    report_prohibited = automator.process_task(task_prohibited)
    assert report_prohibited.status == WorkflowStatus.REJECTED_POLICY_VIOLATION
    assert report_prohibited.auto_resolved is False
    assert "compliance violation" in report_prohibited.decision_reason


def test_commercial_ops_invariance_properties():
    """6. Property that must always hold (invariance):

    - risk_score is strictly bounded in [0.0, 1.0].
    - audit_hash is non-empty 64-character SHA-256 digest.
    - identical tasks produce identical audit hashes (determinism).
    """
    automator = CommercialOpsWorkflowAutomator()

    for amount in [0.0, 100.0, 5000.0, 25000.0, 100000.0, 5000000.0]:
        task = OperationalTask(
            task_id=f"task-inv-{int(amount)}",
            tenant_id="tenant-inv",
            category=WorkflowCategory.BUDGET_DISCREPANCY_TRIAGE,
            account_name="Invariance Corp",
            amount_usd=amount,
            metadata={"discrepancy_percentage": 15.0, "is_new_advertiser": True},
        )
        report1 = automator.process_task(task)
        report2 = automator.process_task(task)

        assert 0.0 <= report1.risk_score <= 1.0
        assert len(report1.audit_hash) == 64
        assert report1.audit_hash == report2.audit_hash  # Deterministic replay invariance
