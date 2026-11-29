"""Tests for Collaborative Agent Workflow Engine."""

from __future__ import annotations

import pytest

from llm_control_plane.collaborative_agent_workflow import (
    CollaborativeWorkflowEngine,
    StepExecutionError,
    StepStatus,
    StepType,
    WorkflowStep,
    WorkflowValidationError,
)


def test_collaborative_workflow_normal_case() -> None:
    """Normal Case: Autonomous agent step executes, pauses for human approval, and finishes with measurable outcome."""
    engine = CollaborativeWorkflowEngine(
        workflow_id="wf-quote-gen-001",
        workflow_name="Enterprise Quote Automation",
    )

    def extract_terms(ctx: dict) -> dict:
        return {
            "confidence": 0.95,
            "cost_usd": 0.0012,
            "contract_type": "ANNUAL_ENTERPRISE",
            "base_amount": 48000,
        }

    def verify_credit(ctx: dict) -> dict:
        contract = ctx.get("step_1", {}).get("contract_type")
        return {
            "confidence": 0.99,
            "cost_usd": 0.0005,
            "credit_score": 820,
            "risk_tier": "LOW" if contract else "UNKNOWN",
        }

    step1 = WorkflowStep(
        step_id="step_1",
        name="Extract Contract Terms",
        step_type=StepType.AUTONOMOUS_AGENT,
        handler=extract_terms,
        confidence_threshold=0.85,
    )
    step2 = WorkflowStep(
        step_id="step_2",
        name="VP Finance Approval",
        step_type=StepType.HUMAN_APPROVAL,
        required_role="FINANCE_VP",
    )
    step3 = WorkflowStep(
        step_id="step_3",
        name="Post-Approval Verification",
        step_type=StepType.VERIFICATION_GATE,
        handler=verify_credit,
        confidence_threshold=0.90,
    )

    engine.add_step(step1)
    engine.add_step(step2)
    engine.add_step(step3)

    # 1. Start execution -> runs step 1, halts at step 2 (waiting for human)
    status_at_gate = engine.run(initial_context={"customer_id": "cust-9981"})
    assert status_at_gate == StepStatus.WAITING_FOR_HUMAN
    assert engine.steps[0].status == StepStatus.COMPLETED
    assert engine.steps[1].status == StepStatus.WAITING_FOR_HUMAN

    # 2. Human reviews and approves
    final_status = engine.submit_human_decision(
        step_id="step_2",
        reviewer_id="vp_finance@enterprise.internal",
        approved=True,
        modifications={"discount_applied": 0.10},
        feedback="Approved with 10% annual prepayment discount.",
    )

    # 3. Completes all steps
    assert final_status == StepStatus.COMPLETED
    outcome = engine.get_outcome()
    assert outcome.success is True
    assert outcome.completed_steps == 3
    assert outcome.total_steps == 3
    assert outcome.metrics["completion_ratio"] == 1.0
    assert outcome.metrics["total_cost_usd"] > 0.0
    assert outcome.metrics["total_latency_ms"] >= 0.0
    assert outcome.step_results["step_2"]["output"]["discount_applied"] == 0.10


def test_collaborative_workflow_empty_input() -> None:
    """Empty Input: Validates that empty IDs, names, or empty step definitions raise WorkflowValidationError."""
    with pytest.raises(WorkflowValidationError, match="Workflow ID cannot be empty"):
        CollaborativeWorkflowEngine(workflow_id="", workflow_name="Valid Name")

    with pytest.raises(WorkflowValidationError, match="Workflow name cannot be empty"):
        CollaborativeWorkflowEngine(workflow_id="wf-1", workflow_name="   ")

    engine = CollaborativeWorkflowEngine(workflow_id="wf-2", workflow_name="Empty Steps Engine")
    with pytest.raises(WorkflowValidationError, match="Workflow contains no steps to execute"):
        engine.run()

    with pytest.raises(WorkflowValidationError, match="Step ID cannot be empty"):
        WorkflowStep(step_id="", name="Valid Step", step_type=StepType.AUTONOMOUS_AGENT).validate()

    with pytest.raises(WorkflowValidationError, match="Step name cannot be empty"):
        WorkflowStep(step_id="s1", name="", step_type=StepType.AUTONOMOUS_AGENT).validate()


def test_collaborative_workflow_malformed_input() -> None:
    """Malformed Input: Validates bounds on thresholds, timeouts, and duplicate step registrations."""
    # Negative confidence threshold
    with pytest.raises(WorkflowValidationError, match="Confidence threshold must be between 0.0 and 1.0"):
        WorkflowStep(
            step_id="s1",
            name="Invalid Confidence Low",
            step_type=StepType.AUTONOMOUS_AGENT,
            confidence_threshold=-0.05,
        ).validate()

    # Excessive confidence threshold
    with pytest.raises(WorkflowValidationError, match="Confidence threshold must be between 0.0 and 1.0"):
        WorkflowStep(
            step_id="s2",
            name="Invalid Confidence High",
            step_type=StepType.AUTONOMOUS_AGENT,
            confidence_threshold=1.05,
        ).validate()

    # Zero or negative timeout
    with pytest.raises(WorkflowValidationError, match="Timeout seconds must be strictly positive"):
        WorkflowStep(
            step_id="s3",
            name="Invalid Timeout",
            step_type=StepType.AUTONOMOUS_AGENT,
            timeout_seconds=0.0,
        ).validate()

    # Duplicate step registration
    engine = CollaborativeWorkflowEngine(workflow_id="wf-dup", workflow_name="Duplicate Step Check")
    s = WorkflowStep(step_id="step_a", name="Step A", step_type=StepType.HUMAN_REVIEW)
    engine.add_step(s)
    with pytest.raises(WorkflowValidationError, match="Duplicate step ID 'step_a' registered"):
        engine.add_step(s)


def test_collaborative_workflow_boundary_values() -> None:
    """Boundary Values: Verifies confidence score exactly at threshold, 0.0, 1.0, and escalation trigger."""
    engine = CollaborativeWorkflowEngine(workflow_id="wf-boundary", workflow_name="Boundary Check")

    # Step with threshold 0.80 receiving exact 0.80 confidence -> should PASS autonomously
    step_exact = WorkflowStep(
        step_id="step_exact",
        name="Exact Threshold Match",
        step_type=StepType.AUTONOMOUS_AGENT,
        handler=lambda ctx: {"confidence": 0.80, "cost_usd": 0.0001},
        confidence_threshold=0.80,
    )
    engine.add_step(step_exact)
    status = engine.run()
    assert status == StepStatus.COMPLETED

    # Step with threshold 0.80 receiving 0.799 -> should ESCALATE to human
    engine2 = CollaborativeWorkflowEngine(workflow_id="wf-escalate", workflow_name="Escalation Check")
    step_low = WorkflowStep(
        step_id="step_low",
        name="Slightly Below Threshold",
        step_type=StepType.AUTONOMOUS_AGENT,
        handler=lambda ctx: {"confidence": 0.799, "draft_response": "Need confirmation"},
        confidence_threshold=0.80,
    )
    engine2.add_step(step_low)
    escalate_status = engine2.run()
    assert escalate_status == StepStatus.ESCALATED
    assert engine2.steps[0].status == StepStatus.ESCALATED

    # Human can resolve escalated step
    resumed = engine2.submit_human_decision(
        step_id="step_low",
        reviewer_id="lead_reviewer",
        approved=True,
        feedback="Verified edge-case output.",
    )
    assert resumed == StepStatus.COMPLETED


def test_collaborative_workflow_dependency_failure() -> None:
    """Dependency Failing: Validates that step handler failure or timeout triggers a clean StepExecutionError."""
    engine = CollaborativeWorkflowEngine(workflow_id="wf-fail", workflow_name="Failure Check")

    def failing_handler(ctx: dict) -> dict:
        raise ConnectionResetError("Model provider endpoint connection reset by peer (timeout=30s)")

    step_broken = WorkflowStep(
        step_id="step_crash",
        name="Crashing Model Step",
        step_type=StepType.AUTONOMOUS_AGENT,
        handler=failing_handler,
    )
    engine.add_step(step_broken)

    with pytest.raises(StepExecutionError, match="Model provider endpoint connection reset"):
        engine.run()

    assert step_broken.status == StepStatus.FAILED
    assert "Model provider endpoint connection reset" in (step_broken.error or "")
    assert engine.events[-1].event_type == "STEP_FAILED"


def test_collaborative_workflow_hash_chain_integrity() -> None:
    """Property: Cryptographic SHA-256 event audit log maintains unbroken hash chain; detects tampering."""
    engine = CollaborativeWorkflowEngine(workflow_id="wf-audit", workflow_name="Audit Chain Test")
    engine.add_step(
        WorkflowStep(
            step_id="s1",
            name="Autonomous Step",
            step_type=StepType.AUTONOMOUS_AGENT,
            handler=lambda ctx: {"confidence": 0.99},
        )
    )
    engine.add_step(
        WorkflowStep(
            step_id="s2",
            name="Review Step",
            step_type=StepType.HUMAN_REVIEW,
        )
    )

    engine.run()
    engine.submit_human_decision(step_id="s2", reviewer_id="auditor_01", approved=True)

    # Invariant holds on honest execution
    assert len(engine.events) >= 4
    assert engine.verify_audit_chain() is True

    # Tampering with an intermediate event must invalidate chain
    original_actor = engine.events[1].actor
    engine.events[1].actor = "unauthorized_impersonator"
    assert engine.verify_audit_chain() is False

    # Restoring actor restores valid chain
    engine.events[1].actor = original_actor
    assert engine.verify_audit_chain() is True
