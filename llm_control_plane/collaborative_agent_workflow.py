"""Collaborative Agent Workflow Engine.

Orchestrates multi-step human-and-agent collaborative workflows across business processes:
- Multi-phase execution blending autonomous agent actions and human review/approval checkpoints.
- Confidence-based escalation routing: actions below configurable thresholds pause for human triage.
- Verifiable, measurable outcomes: quantitative tracking of step latency, token cost, and success criteria.
- Cryptographically chained audit event log ensuring tamper-evident operational compliance.
"""

from __future__ import annotations

import enum
import hashlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional


class StepType(str, enum.Enum):
    AUTONOMOUS_AGENT = "AUTONOMOUS_AGENT"
    HUMAN_REVIEW = "HUMAN_REVIEW"
    HUMAN_APPROVAL = "HUMAN_APPROVAL"
    VERIFICATION_GATE = "VERIFICATION_GATE"


class StepStatus(str, enum.Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_FOR_HUMAN = "WAITING_FOR_HUMAN"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ESCALATED = "ESCALATED"


class WorkflowError(Exception):
    """Base exception for collaborative workflow engine failures."""


class WorkflowValidationError(WorkflowError):
    """Raised when workflow or step definitions fail schema or boundary validation."""


class StepExecutionError(WorkflowError):
    """Raised when an underlying agent step or dependency fails during execution."""


@dataclass
class CollaborativeWorkflowEvent:
    event_id: str
    timestamp: float
    step_id: str
    event_type: str
    actor: str  # e.g., "agent:<model>" or "user:<email>"
    details: Dict[str, Any]
    prev_hash: str
    event_hash: str = field(init=False)

    def __post_init__(self) -> None:
        payload = f"{self.event_id}|{self.timestamp}|{self.step_id}|{self.event_type}|{self.actor}|{self.prev_hash}"
        self.event_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


@dataclass
class CollaborativeWorkflowStep:
    step_id: str
    name: str
    step_type: StepType
    handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
    confidence_threshold: float = 0.80
    timeout_seconds: float = 30.0
    required_role: Optional[str] = None
    status: StepStatus = StepStatus.PENDING
    output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def validate(self) -> None:
        if not self.step_id or not self.step_id.strip():
            raise WorkflowValidationError("Step ID cannot be empty or whitespace.")
        if not self.name or not self.name.strip():
            raise WorkflowValidationError("Step name cannot be empty.")
        if not (0.0 <= self.confidence_threshold <= 1.0):
            raise WorkflowValidationError(
                f"Confidence threshold must be between 0.0 and 1.0, got {self.confidence_threshold}"
            )
        if self.timeout_seconds <= 0.0:
            raise WorkflowValidationError(
                f"Timeout seconds must be strictly positive, got {self.timeout_seconds}"
            )


# Alias for backward compatibility within this module
WorkflowStep = CollaborativeWorkflowStep
WorkflowEvent = CollaborativeWorkflowEvent


@dataclass
class CollaborativeWorkflowOutcome:
    workflow_id: str
    success: bool
    completed_steps: int
    total_steps: int
    total_latency_ms: float
    total_cost_usd: float
    audit_hash_chain: str
    step_results: Dict[str, Dict[str, Any]]
    metrics: Dict[str, float] = field(default_factory=dict)


WorkflowOutcome = CollaborativeWorkflowOutcome


class CollaborativeWorkflowEngine:
    """Stateful execution engine coordinating agents and human stakeholders."""

    def __init__(self, workflow_id: str, workflow_name: str) -> None:
        if not workflow_id or not workflow_id.strip():
            raise WorkflowValidationError("Workflow ID cannot be empty.")
        if not workflow_name or not workflow_name.strip():
            raise WorkflowValidationError("Workflow name cannot be empty.")
        self.workflow_id = workflow_id
        self.workflow_name = workflow_name
        self.steps: List[CollaborativeWorkflowStep] = []
        self.events: List[CollaborativeWorkflowEvent] = []
        self._current_step_index: int = 0
        self._latest_hash: str = "GENESIS"
        self._context: Dict[str, Any] = {}
        self._total_cost_usd: float = 0.0
        self._start_time: float = 0.0

    def add_step(self, step: CollaborativeWorkflowStep) -> None:
        """Register a sequential workflow step."""
        step.validate()
        if any(s.step_id == step.step_id for s in self.steps):
            raise WorkflowValidationError(f"Duplicate step ID '{step.step_id}' registered.")
        self.steps.append(step)

    def _record_event(
        self,
        step_id: str,
        event_type: str,
        actor: str,
        details: Dict[str, Any],
    ) -> CollaborativeWorkflowEvent:
        event = CollaborativeWorkflowEvent(
            event_id=f"evt-{len(self.events) + 1:04d}",
            timestamp=time.time(),
            step_id=step_id,
            event_type=event_type,
            actor=actor,
            details=details,
            prev_hash=self._latest_hash,
        )
        self.events.append(event)
        self._latest_hash = event.event_hash
        return event

    def run(self, initial_context: Optional[Dict[str, Any]] = None) -> StepStatus:
        """Execute autonomous steps until completion, failure, or human interaction gate."""
        if not self.steps:
            raise WorkflowValidationError("Workflow contains no steps to execute.")

        if initial_context:
            self._context.update(initial_context)

        if self._start_time == 0.0:
            self._start_time = time.time()
            self._record_event("root", "WORKFLOW_STARTED", "system", {"workflow_name": self.workflow_name})

        while self._current_step_index < len(self.steps):
            step = self.steps[self._current_step_index]

            if step.step_type in (StepType.HUMAN_REVIEW, StepType.HUMAN_APPROVAL):
                step.status = StepStatus.WAITING_FOR_HUMAN
                self._record_event(
                    step.step_id,
                    "WAITING_FOR_HUMAN",
                    "system",
                    {"required_role": step.required_role, "context_keys": list(self._context.keys())},
                )
                return StepStatus.WAITING_FOR_HUMAN

            # Autonomous agent or verification gate execution
            step.status = StepStatus.RUNNING
            self._record_event(step.step_id, "STEP_STARTED", "agent:executor", {"step_type": step.step_type.value})

            t0 = time.time()
            try:
                if step.handler is None:
                    raise StepExecutionError(f"Autonomous step '{step.step_id}' has no callable handler configured.")

                result = step.handler(self._context)
                duration_ms = (time.time() - t0) * 1000.0

                if not isinstance(result, dict):
                    raise StepExecutionError(f"Step '{step.step_id}' handler must return a dict output.")

                confidence = float(result.get("confidence", 1.0))
                step_cost = float(result.get("cost_usd", 0.0))
                self._total_cost_usd += step_cost

                # Evaluate confidence against policy threshold
                if confidence < step.confidence_threshold:
                    step.status = StepStatus.ESCALATED
                    step.output = result
                    self._context[step.step_id] = result
                    self._record_event(
                        step.step_id,
                        "STEP_ESCALATED",
                        "policy_engine",
                        {"confidence": confidence, "threshold": step.confidence_threshold, "duration_ms": duration_ms},
                    )
                    return StepStatus.ESCALATED

                step.status = StepStatus.COMPLETED
                step.output = result
                self._context[step.step_id] = result
                self._record_event(
                    step.step_id,
                    "STEP_COMPLETED",
                    "agent:executor",
                    {"confidence": confidence, "duration_ms": duration_ms, "cost_usd": step_cost},
                )
                self._current_step_index += 1

            except Exception as exc:
                step.status = StepStatus.FAILED
                step.error = str(exc)
                self._record_event(step.step_id, "STEP_FAILED", "agent:executor", {"error": str(exc)})
                raise StepExecutionError(f"Execution failed at step '{step.step_id}': {exc}") from exc

        self._record_event("root", "WORKFLOW_COMPLETED", "system", {"steps_completed": len(self.steps)})
        return StepStatus.COMPLETED

    def submit_human_decision(
        self,
        step_id: str,
        reviewer_id: str,
        approved: bool,
        modifications: Optional[Dict[str, Any]] = None,
        feedback: str = "",
    ) -> StepStatus:
        """Submit human review or approval decision for a paused gate."""
        if self._current_step_index >= len(self.steps):
            raise WorkflowError("Workflow has already completed all steps.")

        current_step = self.steps[self._current_step_index]
        if current_step.step_id != step_id:
            raise WorkflowError(f"Step mismatch: current step is '{current_step.step_id}', not '{step_id}'.")

        if current_step.status not in (StepStatus.WAITING_FOR_HUMAN, StepStatus.ESCALATED):
            raise WorkflowError(f"Step '{step_id}' is not awaiting human decision (status: {current_step.status}).")

        if not approved:
            current_step.status = StepStatus.REJECTED
            current_step.error = feedback or "Rejected by human reviewer."
            self._record_event(
                step_id,
                "HUMAN_REJECTED",
                f"user:{reviewer_id}",
                {"feedback": feedback},
            )
            return StepStatus.REJECTED

        current_step.status = StepStatus.APPROVED
        merged_output = dict(current_step.output or {})
        if modifications:
            merged_output.update(modifications)
        current_step.output = merged_output
        self._context[step_id] = merged_output

        self._record_event(
            step_id,
            "HUMAN_APPROVED",
            f"user:{reviewer_id}",
            {"feedback": feedback, "modified": bool(modifications)},
        )
        self._current_step_index += 1
        return self.run()

    def get_outcome(self) -> CollaborativeWorkflowOutcome:
        """Compute the final measurable outcome, metrics, and verification status."""
        total_latency_ms = (time.time() - self._start_time) * 1000.0 if self._start_time > 0.0 else 0.0
        completed_steps = sum(1 for s in self.steps if s.status in (StepStatus.COMPLETED, StepStatus.APPROVED))
        is_success = completed_steps == len(self.steps) and len(self.steps) > 0

        step_results = {s.step_id: asdict(s) for s in self.steps}

        confidences = [
            float(s.output.get("confidence", 1.0))
            for s in self.steps
            if s.output and "confidence" in s.output
        ]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 1.0

        metrics = {
            "completion_ratio": completed_steps / len(self.steps) if self.steps else 0.0,
            "average_confidence": round(avg_confidence, 4),
            "total_cost_usd": round(self._total_cost_usd, 6),
            "total_latency_ms": round(total_latency_ms, 2),
            "event_count": float(len(self.events)),
        }

        return CollaborativeWorkflowOutcome(
            workflow_id=self.workflow_id,
            success=is_success,
            completed_steps=completed_steps,
            total_steps=len(self.steps),
            total_latency_ms=round(total_latency_ms, 2),
            total_cost_usd=round(self._total_cost_usd, 6),
            audit_hash_chain=self._latest_hash,
            step_results=step_results,
            metrics=metrics,
        )

    def verify_audit_chain(self) -> bool:
        """Validate cryptographic continuity of the entire event audit log."""
        expected_prev = "GENESIS"
        for evt in self.events:
            if evt.prev_hash != expected_prev:
                return False
            payload = f"{evt.event_id}|{evt.timestamp}|{evt.step_id}|{evt.event_type}|{evt.actor}|{evt.prev_hash}"
            expected_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
            if evt.event_hash != expected_hash:
                return False
            expected_prev = evt.event_hash
        return True
