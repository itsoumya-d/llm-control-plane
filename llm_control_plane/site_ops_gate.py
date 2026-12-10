"""Bounded field-site telemetry validation and agentic workflow gating."""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

TelemetryFailureMode = Literal["silent", "late", "garbage", "queue_overflow"]
_AlertSpec = tuple[TelemetryFailureMode, str, str]


class SiteOpsConfigError(ValueError):
    """Raised when telemetry gate configuration or request payloads are invalid."""


class SiteOpsBackendError(RuntimeError):
    """Raised when a workflow triage dependency fails or returns malformed data."""


def _req_str(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SiteOpsConfigError(f"{field_name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class TelemetryReading:
    """Single machine or sensor reading emitted from a field site."""
    site_id: str
    device_id: str
    seq: int
    observed_ts_s: float
    metric_name: str
    value: float | None
    heartbeat_age_s: float

    def __post_init__(self) -> None:
        _req_str(self.site_id, "site_id")
        _req_str(self.device_id, "device_id")
        _req_str(self.metric_name, "metric_name")
        if self.seq < 0:
            raise SiteOpsConfigError("seq must be >= 0")


@dataclass(frozen=True)
class SiteWorkflowTask:
    """Operational follow-up or onboarding task evaluated by a field workflow agent."""
    task_id: str
    site_id: str
    category: Literal["reporting", "supplier_followup", "order_status", "onboarding_playbook"]
    summary: str

    def __post_init__(self) -> None:
        _req_str(self.task_id, "task_id")
        _req_str(self.site_id, "site_id")
        _req_str(self.summary, "summary")
        if self.category not in {"reporting", "supplier_followup", "order_status", "onboarding_playbook"}:
            raise SiteOpsConfigError(f"Unsupported workflow category: {self.category}")


@dataclass(frozen=True)
class WorkflowActionResult:
    """Structured recommendation returned by a workflow agent."""
    task_id: str
    category: Literal["reporting", "supplier_followup", "order_status", "onboarding_playbook"]
    approved_action: str
    escalate_to: str
    rationale: str
    latency_ms: float


@dataclass(frozen=True)
class TelemetryAlert:
    """Actionable operator alert emitted for telemetry or queue failure modes."""
    device_id: str
    failure_mode: TelemetryFailureMode
    severity: Literal["warning", "critical"]
    detail: str
    action_required: str


@dataclass(frozen=True)
class SiteOpsEvalSnapshot:
    """Bounded operational snapshot covering telemetry hygiene, alerts, and workflows."""
    total_readings: int
    accepted_readings: int
    rejected_readings: int
    dropped_readings: int
    queued_depth: int
    max_queue_size: int
    silent_count: int
    late_count: int
    garbage_count: int
    alerts: tuple[TelemetryAlert, ...]
    workflow_results: tuple[WorkflowActionResult, ...]
    audit_digest: str


@dataclass(frozen=True)
class SiteOpsFailureComparison:
    """Before/after comparison on the 12-case field telemetry & workflow failure suite."""
    total_cases: int
    baseline_handled: int
    gated_handled: int
    handled_rate: float
    dropped_overflow_events: int
    all_alerts_actionable: bool


WorkflowTriageFn = Callable[[SiteWorkflowTask], WorkflowActionResult]


def default_workflow_triage(task: SiteWorkflowTask) -> WorkflowActionResult:
    """Deterministic local workflow planner for offline testing and demos."""
    owners = {"reporting": "site-ops-lead", "supplier_followup": "procurement-desk",
              "order_status": "production-planner", "onboarding_playbook": "fde-oncall"}
    action = f"Execute {task.category} checklist ({task.summary}) on {task.site_id}"
    rationale = f"Validated {task.category} for {task.site_id}."
    return WorkflowActionResult(task.task_id, task.category, action, owners[task.category], rationale, 14.0)


class SiteOpsTelemetryGate:
    """Validates telemetry freshness/integrity under a bounded queue and gates workflows."""

    def __init__(
        self, workflow_fn: WorkflowTriageFn = default_workflow_triage, max_queue_size: int = 32,
        max_heartbeat_silence_s: float = 30.0, max_ingestion_lag_s: float = 15.0, max_abs_value: float = 1e6,
    ) -> None:
        if not callable(workflow_fn) or max_queue_size <= 0:
            raise SiteOpsConfigError("workflow_fn must be callable and max_queue_size must be > 0")
        for val in (max_heartbeat_silence_s, max_ingestion_lag_s, max_abs_value):
            if val <= 0 or not math.isfinite(val):
                raise SiteOpsConfigError("thresholds must be finite and > 0")
        self._workflow_fn = workflow_fn
        self._max_queue_size = max_queue_size
        self._max_heartbeat_silence_s = max_heartbeat_silence_s
        self._max_ingestion_lag_s = max_ingestion_lag_s
        self._max_abs_value = max_abs_value
        self._queue: deque[TelemetryReading] = deque(maxlen=max_queue_size)

    def _classify_failure(self, r: TelemetryReading, ref_ts_s: float) -> _AlertSpec | None:
        if not math.isfinite(r.heartbeat_age_s) or r.heartbeat_age_s < 0:
            return ("garbage", f"invalid heartbeat_age_s={r.heartbeat_age_s}", f"Inspect edge clock on {r.device_id}.")
        if r.heartbeat_age_s > self._max_heartbeat_silence_s:
            detail = f"heartbeat silent {r.heartbeat_age_s:.1f}s (> {self._max_heartbeat_silence_s:.1f}s)"
            return ("silent", detail, f"Check power/PLC link on {r.device_id} at {r.site_id} and restart collector.")
        if not math.isfinite(r.observed_ts_s):
            return ("garbage", "non-finite timestamp", f"Quarantine frame seq={r.seq} and check NTP on {r.device_id}.")
        lag_s = ref_ts_s - r.observed_ts_s
        if abs(lag_s) > self._max_ingestion_lag_s:
            detail = f"timestamp lag/skew {lag_s:.1f}s exceeds +/-{self._max_ingestion_lag_s:.1f}s SLA"
            return ("late", detail, f"Verify NTP clock offset and site gateway uplink backlog on {r.site_id}.")
        if r.value is None or not math.isfinite(r.value) or abs(r.value) > self._max_abs_value:
            return ("garbage", f"corrupted {r.metric_name}={r.value}", f"Clamp {r.metric_name} on {r.device_id}.")
        if r.metric_name in {"spindle_rpm", "coolant_pressure_bar", "power_kw", "cycle_time_s"} and r.value < 0:
            return ("garbage", f"negative {r.metric_name}={r.value}", f"Check polarity on {r.device_id}.")
        return None

    def _run_workflow(self, task: SiteWorkflowTask) -> WorkflowActionResult:
        try:
            res = self._workflow_fn(task)
        except Exception as exc:
            raise SiteOpsBackendError(f"Workflow triage failed for {task.task_id}: {exc}") from exc
        if not isinstance(res, WorkflowActionResult) or res.task_id != task.task_id:
            raise SiteOpsBackendError(f"Invalid WorkflowActionResult for {task.task_id}")
        if not res.approved_action.strip() or not res.escalate_to.strip() or not res.rationale.strip():
            raise SiteOpsBackendError(f"Workflow result for {task.task_id} has blank required fields")
        if not math.isfinite(res.latency_ms) or res.latency_ms <= 0:
            raise SiteOpsBackendError(f"Workflow latency_ms must be finite and > 0 for {task.task_id}")
        return res

    def evaluate(
        self, readings: Sequence[TelemetryReading], tasks: Sequence[SiteWorkflowTask] = (),
        reference_ts_s: float = 1_700_000_000.0,
    ) -> SiteOpsEvalSnapshot:
        """Validates telemetry batch under bounded queue, emits actionable alerts, and runs workflows."""
        if not readings or not math.isfinite(reference_ts_s) or reference_ts_s <= 0:
            raise SiteOpsConfigError("readings must not be empty and reference_ts_s must be finite and > 0")
        self._queue.clear()
        alerts: list[TelemetryAlert] = []
        counts = {"accepted": 0, "rejected": 0, "dropped": 0, "silent": 0, "late": 0, "garbage": 0}
        records: list[dict[str, object]] = []
        for r in readings:
            failure = self._classify_failure(r, reference_ts_s)
            if failure is not None:
                mode, detail, action = failure
                counts["rejected"] += 1
                counts[mode] += 1
                alerts.append(TelemetryAlert(r.device_id, mode, "critical", detail, action))
                records.append({"site": r.site_id, "dev": r.device_id, "seq": r.seq, "status": mode})
                continue
            if len(self._queue) == self._max_queue_size:
                counts["dropped"] += 1
                alerts.append(TelemetryAlert(
                    r.device_id, "queue_overflow", "warning",
                    f"Bounded queue full ({self._max_queue_size}); evicted oldest reading",
                    f"Flush downstream batch sink or scale worker concurrency on {r.site_id}.",
                ))
            self._queue.append(r)
            counts["accepted"] += 1
            records.append({"site": r.site_id, "dev": r.device_id, "seq": r.seq, "status": "ok"})
        seen: set[str] = set()
        wf_results: list[WorkflowActionResult] = []
        for task in tasks:
            if task.task_id in seen:
                raise SiteOpsConfigError(f"Duplicate task_id: {task.task_id}")
            seen.add(task.task_id)
            res = self._run_workflow(task)
            wf_results.append(res)
            records.append({"task": res.task_id, "action": res.approved_action, "owner": res.escalate_to})
        blob = json.dumps(sorted(records, key=lambda x: json.dumps(x, sort_keys=True)), sort_keys=True)
        return SiteOpsEvalSnapshot(
            len(readings), counts["accepted"], counts["rejected"], counts["dropped"], len(self._queue),
            self._max_queue_size, counts["silent"], counts["late"], counts["garbage"],
            tuple(alerts), tuple(wf_results), hashlib.sha256(blob.encode("utf-8")).hexdigest(),
        )


def evaluate_site_ops_failures() -> SiteOpsFailureComparison:
    """Runs 12 fixed silent/late/garbage/overflow failure cases before vs after gating."""
    t0 = 1_700_000_000.0
    warmup = TelemetryReading("s1", "cnc-00", 0, t0 - 1.0, "spindle_rpm", 3100.0, 2.0)
    specs: list[tuple[str, int, float, str, float | None, float]] = [
        ("cnc-01", 1, -2.0, "spindle_rpm", 3200.0, 45.0), ("cnc-02", 2, -1.0, "coolant_pressure_bar", 5.2, 120.0),
        ("cnc-03", 3, -1.0, "power_kw", 9.8, 300.0), ("lathe-01", 4, -35.0, "spindle_rpm", 2100.0, 2.0),
        ("lathe-02", 5, 40.0, "cycle_time_s", 18.0, 3.0), ("press-01", 6, -600.0, "ambient_temp_k", 295.0, 1.0),
        ("cnc-04", 7, -2.0, "power_kw", 11.4, -1.0), ("mill-01", 8, -1.0, "spindle_rpm", float("nan"), 2.0),
        ("mill-02", 9, -1.0, "power_kw", float("inf"), 2.0), ("mill-03", 10, -1.0, "spindle_rpm", -450.0, 2.0),
        ("mill-04", 11, -1.0, "coolant_pressure_bar", None, 2.0), ("weld-01", 12, -1.0, "power_kw", 4.5, 2.0),
    ]
    cases = [TelemetryReading("s1", d, i, t0 + dt, m, v, hb) for d, i, dt, m, v, hb in specs]
    baseline_handled = sum(1 for r in cases if r.value is None)
    gate = SiteOpsTelemetryGate(max_queue_size=1, max_heartbeat_silence_s=30.0, max_ingestion_lag_s=15.0)
    tasks = (SiteWorkflowTask("wf-1", "s1", "reporting", "Shift OEE variance report"),
             SiteWorkflowTask("wf-2", "s1", "supplier_followup", "Carbide tooling backorder"),
             SiteWorkflowTask("wf-3", "s1", "order_status", "Work order WO-409 release"))
    snap = gate.evaluate([warmup, *cases], tasks=tasks, reference_ts_s=t0)
    handled = snap.rejected_readings + snap.dropped_readings
    actionable = bool(snap.alerts) and all(bool(a.action_required.strip()) for a in snap.alerts)
    return SiteOpsFailureComparison(
        len(cases), baseline_handled, handled, round(handled / len(cases), 4), snap.dropped_readings, actionable
    )
