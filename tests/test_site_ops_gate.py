"""Tests for bounded field-site telemetry validation and agentic workflow gating."""

from __future__ import annotations

import json

import pytest

from llm_control_plane import (
    SiteOpsBackendError,
    SiteOpsConfigError,
    SiteOpsTelemetryGate,
    SiteWorkflowTask,
    TelemetryReading,
    WorkflowActionResult,
    evaluate_site_ops_failures,
)
from llm_control_plane.cli import main as cli_main

T0 = 1_700_000_000.0


def test_1_normal_telemetry_ingest_and_workflow_routing():
    """1. Normal case: valid readings enter bounded queue and workflows route with owners."""
    gate = SiteOpsTelemetryGate(max_queue_size=8)
    readings = [
        TelemetryReading("site-uk", "cnc-01", 1, T0 - 2.0, "spindle_rpm", 3100.0, 1.5),
        TelemetryReading("site-uk", "mill-02", 2, T0 - 1.0, "power_kw", 14.2, 2.0),
    ]
    tasks = [
        SiteWorkflowTask("t1", "site-uk", "reporting", "Daily throughput digest"),
        SiteWorkflowTask("t2", "site-uk", "onboarding_playbook", "Connect OPC-UA bridge"),
    ]
    snap = gate.evaluate(readings, tasks=tasks, reference_ts_s=T0)
    assert snap.accepted_readings == 2 and snap.rejected_readings == 0 and snap.queued_depth == 2
    assert snap.alerts == () and [w.escalate_to for w in snap.workflow_results] == ["site-ops-lead", "fde-oncall"]


def test_2_empty_batch_and_blank_identifiers_rejected():
    """2. Empty input: empty batch, blank site/device IDs, or missing callable fail fast."""
    with pytest.raises(SiteOpsConfigError, match="readings"):
        SiteOpsTelemetryGate().evaluate([], reference_ts_s=T0)
    with pytest.raises(SiteOpsConfigError, match="site_id"):
        TelemetryReading("  ", "cnc-01", 1, T0, "power_kw", 5.0, 1.0)
    with pytest.raises(SiteOpsConfigError, match="workflow_fn"):
        SiteOpsTelemetryGate(workflow_fn=None)  # type: ignore[arg-type]


def test_3_silent_late_and_garbage_telemetry_raise_actionable_alerts():
    """3. Malformed/stale input: silent, late, and garbage frames emit actionable alerts."""
    readings = [
        TelemetryReading("s1", "cnc-silent", 1, T0 - 1.0, "spindle_rpm", 2200.0, 45.0),
        TelemetryReading("s1", "lathe-late", 2, T0 - 25.0, "spindle_rpm", 1800.0, 2.0),
        TelemetryReading("s1", "mill-nan", 3, T0 - 1.0, "spindle_rpm", float("nan"), 2.0),
        TelemetryReading("s1", "mill-neg", 4, T0 - 1.0, "coolant_pressure_bar", -2.5, 2.0),
    ]
    gate = SiteOpsTelemetryGate(max_heartbeat_silence_s=30.0, max_ingestion_lag_s=15.0)
    snap = gate.evaluate(readings, reference_ts_s=T0)
    assert snap.accepted_readings == 0 and snap.rejected_readings == 4
    assert snap.silent_count == 1 and snap.late_count == 1 and snap.garbage_count == 2
    assert all(a.action_required.strip() for a in snap.alerts)
    assert "PLC link" in snap.alerts[0].action_required and "NTP" in snap.alerts[1].action_required


def test_4_bounded_queue_enforces_limit_and_reports_overflow():
    """4. Boundary value: bounded queue evicts oldest on saturation and emits overflow alert."""
    batch = [TelemetryReading("s1", f"cnc-{i}", i, T0 - 1.0, "power_kw", 3.0 + i, 1.0) for i in range(5)]
    snap = SiteOpsTelemetryGate(max_queue_size=2).evaluate(batch, reference_ts_s=T0)
    assert snap.queued_depth == 2 and snap.max_queue_size == 2 and snap.dropped_readings == 3
    assert len([a for a in snap.alerts if a.failure_mode == "queue_overflow"]) == 3


def test_5_workflow_backend_timeout_and_malformed_output_fail_loudly():
    """5. Dependency failure: external workflow timeout or blank output raises SiteOpsBackendError."""
    reading = [TelemetryReading("s1", "cnc-01", 1, T0 - 1.0, "power_kw", 8.0, 1.0)]
    task = [SiteWorkflowTask("w1", "s1", "supplier_followup", "Tooling lead time")]
    def down(_t: SiteWorkflowTask) -> WorkflowActionResult:
        raise TimeoutError("erp gateway timed out")

    def blank(t: SiteWorkflowTask) -> WorkflowActionResult:
        return WorkflowActionResult(t.task_id, t.category, "  ", "ops", "reason", 10.0)
    with pytest.raises(SiteOpsBackendError, match="erp gateway timed out"):
        SiteOpsTelemetryGate(workflow_fn=down).evaluate(reading, tasks=task, reference_ts_s=T0)
    with pytest.raises(SiteOpsBackendError, match="blank required fields"):
        SiteOpsTelemetryGate(workflow_fn=blank).evaluate(reading, tasks=task, reference_ts_s=T0)


def test_6_invariant_accounting_and_order_invariant_digest():
    """6. Invariant: accepted + rejected == total, queued <= cap, and digest is order-invariant."""
    r1 = TelemetryReading("s1", "cnc-1", 1, T0 - 1.0, "spindle_rpm", 2000.0, 1.0)
    r2 = TelemetryReading("s1", "cnc-2", 2, T0 - 1.0, "spindle_rpm", float("inf"), 1.0)
    gate = SiteOpsTelemetryGate(max_queue_size=4)
    s_ab, s_ba = gate.evaluate([r1, r2], reference_ts_s=T0), gate.evaluate([r2, r1], reference_ts_s=T0)
    assert s_ab.accepted_readings + s_ab.rejected_readings == s_ab.total_readings == 2
    assert s_ab.queued_depth <= s_ab.max_queue_size and s_ab.audit_digest == s_ba.audit_digest


def test_7_benchmark_12_cases_and_cli_site_ops_eval(capsys):
    """7. Benchmark: measures 12 failure cases before/after and CLI site-ops-eval exits 0."""
    comp = evaluate_site_ops_failures()
    assert comp.total_cases == 12 and comp.baseline_handled == 1 and comp.gated_handled == 12
    assert comp.handled_rate == 1.0 and comp.all_alerts_actionable is True
    assert cli_main(["site-ops-eval"]) == 0
    assert json.loads(capsys.readouterr().out)["gated_handled"] == 12
