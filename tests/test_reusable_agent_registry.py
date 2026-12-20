"""Tests for llm_control_plane.reusable_agent_registry."""

from __future__ import annotations

import pytest

from llm_control_plane.reusable_agent_registry import (
    AgentRegistryError,
    AgentTemplate,
    DeploymentSpec,
    ReusableAgentRegistry,
    evaluate_deployment_suite,
)


def _registry() -> ReusableAgentRegistry:
    reg = ReusableAgentRegistry()
    reg.register(
        AgentTemplate(
            agent_id="intake-agent",
            version="1.0.0",
            required_integrations=("crm", "email"),
            required_controls=("pii_redaction", "audit_chain"),
            min_eval_score=0.85,
            max_p95_latency_ms=400.0,
        )
    )
    return reg


def test_normal_reusable_deployment_approved() -> None:
    reg = _registry()
    spec = DeploymentSpec(
        "dep-01", "client-a", "intake-agent", "1.0.0",
        ("crm", "email"), ("pii_redaction", "audit_chain"), 0.91, 210.0,
    )
    rep = reg.evaluate_deployment(spec, integration_probe=lambda _name: True)
    assert rep.approved is True
    assert rep.template_ref == "intake-agent@1.0.0"
    assert rep.blocked_reasons == ()
    assert len(rep.checksum) == 16


def test_empty_input_rejected() -> None:
    reg = _registry()
    with pytest.raises(AgentRegistryError) as exc1:
        reg.register(AgentTemplate(" ", "1.0.0", ()))
    assert exc1.value.code == "EMPTY_INPUT"
    with pytest.raises(AgentRegistryError) as exc2:
        reg.evaluate_deployment(
            DeploymentSpec(" ", "client-a", "intake-agent", "1.0.0", (), (), 0.9, 100.0)
        )
    assert exc2.value.code == "EMPTY_INPUT"


def test_malformed_template_and_duplicate_rejected() -> None:
    reg = _registry()
    with pytest.raises(AgentRegistryError) as exc1:
        reg.register(AgentTemplate("intake-agent", "1.0.0", ("crm",)))
    assert exc1.value.code == "MALFORMED_INPUT"
    with pytest.raises(AgentRegistryError) as exc2:
        reg.evaluate_deployment(
            DeploymentSpec("dep-x", "client-a", "unknown", "9.9.9", (), (), 0.9, 100.0)
        )
    assert exc2.value.code == "MALFORMED_INPUT"
    with pytest.raises(AgentRegistryError) as exc3:
        reg.evaluate_deployment(
            DeploymentSpec("dep-y", "client-a", "intake-agent", "1.0.0", (), (), 1.2, 100.0)
        )
    assert exc3.value.code == "MALFORMED_INPUT"


def test_boundary_eval_and_latency_thresholds() -> None:
    reg = _registry()
    exact = DeploymentSpec(
        "dep-b1", "client-a", "intake-agent", "1.0.0",
        ("crm", "email"), ("pii_redaction", "audit_chain"), 0.85, 400.0,
    )
    assert reg.evaluate_deployment(exact).approved is True

    over = DeploymentSpec(
        "dep-b2", "client-a", "intake-agent", "1.0.0",
        ("crm", "email"), ("pii_redaction", "audit_chain"), 0.84, 400.1,
    )
    rep = reg.evaluate_deployment(over)
    assert rep.approved is False
    assert any(r.startswith("EVAL_BELOW_THRESHOLD:") for r in rep.blocked_reasons)
    assert any(r.startswith("LATENCY_SLA_BREACH:") for r in rep.blocked_reasons)


def test_dependency_probe_failure_and_unhealthy_integration() -> None:
    reg = _registry()
    spec = DeploymentSpec(
        "dep-p1", "client-a", "intake-agent", "1.0.0",
        ("crm", "email"), ("pii_redaction", "audit_chain"), 0.92, 150.0,
    )
    unhealthy = reg.evaluate_deployment(spec, integration_probe=lambda name: name != "email")
    assert unhealthy.approved is False
    assert "INTEGRATION_UNHEALTHY:email" in unhealthy.blocked_reasons

    def boom(_name: str) -> bool:
        raise TimeoutError("probe timeout")

    with pytest.raises(AgentRegistryError) as exc:
        reg.evaluate_deployment(spec, integration_probe=boom)
    assert exc.value.code == "PROBE_FAILED"


def test_property_order_independent_checksum_and_missing_guards() -> None:
    reg = _registry()
    a = reg.evaluate_deployment(
        DeploymentSpec(
            "dep-c", "client-a", "intake-agent", "1.0.0",
            ("crm", "email"), ("audit_chain", "pii_redaction"), 0.9, 100.0,
        )
    )
    b = reg.evaluate_deployment(
        DeploymentSpec(
            "dep-c", "client-a", "intake-agent", "1.0.0",
            ("email", "crm"), ("pii_redaction", "audit_chain"), 0.9, 100.0,
        )
    )
    assert a.checksum == b.checksum
    summary = evaluate_deployment_suite()
    assert summary["total_cases"] == 12
    assert summary["registry_passed"] == 12
    assert summary["naive_baseline_passed"] == 2
