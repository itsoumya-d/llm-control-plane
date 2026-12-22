"""Tests for enterprise AI Control Tower policy enforcement and FinOps rollups."""

from __future__ import annotations

from llm_control_plane.ai_control_tower_policy import (
    AgentActionRequest,
    ControlTowerPolicy,
    RegisteredAIAsset,
    evaluate_action,
    evaluate_portfolio_batch,
)

POLICY = ControlTowerPolicy(
    policy_version="ct-2026.12",
    approved_runtimes=frozenset({"bedrock-agentcore", "gcp-agent-runtime", "self-hosted"}),
    approved_models=frozenset({"claude-sonnet-4", "gemini-2.5-pro", "gpt-4.1"}),
    restricted_tools=frozenset({"payments_api", "customer_refund"}),
    high_risk_approval_threshold_micros=100_000,
)


def _asset(**overrides: object) -> RegisteredAIAsset:
    base = dict(
        asset_id="agent-claims-01",
        business_owner="claims-ops-lead",
        cost_center="CC-CLAIMS",
        lifecycle="live",
        risk_tier="medium",
        runtime_id="bedrock-agentcore",
        model_id="claude-sonnet-4",
        permitted_tools=("kb_search", "payments_api"),
        monthly_budget_micros=1_000_000,
    )
    base.update(overrides)
    return RegisteredAIAsset(**base)  # type: ignore[arg-type]


def test_compliant_action_allowed_with_deterministic_digest() -> None:
    asset = _asset()
    req = AgentActionRequest(
        asset_id="agent-claims-01",
        requested_tool="kb_search",
        requested_runtime="bedrock-agentcore",
        requested_model="claude-sonnet-4",
        estimated_cost_micros=50_000,
        current_month_spend_micros=200_000,
        trace_id="tr-001",
    )
    d1 = evaluate_action(asset, req, POLICY)
    d2 = evaluate_action(asset, req, POLICY)
    assert d1.decision == "ALLOW"
    assert d1.reasons == ("policy_compliant",)
    assert d1.projected_spend_micros == 250_000
    assert d1.budget_remaining_micros == 750_000
    assert d1.decision_digest == d2.decision_digest
    assert len(d1.decision_digest) == 64


def test_restricted_tool_and_high_risk_require_named_human_approval() -> None:
    asset = _asset(risk_tier="high")
    req_unapproved = AgentActionRequest(
        asset_id="agent-claims-01",
        requested_tool="payments_api",
        requested_runtime="bedrock-agentcore",
        requested_model="claude-sonnet-4",
        estimated_cost_micros=150_000,
        current_month_spend_micros=100_000,
        human_approved=True,
        approver_id="   ",
        trace_id="tr-002",
    )
    d_wait = evaluate_action(asset, req_unapproved, POLICY)
    assert d_wait.decision == "REQUIRE_HUMAN_APPROVAL"
    assert "restricted_tool:payments_api" in d_wait.reasons
    assert "high_risk_spend_threshold" in d_wait.reasons

    req_approved = AgentActionRequest(
        asset_id="agent-claims-01",
        requested_tool="payments_api",
        requested_runtime="bedrock-agentcore",
        requested_model="claude-sonnet-4",
        estimated_cost_micros=150_000,
        current_month_spend_micros=100_000,
        human_approved=True,
        approver_id="risk-owner-01",
        trace_id="tr-003",
    )
    d_ok = evaluate_action(asset, req_approved, POLICY)
    assert d_ok.decision == "ALLOW"


def test_governance_and_budget_violations_deny() -> None:
    bad_asset = _asset(
        business_owner="",
        cost_center="",
        lifecycle="bad_state",
        risk_tier="extreme",
        monthly_budget_micros=-5,
    )
    req = AgentActionRequest(
        asset_id="other-agent",
        requested_tool="shell_exec",
        requested_runtime="shadow-runtime",
        requested_model="shadow-llm",
        estimated_cost_micros=-10,
        current_month_spend_micros=-1,
        trace_id="tr-004",
    )
    d = evaluate_action(bad_asset, req, POLICY)
    assert d.decision == "DENY"
    reasons = set(d.reasons)
    assert {
        "asset_id_mismatch",
        "missing_business_owner",
        "missing_cost_center",
        "invalid_lifecycle:bad_state",
        "invalid_risk_tier:extreme",
        "negative_cost_amount",
        "negative_budget_amount",
        "unapproved_runtime:shadow-runtime",
        "unapproved_model:shadow-llm",
        "tool_out_of_scope:shell_exec",
    }.issubset(reasons)

    # Inactive lifecycle, runtime/model drift, and budget breach
    drift_asset = _asset(lifecycle="draft")
    drift_req = AgentActionRequest(
        asset_id="agent-claims-01",
        requested_tool="kb_search",
        requested_runtime="gcp-agent-runtime",
        requested_model="gpt-4.1",
        estimated_cost_micros=500_000,
        current_month_spend_micros=600_000,
        trace_id="tr-005",
    )
    d2 = evaluate_action(drift_asset, drift_req, POLICY)
    assert d2.decision == "DENY"
    assert "inactive_lifecycle:draft" in d2.reasons
    assert "runtime_drift_from_registry" in d2.reasons
    assert "model_drift_from_registry" in d2.reasons
    assert "monthly_budget_exceeded" in d2.reasons


def test_portfolio_batch_rollups_and_unregistered_asset() -> None:
    assets = [_asset(monthly_budget_micros=1_000_000)]
    requests = [
        AgentActionRequest(
            asset_id="agent-claims-01",
            requested_tool="kb_search",
            requested_runtime="bedrock-agentcore",
            requested_model="claude-sonnet-4",
            estimated_cost_micros=250_000,
            current_month_spend_micros=0,
            trace_id="tr-a",
        ),
        AgentActionRequest(
            asset_id="agent-claims-01",
            requested_tool="payments_api",
            requested_runtime="bedrock-agentcore",
            requested_model="claude-sonnet-4",
            estimated_cost_micros=100_000,
            current_month_spend_micros=250_000,
            trace_id="tr-b",
        ),
        AgentActionRequest(
            asset_id="agent-claims-01",
            requested_tool="shell_exec",
            requested_runtime="bedrock-agentcore",
            requested_model="claude-sonnet-4",
            estimated_cost_micros=10_000,
            current_month_spend_micros=250_000,
            trace_id="tr-c",
        ),
        AgentActionRequest(
            asset_id="shadow-agent-99",
            requested_tool="kb_search",
            requested_runtime="bedrock-agentcore",
            requested_model="claude-sonnet-4",
            estimated_cost_micros=10_000,
            current_month_spend_micros=0,
            trace_id="tr-d",
        ),
    ]
    report = evaluate_portfolio_batch(assets, requests, POLICY)
    assert len(report.decisions) == 4
    assert len(report.report_digest) == 64

    by_cc = {r.cost_center: r for r in report.cost_center_rollups}
    assert by_cc["CC-CLAIMS"].allowed_count == 1
    assert by_cc["CC-CLAIMS"].approval_required_count == 1
    assert by_cc["CC-CLAIMS"].denied_count == 1
    assert by_cc["CC-CLAIMS"].committed_spend_micros == 250_000
    assert by_cc["CC-CLAIMS"].utilization_bps == 2500
    assert by_cc["UNASSIGNED"].denied_count == 1
    assert by_cc["UNASSIGNED"].utilization_bps == 0
