"""Enterprise AI Control Tower policy, runtime governance, and FinOps metering.

Implements vendor-agnostic asset ownership and lifecycle checks, approved
runtime/model allowlists, scoped agent-tool authorization with explicit human
approval gates, exact integer micro-USD budget/showback/chargeback accounting,
and deterministic SHA-256 evidence digests for federated AI delivery.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Sequence

_VALID_LIFECYCLES = frozenset({"draft", "pilot", "live", "deprecated", "retired"})
_ACTIVE_LIFECYCLES = frozenset({"pilot", "live"})
_VALID_RISK_TIERS = frozenset({"low", "medium", "high", "critical"})
_HIGH_RISK_TIERS = frozenset({"high", "critical"})


@dataclass(frozen=True)
class RegisteredAIAsset:
    """Inventory record tying an AI application or agent to ownership and bounds."""

    asset_id: str
    business_owner: str
    cost_center: str
    lifecycle: str
    risk_tier: str
    runtime_id: str
    model_id: str
    permitted_tools: tuple[str, ...]
    monthly_budget_micros: int


@dataclass(frozen=True)
class ControlTowerPolicy:
    """Central enterprise guardrails enforced across federated agent runtimes."""

    policy_version: str
    approved_runtimes: frozenset[str]
    approved_models: frozenset[str]
    restricted_tools: frozenset[str]
    high_risk_approval_threshold_micros: int = 0


@dataclass(frozen=True)
class AgentActionRequest:
    """Proposed runtime invocation submitted for pre-flight control evaluation."""

    asset_id: str
    requested_tool: str
    requested_runtime: str
    requested_model: str
    estimated_cost_micros: int
    current_month_spend_micros: int
    human_approved: bool = False
    approver_id: str | None = None
    trace_id: str = ""


@dataclass(frozen=True)
class PolicyDecision:
    """Auditable enforcement outcome for a single agent invocation."""

    asset_id: str
    trace_id: str
    decision: str
    reasons: tuple[str, ...]
    projected_spend_micros: int
    budget_remaining_micros: int
    decision_digest: str


@dataclass(frozen=True)
class CostCenterRollup:
    """Showback/chargeback ledger summary for one cost center."""

    cost_center: str
    allowed_count: int
    approval_required_count: int
    denied_count: int
    committed_spend_micros: int
    budget_micros: int
    utilization_bps: int


@dataclass(frozen=True)
class PortfolioEvaluationReport:
    """Consolidated runtime governance and FinOps rollup across a batch."""

    policy_version: str
    decisions: tuple[PolicyDecision, ...]
    cost_center_rollups: tuple[CostCenterRollup, ...] = field(default_factory=tuple)
    report_digest: str = ""


def _sha256_json(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def evaluate_action(
    asset: RegisteredAIAsset,
    request: AgentActionRequest,
    policy: ControlTowerPolicy,
) -> PolicyDecision:
    """Evaluate an agent runtime invocation against central governance guardrails."""
    deny_reasons: list[str] = []
    approval_reasons: list[str] = []

    if request.asset_id != asset.asset_id:
        deny_reasons.append("asset_id_mismatch")
    if not asset.business_owner.strip():
        deny_reasons.append("missing_business_owner")
    if not asset.cost_center.strip():
        deny_reasons.append("missing_cost_center")
    if asset.lifecycle not in _VALID_LIFECYCLES:
        deny_reasons.append(f"invalid_lifecycle:{asset.lifecycle}")
    elif asset.lifecycle not in _ACTIVE_LIFECYCLES:
        deny_reasons.append(f"inactive_lifecycle:{asset.lifecycle}")
    if asset.risk_tier not in _VALID_RISK_TIERS:
        deny_reasons.append(f"invalid_risk_tier:{asset.risk_tier}")
    if request.estimated_cost_micros < 0 or request.current_month_spend_micros < 0:
        deny_reasons.append("negative_cost_amount")
    if asset.monthly_budget_micros < 0:
        deny_reasons.append("negative_budget_amount")

    if request.requested_runtime not in policy.approved_runtimes:
        deny_reasons.append(f"unapproved_runtime:{request.requested_runtime}")
    elif request.requested_runtime != asset.runtime_id:
        deny_reasons.append("runtime_drift_from_registry")

    if request.requested_model not in policy.approved_models:
        deny_reasons.append(f"unapproved_model:{request.requested_model}")
    elif request.requested_model != asset.model_id:
        deny_reasons.append("model_drift_from_registry")

    if request.requested_tool not in asset.permitted_tools:
        deny_reasons.append(f"tool_out_of_scope:{request.requested_tool}")

    projected_spend = request.current_month_spend_micros + max(0, request.estimated_cost_micros)
    remaining = asset.monthly_budget_micros - projected_spend
    if projected_spend > asset.monthly_budget_micros:
        deny_reasons.append("monthly_budget_exceeded")

    needs_approval = False
    if request.requested_tool in policy.restricted_tools:
        needs_approval = True
        approval_reasons.append(f"restricted_tool:{request.requested_tool}")
    if (
        asset.risk_tier in _HIGH_RISK_TIERS
        and request.estimated_cost_micros > policy.high_risk_approval_threshold_micros
    ):
        needs_approval = True
        approval_reasons.append("high_risk_spend_threshold")

    valid_approval = request.human_approved and bool(request.approver_id and request.approver_id.strip())
    if deny_reasons:
        decision = "DENY"
        reasons = tuple(deny_reasons)
    elif needs_approval and not valid_approval:
        decision = "REQUIRE_HUMAN_APPROVAL"
        reasons = tuple(approval_reasons)
    else:
        decision = "ALLOW"
        reasons = tuple(approval_reasons) if needs_approval else ("policy_compliant",)

    digest = _sha256_json(
        {
            "policy_version": policy.policy_version,
            "asset_id": asset.asset_id,
            "trace_id": request.trace_id,
            "requested_tool": request.requested_tool,
            "requested_runtime": request.requested_runtime,
            "requested_model": request.requested_model,
            "estimated_cost_micros": request.estimated_cost_micros,
            "projected_spend_micros": projected_spend,
            "human_approved": valid_approval,
            "approver_id": request.approver_id if valid_approval else None,
            "decision": decision,
            "reasons": list(reasons),
        }
    )

    return PolicyDecision(
        asset_id=asset.asset_id,
        trace_id=request.trace_id,
        decision=decision,
        reasons=reasons,
        projected_spend_micros=projected_spend,
        budget_remaining_micros=remaining,
        decision_digest=digest,
    )


def evaluate_portfolio_batch(
    assets: Sequence[RegisteredAIAsset],
    requests: Sequence[AgentActionRequest],
    policy: ControlTowerPolicy,
) -> PortfolioEvaluationReport:
    """Evaluate a batch of agent requests and build FinOps cost-center rollups."""
    registry = {a.asset_id: a for a in assets}
    decisions: list[PolicyDecision] = []
    stats: dict[str, dict[str, int]] = {}
    budget_by_cc: dict[str, int] = {}

    for asset in assets:
        budget_by_cc[asset.cost_center] = budget_by_cc.get(asset.cost_center, 0) + max(
            0, asset.monthly_budget_micros
        )
        stats.setdefault(
            asset.cost_center,
            {"allowed": 0, "approval": 0, "denied": 0, "spend": 0},
        )

    for req in requests:
        asset = registry.get(req.asset_id)
        if asset is None:
            digest = _sha256_json(
                {
                    "policy_version": policy.policy_version,
                    "asset_id": req.asset_id,
                    "trace_id": req.trace_id,
                    "decision": "DENY",
                    "reasons": ["unregistered_asset"],
                }
            )
            decisions.append(
                PolicyDecision(
                    asset_id=req.asset_id,
                    trace_id=req.trace_id,
                    decision="DENY",
                    reasons=("unregistered_asset",),
                    projected_spend_micros=0,
                    budget_remaining_micros=0,
                    decision_digest=digest,
                )
            )
            bucket = stats.setdefault(
                "UNASSIGNED",
                {"allowed": 0, "approval": 0, "denied": 0, "spend": 0},
            )
            bucket["denied"] += 1
            budget_by_cc.setdefault("UNASSIGNED", 0)
            continue

        result = evaluate_action(asset, req, policy)
        decisions.append(result)
        bucket = stats[asset.cost_center]
        if result.decision == "ALLOW":
            bucket["allowed"] += 1
            bucket["spend"] += max(0, req.estimated_cost_micros)
        elif result.decision == "REQUIRE_HUMAN_APPROVAL":
            bucket["approval"] += 1
        else:
            bucket["denied"] += 1

    rollups: list[CostCenterRollup] = []
    for cc in sorted(stats):
        b = stats[cc]
        budget = budget_by_cc.get(cc, 0)
        util_bps = (b["spend"] * 10_000 // budget) if budget > 0 else 0
        rollups.append(
            CostCenterRollup(
                cost_center=cc,
                allowed_count=b["allowed"],
                approval_required_count=b["approval"],
                denied_count=b["denied"],
                committed_spend_micros=b["spend"],
                budget_micros=budget,
                utilization_bps=util_bps,
            )
        )

    report_digest = _sha256_json(
        {
            "policy_version": policy.policy_version,
            "decision_digests": [d.decision_digest for d in decisions],
            "cost_centers": [r.cost_center for r in rollups],
        }
    )

    return PortfolioEvaluationReport(
        policy_version=policy.policy_version,
        decisions=tuple(decisions),
        cost_center_rollups=tuple(rollups),
        report_digest=report_digest,
    )
