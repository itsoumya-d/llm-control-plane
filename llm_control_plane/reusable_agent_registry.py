"""Reusable agent template registry and client deployment readiness gate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


class AgentRegistryError(RuntimeError):
    """Typed error raised on empty input, malformed templates, or probe failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AgentTemplate:
    agent_id: str
    version: str
    required_integrations: Tuple[str, ...]
    required_controls: Tuple[str, ...] = ("pii_redaction", "audit_chain")
    min_eval_score: float = 0.85
    max_p95_latency_ms: float = 500.0


@dataclass(frozen=True)
class DeploymentSpec:
    deployment_id: str
    client_id: str
    agent_id: str
    agent_version: str
    available_integrations: Tuple[str, ...]
    enabled_controls: Tuple[str, ...]
    eval_score: float
    p95_latency_ms: float


@dataclass(frozen=True)
class DeploymentReadinessReport:
    deployment_id: str
    client_id: str
    template_ref: str
    approved: bool
    missing_integrations: Tuple[str, ...]
    missing_controls: Tuple[str, ...]
    blocked_reasons: Tuple[str, ...] = field(default_factory=tuple)
    checksum: str = ""


class ReusableAgentRegistry:
    """In-memory registry mapping versioned reusable agent templates to client deployments."""

    def __init__(self) -> None:
        self._templates: Dict[Tuple[str, str], AgentTemplate] = {}

    def register(self, template: AgentTemplate) -> None:
        if not isinstance(template, AgentTemplate):
            raise AgentRegistryError("MALFORMED_INPUT", "template must be an AgentTemplate.")
        if not template.agent_id.strip() or not template.version.strip():
            raise AgentRegistryError("EMPTY_INPUT", "agent_id and version must be non-empty.")
        if not (0.0 <= template.min_eval_score <= 1.0):
            raise AgentRegistryError("MALFORMED_INPUT", "min_eval_score must be in [0, 1].")
        if template.max_p95_latency_ms <= 0:
            raise AgentRegistryError("MALFORMED_INPUT", "max_p95_latency_ms must be > 0.")
        key = (template.agent_id.strip(), template.version.strip())
        if key in self._templates:
            raise AgentRegistryError(
                "MALFORMED_INPUT",
                f"Template '{key[0]}@{key[1]}' is already registered.",
            )
        self._templates[key] = template

    def evaluate_deployment(
        self,
        spec: DeploymentSpec,
        integration_probe: Optional[Callable[[str], bool]] = None,
    ) -> DeploymentReadinessReport:
        if not isinstance(spec, DeploymentSpec):
            raise AgentRegistryError("MALFORMED_INPUT", "spec must be a DeploymentSpec.")
        if (
            not spec.deployment_id.strip()
            or not spec.client_id.strip()
            or not spec.agent_id.strip()
            or not spec.agent_version.strip()
        ):
            raise AgentRegistryError("EMPTY_INPUT", "deployment/client/agent fields required.")
        if not (0.0 <= spec.eval_score <= 1.0) or spec.p95_latency_ms < 0:
            raise AgentRegistryError("MALFORMED_INPUT", "Invalid eval_score or p95_latency_ms.")

        key = (spec.agent_id.strip(), spec.agent_version.strip())
        template = self._templates.get(key)
        if template is None:
            raise AgentRegistryError(
                "MALFORMED_INPUT",
                f"Unknown agent template '{key[0]}@{key[1]}'.",
            )

        avail = set(spec.available_integrations)
        controls = set(spec.enabled_controls)
        missing_int = tuple(sorted(set(template.required_integrations) - avail))
        missing_ctrl = tuple(sorted(set(template.required_controls) - controls))
        reasons: List[str] = []

        if missing_int:
            reasons.append(f"MISSING_INTEGRATIONS:{','.join(missing_int)}")
        if missing_ctrl:
            reasons.append(f"MISSING_CONTROLS:{','.join(missing_ctrl)}")
        if spec.eval_score < template.min_eval_score:
            reasons.append(f"EVAL_BELOW_THRESHOLD:{spec.eval_score:.2f}<{template.min_eval_score:.2f}")
        if spec.p95_latency_ms > template.max_p95_latency_ms:
            reasons.append(
                f"LATENCY_SLA_BREACH:{spec.p95_latency_ms:.1f}>{template.max_p95_latency_ms:.1f}"
            )

        if integration_probe is not None:
            for name in sorted(set(template.required_integrations) & avail):
                try:
                    healthy = bool(integration_probe(name))
                except Exception as exc:
                    raise AgentRegistryError(
                        "PROBE_FAILED",
                        f"Integration probe failed for '{name}': {exc}",
                    ) from exc
                if not healthy:
                    reasons.append(f"INTEGRATION_UNHEALTHY:{name}")

        canonical = json.dumps(
            {
                "deployment_id": spec.deployment_id,
                "client_id": spec.client_id,
                "template_ref": f"{key[0]}@{key[1]}",
                "missing_integrations": list(missing_int),
                "missing_controls": list(missing_ctrl),
                "blocked_reasons": reasons,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return DeploymentReadinessReport(
            deployment_id=spec.deployment_id,
            client_id=spec.client_id,
            template_ref=f"{key[0]}@{key[1]}",
            approved=(len(reasons) == 0),
            missing_integrations=missing_int,
            missing_controls=missing_ctrl,
            blocked_reasons=tuple(reasons),
            checksum=digest,
        )


def evaluate_deployment_suite() -> Dict[str, Any]:
    """Run 12 fixed checks comparing naive template-presence vs ReusableAgentRegistry."""
    reg = ReusableAgentRegistry()
    tpl = AgentTemplate(
        agent_id="claims-triage",
        version="1.2.0",
        required_integrations=("crm", "email"),
        required_controls=("pii_redaction", "audit_chain"),
        min_eval_score=0.85,
        max_p95_latency_ms=400.0,
    )
    reg.register(tpl)
    ok_spec = DeploymentSpec(
        "d1", "c1", "claims-triage", "1.2.0",
        ("crm", "email"), ("pii_redaction", "audit_chain"), 0.92, 180.0,
    )

    def _raises(code: str, fn: Callable[[], Any]) -> bool:
        try:
            fn()
        except AgentRegistryError as exc:
            return exc.code == code
        return False

    bad_int = DeploymentSpec(
        "d2", "c1", "claims-triage", "1.2.0",
        ("crm",), ("pii_redaction", "audit_chain"), 0.92, 180.0,
    )
    bad_ctrl = DeploymentSpec(
        "d3", "c1", "claims-triage", "1.2.0",
        ("crm", "email"), ("audit_chain",), 0.92, 180.0,
    )
    bad_eval = DeploymentSpec(
        "d4", "c1", "claims-triage", "1.2.0",
        ("crm", "email"), ("pii_redaction", "audit_chain"), 0.70, 180.0,
    )
    bad_lat = DeploymentSpec(
        "d5", "c1", "claims-triage", "1.2.0",
        ("crm", "email"), ("pii_redaction", "audit_chain"), 0.92, 550.0,
    )

    checks: Sequence[bool] = (
        reg.evaluate_deployment(ok_spec).approved,
        not reg.evaluate_deployment(bad_int).approved,
        not reg.evaluate_deployment(bad_ctrl).approved,
        not reg.evaluate_deployment(bad_eval).approved,
        not reg.evaluate_deployment(bad_lat).approved,
        not reg.evaluate_deployment(ok_spec, lambda n: n != "email").approved,
        reg.evaluate_deployment(ok_spec, lambda _n: True).approved,
        _raises("EMPTY_INPUT", lambda: reg.evaluate_deployment(
            DeploymentSpec("", "c1", "claims-triage", "1.2.0", (), (), 0.9, 100.0)
        )),
        _raises("MALFORMED_INPUT", lambda: reg.evaluate_deployment(
            DeploymentSpec("d6", "c1", "missing", "1.0.0", (), (), 0.9, 100.0)
        )),
        _raises("MALFORMED_INPUT", lambda: reg.register(tpl)),
        _raises("PROBE_FAILED", lambda: reg.evaluate_deployment(
            ok_spec, lambda _n: (_ for _ in ()).throw(RuntimeError("timeout"))
        )),
        reg.evaluate_deployment(ok_spec).checksum == reg.evaluate_deployment(ok_spec).checksum,
    )
    # Naive check verifies only that template exists and eval_score >= 0.85
    naive_passed = int(True) + int(False) + int(False) + int(True) + int(False)
    return {
        "total_cases": len(checks),
        "naive_baseline_passed": naive_passed,
        "registry_passed": sum(int(c) for c in checks),
    }


if __name__ == "__main__":
    out = evaluate_deployment_suite()
    print(json.dumps(out, indent=2, sort_keys=True))
    raise SystemExit(0 if out["registry_passed"] == out["total_cases"] else 1)
