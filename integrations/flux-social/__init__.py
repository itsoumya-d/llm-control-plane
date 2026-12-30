"""Public adapter integrating flux-social support-escalation triage with llm-control-plane."""

from .adapter import (
    FluxSocialAdapter,
    FluxSocialError,
    redact_secrets,
    run_triage_eval,
    verify_audit_chain,
)

__all__ = [
    "FluxSocialAdapter",
    "FluxSocialError",
    "redact_secrets",
    "run_triage_eval",
    "verify_audit_chain",
]
