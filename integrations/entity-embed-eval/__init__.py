"""Adapter package joining llm-control-plane with entity-embed-eval's public CLI."""

from .adapter import (
    EmbedEvalBridgeError,
    EntityEmbedEvalClient,
    GroundedCaseResult,
    verify_cases_with_embed_eval,
)

__all__ = [
    "EmbedEvalBridgeError",
    "EntityEmbedEvalClient",
    "GroundedCaseResult",
    "verify_cases_with_embed_eval",
]
