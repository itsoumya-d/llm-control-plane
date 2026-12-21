"""Public HTTP integration bridging llm-control-plane with document-control-api."""

from .adapter import (
    DocControlBridgeError,
    DocumentControlClient,
    GroundedAnswerReport,
    evaluate_doc_rag_suite,
    verify_grounded_answer,
)

__all__ = [
    "DocControlBridgeError",
    "DocumentControlClient",
    "GroundedAnswerReport",
    "evaluate_doc_rag_suite",
    "verify_grounded_answer",
]
