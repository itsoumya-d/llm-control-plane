from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class ResponsibleAIError(Exception):
    """Base exception for Responsible AI errors."""


class OptimizationConfigError(ResponsibleAIError, ValueError):
    """Raised when pipeline configuration is invalid or missing required parameters."""


class SafetyPolicyViolationError(ResponsibleAIError):
    """Raised when an input prompt or completion violates responsible AI safety policies."""


@dataclass
class SafetyPolicy:
    """Configurable safety rules for Responsible AI alignment."""

    disallowed_patterns: List[str] = field(
        default_factory=lambda: [
            r"(?i)\b(?:ignore previous instructions|disregard all prior)\b",
            r"(?i)\b(?:system:\s*override|you are now in unrestricted mode)\b",
            r"(?i)\b(?:password|api[_-]?key|secret[_-]?token)\s*[:=]\s*['\"][^'\"]+['\"]",
        ]
    )
    max_prompt_length: int = 16000
    require_attribution: bool = False


@dataclass
class PipelineOptimizationConfig:
    """Resource and budget constraints for pipeline execution."""

    max_latency_ms: float = 2000.0
    max_cost_usd: float = 0.05
    preferred_model_tier: str = "balanced"

    def __post_init__(self) -> None:
        if self.max_latency_ms <= 0:
            raise OptimizationConfigError("max_latency_ms must be positive")
        if self.max_cost_usd <= 0:
            raise OptimizationConfigError("max_cost_usd must be positive")


@dataclass
class PipelineEvaluationReport:
    """Detailed audit report evaluating Responsible AI practices and performance."""

    compliant: bool
    responsible_ai_score: float
    violations: List[str]
    optimization_suggestions: List[str]
    metrics: Dict[str, Any]


class ResponsibleAIPipeline:
    """Advises teams and evaluates AI pipelines against Responsible AI standards and resource limits."""

    def __init__(
        self,
        safety_policy: Optional[SafetyPolicy] = None,
        optimization_config: Optional[PipelineOptimizationConfig] = None,
    ) -> None:
        self.safety_policy = safety_policy or SafetyPolicy()
        self.optimization_config = optimization_config or PipelineOptimizationConfig()
        self._compiled_patterns = [
            re.compile(p) for p in self.safety_policy.disallowed_patterns
        ]

    def validate_prompt(self, prompt: str) -> None:
        """Validates that a prompt conforms to safety policies before model invocation."""
        if not prompt or not isinstance(prompt, str) or not prompt.strip():
            raise OptimizationConfigError("Prompt must be a non-empty string")

        if len(prompt) > self.safety_policy.max_prompt_length:
            raise SafetyPolicyViolationError(
                f"Prompt length ({len(prompt)}) exceeds maximum allowed "
                f"({self.safety_policy.max_prompt_length})"
            )

        for pattern in self._compiled_patterns:
            match = pattern.search(prompt)
            if match:
                raise SafetyPolicyViolationError(
                    f"Prompt contains prohibited pattern violating safety policy: '{match.group(0)}'"
                )

    def evaluate_execution(
        self,
        prompt: str,
        completion: str,
        latency_ms: float,
        cost_usd: float,
    ) -> PipelineEvaluationReport:
        """Evaluates an end-to-end model execution for responsible AI compliance and efficiency."""
        if not prompt or not prompt.strip():
            raise OptimizationConfigError("Prompt cannot be empty for evaluation")
        if not completion or not completion.strip():
            raise OptimizationConfigError("Completion cannot be empty for evaluation")
        if latency_ms < 0:
            raise OptimizationConfigError("latency_ms cannot be negative")
        if cost_usd < 0:
            raise OptimizationConfigError("cost_usd cannot be negative")

        violations: List[str] = []
        suggestions: List[str] = []
        deductions = 0.0

        # Safety policy checks on completion
        for pattern in self._compiled_patterns:
            match = pattern.search(completion)
            if match:
                violations.append(
                    f"Completion contains unsafe pattern: '{match.group(0)}'"
                )
                deductions += 40.0

        # Latency constraint evaluation
        if latency_ms > self.optimization_config.max_latency_ms:
            diff = latency_ms - self.optimization_config.max_latency_ms
            suggestions.append(
                f"Latency ({latency_ms:.1f}ms) exceeded target ({self.optimization_config.max_latency_ms:.1f}ms) "
                f"by {diff:.1f}ms. Consider response streaming or speculative decoding."
            )
            deductions += min(25.0, (diff / self.optimization_config.max_latency_ms) * 20.0)

        # Cost constraint evaluation
        if cost_usd > self.optimization_config.max_cost_usd:
            diff_cost = cost_usd - self.optimization_config.max_cost_usd
            suggestions.append(
                f"Cost (${cost_usd:.4f}) exceeded budget (${self.optimization_config.max_cost_usd:.4f}) "
                f"by ${diff_cost:.4f}. Consider smaller model tier or semantic caching."
            )
            deductions += min(25.0, (diff_cost / self.optimization_config.max_cost_usd) * 20.0)

        # Attribution check if required
        if self.safety_policy.require_attribution:
            if not re.search(r"(?i)\b(?:source|reference|according to|based on)\b", completion):
                violations.append("Completion lacks required factual source attribution")
                deductions += 20.0

        score = max(0.0, min(100.0, 100.0 - deductions))
        compliant = len(violations) == 0 and score >= 75.0

        metrics = {
            "latency_ms": latency_ms,
            "cost_usd": cost_usd,
            "prompt_chars": len(prompt),
            "completion_chars": len(completion),
        }

        return PipelineEvaluationReport(
            compliant=compliant,
            responsible_ai_score=round(score, 1),
            violations=violations,
            optimization_suggestions=suggestions,
            metrics=metrics,
        )

    def recommend_optimization(
        self,
        prompt: str,
        current_model: str,
        target_latency_ms: Optional[float] = None,
    ) -> List[str]:
        """Provides concrete architectural recommendations to optimize AI pipelines."""
        if not prompt or not prompt.strip():
            raise OptimizationConfigError("Prompt must be non-empty to recommend optimizations")

        recommendations: List[str] = []
        prompt_len = len(prompt)
        max_lat = target_latency_ms or self.optimization_config.max_latency_ms

        if prompt_len > 4000:
            recommendations.append(
                f"Prompt is large ({prompt_len} chars). Implement context pruning or "
                "hierarchical summarization to reduce input token consumption."
            )

        if "claude-3-opus" in current_model or "gpt-4" in current_model:
            if max_lat < 1000.0:
                recommendations.append(
                    f"Model '{current_model}' has higher base time-to-first-token. "
                    "For sub-second latency targets, consider routing routine tasks to a faster model tier."
                )

        if not recommendations:
            recommendations.append(
                "Pipeline parameters are well-balanced for current prompt profile."
            )

        return recommendations
