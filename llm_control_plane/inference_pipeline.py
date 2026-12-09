"""Cloud-native AI inference evaluation, SLO gating, fallback failover, and monitoring pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .audit import canonical_json, sha256_hex


class PipelineConfigError(ValueError):
    """Raised when inference feature specs or pipeline SLO bounds are invalid."""


class PipelineBackendError(RuntimeError):
    """Raised when primary and fallback model calls fail or timeout."""


@dataclass(frozen=True)
class InferenceFeatureRequest:
    """Typed inference request with latency, cost, and quality evaluation targets."""

    request_id: str
    feature_name: str
    prompt: str
    expected_keywords: Tuple[str, ...] = field(default_factory=tuple)
    max_latency_ms: float = 400.0
    max_cost_usd: float = 0.05
    min_quality_score: float = 0.75

    def __post_init__(self) -> None:
        if not self.request_id or not self.request_id.strip():
            raise PipelineConfigError("request_id must be a non-empty string")
        if not self.feature_name or not self.feature_name.strip():
            raise PipelineConfigError("feature_name must be a non-empty string")
        if not self.prompt or not self.prompt.strip():
            raise PipelineConfigError("prompt must be a non-empty string")
        if not math.isfinite(self.max_latency_ms) or self.max_latency_ms <= 0:
            raise PipelineConfigError("max_latency_ms must be positive")
        if not math.isfinite(self.max_cost_usd) or self.max_cost_usd <= 0:
            raise PipelineConfigError("max_cost_usd must be positive")
        if not math.isfinite(self.min_quality_score) or not 0.0 <= self.min_quality_score <= 1.0:
            raise PipelineConfigError("min_quality_score must be in [0.0, 1.0]")


@dataclass(frozen=True)
class ProviderCallResult:
    """Measured outcome returned by an LLM provider invocation."""

    model_id: str
    output_text: str
    latency_ms: float
    cost_usd: float
    schema_valid: bool = True


@dataclass(frozen=True)
class PipelineMonitorSnapshot:
    """Aggregated monitoring snapshot with SLO pass rate, p95 latency, cost, and audit digest."""

    total_requests: int
    passed_requests: int
    degraded_fallback_requests: int
    rejected_requests: int
    pass_rate: float
    p95_latency_ms: float
    total_cost_usd: float
    alert_triggered: bool
    audit_digest: str


@dataclass(frozen=True)
class PipelineEvalComparison:
    """Fixed 12-case before/after reliability comparison for feature inference."""

    total_cases: int
    baseline_passed: int
    pipeline_passed: int
    baseline_accuracy: float
    pipeline_accuracy: float


def _score_output(req: InferenceFeatureRequest, res: ProviderCallResult) -> float:
    if not res.schema_valid or not res.output_text or not res.output_text.strip():
        return 0.0
    if not req.expected_keywords:
        return 1.0
    lowered = res.output_text.lower()
    hits = sum(1 for kw in req.expected_keywords if kw.lower() in lowered)
    return hits / len(req.expected_keywords)


def _passes_slo(req: InferenceFeatureRequest, res: ProviderCallResult) -> bool:
    return (
        _score_output(req, res) >= req.min_quality_score
        and 0.0 <= res.latency_ms <= req.max_latency_ms
        and 0.0 <= res.cost_usd <= req.max_cost_usd
    )


class FeatureInferencePipeline:
    """Evaluates and monitors AI feature calls with fallback failover and SLO alerts."""

    def __init__(
        self,
        primary_fn: Callable[[InferenceFeatureRequest], ProviderCallResult],
        fallback_fn: Optional[Callable[[InferenceFeatureRequest], ProviderCallResult]] = None,
        *,
        alert_pass_rate_floor: float = 0.90,
    ) -> None:
        if not callable(primary_fn):
            raise PipelineConfigError("primary_fn must be callable")
        if fallback_fn is not None and not callable(fallback_fn):
            raise PipelineConfigError("fallback_fn must be callable")
        self._primary_fn = primary_fn
        self._fallback_fn = fallback_fn
        self._alert_floor = alert_pass_rate_floor

    def _call_with_fallback(self, req: InferenceFeatureRequest) -> Tuple[ProviderCallResult, bool]:
        primary_err: Optional[Exception] = None
        try:
            res = self._primary_fn(req)
            if _passes_slo(req, res) or self._fallback_fn is None:
                return res, False
        except Exception as exc:
            primary_err = exc
            if self._fallback_fn is None:
                raise PipelineBackendError(f"Primary provider failed for '{req.request_id}': {exc}") from exc

        try:
            fb_res = self._fallback_fn(req)
            return fb_res, True
        except Exception as fb_exc:
            raise PipelineBackendError(
                f"Primary ({primary_err}) and fallback failed for '{req.request_id}': {fb_exc}"
            ) from fb_exc

    def run_batch(self, requests: Sequence[InferenceFeatureRequest]) -> PipelineMonitorSnapshot:
        if not requests:
            raise PipelineConfigError("requests must be non-empty")
        seen = set()
        for r in requests:
            if r.request_id in seen:
                raise PipelineConfigError(f"Duplicate request_id '{r.request_id}'")
            seen.add(r.request_id)

        passed = degraded = rejected = 0
        latencies: List[float] = []
        total_cost = 0.0
        outcomes: List[Dict[str, object]] = []
        for req in requests:
            res, used_fallback = self._call_with_fallback(req)
            latencies.append(res.latency_ms)
            total_cost += res.cost_usd
            ok = _passes_slo(req, res)
            if ok:
                passed += 1
                if used_fallback:
                    degraded += 1
            else:
                rejected += 1
            outcomes.append({"id": req.request_id, "ok": ok, "fallback": used_fallback, "model": res.model_id})

        sorted_lats = sorted(latencies)
        p95_idx = max(0, math.ceil(0.95 * len(sorted_lats)) - 1)
        pass_rate = round(passed / len(requests), 4)
        digest = sha256_hex(canonical_json({"outcomes": outcomes, "pass_rate": pass_rate}))
        return PipelineMonitorSnapshot(
            total_requests=len(requests),
            passed_requests=passed,
            degraded_fallback_requests=degraded,
            rejected_requests=rejected,
            pass_rate=pass_rate,
            p95_latency_ms=round(sorted_lats[p95_idx], 2),
            total_cost_usd=round(total_cost, 6),
            alert_triggered=pass_rate < self._alert_floor,
            audit_digest=digest,
        )


def benchmark_feature_pipeline() -> PipelineEvalComparison:
    """Evaluates single-provider baseline vs FeatureInferencePipeline across 12 fixed cases."""
    degraded_ids = {"p03", "p06", "p08", "p10"}
    timeout_ids = {"p04", "p12"}

    def primary(req: InferenceFeatureRequest) -> ProviderCallResult:
        if req.request_id in timeout_ids:
            raise TimeoutError(f"timeout on {req.request_id}")
        if req.request_id in degraded_ids:
            return ProviderCallResult("fast-mini", "unstructured", 120.0, 0.002, False)
        return ProviderCallResult("fast-mini", f"valid {' '.join(req.expected_keywords)}", 80.0, 0.003, True)

    def fallback(req: InferenceFeatureRequest) -> ProviderCallResult:
        return ProviderCallResult("frontier-pro", f"recovered {' '.join(req.expected_keywords)}", 160.0, 0.008, True)

    cases = [
        InferenceFeatureRequest(f"p{i:02d}", f"feature-{i}", f"Run prompt {i}", (f"kw{i}",), 300.0, 0.02, 0.8)
        for i in range(1, 13)
    ]
    baseline_passed = 0
    for c in cases:
        try:
            if _passes_slo(c, primary(c)):
                baseline_passed += 1
        except TimeoutError:
            pass

    snap = FeatureInferencePipeline(primary, fallback).run_batch(cases)
    return PipelineEvalComparison(
        total_cases=12,
        baseline_passed=baseline_passed,
        pipeline_passed=snap.passed_requests,
        baseline_accuracy=round(baseline_passed / 12, 4),
        pipeline_accuracy=snap.pass_rate,
    )
