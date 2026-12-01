"""Ground-truth dataset quality controls and prompt lifecycle rollout gates."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Set

from .audit import canonical_json, sha256_hex


class GroundTruthError(ValueError):
    """Base error for ground-truth dataset and rollout validation."""


class EvalBackendTimeoutError(RuntimeError):
    """Raised when an upstream evaluation runner times out or fails."""


@dataclass(frozen=True)
class LabeledSample:
    sample_id: str
    prompt: str
    annotator_labels: Dict[str, str]
    ontology_version: str
    ground_truth: Optional[str] = None


@dataclass(frozen=True)
class DatasetQualityReport:
    accepted_ids: List[str]
    quarantined_ids: Dict[str, str]
    mean_agreement: float
    dataset_digest: str
    ontology_version: str


@dataclass(frozen=True)
class PromptCandidateMetrics:
    version: str
    offline_accuracy: float
    production_accuracy: float
    latency_p95_ms: float
    evaluated_samples: int


@dataclass(frozen=True)
class RolloutGateConfig:
    min_samples: int = 50
    min_accuracy: float = 0.85
    max_measurement_drift: float = 0.08
    max_latency_p95_ms: float = 1500.0
    max_regression_delta: float = 0.02


@dataclass(frozen=True)
class RolloutDecision:
    approved: bool
    candidate_version: str
    reasons: List[str] = field(default_factory=list)
    measurement_drift: float = 0.0
    rollout_digest: str = ""


class PromptEvalRunner(Protocol):
    def evaluate(self, candidate_version: str, sample_ids: Sequence[str]) -> PromptCandidateMetrics: ...


def audit_ground_truth_dataset(
    samples: Sequence[LabeledSample],
    *,
    expected_ontology_version: str,
    allowed_labels: Set[str],
    min_agreement: float = 0.80,
) -> DatasetQualityReport:
    """Validate ground-truth dataset consistency, ontology alignment, and annotator agreement."""
    if not samples:
        raise GroundTruthError("dataset must contain at least one labeled sample")
    if not expected_ontology_version.strip():
        raise GroundTruthError("expected_ontology_version must be non-empty")
    if not allowed_labels:
        raise GroundTruthError("allowed_labels must be non-empty")
    if not (0.0 < min_agreement <= 1.0):
        raise GroundTruthError(f"min_agreement must be in (0, 1], got {min_agreement}")

    seen_ids: Set[str] = set()
    accepted_ids: List[str] = []
    quarantined: Dict[str, str] = {}
    agreements: List[float] = []

    for sample in sorted(samples, key=lambda s: s.sample_id):
        sid = sample.sample_id.strip()
        if not sid:
            raise GroundTruthError("sample_id cannot be empty")
        if sid in seen_ids:
            raise GroundTruthError(f"duplicate sample_id '{sid}'")
        seen_ids.add(sid)

        if not sample.prompt.strip():
            raise GroundTruthError(f"sample '{sid}' has empty prompt")
        if sample.ontology_version != expected_ontology_version:
            raise GroundTruthError(
                f"ontology mismatch on '{sid}': expected '{expected_ontology_version}', got '{sample.ontology_version}'"
            )
        if not sample.annotator_labels:
            quarantined[sid] = "missing annotator labels"
            agreements.append(0.0)
            continue

        cleaned_labels: List[str] = []
        for annotator, label in sorted(sample.annotator_labels.items()):
            lbl = label.strip()
            if lbl not in allowed_labels:
                raise GroundTruthError(f"invalid label '{lbl}' from annotator '{annotator}' on '{sid}'")
            cleaned_labels.append(lbl)

        counts = Counter(cleaned_labels)
        _, top_count = counts.most_common(1)[0]
        agreement = top_count / len(cleaned_labels)
        agreements.append(agreement)

        if agreement < min_agreement:
            quarantined[sid] = f"low annotator agreement ({agreement:.2f} < {min_agreement:.2f})"
            continue
        accepted_ids.append(sid)

    mean_agreement = sum(agreements) / len(agreements)
    digest_payload = {
        "ontology_version": expected_ontology_version,
        "accepted_ids": accepted_ids,
        "quarantined_ids": quarantined,
    }
    return DatasetQualityReport(
        accepted_ids=accepted_ids,
        quarantined_ids=quarantined,
        mean_agreement=round(mean_agreement, 6),
        dataset_digest=sha256_hex(canonical_json(digest_payload)),
        ontology_version=expected_ontology_version,
    )


def evaluate_prompt_rollout(
    candidate_version: str,
    baseline: PromptCandidateMetrics,
    dataset_report: DatasetQualityReport,
    runner: PromptEvalRunner,
    config: Optional[RolloutGateConfig] = None,
) -> RolloutDecision:
    """Run candidate evaluation on verified ground-truth samples and gate production rollout."""
    cfg = config or RolloutGateConfig()
    if not candidate_version.strip():
        raise GroundTruthError("candidate_version must be non-empty")
    if not dataset_report.accepted_ids:
        raise GroundTruthError("cannot evaluate rollout with zero accepted ground-truth samples")

    metrics = runner.evaluate(candidate_version, dataset_report.accepted_ids)
    for score in (metrics.offline_accuracy, metrics.production_accuracy):
        if not (0.0 <= score <= 1.0):
            raise GroundTruthError(f"accuracy score must be in [0, 1], got {score}")

    drift = round(abs(metrics.offline_accuracy - metrics.production_accuracy), 6)
    reasons: List[str] = []

    if metrics.evaluated_samples < cfg.min_samples:
        reasons.append(f"insufficient samples: {metrics.evaluated_samples} < {cfg.min_samples}")
    if metrics.offline_accuracy < cfg.min_accuracy:
        reasons.append(f"offline accuracy {metrics.offline_accuracy:.3f} < {cfg.min_accuracy:.3f}")
    if metrics.production_accuracy < baseline.production_accuracy - cfg.max_regression_delta:
        reasons.append(
            f"production accuracy {metrics.production_accuracy:.3f} regressed vs baseline "
            f"{baseline.production_accuracy:.3f}"
        )
    if drift > cfg.max_measurement_drift:
        reasons.append(f"measurement-path drift {drift:.3f} exceeds {cfg.max_measurement_drift:.3f}")
    if metrics.latency_p95_ms > cfg.max_latency_p95_ms:
        reasons.append(f"p95 latency {metrics.latency_p95_ms:.1f}ms > {cfg.max_latency_p95_ms:.1f}ms")

    approved = len(reasons) == 0
    digest = sha256_hex(
        canonical_json(
            {
                "candidate": candidate_version,
                "dataset_digest": dataset_report.dataset_digest,
                "approved": approved,
                "drift": drift,
                "reasons": reasons,
            }
        )
    )
    return RolloutDecision(
        approved=approved,
        candidate_version=candidate_version,
        reasons=reasons,
        measurement_drift=drift,
        rollout_digest=digest,
    )
