"""Multi-region canary deployment SLO verifier and fail-closed rollback engine."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Sequence, Tuple

from .audit import canonical_json, sha256_hex


class CanaryConfigError(ValueError):
    """Raised when canary deployment targets or SLO budgets are malformed."""


class ProbeTimeoutError(RuntimeError):
    """Raised when an external telemetry probe times out or returns invalid metrics."""


@dataclass(frozen=True)
class RegionTarget:
    region: str
    observed_p99_ms: float = 0.0
    observed_error_pct: float = 0.0

    def __post_init__(self) -> None:
        if not self.region.strip():
            raise CanaryConfigError("region must be non-empty")
        if (
            isinstance(self.observed_p99_ms, bool)
            or not math.isfinite(self.observed_p99_ms)
            or self.observed_p99_ms < 0
        ):
            raise CanaryConfigError(f"region '{self.region}' observed_p99_ms must be non-negative")
        if (
            isinstance(self.observed_error_pct, bool)
            or not math.isfinite(self.observed_error_pct)
            or self.observed_error_pct < 0
        ):
            raise CanaryConfigError(f"region '{self.region}' observed_error_pct must be non-negative")


@dataclass(frozen=True)
class CanarySloContract:
    release_version: str
    max_error_rate_pct: float
    max_p99_ms: float
    canary_step_pct: int
    targets: Sequence[RegionTarget]

    def __post_init__(self) -> None:
        if not self.release_version.strip():
            raise CanaryConfigError("release_version must be non-empty")
        if (
            isinstance(self.max_error_rate_pct, bool)
            or not math.isfinite(self.max_error_rate_pct)
            or self.max_error_rate_pct < 0
            or self.max_error_rate_pct > 100
        ):
            raise CanaryConfigError("max_error_rate_pct must be finite inside [0, 100]")
        if (
            isinstance(self.max_p99_ms, bool)
            or not math.isfinite(self.max_p99_ms)
            or self.max_p99_ms <= 0
        ):
            raise CanaryConfigError("max_p99_ms must be a positive finite number")
        if isinstance(self.canary_step_pct, bool) or not (1 <= self.canary_step_pct <= 100):
            raise CanaryConfigError("canary_step_pct must be an integer between 1 and 100")
        if not self.targets:
            raise CanaryConfigError("targets must contain at least one RegionTarget")


@dataclass(frozen=True)
class CanaryDecision:
    release_version: str
    action: str
    verified_regions: int
    failed_regions: List[str] = field(default_factory=list)
    max_observed_p99_ms: float = 0.0
    max_observed_error_pct: float = 0.0
    elapsed_ms: float = 0.0
    decision_digest: str = ""


class EnvironmentProbeProtocol(Protocol):
    def fetch_metrics(self, region: str, release_version: str) -> Tuple[float, float]: ...


def verify_canary_rollout(
    contract: CanarySloContract,
    probe: Optional[EnvironmentProbeProtocol] = None,
) -> CanaryDecision:
    """Evaluate all regional targets against SLO ceilings with fail-closed rollback."""
    t0 = time.perf_counter()
    failed: List[str] = []
    max_p99 = 0.0
    max_err = 0.0

    for target in contract.targets:
        if probe is not None:
            try:
                p99, err_pct = probe.fetch_metrics(target.region, contract.release_version)
            except TimeoutError as exc:
                raise ProbeTimeoutError(f"Environment probe timed out: {exc}") from exc
            except Exception as exc:
                raise ProbeTimeoutError(f"Environment probe failed: {exc}") from exc
            if (
                isinstance(p99, bool)
                or isinstance(err_pct, bool)
                or not (math.isfinite(p99) and math.isfinite(err_pct))
                or p99 < 0
                or err_pct < 0
            ):
                raise ProbeTimeoutError(f"Probe returned invalid non-numeric telemetry for '{target.region}'")
        else:
            p99, err_pct = target.observed_p99_ms, target.observed_error_pct

        max_p99 = max(max_p99, float(p99))
        max_err = max(max_err, float(err_pct))
        if p99 > contract.max_p99_ms or err_pct > contract.max_error_rate_pct:
            failed.append(target.region)

    action = "PROMOTE" if not failed else "ROLLBACK"
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    digest = sha256_hex(
        canonical_json(
            {
                "release_version": contract.release_version,
                "action": action,
                "failed_regions": failed,
                "max_p99_ms": max_p99,
                "max_error_pct": max_err,
            }
        )
    )
    return CanaryDecision(
        release_version=contract.release_version,
        action=action,
        verified_regions=len(contract.targets),
        failed_regions=failed,
        max_observed_p99_ms=round(max_p99, 3),
        max_observed_error_pct=round(max_err, 3),
        elapsed_ms=elapsed_ms,
        decision_digest=digest,
    )


def run_canary_eval_suite() -> Tuple[int, int, float, int]:
    """Run 12 fixed multi-region SLO promotion/rollback evaluation cases."""
    t0 = time.perf_counter()
    cases = [
        ("promote", CanarySloContract("r1", 1.0, 200.0, 20, [RegionTarget("aws-us-west-2", 90.0, 0.2)])),
        ("promote", CanarySloContract("r2", 1.0, 200.0, 25, [RegionTarget("gcp-us-east1", 199.9, 0.99)])),
        ("promote", CanarySloContract("r3", 2.0, 300.0, 50, [RegionTarget("aws-ap-southeast-2", 300.0, 2.0)])),
        ("promote", CanarySloContract("r4", 0.5, 150.0, 10, [
            RegionTarget("aws-eu-west-1", 45.0, 0.0),
            RegionTarget("gcp-europe-west1", 110.0, 0.5),
        ])),
        ("rollback", CanarySloContract("r5", 1.0, 200.0, 20, [RegionTarget("aws-us-east-1", 200.1, 0.1)])),
        ("rollback", CanarySloContract("r6", 1.0, 200.0, 20, [RegionTarget("aws-us-east-1", 80.0, 1.01)])),
        ("rollback", CanarySloContract("r7", 0.5, 150.0, 15, [
            RegionTarget("r-a", 100.0, 0.2),
            RegionTarget("r-b", 220.0, 0.1),
        ])),
        ("rollback", CanarySloContract("r8", 0.5, 150.0, 15, [
            RegionTarget("r-a", 100.0, 0.2),
            RegionTarget("r-b", 120.0, 3.0),
        ])),
        ("promote", CanarySloContract("r9", 1.5, 250.0, 100, [RegionTarget("aws-ap-south-1", 120.0, 0.4)])),
        ("promote", CanarySloContract("r10", 1.0, 500.0, 5, [RegionTarget("gcp-asia-southeast1", 420.0, 0.8)])),
        ("rollback", CanarySloContract("r11", 0.1, 100.0, 10, [RegionTarget("aws-eu-central-1", 105.0, 0.2)])),
        ("rollback", CanarySloContract("r12", 1.0, 180.0, 25, [RegionTarget("gcp-us-west1", 180.0, 1.2)])),
    ]
    passed = sum(1 for expected, contract in cases if verify_canary_rollout(contract).action.lower() == expected)
    return 0, passed, round((time.perf_counter() - t0) * 1000.0, 3), len(cases)
