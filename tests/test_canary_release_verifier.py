"""Tests for multi-region canary rollout SLO verification."""

from __future__ import annotations

import math
import random

import pytest

from llm_control_plane.canary_release_verifier import (
    CanaryConfigError,
    CanarySloContract,
    ProbeTimeoutError,
    RegionTarget,
    run_canary_eval_suite,
    verify_canary_rollout,
)


def test_canary_normal_multi_region_promote() -> None:
    contract = CanarySloContract(
        release_version="v2026.12.06-rc1",
        max_error_rate_pct=1.0,
        max_p99_ms=250.0,
        canary_step_pct=20,
        targets=[
            RegionTarget(region="aws-ap-southeast-2", observed_p99_ms=142.0, observed_error_pct=0.25),
            RegionTarget(region="gcp-australia-southeast1", observed_p99_ms=168.5, observed_error_pct=0.40),
        ],
    )
    decision = verify_canary_rollout(contract)
    assert decision.action == "PROMOTE"
    assert decision.verified_regions == 2
    assert decision.failed_regions == []
    assert decision.max_observed_p99_ms == 168.5
    assert len(decision.decision_digest) == 64


def test_canary_empty_input_raises() -> None:
    with pytest.raises(CanaryConfigError, match="release_version"):
        CanarySloContract("   ", 1.0, 200.0, 10, [RegionTarget("aws-us-west-2", 50.0, 0.1)])
    with pytest.raises(CanaryConfigError, match="targets"):
        CanarySloContract("v1.0.0", 1.0, 200.0, 10, [])


def test_canary_malformed_input_raises() -> None:
    t = [RegionTarget("aws-us-east-1", 80.0, 0.2)]
    with pytest.raises(CanaryConfigError, match="max_p99_ms"):
        CanarySloContract("v1.0.0", 1.0, -5.0, 10, t)
    with pytest.raises(CanaryConfigError, match="canary_step_pct"):
        CanarySloContract("v1.0.0", 1.0, 200.0, 0, t)
    with pytest.raises(CanaryConfigError, match="canary_step_pct"):
        CanarySloContract("v1.0.0", 1.0, 200.0, 101, t)
    with pytest.raises(CanaryConfigError, match="max_error_rate_pct"):
        CanarySloContract("v1.0.0", math.nan, 200.0, 10, t)


def test_canary_boundary_exact_slo_threshold() -> None:
    at_limit = CanarySloContract(
        "v1.2.0", 1.5, 300.0, 25,
        [RegionTarget("aws-ap-southeast-2", 300.0, 1.5)],
    )
    res_ok = verify_canary_rollout(at_limit)
    assert res_ok.action == "PROMOTE"
    assert res_ok.failed_regions == []

    over_limit = CanarySloContract(
        "v1.2.0", 1.5, 300.0, 25,
        [RegionTarget("aws-ap-southeast-2", 120.0, 0.1), RegionTarget("gcp-us-central1", 300.01, 0.2)],
    )
    res_fail = verify_canary_rollout(over_limit)
    assert res_fail.action == "ROLLBACK"
    assert res_fail.failed_regions == ["gcp-us-central1"]


def test_canary_probe_failure_and_timeout() -> None:
    contract = CanarySloContract(
        "v1.3.0", 1.0, 200.0, 10, [RegionTarget("aws-ap-southeast-2", 90.0, 0.1)]
    )

    class _TimeoutProbe:
        def fetch_metrics(self, region: str, release_version: str) -> tuple[float, float]:
            raise TimeoutError(f"probe timed out for {region}")

    class _MalformedProbe:
        def fetch_metrics(self, region: str, release_version: str) -> tuple[bool, float]:  # type: ignore[override]
            return (True, 0.1)

    with pytest.raises(ProbeTimeoutError, match="timed out"):
        verify_canary_rollout(contract, probe=_TimeoutProbe())
    with pytest.raises(ProbeTimeoutError, match="numeric"):
        verify_canary_rollout(contract, probe=_MalformedProbe())  # type: ignore[arg-type]


def test_canary_property_determinism_and_conservation() -> None:
    rng = random.Random(20261206)
    for idx in range(15):
        targets = [
            RegionTarget(f"region-{r}", round(rng.uniform(40.0, 350.0), 2), round(rng.uniform(0.0, 2.5), 2))
            for r in range(3)
        ]
        contract = CanarySloContract(
            f"rel-{idx}", max_error_rate_pct=1.5, max_p99_ms=250.0, canary_step_pct=20, targets=targets
        )
        d1 = verify_canary_rollout(contract)
        d2 = verify_canary_rollout(contract)
        assert d1.decision_digest == d2.decision_digest
        assert d1.action == d2.action
        assert len(d1.failed_regions) <= len(contract.targets)
        if d1.action == "PROMOTE":
            assert d1.max_observed_p99_ms <= contract.max_p99_ms
            assert d1.max_observed_error_pct <= contract.max_error_rate_pct


def test_canary_12_case_eval_benchmark() -> None:
    baseline_pass, verified_pass, elapsed_ms, total = run_canary_eval_suite()
    assert total == 12
    assert baseline_pass == 0
    assert verified_pass == 12
    assert elapsed_ms < 250.0
