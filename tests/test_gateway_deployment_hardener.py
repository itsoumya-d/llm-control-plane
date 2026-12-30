"""Tests for self-hosted AI gateway deployment hardening validator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_control_plane.gateway_deployment_hardener import (
    DeploymentConfigError,
    GatewayHardener,
    evaluate_hardening_suite,
    load_manifest_file,
    main,
)


def _valid_manifest(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "deployment_id": "prod-gateway-apac",
        "mode": "self_hosted",
        "image_ref": "ghcr.io/example/ai-gateway@sha256:" + "a" * 64,
        "oidc": {"enabled": True, "issuer_url": "https://idp.example.internal/oauth2", "enforce_pkce": True},
        "tls": {"enabled": True, "min_version": "1.3", "mtls_internal": True},
        "waf": {"enabled": True, "mode": "block"},
        "egress": {"allowlist": ["api.openai.com", "bedrock-runtime.ap-southeast-1.amazonaws.com"], "deny_all_other": True},  # noqa: E501
        "endpoints": ["https://llm-gw.internal.example/v1"],
        "budget_caps_usd": {"api_key": 25.0, "user": 100.0, "team": 500.0, "org": 2000.0},
        "pii_redaction": True,
        "ci_checks_required": True,
    }
    base.update(overrides)
    return base


def test_normal_hardened_manifest_passes_with_audit() -> None:
    hardener = GatewayHardener(clock=lambda: 1700000000.0)
    res = hardener.validate(_valid_manifest())
    assert res["approved"] is True
    assert res["findings"] == []
    assert res["passed_controls"] == res["total_controls"]
    assert res["audit_valid"] is True


def test_empty_input_rejected() -> None:
    hardener = GatewayHardener()
    with pytest.raises(DeploymentConfigError, match="empty"):
        hardener.validate({})


def test_malformed_input_types_rejected() -> None:
    hardener = GatewayHardener()
    with pytest.raises(DeploymentConfigError, match="mode"):
        hardener.validate(_valid_manifest(mode="laptop"))
    with pytest.raises(DeploymentConfigError, match="dict"):
        hardener.validate(_valid_manifest(budget_caps_usd="unlimited"))
    with pytest.raises(DeploymentConfigError, match="list"):
        hardener.validate(_valid_manifest(endpoints="https://ok.example"))


def test_boundary_budget_monotonicity_and_tls_version() -> None:
    hardener = GatewayHardener()
    # Equal nested caps (api_key == user == team == org) are valid boundary values
    equal_caps = _valid_manifest(budget_caps_usd={"api_key": 10.0, "user": 10.0, "team": 10.0, "org": 10.0})
    assert hardener.validate(equal_caps)["approved"] is True
    # Inverted cap (api_key > user) and TLS 1.1 must be blocked
    inverted = _valid_manifest(budget_caps_usd={"api_key": 50.0, "user": 20.0, "team": 100.0, "org": 200.0})
    res_inv = hardener.validate(inverted)
    assert res_inv["approved"] is False and "budget_hierarchy" in res_inv["failed_ids"]
    res_tls = hardener.validate(_valid_manifest(tls={"enabled": True, "min_version": "1.1", "mtls_internal": True}))
    assert res_tls["approved"] is False and "tls_hardening" in res_tls["failed_ids"]


def test_missing_or_corrupt_manifest_file_raises_error(tmp_path: Path) -> None:
    with pytest.raises(DeploymentConfigError, match="missing"):
        load_manifest_file(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(DeploymentConfigError, match="malformed"):
        load_manifest_file(bad)
    arr = tmp_path / "arr.json"
    arr.write_text("[]", encoding="utf-8")
    with pytest.raises(DeploymentConfigError, match="object"):
        load_manifest_file(arr)


def test_property_control_conservation_and_egress_wildcard_block() -> None:
    hardener = GatewayHardener(clock=lambda: 1700000000.0)
    bad = _valid_manifest(
        image_ref="ghcr.io/example/ai-gateway:latest",
        oidc={"enabled": False, "issuer_url": "http://insecure", "enforce_pkce": False},
        waf={"enabled": True, "mode": "log"},
        egress={"allowlist": ["*"], "deny_all_other": False},
        endpoints=["http://plain.internal/v1"],
        pii_redaction=False,
    )
    res = hardener.validate(bad)
    assert res["approved"] is False
    assert res["passed_controls"] + len(res["failed_ids"]) == res["total_controls"]
    for cid in ("pinned_image_digest", "oidc_sso", "waf_blocking", "egress_allowlist", "https_endpoints", "pii_redaction"):  # noqa: E501
        assert cid in res["failed_ids"]
    assert hardener.audit_log.verify() is True


def test_eval_suite_and_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = evaluate_hardening_suite()
    assert report["baseline_caught"] < report["validator_caught"] == report["total_cases"]
    assert report["audit_valid"] is True
    assert main(["--eval"]) == 0
    assert json.loads(capsys.readouterr().out)["validator_caught"] == report["total_cases"]
    bad_file = tmp_path / "weak.json"
    bad_file.write_text(json.dumps(_valid_manifest(pii_redaction=False)), encoding="utf-8")
    assert main(["--manifest", str(bad_file)]) == 2
