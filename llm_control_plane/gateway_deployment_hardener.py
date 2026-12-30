"""Pre-deploy hardening validator for SaaS, hybrid, and self-hosted AI gateway manifests."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from llm_control_plane.audit import AuditLog

VALID_MODES = ("saas", "hybrid", "self_hosted")
VALID_TLS_VERSIONS = ("1.2", "1.3")
BUDGET_TIERS = ("api_key", "user", "team", "org")
_DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")


class DeploymentConfigError(ValueError):
    """Raised when a gateway deployment manifest or file is missing or malformed."""


@dataclass(frozen=True)
class HardeningFinding:
    control_id: str
    severity: str
    message: str


def _req_dict(manifest: Dict[str, Any], key: str) -> Dict[str, Any]:
    val = manifest.get(key)
    if not isinstance(val, dict):
        raise DeploymentConfigError(f"field '{key}' must be a dict")
    return val


def _req_list(manifest: Dict[str, Any], key: str) -> List[Any]:
    val = manifest.get(key)
    if not isinstance(val, list):
        raise DeploymentConfigError(f"field '{key}' must be a list")
    return val


def _check_budget_hierarchy(caps: Dict[str, Any]) -> Optional[str]:
    values: Dict[str, float] = {}
    for tier in BUDGET_TIERS:
        raw = caps.get(tier)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw <= 0:
            return f"budget_caps_usd.{tier} must be a positive finite number"
        values[tier] = float(raw)
    if not (values["api_key"] <= values["user"] <= values["team"] <= values["org"]):
        return "budget caps must satisfy api_key <= user <= team <= org"
    return None


class GatewayHardener:
    """Evaluates AI gateway deployment manifests against 9 security and governance controls."""

    def __init__(self, clock: Callable[[], float] = time.time, audit_log: Optional[AuditLog] = None) -> None:
        self.audit_log = audit_log if audit_log is not None else AuditLog(clock=clock)

    def validate(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(manifest, dict) or not manifest:
            raise DeploymentConfigError("deployment manifest must be a non-empty dict")
        dep_id = manifest.get("deployment_id")
        if not isinstance(dep_id, str) or not dep_id.strip():
            raise DeploymentConfigError("deployment_id must be a non-empty string")
        mode = manifest.get("mode")
        if mode not in VALID_MODES:
            raise DeploymentConfigError(f"mode must be one of {VALID_MODES}, got {mode!r}")

        oidc = _req_dict(manifest, "oidc")
        tls = _req_dict(manifest, "tls")
        waf = _req_dict(manifest, "waf")
        egress = _req_dict(manifest, "egress")
        caps = _req_dict(manifest, "budget_caps_usd")
        endpoints = _req_list(manifest, "endpoints")

        findings: List[HardeningFinding] = []
        image_ref = str(manifest.get("image_ref", "")).strip()
        if not _DIGEST_RE.search(image_ref):
            findings.append(HardeningFinding("pinned_image_digest", "high", "image_ref must be pinned by @sha256 digest"))  # noqa: E501

        issuer = str(oidc.get("issuer_url", "")).strip()
        if not (oidc.get("enabled") is True and issuer.startswith("https://") and oidc.get("enforce_pkce") is True):
            findings.append(HardeningFinding("oidc_sso", "critical", "OIDC SSO requires enabled=true, https issuer, and enforce_pkce=true"))  # noqa: E501

        mtls_ok = True if mode == "saas" else tls.get("mtls_internal") is True
        if not (tls.get("enabled") is True and str(tls.get("min_version", "")) in VALID_TLS_VERSIONS and mtls_ok):
            findings.append(HardeningFinding("tls_hardening", "critical", "TLS must enforce >=1.2 and internal mTLS for hybrid/self_hosted"))  # noqa: E501

        if not (waf.get("enabled") is True and waf.get("mode") == "block"):
            findings.append(HardeningFinding("waf_blocking", "high", "WAF must be enabled in 'block' mode"))

        allowlist = egress.get("allowlist")
        if (
            not isinstance(allowlist, list)
            or not allowlist
            or any(not isinstance(h, str) or not h.strip() or "*" in h for h in allowlist)
            or egress.get("deny_all_other") is not True
        ):
            findings.append(HardeningFinding("egress_allowlist", "critical", "egress requires non-wildcard allowlist and deny_all_other=true"))  # noqa: E501

        if not endpoints or any(not isinstance(u, str) or not u.strip().startswith("https://") for u in endpoints):
            findings.append(HardeningFinding("https_endpoints", "critical", "all model endpoints must use https://"))

        budget_err = _check_budget_hierarchy(caps)
        if budget_err is not None:
            findings.append(HardeningFinding("budget_hierarchy", "high", budget_err))

        if manifest.get("pii_redaction") is not True:
            findings.append(HardeningFinding("pii_redaction", "high", "pii_redaction must be enabled before rollout"))

        if manifest.get("ci_checks_required") is not True:
            findings.append(HardeningFinding("ci_gate", "medium", "ci_checks_required must be true"))

        total_controls = 9
        failed_ids = [f.control_id for f in findings]
        passed_controls = total_controls - len(failed_ids)
        approved = not findings
        event = self.audit_log.append(
            "gateway_hardening_check",
            {"deployment_id": dep_id.strip(), "mode": mode, "approved": approved, "failed_ids": failed_ids},
        )
        return {
            "deployment_id": dep_id.strip(),
            "mode": mode,
            "approved": approved,
            "total_controls": total_controls,
            "passed_controls": passed_controls,
            "failed_ids": failed_ids,
            "findings": [{"control_id": f.control_id, "severity": f.severity, "message": f.message} for f in findings],
            "audit_hash": event.hash,
            "audit_valid": self.audit_log.verify(),
        }


def load_manifest_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise DeploymentConfigError(f"missing manifest file: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DeploymentConfigError(f"malformed JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DeploymentConfigError("manifest root must be a JSON object")
    return raw


def _base_manifest(**overrides: Any) -> Dict[str, Any]:
    m: Dict[str, Any] = {
        "deployment_id": "eval-gw",
        "mode": "self_hosted",
        "image_ref": "ghcr.io/example/ai-gateway@sha256:" + "b" * 64,
        "oidc": {"enabled": True, "issuer_url": "https://idp.example.internal", "enforce_pkce": True},
        "tls": {"enabled": True, "min_version": "1.3", "mtls_internal": True},
        "waf": {"enabled": True, "mode": "block"},
        "egress": {"allowlist": ["api.openai.com"], "deny_all_other": True},
        "endpoints": ["https://gw.internal.example/v1"],
        "budget_caps_usd": {"api_key": 20.0, "user": 80.0, "team": 400.0, "org": 1600.0},
        "pii_redaction": True,
        "ci_checks_required": True,
    }
    m.update(overrides)
    return m


def evaluate_hardening_suite() -> Dict[str, Any]:
    cases = [
        ("valid_self_hosted", _base_manifest(), True),
        ("valid_saas_no_mtls", _base_manifest(mode="saas", tls={"enabled": True, "min_version": "1.2", "mtls_internal": False}), True),  # noqa: E501
        ("valid_equal_budgets", _base_manifest(budget_caps_usd={"api_key": 50.0, "user": 50.0, "team": 50.0, "org": 50.0}), True),  # noqa: E501
        ("unpinned_latest_tag", _base_manifest(image_ref="ghcr.io/example/ai-gateway:latest"), False),
        ("oidc_disabled", _base_manifest(oidc={"enabled": False, "issuer_url": "https://idp.example", "enforce_pkce": False}), False),  # noqa: E501
        ("tls_1_1_downgrade", _base_manifest(tls={"enabled": True, "min_version": "1.1", "mtls_internal": True}), False),  # noqa: E501
        ("waf_log_only", _base_manifest(waf={"enabled": True, "mode": "log"}), False),
        ("wildcard_egress", _base_manifest(egress={"allowlist": ["*.amazonaws.com"], "deny_all_other": True}), False),
        ("http_endpoint", _base_manifest(endpoints=["http://gw.internal/v1"]), False),
        ("inverted_budget_caps", _base_manifest(budget_caps_usd={"api_key": 90.0, "user": 40.0, "team": 200.0, "org": 500.0}), False),  # noqa: E501
        ("pii_redaction_off", _base_manifest(pii_redaction=False), False),
        ("ci_checks_disabled", _base_manifest(ci_checks_required=False), False),
    ]
    hardener = GatewayHardener(clock=lambda: 1700000000.0)
    baseline_caught = validator_caught = 0
    for _name, manifest, expect_ok in cases:
        # Baseline only checks non-empty https endpoint presence
        base_ok = bool(manifest.get("endpoints")) and all(str(u).startswith("https://") for u in manifest["endpoints"])
        if base_ok == expect_ok:
            baseline_caught += 1
        if hardener.validate(manifest)["approved"] == expect_ok:
            validator_caught += 1
    return {
        "total_cases": len(cases),
        "baseline_caught": baseline_caught,
        "validator_caught": validator_caught,
        "audit_valid": hardener.audit_log.verify(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AI gateway deployment hardening validator")
    parser.add_argument("--eval", action="store_true", help="Run fixed 12-case hardening evaluation suite")
    parser.add_argument("--manifest", type=Path, help="Validate a JSON deployment manifest (exit 2 if blocked)")
    args = parser.parse_args(argv)
    if args.eval:
        print(json.dumps(evaluate_hardening_suite(), indent=2, sort_keys=True))
        return 0
    if args.manifest:
        res = GatewayHardener().validate(load_manifest_file(args.manifest))
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["approved"] else 2
    parser.error("pass --eval or --manifest <path>")
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
