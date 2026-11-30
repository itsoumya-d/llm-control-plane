"""Adapter integrating gcp-workspace-identity-governor security rules with llm-control-plane."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class GCPIdentityGovernorAdapter:
    """Evaluates LLM control plane requests against GCP IAM, OU, and Gemini Enterprise governance policies."""

    def __init__(self, policy_path: Optional[Path] = None):
        if policy_path is None:
            self.policy_path = Path(__file__).parent / "fixtures" / "identity_policy.json"
        else:
            self.policy_path = Path(policy_path)
        self._policy_cache: Optional[Dict[str, Any]] = None

    def load_policy(self) -> Dict[str, Any]:
        """Loads and parses the identity and governance policy JSON definition."""
        if not self.policy_path.exists():
            raise FileNotFoundError(f"Identity policy file not found at {self.policy_path}")

        with open(self.policy_path, "r", encoding="utf-8") as f:
            policy = json.load(f)

        required_keys = ["version", "max_enterprise_licenses", "allowed_read_scopes"]
        for key in required_keys:
            if key not in policy:
                raise ValueError(f"Malformed identity policy: missing required field '{key}'")

        self._policy_cache = policy
        return policy

    def evaluate_caller_access(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluates an agent model invocation request against identity governance and IAM rules."""
        policy = self._policy_cache or self.load_policy()

        user_email = (request.get("user_email") or "").strip()
        if not user_email:
            raise ValueError("user_email cannot be empty")
        if not re.match(r"^[^@]+@[^@]+\.[^@]+$", user_email):
            raise ValueError(f"Malformed user email: {user_email}")

        ou_path = (request.get("ou_path") or "").strip()
        if not ou_path or not ou_path.startswith("/"):
            raise ValueError(f"Malformed OU path: '{ou_path}' (must start with '/')")

        license_tier = (request.get("license_tier") or "UNLICENSED").upper()
        sensitivity = (request.get("sensitivity") or "INTERNAL").upper()
        cmek_key = request.get("cmek_key")
        sa_email = (request.get("service_account") or "").strip()

        security_flags: List[str] = []
        is_compliant = True

        # 1. License Check
        if license_tier == "UNLICENSED":
            is_compliant = False
            security_flags.append("User is UNLICENSED for enterprise model invocation")

        # 2. CMEK & Data Sensitivity Boundaries
        require_cmek = policy.get("require_cmek_for_confidential", True)
        if sensitivity == "CONFIDENTIAL" and require_cmek and not cmek_key:
            is_compliant = False
            security_flags.append("CMEK required for confidential data source")

        if sensitivity == "RESTRICTED" and policy.get("disallow_restricted_indexing", True):
            is_compliant = False
            security_flags.append("Restricted data ingestion disallowed by enterprise policy")

        # 3. Service Account IAM Audit
        disallowed_roles = set(policy.get("disallowed_roles", ["roles/owner", "roles/editor"]))
        allowed_scopes = set(policy.get("allowed_read_scopes", []))
        sa_registry = policy.get("service_accounts", {})

        if sa_email:
            if sa_email not in sa_registry:
                is_compliant = False
                security_flags.append(f"Unregistered service account: {sa_email}")
            else:
                sa_info = sa_registry[sa_email]
                assigned_roles = set(sa_info.get("roles", []))
                overprivileged = assigned_roles.intersection(disallowed_roles)
                if overprivileged:
                    is_compliant = False
                    for r in overprivileged:
                        security_flags.append(f"Overprivileged IAM role {r} detected")

                # Verify scoped data read access
                if not assigned_roles.intersection(allowed_scopes):
                    is_compliant = False
                    security_flags.append(f"Service account lacks required read scope in {allowed_scopes}")

        has_denied = any("Overprivileged" in f or "UNLICENSED" in f for f in security_flags)
        status = "APPROVED" if is_compliant else ("DENIED" if has_denied else "REJECTED")

        return {
            "status": status,
            "compliant": is_compliant,
            "user_email": user_email,
            "ou_path": ou_path,
            "license_tier": license_tier,
            "sensitivity": sensitivity,
            "security_flags": security_flags,
            "policy_version": policy.get("version", "1.0"),
        }

    def generate_security_envelope(self, request: Dict[str, Any], evaluation: Dict[str, Any]) -> Dict[str, Any]:
        """Generates a tamper-evident security envelope attaching identity governance receipts to model requests."""
        timestamp = datetime.now(timezone.utc).isoformat()
        caller_str = f"{request.get('user_email')}|{request.get('ou_path')}|{request.get('request_id')}|{timestamp}"
        caller_hash = hashlib.sha256(caller_str.encode("utf-8")).hexdigest()[:16]

        return {
            "governance_status": evaluation.get("status", "DENIED"),
            "is_compliant": evaluation.get("compliant", False),
            "caller_hash": f"caller-{caller_hash}",
            "audit_timestamp": timestamp,
            "policy_version": evaluation.get("policy_version", "1.0"),
            "security_flags": evaluation.get("security_flags", []),
            "metadata": {
                "request_id": request.get("request_id", "req-unknown"),
                "user_email": request.get("user_email", ""),
                "ou_path": request.get("ou_path", ""),
                "license_tier": request.get("license_tier", ""),
                "sensitivity": request.get("sensitivity", ""),
            },
        }
