"""Integration tests for gcp-workspace-identity-governor adapter in llm-control-plane."""

import importlib.util
import json
from pathlib import Path

import pytest

# Dynamically import adapter from integrations/gcp-workspace-identity-governor/adapter.py
adapter_path = Path(__file__).parent.parent / "integrations" / "gcp-workspace-identity-governor" / "adapter.py"
spec = importlib.util.spec_from_file_location("gcp_identity_adapter", adapter_path)
adapter_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter_module)
GCPIdentityGovernorAdapter = adapter_module.GCPIdentityGovernorAdapter


@pytest.fixture
def adapter():
    base_dir = Path(__file__).parent.parent / "integrations" / "gcp-workspace-identity-governor"
    policy_path = base_dir / "fixtures" / "identity_policy.json"
    return GCPIdentityGovernorAdapter(policy_path=policy_path)


def test_adapter_loads_identity_policy(adapter):
    """Verifies that identity and governance policy loads version 1.0 and Cloud AI Companion scopes."""
    policy = adapter.load_policy()
    assert policy["version"] == "1.0"
    assert policy["max_enterprise_licenses"] == 50
    assert "roles/cloudaicompanion.dataViewer" in policy["allowed_read_scopes"]
    assert "roles/owner" in policy["disallowed_roles"]


def test_adapter_approves_compliant_engineering_request(adapter):
    """Compliant request from Engineering OU with valid service account passes governance."""
    request_fixture = (
        Path(__file__).parent.parent
        / "integrations"
        / "gcp-workspace-identity-governor"
        / "fixtures"
        / "sample_agent_request.json"
    )
    with open(request_fixture, "r", encoding="utf-8") as f:
        req = json.load(f)

    evaluation = adapter.evaluate_caller_access(req)
    assert evaluation["status"] == "APPROVED"
    assert evaluation["compliant"] is True
    assert len(evaluation["security_flags"]) == 0
    assert evaluation["user_email"] == "alice@corp.internal"
    assert evaluation["ou_path"] == "/Engineering"


def test_adapter_rejects_missing_cmek_on_confidential_source(adapter):
    """Confidential sensitivity requires CMEK key, rejecting invocation when missing."""
    req = {
        "request_id": "req-conf-01",
        "user_email": "bob@corp.internal",
        "ou_path": "/Engineering",
        "license_tier": "GEMINI_ENTERPRISE",
        "service_account": "gemini-drive-sync@prod.iam.gserviceaccount.com",
        "sensitivity": "CONFIDENTIAL",
        "cmek_key": None,
    }
    evaluation = adapter.evaluate_caller_access(req)
    assert evaluation["status"] == "REJECTED"
    assert evaluation["compliant"] is False
    assert any("CMEK required for confidential data" in f for f in evaluation["security_flags"])


def test_adapter_flags_overprivileged_service_account(adapter):
    """Service account holding roles/owner is flagged and denied under least-privilege policy."""
    req = {
        "request_id": "req-priv-01",
        "user_email": "carol@corp.internal",
        "ou_path": "/Operations",
        "license_tier": "GEMINI_ENTERPRISE",
        "service_account": "overprivileged-agent@prod.iam.gserviceaccount.com",
        "sensitivity": "INTERNAL",
    }
    evaluation = adapter.evaluate_caller_access(req)
    assert evaluation["status"] == "DENIED"
    assert evaluation["compliant"] is False
    assert any("Overprivileged IAM role roles/owner detected" in f for f in evaluation["security_flags"])


def test_adapter_generates_governance_security_envelope(adapter):
    """Generates tamper-evident audit envelope with sha256 caller hash and ISO timestamp."""
    req = {
        "request_id": "req-env-101",
        "user_email": "alice@corp.internal",
        "ou_path": "/Engineering",
        "license_tier": "GEMINI_ENTERPRISE",
        "service_account": "gemini-drive-sync@prod.iam.gserviceaccount.com",
        "sensitivity": "INTERNAL",
    }
    evaluation = adapter.evaluate_caller_access(req)
    envelope = adapter.generate_security_envelope(req, evaluation)

    assert envelope["governance_status"] == "APPROVED"
    assert envelope["is_compliant"] is True
    assert envelope["caller_hash"].startswith("caller-")
    assert len(envelope["caller_hash"]) > 10
    assert "T" in envelope["audit_timestamp"]
    assert envelope["policy_version"] == "1.0"
    assert envelope["metadata"]["request_id"] == "req-env-101"


def test_adapter_handles_missing_policy_file():
    """Missing policy file raises FileNotFoundError instead of silent approval."""
    bad_adapter = GCPIdentityGovernorAdapter(policy_path=Path("/tmp/nonexistent_policy.json"))
    with pytest.raises(FileNotFoundError, match="Identity policy file not found"):
        bad_adapter.load_policy()


def test_adapter_validates_malformed_email_and_ou(adapter):
    """Rejects malformed emails and OU paths missing leading slash."""
    with pytest.raises(ValueError, match="user_email cannot be empty"):
        adapter.evaluate_caller_access({"user_email": "", "ou_path": "/Eng"})

    with pytest.raises(ValueError, match="Malformed user email"):
        adapter.evaluate_caller_access({"user_email": "not-an-email", "ou_path": "/Eng"})

    with pytest.raises(ValueError, match="Malformed OU path"):
        adapter.evaluate_caller_access({"user_email": "test@corp.internal", "ou_path": "Engineering"})
