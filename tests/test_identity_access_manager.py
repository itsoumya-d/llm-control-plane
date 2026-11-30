"""Unit tests for IdentityAccessManager: issuance, verification, rotation, revocation, and federation."""

import time

import pytest

from llm_control_plane.identity_access_manager import (
    IdentityAccessManager,
    TokenRevokedError,
)


def test_identity_token_issuance_and_verification_normal() -> None:
    """1. Normal case: valid token issues with correct claims, signature verifies, and payload matches."""
    iam = IdentityAccessManager(secret_key="top-secret-signing-key-12345", issuer="https://auth.internal")

    token = iam.issue_token(
        subject="usr_agent_001",
        audience="llm-control-plane",
        roles=["inference.read", "gateway.execute"],
        session_id="sess_live_999",
        custom_claims={"tenant_id": "tenant_enterprise_a"},
        ttl_seconds=300,
    )

    assert isinstance(token, str)
    assert len(token.split(".")) == 3

    result = iam.verify_token(token, expected_audience="llm-control-plane", required_roles=["inference.read"])
    assert result.valid is True
    assert result.error is None
    assert result.claims["sub"] == "usr_agent_001"
    assert result.claims["iss"] == "https://auth.internal"
    assert result.claims["aud"] == "llm-control-plane"
    assert "gateway.execute" in result.claims["roles"]
    assert result.claims["session_id"] == "sess_live_999"
    assert result.claims["custom_claims"]["tenant_id"] == "tenant_enterprise_a"


def test_identity_token_empty_input_rejected() -> None:
    """2. Empty input: empty/whitespace secrets, subjects, or audiences raise ValueError."""
    with pytest.raises(ValueError, match="secret_key must be a non-empty string"):
        IdentityAccessManager(secret_key="")

    with pytest.raises(ValueError, match="secret_key must be a non-empty string"):
        IdentityAccessManager(secret_key="   ")

    iam = IdentityAccessManager(secret_key="valid-secret-key")

    with pytest.raises(ValueError, match="subject must be a non-empty string"):
        iam.issue_token(subject="", audience="test-aud")

    with pytest.raises(ValueError, match="audience must be a non-empty string"):
        iam.issue_token(subject="user1", audience="  ")

    empty_verify = iam.verify_token("")
    assert empty_verify.valid is False
    assert "non-empty string" in str(empty_verify.error)


def test_identity_token_malformed_jwt_rejected() -> None:
    """3. Malformed input: non-three-part strings, invalid base64, or corrupted JSON fail verification."""
    iam = IdentityAccessManager(secret_key="valid-secret-key")

    res_parts = iam.verify_token("header.only")
    assert res_parts.valid is False
    assert "Malformed token: expected header.payload.signature" in str(res_parts.error)

    res_b64 = iam.verify_token("invalid!base64.invalid!payload.invalid!signature")
    assert res_b64.valid is False

    # Valid signature format but corrupted JSON payload
    import base64
    h = base64.urlsafe_b64encode(b'{"alg":"HS256"}').rstrip(b"=").decode("ascii")
    p = base64.urlsafe_b64encode(b'not a json string').rstrip(b"=").decode("ascii")
    import hashlib
    import hmac
    sig = base64.urlsafe_b64encode(
        hmac.new(b"valid-secret-key", f"{h}.{p}".encode("ascii"), hashlib.sha256).digest()
    ).rstrip(b"=").decode("ascii")
    bad_json_token = f"{h}.{p}.{sig}"

    res_json = iam.verify_token(bad_json_token)
    assert res_json.valid is False
    assert "Malformed payload JSON" in str(res_json.error)


def test_identity_token_boundary_expiration_and_clock_skew() -> None:
    """4. Boundary values: token within clock skew succeeds; token beyond clock skew fails."""
    # Clock skew of 5 seconds, TTL of 1 second
    iam = IdentityAccessManager(secret_key="test-key", default_ttl_seconds=1, clock_skew_seconds=5)

    token = iam.issue_token(subject="usr_boundary", audience="api_gateway", ttl_seconds=1)

    # Immediately verify (normal)
    v1 = iam.verify_token(token)
    assert v1.valid is True

    # Sleep 2 seconds (past TTL 1s, but within clock skew 5s)
    time.sleep(2)
    v2 = iam.verify_token(token)
    assert v2.valid is True, "Token must pass within allowed clock skew boundary"

    # Zero clock skew manager must immediately reject expired token
    strict_iam = IdentityAccessManager(secret_key="test-key", clock_skew_seconds=0)
    v3 = strict_iam.verify_token(token)
    assert v3.valid is False
    assert v3.expired is True


def test_identity_token_revocation_and_replay_defense() -> None:
    """5. Revocation & rotation: revoked token fails verification; replay of old rotated token is rejected."""
    iam = IdentityAccessManager(secret_key="test-key")

    token = iam.issue_token(subject="usr_rotate", audience="api_gateway", session_id="sess_123")
    v_initial = iam.verify_token(token)
    assert v_initial.valid is True

    # Rotate token
    new_token, old_res = iam.rotate_token(token, expected_audience="api_gateway")
    assert old_res.valid is True
    assert new_token != token

    # Verification of old token must now FAIL as revoked
    v_old = iam.verify_token(token)
    assert v_old.valid is False
    assert v_old.revoked is True
    assert "is revoked" in str(v_old.error)

    # Attempting to rotate the old revoked token must raise TokenRevokedError
    with pytest.raises(TokenRevokedError):
        iam.rotate_token(token)

    # Verification of new token must SUCCEED
    v_new = iam.verify_token(new_token)
    assert v_new.valid is True

    # Session revocation invalidates all tokens in session
    iam.revoke_session("sess_123")
    v_session = iam.verify_token(new_token)
    assert v_session.valid is False
    assert v_session.revoked is True
    assert "Session 'sess_123' is revoked" in str(v_session.error)


def test_identity_token_invariance_signature_tamper_rejected() -> None:
    """6. Invariance property: any tampering of header or payload claims causes signature mismatch."""
    iam = IdentityAccessManager(secret_key="super-secure-key")
    token = iam.issue_token(subject="usr_immutable", audience="billing_api", roles=["user"])

    h_enc, p_enc, sig_enc = token.split(".")

    # Tamper payload to escalate role to admin
    import base64
    import json
    p_dict = json.loads(base64.urlsafe_b64decode(p_enc + "==").decode("utf-8"))
    p_dict["roles"] = ["admin", "superadmin"]
    tampered_p_enc = base64.urlsafe_b64encode(json.dumps(p_dict).encode("utf-8")).rstrip(b"=").decode("ascii")

    tampered_token = f"{h_enc}.{tampered_p_enc}.{sig_enc}"
    result = iam.verify_token(tampered_token)
    assert result.valid is False
    assert result.error == "Invalid signature."


def test_identity_token_federate_claims_from_upstream_idp() -> None:
    """7. Federation: maps Cognito and Keycloak upstream claims into normalized TokenPayload."""
    iam = IdentityAccessManager(secret_key="test-key")

    cognito_claims = {
        "sub": "cognito_user_9988",
        "email": "user@enterprise.com",
        "cognito:groups": ["Engineering", "SecurityAuditors"],
        "aud": "control-plane-app",
    }
    role_mapping = {
        "Engineering": ["developer", "operator"],
        "SecurityAuditors": ["auditor"],
    }

    payload = iam.federate_claims(cognito_claims, idp_name="aws_cognito", role_mapping=role_mapping)
    assert payload.sub == "aws_cognito:cognito_user_9988"
    assert payload.aud == "control-plane-app"
    assert "auditor" in payload.roles
    assert "developer" in payload.roles
    assert payload.custom_claims["idp"] == "aws_cognito"
    assert payload.custom_claims["email"] == "user@enterprise.com"
