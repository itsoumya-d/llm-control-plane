"""High-throughput, low-latency Identity & Access Management (IAM) service.

Provides OIDC/OAuth2-compatible token issuance, HMAC-SHA256 signature verification,
session validation, token rotation with replay defense, and in-memory revocation blocklisting.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

MAX_PAYLOAD_BYTES = 16384


class IdentityError(Exception):
    """Base exception for identity and access management errors."""


class TokenValidationError(IdentityError):
    """Raised when token validation fails due to format, signature, or claims mismatch."""


class TokenExpiredError(IdentityError):
    """Raised when a token has exceeded its expiration timestamp."""


class TokenRevokedError(IdentityError):
    """Raised when an issued token or session has been explicitly revoked."""


@dataclass
class TokenPayload:
    """Decoded representation of an identity token payload."""

    sub: str
    iss: str
    aud: str
    exp: int
    iat: int
    jti: str
    roles: list[str] = field(default_factory=list)
    session_id: str | None = None
    custom_claims: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert payload to claims dictionary."""
        data: dict[str, Any] = {
            "sub": self.sub,
            "iss": self.iss,
            "aud": self.aud,
            "exp": self.exp,
            "iat": self.iat,
            "jti": self.jti,
            "roles": list(self.roles),
        }
        if self.session_id:
            data["session_id"] = self.session_id
        if self.custom_claims:
            data["custom_claims"] = self.custom_claims
        return data


@dataclass
class VerificationResult:
    """Outcome of token signature, timing, and revocation verification."""

    valid: bool
    claims: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    revoked: bool = False
    expired: bool = False


def _b64url_encode(data: bytes) -> str:
    """Encode bytes into URL-safe base64 without trailing padding."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    """Decode URL-safe base64 string with automatic padding restoration."""
    rem = len(segment) % 4
    if rem > 0:
        segment += "=" * (4 - rem)
    return base64.urlsafe_b64decode(segment.encode("ascii"))


class IdentityAccessManager:
    """Manages high-throughput token issuance, cryptographic verification, and revocation."""

    def __init__(
        self,
        secret_key: str,
        issuer: str = "https://identity.controlplane.local",
        default_ttl_seconds: int = 3600,
        clock_skew_seconds: int = 60,
    ) -> None:
        if not secret_key or not isinstance(secret_key, str) or not secret_key.strip():
            raise ValueError("secret_key must be a non-empty string.")
        if not issuer or not isinstance(issuer, str) or not issuer.strip():
            raise ValueError("issuer must be a non-empty string.")
        if default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be positive.")
        if clock_skew_seconds < 0:
            raise ValueError("clock_skew_seconds must be non-negative.")

        self._secret_bytes = secret_key.encode("utf-8")
        self.issuer = issuer
        self.default_ttl = default_ttl_seconds
        self.clock_skew = clock_skew_seconds

        self._lock = threading.Lock()
        # Maps jti or session_id -> revocation unix timestamp
        self._revoked_tokens: dict[str, float] = {}
        self._revoked_sessions: dict[str, float] = {}

    def issue_token(
        self,
        subject: str,
        audience: str,
        roles: list[str] | None = None,
        session_id: str | None = None,
        custom_claims: dict[str, Any] | None = None,
        ttl_seconds: int | None = None,
    ) -> str:
        """Issue a cryptographically signed HMAC-SHA256 JWT token."""
        if not subject or not isinstance(subject, str) or not subject.strip():
            raise ValueError("subject must be a non-empty string.")
        if not audience or not isinstance(audience, str) or not audience.strip():
            raise ValueError("audience must be a non-empty string.")

        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl
        if ttl <= 0:
            raise ValueError("ttl_seconds must be positive.")

        now = int(time.time())
        jti = str(uuid.uuid4())
        payload = TokenPayload(
            sub=subject.strip(),
            iss=self.issuer,
            aud=audience.strip(),
            exp=now + ttl,
            iat=now,
            jti=jti,
            roles=list(roles) if roles else [],
            session_id=session_id.strip() if session_id and session_id.strip() else None,
            custom_claims=dict(custom_claims) if custom_claims else {},
        )

        header_bytes = json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
        payload_bytes = json.dumps(payload.to_dict(), separators=(",", ":")).encode("utf-8")

        if len(payload_bytes) > MAX_PAYLOAD_BYTES:
            raise ValueError(f"Payload size ({len(payload_bytes)} bytes) exceeds maximum of {MAX_PAYLOAD_BYTES} bytes.")

        h_enc = _b64url_encode(header_bytes)
        p_enc = _b64url_encode(payload_bytes)
        signing_input = f"{h_enc}.{p_enc}".encode("ascii")

        sig = hmac.new(self._secret_bytes, signing_input, hashlib.sha256).digest()
        sig_enc = _b64url_encode(sig)

        return f"{h_enc}.{p_enc}.{sig_enc}"

    def verify_token(
        self,
        token: str,
        expected_audience: str | None = None,
        required_roles: list[str] | None = None,
    ) -> VerificationResult:
        """Validate signature, expiration, audience, roles, and revocation status."""
        if not token or not isinstance(token, str) or not token.strip():
            return VerificationResult(valid=False, error="Token must be a non-empty string.")

        parts = token.strip().split(".")
        if len(parts) != 3:
            return VerificationResult(valid=False, error="Malformed token: expected header.payload.signature.")

        h_enc, p_enc, sig_enc = parts
        signing_input = f"{h_enc}.{p_enc}".encode("ascii")
        expected_sig = hmac.new(self._secret_bytes, signing_input, hashlib.sha256).digest()

        try:
            provided_sig = _b64url_decode(sig_enc)
        except Exception:
            return VerificationResult(valid=False, error="Malformed signature base64 encoding.")

        if not hmac.compare_digest(expected_sig, provided_sig):
            return VerificationResult(valid=False, error="Invalid signature.")

        try:
            payload_raw = _b64url_decode(p_enc)
            if len(payload_raw) > MAX_PAYLOAD_BYTES:
                return VerificationResult(valid=False, error="Payload exceeds allowed maximum byte length.")
            claims = json.loads(payload_raw.decode("utf-8"))
        except Exception as e:
            return VerificationResult(valid=False, error=f"Malformed payload JSON: {e}")

        now = int(time.time())
        exp = claims.get("exp")
        if exp is None or not isinstance(exp, (int, float)):
            return VerificationResult(valid=False, error="Missing or non-numeric 'exp' claim.", claims=claims)

        # Expiration with clock skew
        if now > (exp + self.clock_skew):
            return VerificationResult(
                valid=False,
                error=f"Token expired at {exp} (current time {now}).",
                expired=True,
                claims=claims,
            )

        jti = claims.get("jti")
        session_id = claims.get("session_id")

        with self._lock:
            if jti and jti in self._revoked_tokens:
                return VerificationResult(valid=False, error=f"Token '{jti}' is revoked.", revoked=True, claims=claims)
            if session_id and session_id in self._revoked_sessions:
                return VerificationResult(
                    valid=False,
                    error=f"Session '{session_id}' is revoked.",
                    revoked=True,
                    claims=claims,
                )

        if expected_audience:
            token_aud = claims.get("aud")
            if token_aud != expected_audience.strip():
                return VerificationResult(
                    valid=False,
                    error=f"Audience mismatch: expected '{expected_audience}', got '{token_aud}'.",
                    claims=claims,
                )

        if required_roles:
            token_roles = set(claims.get("roles") or [])
            missing_roles = [r for r in required_roles if r not in token_roles]
            if missing_roles:
                return VerificationResult(
                    valid=False,
                    error=f"Missing required roles: {missing_roles}.",
                    claims=claims,
                )

        return VerificationResult(valid=True, claims=claims)

    def rotate_token(
        self,
        token: str,
        expected_audience: str | None = None,
        new_ttl_seconds: int | None = None,
    ) -> tuple[str, VerificationResult]:
        """Atomically revoke the provided token and issue a fresh replacement token."""
        result = self.verify_token(token, expected_audience=expected_audience)
        if not result.valid:
            if result.revoked:
                raise TokenRevokedError(f"Cannot rotate revoked token: {result.error}")
            if result.expired:
                raise TokenExpiredError(f"Cannot rotate expired token: {result.error}")
            raise TokenValidationError(f"Cannot rotate invalid token: {result.error}")

        claims = result.claims
        jti = claims.get("jti")
        if jti:
            self.revoke_token(jti, reason="rotated")

        new_token = self.issue_token(
            subject=claims["sub"],
            audience=claims["aud"],
            roles=claims.get("roles"),
            session_id=claims.get("session_id"),
            custom_claims=claims.get("custom_claims"),
            ttl_seconds=new_ttl_seconds,
        )
        return new_token, result

    def revoke_token(self, token_or_jti: str, reason: str = "revoked") -> None:
        """Revoke a token by jti identifier or full token string."""
        if not token_or_jti or not isinstance(token_or_jti, str) or not token_or_jti.strip():
            return
        candidate = token_or_jti.strip()
        jti = candidate
        if "." in candidate:
            parts = candidate.split(".")
            if len(parts) == 3:
                try:
                    p = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
                    jti = p.get("jti") or candidate
                except Exception:
                    jti = candidate

        with self._lock:
            self._revoked_tokens[jti] = time.time()

    def revoke_session(self, session_id: str) -> None:
        """Revoke all tokens associated with an active session identifier."""
        if not session_id or not isinstance(session_id, str) or not session_id.strip():
            return
        with self._lock:
            self._revoked_sessions[session_id.strip()] = time.time()

    def federate_claims(
        self,
        upstream_claims: dict[str, Any],
        idp_name: str,
        role_mapping: dict[str, list[str]] | None = None,
    ) -> TokenPayload:
        """Normalize upstream Identity Provider claims (e.g. AWS Cognito, Keycloak) into a TokenPayload."""
        if not isinstance(upstream_claims, dict) or not upstream_claims:
            raise ValueError("upstream_claims must be a non-empty dictionary.")
        if not idp_name or not isinstance(idp_name, str) or not idp_name.strip():
            raise ValueError("idp_name must be a non-empty string.")

        sub = upstream_claims.get("sub") or upstream_claims.get("username")
        if not sub:
            raise ValueError("Upstream claims lack subject identifier ('sub' or 'username').")

        # Map groups/roles from Keycloak ('realm_access.roles') or Cognito ('cognito:groups')
        raw_groups: list[str] = []
        if "cognito:groups" in upstream_claims:
            raw_groups.extend(upstream_claims["cognito:groups"])
        if "realm_access" in upstream_claims and isinstance(upstream_claims["realm_access"], dict):
            raw_groups.extend(upstream_claims["realm_access"].get("roles", []))
        if "roles" in upstream_claims and isinstance(upstream_claims["roles"], list):
            raw_groups.extend(upstream_claims["roles"])

        mapped_roles: set[str] = set()
        if role_mapping:
            for g in raw_groups:
                if g in role_mapping:
                    mapped_roles.update(role_mapping[g])
        else:
            mapped_roles.update(raw_groups)

        now = int(time.time())
        return TokenPayload(
            sub=f"{idp_name.strip()}:{sub}",
            iss=self.issuer,
            aud=upstream_claims.get("aud") or "llm-control-plane",
            exp=now + self.default_ttl,
            iat=now,
            jti=str(uuid.uuid4()),
            roles=sorted(mapped_roles),
            session_id=upstream_claims.get("session_id") or upstream_claims.get("sid"),
            custom_claims={"idp": idp_name.strip(), "email": upstream_claims.get("email")},
        )
