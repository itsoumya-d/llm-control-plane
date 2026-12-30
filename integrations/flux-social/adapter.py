"""Subprocess adapter calling flux-social's public lib/support-escalation.ts module.

Calls flux-social without copying its logic, redacts secrets before invocation and
receipt storage, validates ticket bounds, and chains every decision into a SHA-256
verifiable audit receipt sequence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

_SECRET_RE = re.compile(
    r"(?:sk[-_](?:live|test)[-_][A-Za-z0-9]+|sk-[A-Za-z0-9_-]{8,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._\-]{10,}|(?:api_?key|token|secret|password|authorization)\s*[=:]\s*[^\s,;]+)",
    re.IGNORECASE,
)
_VALID_SURFACES = frozenset({"supabase", "stripe", "cloudflare", "dns", "temporal", "auth", "billing", "other"})
_VALID_SEVERITIES = frozenset({"sev1", "sev2", "sev3"})
_GENESIS_HASH = "0" * 64


class FluxSocialError(RuntimeError):
    """Raised when flux-social cannot be reached, times out, or returns invalid JSON."""


def redact_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


def _canonical_json(data: Dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def _validate_ticket(ticket: Dict[str, Any]) -> List[str]:
    flags: List[str] = []
    if not isinstance(ticket, dict):
        return ["ticket must be an object"]
    if not isinstance(ticket.get("id"), str) or not ticket["id"].strip():
        flags.append("missing ticket.id")
    if not isinstance(ticket.get("summary"), str) or not ticket["summary"].strip():
        flags.append("missing ticket.summary")
    if ticket.get("surface") not in _VALID_SURFACES:
        flags.append(f"invalid surface: {ticket.get('surface')}")
    if ticket.get("severity") not in _VALID_SEVERITIES:
        flags.append(f"invalid severity: {ticket.get('severity')}")
    conf = ticket.get("aiConfidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
        flags.append("aiConfidence out of [0, 1]")
    att = ticket.get("aiAttempts")
    if isinstance(att, bool) or not isinstance(att, int) or att < 0:
        flags.append("aiAttempts must be non-negative int")
    if not isinstance(ticket.get("repeatSignature"), str) or not ticket["repeatSignature"].strip():
        flags.append("missing repeatSignature")
    return flags


def _sanitize_ticket(ticket: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(ticket)
    if isinstance(cleaned.get("summary"), str):
        cleaned["summary"] = redact_secrets(cleaned["summary"])
    if isinstance(cleaned.get("userErrorText"), str):
        cleaned["userErrorText"] = redact_secrets(cleaned["userErrorText"])
    return cleaned


def _chain_digest(prev_hash: str, status: str, decision: Optional[Dict[str, Any]], flags: List[str]) -> str:
    payload = _canonical_json({"prev_hash": prev_hash, "status": status, "decision": decision, "flags": flags})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_audit_chain(entries: Sequence[Dict[str, Any]]) -> bool:
    prev = _GENESIS_HASH
    for entry in entries:
        if entry.get("prev_hash") != prev:
            return False
        expected = _chain_digest(prev, str(entry.get("status")), entry.get("decision"), list(entry.get("flags", [])))
        if entry.get("audit_hash") != expected:
            return False
        prev = expected
    return True


class FluxSocialAdapter:
    """Gates and audits AI support triage via flux-social's public triageSupportTicket export."""

    def __init__(
        self,
        flux_social_dir: Optional[Path] = None,
        *,
        runner: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
        timeout_seconds: int = 10,
    ) -> None:
        env_dir = os.environ.get("FLUX_SOCIAL_DIR")
        self.flux_social_dir = Path(flux_social_dir) if flux_social_dir else (Path(env_dir) if env_dir else None)
        self.runner = runner
        self.timeout_seconds = timeout_seconds
        self._last_hash = _GENESIS_HASH

    def _invoke_subprocess(self, ticket: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        if self.flux_social_dir is None:
            raise FluxSocialError("flux_social_dir not configured; pass --flux-social-dir or set FLUX_SOCIAL_DIR")
        module_path = self.flux_social_dir.resolve() / "lib" / "support-escalation.ts"
        if not module_path.is_file():
            raise FluxSocialError(f"flux-social public module not found: {module_path}")
        script = (
            f"import {{ triageSupportTicket }} from {json.dumps(module_path.as_uri())};"
            "const payload = JSON.parse(process.env.FLUX_PAYLOAD || '{}');"
            "console.log(JSON.stringify(triageSupportTicket(payload.ticket, payload.context || {})));"
        )
        env = {**os.environ, "FLUX_PAYLOAD": json.dumps({"ticket": ticket, "context": context})}
        try:
            proc = subprocess.run(
                ["node", "--experimental-strip-types", "--input-type=module", "-e", script],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=env,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise FluxSocialError(redact_secrets(f"flux-social subprocess failed: {exc}")) from exc
        if proc.returncode != 0:
            raise FluxSocialError(redact_secrets(f"flux-social exited {proc.returncode}: {proc.stderr.strip()}"))
        try:
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise FluxSocialError(f"Invalid JSON from flux-social: {exc}") from exc
        if not isinstance(data, dict) or "route" not in data:
            raise FluxSocialError("Malformed response from flux-social: missing 'route'")
        return data

    def triage_and_audit(self, ticket: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ctx = context or {}
        flags = _validate_ticket(ticket)
        if flags:
            status = "REJECT"
            decision = None
        else:
            safe_ticket = _sanitize_ticket(ticket)
            if self.runner is not None:
                try:
                    raw = self.runner(safe_ticket, ctx)
                except Exception as exc:
                    raise FluxSocialError(redact_secrets(f"flux-social runner failed: {exc}")) from exc
                if not isinstance(raw, dict) or "route" not in raw:
                    raise FluxSocialError("Malformed response from runner: missing 'route'")
                decision = raw
            else:
                decision = self._invoke_subprocess(safe_ticket, ctx)
            status = "APPROVED" if decision.get("route") == "auto_resolve" else "ESCALATED"
        prev_hash = self._last_hash
        audit_hash = _chain_digest(prev_hash, status, decision, flags)
        self._last_hash = audit_hash
        return {
            "status": status,
            "decision": decision,
            "audit_hash": audit_hash,
            "prev_hash": prev_hash,
            "flags": flags,
        }


def run_triage_eval(adapter: FluxSocialAdapter, cases_path: Path) -> Dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    results: List[Dict[str, Any]] = []
    receipts: List[Dict[str, Any]] = []
    baseline_matched = 0
    combined_matched = 0
    for case in cases:
        expected = case["expected_route"]
        if expected == "auto_resolve":
            baseline_matched += 1
        receipt = adapter.triage_and_audit(case["ticket"], case.get("context"))
        receipts.append(receipt)
        actual = "REJECT" if receipt["status"] == "REJECT" else receipt["decision"]["route"]
        ok = actual == expected
        if case.get("expect_secret_redacted") and receipt["decision"]:
            summary = receipt["decision"].get("safeSummary", "")
            ok = ok and "[REDACTED]" in summary and "sk-live" not in summary and "AKIA" not in summary
        if ok:
            combined_matched += 1
        results.append({"id": case["id"], "expected": expected, "actual": actual, "ok": ok})
    return {
        "baseline_matched": baseline_matched,
        "combined_matched": combined_matched,
        "total": len(cases),
        "chain_valid": verify_audit_chain(receipts),
        "results": results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate llm-control-plane + flux-social triage integration.")
    parser.add_argument("--eval", action="store_true", help="Run fixed 10-case triage fixture suite.")
    parser.add_argument("--flux-social-dir", type=Path, default=None, help="Path to local flux-social checkout.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).parent / "fixtures" / "triage_cases.json",
        help="Path to JSON fixture cases.",
    )
    args = parser.parse_args(argv)
    if not args.eval:
        parser.print_help()
        return 2
    adapter = FluxSocialAdapter(flux_social_dir=args.flux_social_dir)
    print(json.dumps(run_triage_eval(adapter, args.cases), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
