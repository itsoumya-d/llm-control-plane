from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_ADAPTER_PATH = Path(__file__).resolve().parent.parent / "integrations" / "flux-social" / "adapter.py"
_SPEC = importlib.util.spec_from_file_location("flux_social_adapter", _ADAPTER_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["flux_social_adapter"] = _MOD
_SPEC.loader.exec_module(_MOD)

FluxSocialAdapter = _MOD.FluxSocialAdapter
FluxSocialError = _MOD.FluxSocialError
run_triage_eval = _MOD.run_triage_eval
verify_audit_chain = _MOD.verify_audit_chain
_CASES_PATH = Path(__file__).resolve().parent.parent / "integrations" / "flux-social" / "fixtures" / "triage_cases.json"


def _contract_runner(ticket: dict, ctx: dict) -> dict:
    """In-process stub matching flux-social's public TriageDecision contract."""
    sig = ticket["repeatSignature"].strip().lower()
    known = {s.strip().lower() for s in ctx.get("knownKbSignatures", [])}
    repeat = ctx.get("recentSignatureCounts", {}).get(sig, 0) + 1
    if ticket["severity"] == "sev1":
        route = "escalate_human_oncall"
    elif repeat >= 3:
        route = "escalate_product_bug"
    elif sig in known and ticket["aiConfidence"] >= 0.85 and ticket["aiAttempts"] <= 2:
        route = "auto_resolve"
    else:
        route = "kb_update_and_reply"
    return {"ticketId": ticket["id"], "route": route, "repeatCount": repeat, "safeSummary": ticket["summary"]}


def _base_ticket(**kw) -> dict:
    base = {
        "id": "t-ok",
        "surface": "auth",
        "summary": "Login issue",
        "aiConfidence": 0.92,
        "aiAttempts": 1,
        "severity": "sev3",
        "repeatSignature": "auth-login",
        "evidenceAttached": True,
    }
    return {**base, **kw}


def test_normal_auto_resolve_and_audit_chain() -> None:
    adapter = FluxSocialAdapter(runner=_contract_runner)
    r = adapter.triage_and_audit(_base_ticket(), {"knownKbSignatures": ["auth-login"]})
    assert r["status"] == "APPROVED"
    assert r["decision"]["route"] == "auto_resolve"
    assert verify_audit_chain([r]) is True


def test_empty_and_malformed_tickets_rejected() -> None:
    adapter = FluxSocialAdapter(runner=_contract_runner)
    for bad in (
        _base_ticket(id="  "),
        _base_ticket(severity="sev9"),
        _base_ticket(aiConfidence=1.2),
        _base_ticket(aiAttempts=-1),
    ):
        r = adapter.triage_and_audit(bad)
        assert r["status"] == "REJECT"
        assert r["decision"] is None
        assert r["flags"]


def test_secret_redaction_before_subprocess_and_receipt() -> None:
    seen: list[str] = []

    def _spy(ticket: dict, _ctx: dict) -> dict:
        seen.append(ticket["summary"])
        return {"ticketId": ticket["id"], "route": "kb_update_and_reply", "safeSummary": ticket["summary"]}

    adapter = FluxSocialAdapter(runner=_spy)
    r = adapter.triage_and_audit(_base_ticket(summary="Error with sk-live12345678 and AKIAIOSFODNN7EXAMPLE"))
    assert "sk-live12345678" not in seen[0]
    assert "AKIAIOSFODNN7EXAMPLE" not in seen[0]
    assert "[REDACTED]" in r["decision"]["safeSummary"]


def test_missing_repo_dir_and_bad_runner_json(tmp_path: Path) -> None:
    with pytest.raises(FluxSocialError):
        FluxSocialAdapter(flux_social_dir=tmp_path / "missing").triage_and_audit(_base_ticket())
    with pytest.raises(FluxSocialError):
        FluxSocialAdapter(runner=lambda _t, _c: {"ok": True}).triage_and_audit(_base_ticket())  # type: ignore[arg-type]


def test_subprocess_timeout_handled() -> None:
    def _boom(_t: dict, _c: dict) -> dict:
        raise TimeoutError("node timeout with Bearer supersecretvalue123")

    with pytest.raises(FluxSocialError) as exc:
        FluxSocialAdapter(runner=_boom).triage_and_audit(_base_ticket())
    assert "supersecretvalue123" not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)


def test_property_audit_chain_detects_tampering() -> None:
    adapter = FluxSocialAdapter(runner=_contract_runner)
    r1 = adapter.triage_and_audit(_base_ticket(id="t1"), {"knownKbSignatures": ["auth-login"]})
    r2 = adapter.triage_and_audit(_base_ticket(id="t2", severity="sev1"))
    assert verify_audit_chain([r1, r2]) is True
    tampered = dict(r2, status="APPROVED")
    assert verify_audit_chain([r1, tampered]) is False


def test_fixture_eval_matches_all_ten_cases() -> None:
    res = run_triage_eval(FluxSocialAdapter(runner=_contract_runner), _CASES_PATH)
    assert res["baseline_matched"] == 4
    assert res["combined_matched"] == 10
    assert res["total"] == 10
    assert all(item["ok"] for item in res["results"])
    assert json.loads(_CASES_PATH.read_text(encoding="utf-8"))[0]["id"] == "ok-auth-kb"
