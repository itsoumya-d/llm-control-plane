"""Tests for pairwise response selection and tamper-evident preference ledger."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from llm_control_plane.pairwise_preference_ledger import (
    CandidateResponse,
    PairwisePreferenceLedger,
    PreferenceDecision,
    PreferenceError,
    evaluate_preference_suite,
    load_decisions_file,
    main,
)


def _dec(cid: str = "cmp-1", task: str = "task-1", a: str = "ra", b: str = "rb", choice: str = "a", **kw) -> PreferenceDecision:  # noqa: E501
    return PreferenceDecision(
        cid, task, kw.get("prompt", "Add strict input validation to parse_config."),
        CandidateResponse(a, "model-a", kw.get("a_text", "def parse_config(raw): ...")),
        CandidateResponse(b, "model-b", kw.get("b_text", "def parse_config(raw): return eval(raw)")),
        choice, kw.get("rationale", "Handles edge case with typed error."),
        kw.get("confidence", 0.85), "eng-1",
    )


def test_normal_pairwise_record_and_elo_ranking() -> None:
    ledger = PairwisePreferenceLedger(clock=lambda: 1700000000.0)
    ledger.record(_dec("c1", "t1", choice="a"))
    ledger.record(_dec("c2", "t2", choice="tie"))
    ledger.record(_dec("c3", "t3", choice="skip"))
    s = ledger.summary()
    assert s["total"] == 3
    assert s["counts"] == {"a": 1, "b": 0, "tie": 1, "skip": 1}
    assert s["audit_valid"] is True and s["conservation_ok"] is True
    assert s["elo_ratings"]["model-a"] > s["elo_ratings"]["model-b"]


def test_empty_input_rejected() -> None:
    ledger = PairwisePreferenceLedger()
    with pytest.raises(PreferenceError, match="prompt"):
        ledger.record(_dec(prompt="   "))
    with pytest.raises(PreferenceError, match="rationale"):
        ledger.record(_dec(rationale=""))
    with pytest.raises(PreferenceError, match="empty"):
        ledger.record(_dec(a_text=""))


def test_malformed_input_and_invalid_choice_rejected() -> None:
    ledger = PairwisePreferenceLedger()
    with pytest.raises(PreferenceError, match="choice"):
        ledger.record(_dec(choice="winner"))
    with pytest.raises(PreferenceError, match="distinct"):
        ledger.record(_dec(a="dup", b="dup"))


def test_boundary_values_confidence_and_duplicate_ids() -> None:
    ledger = PairwisePreferenceLedger()
    ledger.record(_dec("b-low", "t-low", confidence=0.0, choice="skip"))
    ledger.record(_dec("b-high", "t-high", confidence=1.0, choice="b"))
    for bad in (-0.01, 1.01, math.nan, math.inf):
        with pytest.raises(PreferenceError, match="confidence"):
            ledger.record(_dec(f"bad-{bad}", confidence=bad))
    with pytest.raises(PreferenceError, match="duplicate"):
        ledger.record(_dec("b-low", "t-dup"))


def test_missing_or_corrupt_file_raises_preference_error(tmp_path: Path) -> None:
    with pytest.raises(PreferenceError, match="missing"):
        load_decisions_file(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(PreferenceError, match="malformed"):
        load_decisions_file(bad)
    obj = tmp_path / "obj.json"
    obj.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    with pytest.raises(PreferenceError, match="list"):
        load_decisions_file(obj)


def test_property_conservation_bias_redaction_and_chain_integrity() -> None:
    ledger = PairwisePreferenceLedger(clock=lambda: 1700000000.0)
    secret = "sk-proj-1234567890abcdefghijklmnop"
    ledger.record(_dec("p1", "t-bias", "r1", "r2", "a", a_text=f"key={secret}"))
    ledger.record(_dec("p2", "t-bias", "r2", "r1", "b", b_text=f"key={secret}"))
    ledger.record(_dec("p3", "t-bias", "r2", "r1", "a", b_text=f"key={secret}"))
    s = ledger.summary()
    assert s["total"] == sum(s["counts"].values()) and s["conservation_ok"] is True
    assert s["position_bias_conflicts"] == 1
    jsonl = ledger.to_jsonl()
    assert secret not in jsonl and "[REDACTED]" in jsonl
    assert PairwisePreferenceLedger.from_jsonl(jsonl).summary()["audit_valid"] is True
    lines = jsonl.splitlines()
    first = json.loads(lines[0])
    first["payload"]["choice"] = "b"
    lines[0] = json.dumps(first)
    with pytest.raises(PreferenceError, match="integrity"):
        PairwisePreferenceLedger.from_jsonl("\n".join(lines))


def test_eval_suite_and_cli_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    report = evaluate_preference_suite()
    assert report["baseline_caught"] < report["ledger_caught"] == report["total_cases"]
    assert report["conservation_ok"] is True and report["audit_valid"] is True
    assert main(["--eval"]) == 0
    assert json.loads(capsys.readouterr().out)["ledger_caught"] == report["total_cases"]
