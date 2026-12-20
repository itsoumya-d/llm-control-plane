"""Integration tests for llm-control-plane + survey-analytics-privacy-runtime."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

adapter = import_module("integrations.survey-analytics-privacy-runtime.adapter")
PrivacyBridgeError = adapter.PrivacyBridgeError
evaluate_llm_batch = adapter.evaluate_llm_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
SIBLING_RUNTIME = REPO_ROOT.parent / "survey-analytics-privacy-runtime"


def _load_cases() -> list[dict[str, Any]]:
    return json.loads(adapter.DEFAULT_CASES_PATH.read_text(encoding="utf-8"))


def test_eval_improves_accuracy_over_llm_score_baseline() -> None:
    summary = evaluate_llm_batch(_load_cases())
    assert summary["rows_in"] == 12
    assert summary["rows_out"] == 4
    assert summary["rows_rejected"] == 8
    assert summary["baseline_matched"] == 7
    assert summary["combined_matched"] == 12


def test_blocks_abdm_k_anonymity_violation_with_source_url() -> None:
    cases = {c["case_id"]: c for c in _load_cases()}
    res = evaluate_llm_batch([cases["l07-block-k-anonymity-4"]])["results"][0]
    assert res["decision"] == "block"
    assert res["reasons"][0]["rule_id"] == "in-abdm-k-anonymity"
    assert "abdm.gov.in" in res["reasons"][0]["source_url"]


def test_blocks_cert_in_log_retention_and_null() -> None:
    cases = {c["case_id"]: c for c in _load_cases()}
    for cid in ("l09-block-retention-90d", "l10-block-retention-null"):
        res = evaluate_llm_batch([cases[cid]])["results"][0]
        assert res["decision"] == "block"
        assert res["reasons"][0]["rule_id"] == "in-cert-log-retention-days"


def test_blocks_dpdp_minors_without_parental_consent() -> None:
    cases = {c["case_id"]: c for c in _load_cases()}
    res = evaluate_llm_batch([cases["l11-block-minors-no-consent"]])["results"][0]
    assert res["decision"] == "block"
    assert res["reasons"][0]["rule_id"] == "in-dpdp-minor-age-threshold"
    assert "meity.gov.in" in res["reasons"][0]["source_url"]


def test_reads_thresholds_from_pack_data(tmp_path: Path) -> None:
    pack_path = tmp_path / "data" / "packs" / "in" / "rules.json"
    pack_path.parent.mkdir(parents=True)
    pack_path.write_text(
        json.dumps(
            {
                "country": "in",
                "name": "Custom",
                "rules": [
                    {
                        "id": "custom-k",
                        "metric": "k_anonymity",
                        "threshold": 25,
                        "source_url": "https://abdm.gov.in/home/ndhm_policy",
                        "checked_on": "2026-11-28",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    case = _load_cases()[0]  # cohort_k=14 passes k=10, must block at k=25
    res = evaluate_llm_batch([case], runtime_dir=tmp_path)["results"][0]
    assert res["decision"] == "block"
    assert res["reasons"][0]["rule_id"] == "custom-k"


def test_row_conservation_and_idempotency() -> None:
    cases = _load_cases()
    first = evaluate_llm_batch(cases)
    second = evaluate_llm_batch(cases)
    assert first["rows_in"] == first["rows_out"] + first["rows_rejected"]
    assert first["results"] == second["results"]


def test_rejects_empty_malformed_and_missing_inputs(tmp_path: Path) -> None:
    with pytest.raises(PrivacyBridgeError, match="non-empty"):
        evaluate_llm_batch([])
    with pytest.raises(PrivacyBridgeError, match="Could not find"):
        evaluate_llm_batch(_load_cases()[:1], runtime_dir=tmp_path / "missing")
    bad_pack = tmp_path / "data" / "packs" / "in" / "rules.json"
    bad_pack.parent.mkdir(parents=True)
    bad_pack.write_text("{bad-json", encoding="utf-8")
    with pytest.raises(PrivacyBridgeError, match="malformed"):
        evaluate_llm_batch(_load_cases()[:1], runtime_dir=tmp_path)


@pytest.mark.skipif(
    not (SIBLING_RUNTIME / "data" / "packs" / "in" / "rules.json").is_file(),
    reason="sibling survey-analytics-privacy-runtime checkout not present",
)
def test_live_sibling_checkout_end_to_end() -> None:
    summary = evaluate_llm_batch(_load_cases(), runtime_dir=SIBLING_RUNTIME)
    assert summary["rows_in"] == 12
    assert summary["combined_matched"] == 12
    assert any(w.startswith("stale:") for r in summary["results"] for w in r["warnings"])
