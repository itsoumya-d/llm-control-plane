"""Adapter reading survey-analytics-privacy-runtime public pack and watch JSON files."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DEFAULT_FIXTURE_RUNTIME = FIXTURES_DIR / "privacy_runtime_checkout"
DEFAULT_CASES_PATH = FIXTURES_DIR / "cases.json"


class PrivacyBridgeError(RuntimeError):
    """Raised when runtime artifacts or LLM privacy cases are missing or malformed."""


def resolve_runtime_dir(runtime_dir: Path | str | None = None, *, country: str = "in") -> Path:
    """Resolve an explicit path, SURVEY_PRIVACY_RUNTIME_DIR, sibling repo, or bundled fixture."""
    code = (country or "").strip().lower()
    if not code:
        raise PrivacyBridgeError("country must be non-empty")

    if runtime_dir is not None:
        cand = Path(runtime_dir)
        if (cand / "data" / "packs" / code / "rules.json").is_file():
            return cand.resolve()
        raise PrivacyBridgeError(f"Could not find data/packs/{code}/rules.json under {cand}")

    candidates: list[Path] = []
    if env_dir := os.environ.get("SURVEY_PRIVACY_RUNTIME_DIR"):
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            REPO_ROOT.parent / "survey-analytics-privacy-runtime",
            REPO_ROOT.parent.parent / "survey-analytics-privacy-runtime",
            DEFAULT_FIXTURE_RUNTIME,
        ]
    )
    for cand in candidates:
        if (cand / "data" / "packs" / code / "rules.json").is_file():
            return cand.resolve()
    raise PrivacyBridgeError(f"Could not find data/packs/{code}/rules.json in any search root")


def load_privacy_pack_and_watch(
    country: str = "in",
    runtime_dir: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load survey-analytics-privacy-runtime's public rules.json and optional watch/latest.json."""
    code = (country or "").strip().lower()
    root = resolve_runtime_dir(runtime_dir, country=code)
    pack_path = root / "data" / "packs" / code / "rules.json"
    try:
        pack = json.loads(pack_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PrivacyBridgeError(f"malformed privacy pack at {pack_path}: {exc}") from exc
    if not isinstance(pack, dict) or not isinstance(pack.get("rules"), list) or not pack["rules"]:
        raise PrivacyBridgeError(f"malformed privacy pack schema at {pack_path}")

    watch_path = root / "watch" / "latest.json"
    watch: dict[str, Any] = {}
    if watch_path.is_file():
        try:
            watch = json.loads(watch_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PrivacyBridgeError(f"malformed watch index at {watch_path}: {exc}") from exc
    return pack, watch


def _check_case(
    case: dict[str, Any],
    min_llm_score: float,
    runtime_dir: Path | str | None,
) -> tuple[dict[str, Any], bool]:
    if not isinstance(case, dict):
        raise PrivacyBridgeError("case must be a JSON object")
    cid = str(case.get("case_id", "")).strip()
    country = str(case.get("country", "in")).strip().lower()
    score = case.get("llm_score")
    if not cid or isinstance(score, bool) or not isinstance(score, (int, float)):
        raise PrivacyBridgeError("case requires non-empty case_id and numeric llm_score")

    pack, watch = load_privacy_pack_and_watch(country=country, runtime_dir=runtime_dir)
    sources = watch.get("sources", {}) if isinstance(watch, dict) else {}

    reasons: list[dict[str, str]] = []
    warnings: list[str] = []
    llm_ok = float(score) >= min_llm_score
    if not llm_ok:
        reasons.append({"rule_id": "llm-eval-score", "why": f"llm_score={score} < {min_llm_score}"})

    for rule in pack["rules"]:
        rid = str(rule.get("id", ""))
        metric = str(rule.get("metric", ""))
        threshold = rule.get("threshold")
        src = str(rule.get("source_url", ""))
        checked_on = str(rule.get("checked_on", ""))
        if isinstance(sources, dict) and src in sources:
            changed = str(sources[src].get("last_changed", ""))
            if changed and checked_on and changed > checked_on:
                warnings.append(f"stale:{rid} (checked={checked_on}, changed={changed})")
        if not isinstance(threshold, (int, float)):
            continue
        if metric == "k_anonymity":
            k_val = case.get("cohort_k")
            if isinstance(k_val, bool) or not isinstance(k_val, (int, float)) or k_val < threshold:
                reasons.append(
                    {"rule_id": rid, "why": f"cohort_k={k_val} < {int(threshold)}", "source_url": src}
                )
        elif metric == "log_retention_days":
            days = case.get("log_retention_days")
            if isinstance(days, bool) or not isinstance(days, (int, float)) or days < threshold:
                reasons.append(
                    {"rule_id": rid, "why": f"log_retention_days={days} < {int(threshold)}", "source_url": src}
                )
        elif metric == "minor_age_years":
            if case.get("has_minors") is True and case.get("parental_consent_enabled") is not True:
                reasons.append(
                    {
                        "rule_id": rid,
                        "why": f"minors (<{int(threshold)}y) missing parental consent",
                        "source_url": src,
                    }
                )

    outcome = {
        "case_id": cid,
        "country": country,
        "decision": "allow" if not reasons else "block",
        "llm_ok": llm_ok,
        "reasons": reasons,
        "warnings": warnings,
    }
    return outcome, llm_ok


def evaluate_llm_batch(
    cases: list[dict[str, Any]],
    *,
    min_llm_score: float = 0.70,
    runtime_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Gate LLM cases on both eval score and survey-analytics-privacy-runtime pack rules."""
    if not isinstance(cases, list) or not cases:
        raise PrivacyBridgeError("cases must be a non-empty list")
    if isinstance(min_llm_score, bool) or not (0.0 <= float(min_llm_score) <= 1.0):
        raise PrivacyBridgeError("min_llm_score must be within [0.0, 1.0]")

    t0 = time.perf_counter()
    rows_out = 0
    rows_rejected = 0
    baseline_matched = 0
    combined_matched = 0
    results: list[dict[str, Any]] = []

    for case in cases:
        outcome, llm_ok = _check_case(case, float(min_llm_score), runtime_dir)
        expected = case.get("expected_decision")
        if outcome["decision"] == "allow":
            rows_out += 1
        else:
            rows_rejected += 1
        if expected == ("allow" if llm_ok else "block"):
            baseline_matched += 1
        if expected == outcome["decision"]:
            combined_matched += 1
        results.append(outcome)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "rows_in": len(cases),
        "rows_out": rows_out,
        "rows_rejected": rows_rejected,
        "elapsed_ms": elapsed_ms,
        "baseline_matched": baseline_matched,
        "combined_matched": combined_matched,
        "results": results,
    }
