"""Pairwise AI response selection with validation, bias detection, and hash-chained JSONL audit."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from llm_control_plane.audit import AuditLog, sha256_hex

VALID_CHOICES = ("a", "b", "tie", "skip")
_SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})")


class PreferenceError(ValueError):
    """Raised when a pairwise preference record or input file is invalid."""


@dataclass(frozen=True)
class CandidateResponse:
    id: str
    model: str
    text: str


@dataclass(frozen=True)
class PreferenceDecision:
    comparison_id: str
    task_id: str
    prompt: str
    response_a: CandidateResponse
    response_b: CandidateResponse
    choice: str
    rationale: str
    confidence: float
    rater_id: str
    latency_ms: int = 0


def redact_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


def _validate(dec: PreferenceDecision) -> None:
    non_empty = (
        ("comparison_id", dec.comparison_id), ("task_id", dec.task_id),
        ("prompt", dec.prompt), ("rationale", dec.rationale), ("rater_id", dec.rater_id),
        ("response_a.id", dec.response_a.id), ("response_b.id", dec.response_b.id),
        ("response_a.model", dec.response_a.model), ("response_b.model", dec.response_b.model),
        ("response_a.text", dec.response_a.text), ("response_b.text", dec.response_b.text),
    )
    for label, val in non_empty:
        if not val.strip():
            raise PreferenceError(f"{label} must not be empty")
    if dec.response_a.id.strip() == dec.response_b.id.strip():
        raise PreferenceError("candidate response ids must be distinct")
    if dec.choice not in VALID_CHOICES:
        raise PreferenceError(f"choice must be one of {VALID_CHOICES}, got {dec.choice!r}")
    if isinstance(dec.confidence, bool) or not isinstance(dec.confidence, (int, float)):
        raise PreferenceError("confidence must be a finite number in [0.0, 1.0]")
    if not math.isfinite(dec.confidence) or not (0.0 <= float(dec.confidence) <= 1.0):
        raise PreferenceError("confidence must be in [0.0, 1.0]")
    if dec.latency_ms < 0:
        raise PreferenceError("latency_ms must be non-negative")


def _winner_id(payload: Dict[str, Any]) -> Optional[str]:
    choice = payload["choice"]
    if choice == "a":
        return str(payload["response_a"]["id"])
    if choice == "b":
        return str(payload["response_b"]["id"])
    return "__tie__" if choice == "tie" else None


class PairwisePreferenceLedger:
    """Append-only ledger for human pairwise preferences between AI coding responses."""

    def __init__(self, clock: Callable[[], float] = time.time, audit_log: Optional[AuditLog] = None) -> None:
        self._audit = audit_log if audit_log is not None else AuditLog(clock=clock)
        self._seen_ids: set[str] = set()
        self._pair_outcomes: Dict[Tuple[str, str, str], set[str]] = {}
        self._bias_conflicts = 0
        for ev in self._audit.events():
            if ev.event_type == "pairwise_preference":
                self._index(ev.payload)

    def _index(self, payload: Dict[str, Any]) -> bool:
        self._seen_ids.add(str(payload["comparison_id"]))
        winner = _winner_id(payload)
        if winner is None:
            return False
        a_id, b_id = str(payload["response_a"]["id"]), str(payload["response_b"]["id"])
        key = (str(payload["task_id"]), min(a_id, b_id), max(a_id, b_id))
        prior = self._pair_outcomes.setdefault(key, set())
        conflict = bool(prior and winner not in prior)
        if conflict:
            self._bias_conflicts += 1
        prior.add(winner)
        return conflict

    def record(self, dec: PreferenceDecision) -> Dict[str, Any]:
        _validate(dec)
        cid = dec.comparison_id.strip()
        if cid in self._seen_ids:
            raise PreferenceError(f"duplicate comparison_id: {cid}")
        sa, sb = redact_secrets(dec.response_a.text.strip()), redact_secrets(dec.response_b.text.strip())
        payload: Dict[str, Any] = {
            "comparison_id": cid,
            "task_id": dec.task_id.strip(),
            "prompt": redact_secrets(dec.prompt.strip()),
            "response_a": {"id": dec.response_a.id.strip(), "model": dec.response_a.model.strip(), "text": sa, "sha256": sha256_hex(sa)},  # noqa: E501
            "response_b": {"id": dec.response_b.id.strip(), "model": dec.response_b.model.strip(), "text": sb, "sha256": sha256_hex(sb)},  # noqa: E501
            "choice": dec.choice,
            "rationale": redact_secrets(dec.rationale.strip()),
            "confidence": round(float(dec.confidence), 6),
            "rater_id": dec.rater_id.strip(),
            "latency_ms": int(dec.latency_ms),
        }
        payload["position_bias_conflict"] = self._index(payload)
        return self._audit.append("pairwise_preference", payload).to_dict()

    def elo_ratings(self, k: float = 32.0, base: float = 1500.0) -> Dict[str, float]:
        ratings: Dict[str, float] = {}
        for ev in self._audit.events():
            if ev.event_type != "pairwise_preference" or ev.payload["choice"] == "skip":
                continue
            p = ev.payload
            ma, mb, choice = str(p["response_a"]["model"]), str(p["response_b"]["model"]), p["choice"]
            ra, rb = ratings.setdefault(ma, base), ratings.setdefault(mb, base)
            ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
            sa = 1.0 if choice == "a" else (0.0 if choice == "b" else 0.5)
            ratings[ma], ratings[mb] = ra + k * (sa - ea), rb + k * ((1.0 - sa) - (1.0 - ea))
        return {m: round(v, 2) for m, v in sorted(ratings.items())}

    def summary(self) -> Dict[str, Any]:
        counts = {c: 0 for c in VALID_CHOICES}
        for ev in self._audit.events():
            if ev.event_type == "pairwise_preference":
                counts[ev.payload["choice"]] += 1
        total = sum(counts.values())
        return {
            "total": total,
            "counts": counts,
            "conservation_ok": total == sum(counts.values()),
            "position_bias_conflicts": self._bias_conflicts,
            "audit_valid": self._audit.verify(),
            "elo_ratings": self.elo_ratings(),
        }

    def to_jsonl(self) -> str:
        return self._audit.to_jsonl()

    @classmethod
    def from_jsonl(cls, raw: str) -> "PairwisePreferenceLedger":
        lines = [line for line in raw.splitlines() if line.strip()]
        if not lines:
            return cls()
        events: List[Dict[str, Any]] = []
        for idx, line in enumerate(lines, start=1):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise PreferenceError(f"malformed JSONL on line {idx}: {exc}") from exc
        try:
            return cls(audit_log=AuditLog.from_events(events))
        except (KeyError, TypeError, ValueError) as exc:
            raise PreferenceError(f"audit chain integrity check failed: {exc}") from exc


def load_decisions_file(path: Path) -> List[PreferenceDecision]:
    if not path.exists():
        raise PreferenceError(f"missing decisions file: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PreferenceError(f"malformed JSON file {path}: {exc}") from exc
    if not isinstance(raw, list):
        raise PreferenceError("decisions file root must be a JSON list")
    out: List[PreferenceDecision] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise PreferenceError(f"entry {idx} must be an object")
        try:
            ra, rb = item["response_a"], item["response_b"]
            out.append(PreferenceDecision(
                str(item["comparison_id"]), str(item["task_id"]), str(item["prompt"]),
                CandidateResponse(str(ra["id"]), str(ra["model"]), str(ra["text"])),
                CandidateResponse(str(rb["id"]), str(rb["model"]), str(rb["text"])),
                str(item["choice"]), str(item["rationale"]), float(item["confidence"]),
                str(item["rater_id"]), int(item.get("latency_ms", 0)),
            ))
        except (KeyError, TypeError, ValueError) as exc:
            raise PreferenceError(f"entry {idx} missing or invalid field: {exc}") from exc
    return out


def _eval_cases() -> List[Tuple[str, PreferenceDecision, str]]:
    def mk(cid: str, task: str = "t1", a: str = "ra", b: str = "rb", choice: str = "a", **kw: Any) -> PreferenceDecision:  # noqa: E501
        return PreferenceDecision(
            cid, task, kw.get("prompt", "Fix null pointer in handler"),
            CandidateResponse(a, "model-alpha", kw.get("ta", "return None if x is None else x")),
            CandidateResponse(b, "model-beta", kw.get("tb", "return x.value")),
            choice, kw.get("rationale", "Guards against None safely."),
            kw.get("confidence", 0.9), "eng-1",
        )

    return [
        ("valid_a", mk("e1"), "accept"),
        ("valid_b", mk("e2", task="t2", choice="b"), "accept"),
        ("valid_tie", mk("e3", task="t3", choice="tie"), "accept"),
        ("valid_skip", mk("e4", task="t4", choice="skip", confidence=0.0), "accept"),
        ("empty_prompt", mk("e5", prompt="   "), "reject"),
        ("empty_rationale", mk("e6", rationale=""), "reject"),
        ("empty_candidate", mk("e7", ta=""), "reject"),
        ("duplicate_candidate_id", mk("e8", a="same", b="same"), "reject"),
        ("invalid_choice", mk("e9", choice="both"), "reject"),
        ("confidence_out_of_range", mk("e10", confidence=1.5), "reject"),
        ("duplicate_comparison_id", mk("e1"), "reject"),
        ("swapped_bias_conflict", mk("e11", task="t1", a="rb", b="ra", choice="a"), "conflict"),
    ]


def evaluate_preference_suite() -> Dict[str, Any]:
    ledger = PairwisePreferenceLedger(clock=lambda: 1700000000.0)
    cases = _eval_cases()
    baseline_caught = ledger_caught = 0
    for _name, dec, expected in cases:
        base_ok = dec.choice in VALID_CHOICES
        if (expected == "accept" and base_ok) or (expected == "reject" and not base_ok):
            baseline_caught += 1
        try:
            rec = ledger.record(dec)
            got = "conflict" if rec["payload"]["position_bias_conflict"] else "accept"
        except PreferenceError:
            got = "reject"
        if got == expected:
            ledger_caught += 1
    s = ledger.summary()
    return {
        "total_cases": len(cases), "baseline_caught": baseline_caught, "ledger_caught": ledger_caught,
        "conservation_ok": s["conservation_ok"], "position_bias_conflicts": s["position_bias_conflicts"],
        "audit_valid": s["audit_valid"], "elo_ratings": s["elo_ratings"],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pairwise AI response preference ledger")
    parser.add_argument("--eval", action="store_true", help="Run the fixed 12-case evaluation suite")
    parser.add_argument("--input", type=Path, help="Validate a JSON list of PreferenceDecision records")
    args = parser.parse_args(argv)
    if args.eval:
        print(json.dumps(evaluate_preference_suite(), indent=2, sort_keys=True))
        return 0
    if args.input:
        ledger = PairwisePreferenceLedger()
        for dec in load_decisions_file(args.input):
            ledger.record(dec)
        print(json.dumps(ledger.summary(), indent=2, sort_keys=True))
        return 0
    parser.error("pass --eval or --input <path>")
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
