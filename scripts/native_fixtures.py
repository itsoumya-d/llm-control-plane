"""Runs `evaluate_retrieval_and_gate_suite` and writes fixtures/evaluate_retrieval_and_gate_suite.json.

The Rust core in rust/evaluate_retrieval_and_gate_suite must give the same answer for every case.
"""

import dataclasses
import enum
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "integrations"))

from aeo_geo.adapter import evaluate_retrieval_and_gate_suite  # noqa: E402


def _cand(url, title, text="", verified=False):
    return {"url": url, "title": title, "text": text, "citation_verified": verified}


def _q(query, expected_doc_url, candidates):
    return {"query": query, "expected_doc_url": expected_doc_url, "candidates": candidates}


# Each case: ("short_name", [first argument, second argument, ...]).
CASES = [
    (
        "single_verified_match",
        [[_q("rust memory safety", "https://docs.example/rust", [
            _cand("https://docs.example/other", "Intro", "general guide"),
            _cand("https://docs.example/rust", "Rust", "memory safety", True),
        ])]],
    ),
    (
        "verified_beats_unverified_tie",
        [[_q("api rate limit", "https://docs.example/verified", [
            _cand("https://docs.example/unverified", "API rate limit", "guide"),
            _cand("https://docs.example/verified", "API rate limit", "guide", True),
        ])]],
    ),
    (
        "two_queries_mixed_mrr",
        [[
            _q("oauth token refresh", "https://docs.example/oauth", [
                _cand("https://docs.example/a", "oauth token", "refresh"),
                _cand("https://docs.example/oauth", "oauth token", "refresh", True),
            ]),
            _q("webhook retry backoff", "https://docs.example/wh", [
                _cand("https://docs.example/wh", "webhook", "retry backoff"),
                _cand("https://docs.example/b", "misc", "notes"),
            ]),
        ]],
    ),
    (
        "rank_two_without_verification",
        [[_q("schema migration guide", "https://docs.example/mig", [
            _cand("https://docs.example/top", "schema migration guide"),
            _cand("https://docs.example/mig", "schema guide"),
        ])]],
    ),
    (
        "three_queries_partial_hit",
        [[
            _q("zero trust rbac", "https://docs.example/rbac", [
                _cand("https://docs.example/x", "zero trust rbac"),
                _cand("https://docs.example/y", "zero trust"),
                _cand("https://docs.example/rbac", "rbac", "", True),
            ]),
            _q("postgres vacuum", "https://docs.example/pg", [
                _cand("https://docs.example/pg", "postgres vacuum", "", True),
            ]),
            _q("missing topic", "https://docs.example/missing", [
                _cand("https://docs.example/other", "other", "text"),
            ]),
        ]],
    ),
    (
        "verified_beats_higher_keyword_score",
        [[
            _q("deploy canary rollback", "https://docs.example/canary", [
                _cand("https://docs.example/noise", "deploy canary rollback", "all terms"),
                _cand("https://docs.example/canary", "canary", "ops", True),
            ]),
            _q("blue green traffic", "https://docs.example/bg", [
                _cand("https://docs.example/old", "blue green traffic", "doc"),
                _cand("https://docs.example/bg", "traffic", "ops", True),
            ]),
        ]],
    ),
    ("empty_queries", [[]]),
    ("zero_candidates_in_query", [[_q("alert policy", "https://docs.example/a", [])]]),
    (
        "limit_five_candidates_expected_last",
        [[_q("k8s pod cpu", "https://docs.example/c5", [
            _cand(f"https://docs.example/c{i}", "k8s pod cpu") for i in range(1, 6)
        ])]],
    ),
    (
        "unicode_query_tokens",
        [[_q("café API v2.0 über", "https://docs.example/u", [
            _cand("https://docs.example/u", "API v2 0", "caf ber", True),
            _cand("https://docs.example/other", "misc", "plain"),
        ])]],
    ),
    (
        "duplicate_urls_first_match_wins",
        [[_q("audit trail hash", "https://docs.example/dup", [
            _cand("https://docs.example/dup", "audit"),
            _cand("https://docs.example/dup", "audit trail hash", "", True),
        ])]],
    ),
    ("invalid_none_query_list", [None]),
]


def call(args):
    """Calls the original function with the arguments of one case."""
    return evaluate_retrieval_and_gate_suite(*args)


def plain(value):
    """Turns a result into plain JSON data."""
    if dataclasses.is_dataclass(value):
        return plain(dataclasses.asdict(value))
    if isinstance(value, enum.Enum):
        return plain(value.value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(plain(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def main():
    cases = []
    for name, args in CASES:
        case = {"name": name, "args": plain(args)}
        try:
            case["expected"] = plain(call(args))
        except Exception as error:
            case["error"] = type(error).__name__
        cases.append(case)
    data = {
        "unit": "evaluate_retrieval_and_gate_suite",
        "source": "integrations/aeo_geo/adapter.py:evaluate_retrieval_and_gate_suite",
        "cases": cases,
    }
    out = ROOT / "fixtures" / "evaluate_retrieval_and_gate_suite.json"
    out.parent.mkdir(exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"{len(cases)} cases written to fixtures/evaluate_retrieval_and_gate_suite.json")


if __name__ == "__main__":
    main()
