"""Offline integration tests for integrations/entity-embed-eval subprocess CLI adapter."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_PATH = ROOT / "integrations" / "entity-embed-eval" / "adapter.py"
SPEC = importlib.util.spec_from_file_location("entity_embed_eval_adapter", ADAPTER_PATH)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)

EmbedEvalBridgeError = MOD.EmbedEvalBridgeError
EntityEmbedEvalClient = MOD.EntityEmbedEvalClient
verify_cases_with_embed_eval = MOD.verify_cases_with_embed_eval

FIXTURE_PATH = ROOT / "integrations" / "entity-embed-eval" / "fixtures" / "cases.json"

STUB_CLI_CODE = r"""
import argparse, json, re, sys, time
from pathlib import Path

def tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))

p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="command")
pc = sub.add_parser("compare")
pc.add_argument("--text-a", required=True)
pc.add_argument("--text-b", required=True)
pc.add_argument("--threshold", type=float, default=0.35)
pc.add_argument("--dim", type=int, default=64)
pb = sub.add_parser("benchmark")
pb.add_argument("--input", required=True)
pb.add_argument("--threshold", type=float, default=0.35)
pb.add_argument("--dim", type=int, default=64)
args = p.parse_args()

mode = "__MODE__"
if mode == "fail":
    sys.stderr.write("stub crash\n")
    raise SystemExit(2)
if mode == "slow":
    time.sleep(2.0)
if mode == "bad_json":
    print("{not-json")
    raise SystemExit(0)
if mode == "missing_key":
    print(json.dumps({"threshold": args.threshold}))
    raise SystemExit(0)
if mode == "fixed":
    print(json.dumps({"similarity": __SIM__, "threshold": args.threshold}))
    raise SystemExit(0)

if args.command == "compare":
    a, b = tokens(args.text_a), tokens(args.text_b)
    sim = len(a & b) / max(len(a | b), 1)
    print(json.dumps({
        "similarity": round(sim, 4),
        "threshold": args.threshold,
        "is_match": sim >= args.threshold,
    }))
elif args.command == "benchmark":
    rows = json.loads(Path(args.input).read_text(encoding="utf-8"))
    print(json.dumps({"total_pairs": len(rows), "accuracy": 1.0}))
"""


def _write_stub(tmp_path: Path, mode: str = "ok", sim: float = 0.5) -> Path:
    script = tmp_path / f"stub_{mode}.py"
    code = STUB_CLI_CODE.replace("__MODE__", mode).replace("__SIM__", str(sim))
    script.write_text(code, encoding="utf-8")
    return script


def test_normal_batch_counts_match_invariant(tmp_path: Path) -> None:
    stub = _write_stub(tmp_path)
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    client = EntityEmbedEvalClient(cli_cmd=(sys.executable, str(stub)))
    report = verify_cases_with_embed_eval(
        fixture["cases"],
        client,
        min_similarity=fixture["min_similarity"],
    )
    assert report["rows_in"] == 6
    assert report["rows_out"] == 4
    assert report["rows_rejected"] == 2
    assert report["rows_in"] == report["rows_out"] + report["rows_rejected"]
    by_id = {r.case_id: r for r in report["results"]}
    assert any(s.startswith("LOW_SIMILARITY:") for s in by_id["npc-offtopic-05"].blocked_reasons)
    assert any(
        s.startswith("GATEWAY_VERIFY_FAILED:") for s in by_id["npc-badenv-06"].blocked_reasons
    )


def test_empty_input_rejected(tmp_path: Path) -> None:
    stub = _write_stub(tmp_path)
    client = EntityEmbedEvalClient(cli_cmd=(sys.executable, str(stub)))
    with pytest.raises(EmbedEvalBridgeError) as exc1:
        verify_cases_with_embed_eval([], client)
    assert exc1.value.code == "INVALID_INPUT"
    with pytest.raises(EmbedEvalBridgeError) as exc2:
        client.compare("   ", "hello")
    assert exc2.value.code == "INVALID_INPUT"
    with pytest.raises(EmbedEvalBridgeError) as exc3:
        client.compare("a", "b", threshold=1.5)
    assert exc3.value.code == "INVALID_INPUT"


def test_malformed_cli_json_rejected(tmp_path: Path) -> None:
    bad = EntityEmbedEvalClient(cli_cmd=(sys.executable, str(_write_stub(tmp_path, "bad_json"))))
    with pytest.raises(EmbedEvalBridgeError) as exc1:
        bad.compare("alpha", "alpha")
    assert exc1.value.code == "MALFORMED_RESPONSE"

    miss = EntityEmbedEvalClient(
        cli_cmd=(sys.executable, str(_write_stub(tmp_path, "missing_key")))
    )
    with pytest.raises(EmbedEvalBridgeError) as exc2:
        miss.compare("alpha", "alpha")
    assert exc2.value.code == "MALFORMED_RESPONSE"


def test_boundary_similarity_exact_threshold(tmp_path: Path) -> None:
    payload = {
        "text": "ok",
        "provider": "fake",
        "model": "m1",
        "trace_id": "tr-b1",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "cost_usd": 0.0,
        "latency_ms": 1.0,
    }
    case = [{"id": "b1", "query": "q", "context": "c", "gateway_payload": payload}]

    exact_client = EntityEmbedEvalClient(
        cli_cmd=(sys.executable, str(_write_stub(tmp_path, "fixed", sim=0.35)))
    )
    exact_rep = verify_cases_with_embed_eval(case, exact_client, min_similarity=0.35)
    assert exact_rep["rows_out"] == 1

    below_client = EntityEmbedEvalClient(
        cli_cmd=(sys.executable, str(_write_stub(tmp_path, "fixed", sim=0.34)))
    )
    below_rep = verify_cases_with_embed_eval(case, below_client, min_similarity=0.35)
    assert below_rep["rows_rejected"] == 1


def test_cli_failure_and_timeout_raise_typed_error(tmp_path: Path) -> None:
    fail_client = EntityEmbedEvalClient(
        cli_cmd=(sys.executable, str(_write_stub(tmp_path, "fail")))
    )
    with pytest.raises(EmbedEvalBridgeError) as exc1:
        fail_client.compare("a", "b")
    assert exc1.value.code == "CLI_ERROR"

    slow_client = EntityEmbedEvalClient(
        cli_cmd=(sys.executable, str(_write_stub(tmp_path, "slow"))),
        timeout_s=0.1,
    )
    with pytest.raises(EmbedEvalBridgeError) as exc2:
        slow_client.compare("a", "b")
    assert exc2.value.code == "CLI_ERROR"


def test_benchmark_command_forwards_fixture_path(tmp_path: Path) -> None:
    stub = _write_stub(tmp_path)
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    ds_path = tmp_path / "pairs.json"
    ds_path.write_text(json.dumps(fixture["benchmark_pairs"]), encoding="utf-8")
    client = EntityEmbedEvalClient(cli_cmd=(sys.executable, str(stub)))
    res = client.benchmark(ds_path, threshold=0.35)
    assert res["total_pairs"] == 2


def test_row_conservation_and_end_to_end_example(tmp_path: Path) -> None:
    stub = _write_stub(tmp_path)
    example = ROOT / "integrations" / "entity-embed-eval" / "example.py"
    proc = subprocess.run(
        [sys.executable, str(example), "--cli-script", str(stub)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["rows_in"] == 6
    assert data["rows_in"] == data["rows_out"] + data["rows_rejected"]
    assert data["rows_out"] == 4
    assert data["rows_rejected"] == 2
