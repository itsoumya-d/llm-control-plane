"""Smoke and determinism checks for eval/run_eval.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

EVAL_SCRIPT = Path(__file__).resolve().parent.parent / "eval" / "run_eval.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("run_eval", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_eval_script_runs_and_reports_fixed_accuracy(tmp_path: Path) -> None:
    mod = _load_eval_module()
    results = mod.run_all(gateway_iters=50, audit_iters=50, eval_iters=10, eval_runs=2)

    assert results["gateway"]["audit_events"] == 200.0
    assert results["gateway"]["throughput_rps"] > 0.0
    assert results["audit"]["valid"] == 1.0
    assert results["evals"]["cases"] == 20.0
    assert results["accuracy"]["passed_cases"] == 9
    assert results["accuracy"]["failed_cases"] == 3
    assert results["accuracy"]["total_cases"] == 12
    assert results["accuracy"]["audit_valid"] is True

    out = tmp_path / "results.md"
    rc = mod.main([
        "--gateway-iters", "20",
        "--audit-iters", "20",
        "--eval-iters", "5",
        "--eval-runs", "1",
        "--out", str(out),
    ])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "| Gateway routing" in text
    assert "| Audit chain verification" in text
    assert "| Fixed accuracy eval" in text
