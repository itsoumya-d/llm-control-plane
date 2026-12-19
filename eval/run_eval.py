"""Fixed-input latency, throughput, audit, and eval accuracy runner for llm-control-plane."""

from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_control_plane.bench import bench_audit, bench_evals, bench_gateway  # noqa: E402
from llm_control_plane.evals import ContainsScorer, Dataset, EvalCase, EvalRunner  # noqa: E402
from llm_control_plane.gateway import LLMGateway  # noqa: E402
from llm_control_plane.providers import FakeProvider, provider_map  # noqa: E402
from llm_control_plane.rate_limit import TenantRateLimiter  # noqa: E402
from llm_control_plane.routing import RoutingTable  # noqa: E402

FIXED_EVAL_CASES: List[Dict[str, str]] = [
    {"id": "c01", "input": "Capital of France?", "expected": "Paris", "response": "Paris"},
    {"id": "c02", "input": "Capital of Japan?", "expected": "Tokyo", "response": "Tokyo is the capital."},
    {"id": "c03", "input": "2 + 2?", "expected": "4", "response": "4"},
    {"id": "c04", "input": "HTTP status for OK?", "expected": "200", "response": "Status 200 OK"},
    {"id": "c05", "input": "HTTP status for Not Found?", "expected": "404", "response": "404 Not Found"},
    {"id": "c06", "input": "Primary key uniqueness?", "expected": "unique", "response": "Rows stay unique."},
    {"id": "c07", "input": "TLS default port?", "expected": "443", "response": "Port 443"},
    {"id": "c08", "input": "SSH default port?", "expected": "22", "response": "Port 22"},
    {"id": "c09", "input": "DNS default port?", "expected": "53", "response": "Port 53"},
    {"id": "c10", "input": "Wrong capital test", "expected": "Berlin", "response": "Munich"},
    {"id": "c11", "input": "Wrong code test", "expected": "201", "response": "500"},
    {"id": "c12", "input": "Missing keyword test", "expected": "idempotent", "response": "retried twice"},
]


def eval_fixed_accuracy() -> Dict[str, Any]:
    responses = [row["response"] for row in FIXED_EVAL_CASES]
    provider = FakeProvider("fake-eval", responses=responses, latency_ms=0.0)
    routing = RoutingTable.from_dict({"smart": [{"provider": "fake-eval", "model": "fake-large"}]})
    gateway = LLMGateway(
        provider_map(provider),
        routing,
        limiter=TenantRateLimiter(capacity=10**9, refill_per_second=10**9),
    )
    dataset = Dataset(
        name="fixed-eval-v1",
        version="1.0",
        cases=[EvalCase(id=row["id"], input=row["input"], expected=row["expected"]) for row in FIXED_EVAL_CASES],
    )
    started = time.perf_counter()
    report = EvalRunner(gateway, [ContainsScorer()]).run(dataset, model_alias="smart", tenant_id="eval")
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    passed = sum(1 for item in report.results if item.passed)
    total = len(report.results)
    return {
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": total - passed,
        "accuracy": passed / total if total else 0.0,
        "elapsed_ms": elapsed_ms,
        "audit_valid": gateway.audit.verify(),
    }


def run_all(
    gateway_iters: int = 2000,
    audit_iters: int = 2000,
    eval_iters: int = 100,
    eval_runs: int = 3,
) -> Dict[str, Any]:
    gw = bench_gateway(iterations=gateway_iters)
    au = bench_audit(iterations=audit_iters)
    ev = bench_evals(iterations=eval_iters, runs=eval_runs)
    acc = eval_fixed_accuracy()
    return {"gateway": gw, "audit": au, "evals": ev, "accuracy": acc}


def render_markdown(results: Dict[str, Any], run_date: str) -> str:
    gw = results["gateway"]
    au = results["audit"]
    ev = results["evals"]
    acc = results["accuracy"]
    lines = [
        f"# Benchmark & Eval Results — {run_date}",
        "",
        f"- Python: `{platform.python_version()}` ({platform.platform()})",
        "- Command: `python3 eval/run_eval.py`",
        f"- Gateway iterations: `{int(gw['iterations'])}` | Audit chain events: `{int(au['events'])}` "
        f"| Eval throughput cases: `{int(ev['cases'])}` | Fixed accuracy suite: `{acc['total_cases']}`",
        "",
        "| Benchmark | Primary Metric | Secondary Metric | Status |",
        "|---|---|---|---|",
        f"| Gateway routing (`{int(gw['iterations'])}` calls) | {gw['throughput_rps']:.1f} req/s "
        f"| p50 {gw['p50_ms']:.3f} ms / p95 {gw['p95_ms']:.3f} ms / p99 {gw['p99_ms']:.3f} ms "
        f"| {int(gw['audit_events'])} audit events |",
        f"| Audit chain verification (`{int(au['events'])}` events) | {au['verify_ms']:.2f} ms total "
        f"| {au['events'] / (au['verify_ms'] / 1000.0):.0f} events/s "
        f"| {'valid' if au['valid'] == 1.0 else 'invalid'} |",
        f"| Eval runner throughput (`{int(ev['cases'])}` cases) | {ev['cases_per_second']:.1f} cases/s "
        f"| {ev['total_ms']:.2f} ms total | deterministic FakeProvider |",
        f"| Fixed accuracy eval (`ContainsScorer`) | {acc['passed_cases']}/{acc['total_cases']} "
        f"({acc['accuracy'] * 100:.1f}%) | {acc['elapsed_ms']:.2f} ms total "
        f"| audit={'valid' if acc['audit_valid'] else 'invalid'} |",
        "",
        "## Notes",
        "- All latencies measure in-process `llm_control_plane` overhead using zero-latency `FakeProvider` "
        "(no live LLM API calls).",
        "- Expected accuracy on the 12-case `FIXED_EVAL_CASES` fixture is `9/12` (75.0%): 9 positive cases "
        "and 3 intentional negative controls (`c10`, `c11`, `c12`).",
        "",
    ]
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run fixed-input benchmark & eval suite.")
    parser.add_argument("--gateway-iters", type=int, default=2000)
    parser.add_argument("--audit-iters", type=int, default=2000)
    parser.add_argument("--eval-iters", type=int, default=100)
    parser.add_argument("--eval-runs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None, help="Optional markdown output path.")
    args = parser.parse_args(argv)

    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    results = run_all(
        gateway_iters=args.gateway_iters,
        audit_iters=args.audit_iters,
        eval_iters=args.eval_iters,
        eval_runs=args.eval_runs,
    )
    md = render_markdown(results, run_date)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
