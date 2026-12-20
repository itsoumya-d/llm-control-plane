"""End-to-end example combining llm-control-plane with survey-analytics-privacy-runtime."""

from __future__ import annotations

import argparse
import json
from importlib import import_module

adapter = import_module("integrations.survey-analytics-privacy-runtime.adapter")


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate LLM batches with privacy-runtime pack rules.")
    parser.add_argument("--eval", action="store_true", help="Run the 12-case eval fixture.")
    parser.add_argument("--runtime-dir", default=None, help="Path to survey-analytics-privacy-runtime checkout.")
    args = parser.parse_args()

    cases = json.loads(adapter.DEFAULT_CASES_PATH.read_text(encoding="utf-8"))
    summary = adapter.evaluate_llm_batch(cases, runtime_dir=args.runtime_dir)
    print(
        f"llm_privacy_eval rows_in={summary['rows_in']} "
        f"rows_out={summary['rows_out']} rows_rejected={summary['rows_rejected']} "
        f"elapsed_ms={summary['elapsed_ms']} "
        f"before={summary['baseline_matched']}/{summary['rows_in']} "
        f"after={summary['combined_matched']}/{summary['rows_in']}"
    )
    for row in summary["results"]:
        reason_ids = ",".join(r["rule_id"] for r in row["reasons"]) or "none"
        print(f"  {row['case_id']}: decision={row['decision']:5s} reasons={reason_ids} warnings={len(row['warnings'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
