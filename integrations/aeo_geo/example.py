#!/usr/bin/env python3
"""Runnable end-to-end fixture grounding llm-control-plane outputs against aeo_geo pages."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integrations.aeo_geo.adapter import (  # noqa: E402
    AeoGeoDocumentClient,
    evaluate_retrieval_and_gate_suite,
    verify_grounded_response,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify gateway outputs grounded in aeo_geo crawl data.")
    parser.add_argument("--aeo-geo-url", required=True, help="Base URL of aeo_geo service.")
    args = parser.parse_args(argv)

    fixture_path = Path(__file__).resolve().parent / "fixtures" / "doc_search_eval_fixture.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    report = verify_grounded_response(
        fixture["website_url"],
        fixture["primary_query"],
        fixture["gateway_payload"],
        AeoGeoDocumentClient(args.aeo_geo_url),
    )
    eval_summary = evaluate_retrieval_and_gate_suite(fixture["judged_queries"])
    out = {"approved": report.approved, "gateway_score": report.gateway_score, "eval_summary": eval_summary}
    print(json.dumps(out))
    return 0 if report.approved else 2


if __name__ == "__main__":
    raise SystemExit(main())
