#!/usr/bin/env python3
"""Runnable end-to-end fixture pairing llm-control-plane with entity-embed-eval CLI."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_ADAPTER_PATH = Path(__file__).resolve().parent / "adapter.py"
_SPEC = importlib.util.spec_from_file_location("entity_embed_eval_adapter", _ADAPTER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)
EntityEmbedEvalClient = _MOD.EntityEmbedEvalClient
verify_cases_with_embed_eval = _MOD.verify_cases_with_embed_eval


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify gateway outputs grounded via entity-embed-eval CLI."
    )
    parser.add_argument(
        "--cli-module",
        default="entity_embed_eval.cli",
        help="Python module exposing entity-embed-eval CLI subcommands.",
    )
    parser.add_argument(
        "--cli-script",
        default="",
        help="Optional path to an executable Python CLI script.",
    )
    parser.add_argument(
        "--fixture",
        default=str(Path(__file__).resolve().parent / "fixtures" / "cases.json"),
        help="Path to fixture JSON file.",
    )
    args = parser.parse_args(argv)

    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    cmd = (sys.executable, args.cli_script) if args.cli_script else (
        sys.executable,
        "-m",
        args.cli_module,
    )
    client = EntityEmbedEvalClient(cli_cmd=cmd)
    report = verify_cases_with_embed_eval(
        fixture["cases"],
        client,
        min_similarity=float(fixture.get("min_similarity", 0.35)),
    )
    out = {
        "rows_in": report["rows_in"],
        "rows_out": report["rows_out"],
        "rows_rejected": report["rows_rejected"],
        "approved_rate": report["approved_rate"],
        "run_ms": report["run_ms"],
        "blocked": {
            r.case_id: list(r.blocked_reasons) for r in report["results"] if not r.approved
        },
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
