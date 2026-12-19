"""Subprocess CLI adapter connecting llm-control-plane with entity-embed-eval."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from llm_control_plane.verify_repair import verify_gateway_output


class EmbedEvalBridgeError(RuntimeError):
    """Typed error raised on invalid input, CLI failures, or malformed responses."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class GroundedCaseResult:
    case_id: str
    gateway_score: int
    gateway_passed: bool
    similarity: float
    is_match: bool
    approved: bool
    blocked_reasons: Tuple[str, ...]


class EntityEmbedEvalClient:
    """Client calling entity-embed-eval through its public CLI subcommands only."""

    def __init__(
        self,
        cli_cmd: Sequence[str] = ("python3", "-m", "entity_embed_eval.cli"),
        timeout_s: float = 10.0,
    ) -> None:
        cmd = tuple(str(part) for part in cli_cmd if str(part).strip())
        if not cmd:
            raise EmbedEvalBridgeError("INVALID_INPUT", "cli_cmd must be non-empty.")
        if timeout_s <= 0:
            raise EmbedEvalBridgeError("INVALID_INPUT", "timeout_s must be > 0.")
        self.cli_cmd = cmd
        self.timeout_s = float(timeout_s)

    def _run_json(self, args: Sequence[str]) -> Dict[str, Any]:
        full_cmd = [*self.cli_cmd, *args]
        try:
            proc = subprocess.run(
                full_cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise EmbedEvalBridgeError(
                "CLI_ERROR",
                f"entity-embed-eval CLI timed out after {self.timeout_s}s.",
            ) from exc
        except OSError as exc:
            raise EmbedEvalBridgeError(
                "CLI_ERROR",
                f"Failed to launch entity-embed-eval CLI: {exc}",
            ) from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[:200]
            raise EmbedEvalBridgeError(
                "CLI_ERROR",
                f"entity-embed-eval exited with {proc.returncode}: {detail}",
            )
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise EmbedEvalBridgeError(
                "MALFORMED_RESPONSE",
                "entity-embed-eval CLI did not emit valid JSON.",
            ) from exc
        if not isinstance(parsed, dict):
            raise EmbedEvalBridgeError(
                "MALFORMED_RESPONSE",
                "entity-embed-eval CLI response must be a JSON object.",
            )
        return parsed

    def compare(
        self,
        text_a: str,
        text_b: str,
        threshold: float = 0.35,
        dim: int = 64,
    ) -> Dict[str, Any]:
        if not isinstance(text_a, str) or not text_a.strip():
            raise EmbedEvalBridgeError("INVALID_INPUT", "text_a must be non-empty.")
        if not isinstance(text_b, str) or not text_b.strip():
            raise EmbedEvalBridgeError("INVALID_INPUT", "text_b must be non-empty.")
        if not (0.0 <= threshold <= 1.0):
            raise EmbedEvalBridgeError("INVALID_INPUT", "threshold must be in [0, 1].")
        data = self._run_json(
            [
                "compare",
                "--text-a",
                text_a,
                "--text-b",
                text_b,
                "--threshold",
                str(threshold),
                "--dim",
                str(dim),
            ]
        )
        if "similarity" not in data or not isinstance(data["similarity"], (int, float)):
            raise EmbedEvalBridgeError(
                "MALFORMED_RESPONSE",
                "compare response missing numeric 'similarity' field.",
            )
        if "is_match" not in data:
            data["is_match"] = bool(float(data["similarity"]) >= threshold)
        return data

    def benchmark(
        self,
        dataset_path: str | Path,
        threshold: float = 0.35,
        dim: int = 64,
    ) -> Dict[str, Any]:
        path = Path(dataset_path)
        if not path.is_file():
            raise EmbedEvalBridgeError("INVALID_INPUT", f"Dataset not found: {path}")
        if not (0.0 <= threshold <= 1.0):
            raise EmbedEvalBridgeError("INVALID_INPUT", "threshold must be in [0, 1].")
        return self._run_json(
            [
                "benchmark",
                "--input",
                str(path),
                "--threshold",
                str(threshold),
                "--dim",
                str(dim),
            ]
        )


def verify_cases_with_embed_eval(
    cases: Sequence[Dict[str, Any]],
    client: EntityEmbedEvalClient,
    min_similarity: float = 0.35,
) -> Dict[str, Any]:
    """Verify gateway output envelopes and semantic grounding via entity-embed-eval."""
    if not cases:
        raise EmbedEvalBridgeError("INVALID_INPUT", "cases must contain at least one item.")
    if not (0.0 <= min_similarity <= 1.0):
        raise EmbedEvalBridgeError("INVALID_INPUT", "min_similarity must be in [0, 1].")

    start = time.perf_counter()
    results: List[GroundedCaseResult] = []
    approved_count = 0
    for row in cases:
        case_id = str(row.get("id", "")).strip()
        query = str(row.get("query", "")).strip()
        context = str(row.get("context", "")).strip()
        payload = row.get("gateway_payload")
        if not case_id or not query or not context or not isinstance(payload, dict):
            raise EmbedEvalBridgeError(
                "INVALID_INPUT",
                "Each case requires id, query, context, and gateway_payload dict.",
            )
        cmp_res = client.compare(query, context, threshold=min_similarity)
        sim = float(cmp_res["similarity"])
        is_match = sim >= min_similarity
        gw = verify_gateway_output(payload)

        reasons: List[str] = []
        if not gw.passed:
            reasons.append(f"GATEWAY_VERIFY_FAILED:{gw.score}<{gw.threshold}")
        if not is_match:
            reasons.append(f"LOW_SIMILARITY:{sim:.4f}<{min_similarity:.4f}")
        approved = len(reasons) == 0
        if approved:
            approved_count += 1
        results.append(
            GroundedCaseResult(
                case_id=case_id,
                gateway_score=gw.score,
                gateway_passed=gw.passed,
                similarity=round(sim, 4),
                is_match=is_match,
                approved=approved,
                blocked_reasons=tuple(reasons),
            )
        )

    rows_in = len(cases)
    run_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return {
        "rows_in": rows_in,
        "rows_out": approved_count,
        "rows_rejected": rows_in - approved_count,
        "approved_rate": round(approved_count / rows_in, 4),
        "run_ms": run_ms,
        "results": results,
    }
