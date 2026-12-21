"""HTTP adapter connecting llm-control-plane with document-control-api public endpoints."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from llm_control_plane.verify_repair import verify_gateway_output

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class DocControlBridgeError(RuntimeError):
    """Typed error raised on invalid inputs or document-control-api HTTP failures."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class GroundedAnswerReport:
    gateway_score: int
    gateway_passed: bool
    retrieved_count: int
    approved_doc_ids: Tuple[str, ...]
    blocked_doc_ids: Tuple[str, ...]
    query_overlap: float
    approved: bool
    blocked_reasons: Tuple[str, ...]


class DocumentControlClient:
    """HTTP client calling document-control-api public endpoints without code duplication."""

    def __init__(self, base_url: str, api_key: str = "", timeout_s: float = 10.0) -> None:
        cleaned = (base_url or "").strip().rstrip("/")
        parsed = urllib.parse.urlparse(cleaned)
        if not cleaned or parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise DocControlBridgeError("INVALID_INPUT", "base_url must be a valid http(s) URL.")
        if timeout_s <= 0:
            raise DocControlBridgeError("INVALID_INPUT", "timeout_s must be > 0.")
        self.base_url = cleaned
        self.api_key = api_key
        self.timeout_s = float(timeout_s)

    def _opener_for(self, url: str) -> urllib.request.OpenerDirector:
        host = urllib.parse.urlparse(url).hostname
        if host in {"127.0.0.1", "localhost"}:
            return urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return urllib.request.build_opener()

    def _request_json(
        self, method: str, route: str, body: Dict[str, Any] | None = None
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{route}"
        headers: Dict[str, str] = {"Accept": "application/json"}
        data: bytes | None = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        if self.api_key:
            headers["x-api-key"] = self.api_key
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener_for(url).open(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise DocControlBridgeError(
                "API_ERROR", f"document-control-api {method} {route} returned HTTP {exc.code}."
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise DocControlBridgeError(
                "API_ERROR", f"document-control-api {method} {route} failed: {exc}"
            ) from exc
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DocControlBridgeError(
                "MALFORMED_RESPONSE", f"document-control-api {route} returned invalid JSON."
            ) from exc
        if not isinstance(parsed, dict):
            raise DocControlBridgeError(
                "MALFORMED_RESPONSE", f"document-control-api {route} must return a JSON object."
            )
        return parsed

    def health(self) -> Dict[str, Any]:
        """Checks GET /health readiness on document-control-api."""
        return self._request_json("GET", "/health")

    def search_retrieval(
        self, documents: Sequence[Dict[str, Any]], query: str, top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Calls POST /retrieval/search and returns ranked hit dicts."""
        clean_query = (query or "").strip()
        if not clean_query:
            raise DocControlBridgeError("INVALID_INPUT", "query must be non-empty.")
        if not isinstance(documents, Sequence) or len(documents) == 0:
            raise DocControlBridgeError("INVALID_INPUT", "documents must be a non-empty sequence.")
        res = self._request_json(
            "POST",
            "/retrieval/search",
            {"documents": list(documents), "query": clean_query, "topK": int(top_k)},
        )
        hits = res.get("hits")
        if not isinstance(hits, list):
            raise DocControlBridgeError(
                "MALFORMED_RESPONSE", "/retrieval/search response missing list 'hits'."
            )
        return [h for h in hits if isinstance(h, dict)]

    def get_approval(self, doc_id: str) -> Dict[str, Any]:
        """Calls GET /documents/{docId}/approval to verify document version compliance."""
        clean_id = (doc_id or "").strip()
        if not clean_id:
            raise DocControlBridgeError("INVALID_INPUT", "doc_id must be non-empty.")
        encoded = urllib.parse.quote(clean_id, safe="")
        res = self._request_json("GET", f"/documents/{encoded}/approval")
        if "approvable" not in res or not isinstance(res["approvable"], bool):
            raise DocControlBridgeError(
                "MALFORMED_RESPONSE",
                f"/documents/{clean_id}/approval missing boolean 'approvable'.",
            )
        return res


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def verify_grounded_answer(
    query: str,
    documents: Sequence[Dict[str, Any]],
    gateway_payload: Dict[str, Any],
    client: DocumentControlClient,
    *,
    top_k: int = 3,
    min_overlap: float = 0.25,
) -> GroundedAnswerReport:
    """Retrieves hits, checks document approvals, and verifies gateway envelope quality."""
    v = verify_gateway_output(gateway_payload)
    hits = client.search_retrieval(documents, query, top_k=top_k)

    approved_ids: List[str] = []
    blocked_ids: List[str] = []
    approved_text_parts: List[str] = []
    for hit in hits:
        doc_id = str(hit.get("docId") or "").strip()
        if not doc_id:
            continue
        state = client.get_approval(doc_id)
        if state["approvable"]:
            approved_ids.append(doc_id)
            approved_text_parts.append(f"{hit.get('title', '')} {hit.get('text', '')}")
        else:
            blocked_ids.append(doc_id)

    q_toks = _tokens(query)
    a_toks = _tokens(" ".join(approved_text_parts))
    overlap = (len(q_toks & a_toks) / len(q_toks)) if q_toks and approved_ids else 0.0

    blocked_reasons: List[str] = []
    if not v.passed:
        blocked_reasons.append(f"gateway_rubric_failed:{v.score}")
    if not approved_ids:
        blocked_reasons.append("no_approved_documents" if hits else "no_retrieval_hits")
    elif overlap < min_overlap:
        blocked_reasons.append(f"low_query_overlap:{overlap:.2f}")

    return GroundedAnswerReport(
        gateway_score=v.score,
        gateway_passed=v.passed,
        retrieved_count=len(hits),
        approved_doc_ids=tuple(approved_ids),
        blocked_doc_ids=tuple(blocked_ids),
        query_overlap=round(overlap, 4),
        approved=len(blocked_reasons) == 0,
        blocked_reasons=tuple(blocked_reasons),
    )


def _naive_lexical_rank(documents: Sequence[Dict[str, Any]], query: str) -> List[str]:
    q_toks = _tokens(query)
    scored: List[Tuple[int, str]] = []
    for doc in documents:
        body = f"{doc.get('title', '')} {doc.get('text', '')}".lower()
        hits = sum(body.count(tok) for tok in q_toks)
        scored.append((hits, str(doc.get("docId") or "")))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc_id for _, doc_id in scored if doc_id]


def evaluate_doc_rag_suite(
    fixture: Dict[str, Any], client: DocumentControlClient
) -> Dict[str, Any]:
    """Measures baseline lexical ranking vs approval-gated retrieval accuracy and MRR."""
    documents = list(fixture.get("documents") or [])
    cases = list(fixture.get("cases") or [])
    top_k = int(fixture.get("topK", 3))
    min_overlap = float(fixture.get("minOverlap", 0.25))

    baseline_rr_sum = 0.0
    gated_rr_sum = 0.0
    baseline_correct = 0
    gated_correct = 0
    details: List[Dict[str, Any]] = []

    for case in cases:
        case_id = str(case["caseId"])
        query = str(case["query"])
        expected_ids = set(str(x) for x in case.get("expectedDocIds", []))
        expect_approved = bool(case.get("expectApproved", False))
        payload = dict(case.get("gatewayPayload") or {})

        # Baseline: naive keyword match blindly assumes top hit is approved
        naive_ids = _naive_lexical_rank(documents, query)[:top_k]
        naive_top_approved = bool(naive_ids) and naive_ids[0] in expected_ids
        if naive_top_approved == expect_approved:
            baseline_correct += 1
        for rank, doc_id in enumerate(naive_ids, start=1):
            if doc_id in expected_ids:
                baseline_rr_sum += 1.0 / rank
                break

        report = verify_grounded_answer(
            query, documents, payload, client, top_k=top_k, min_overlap=min_overlap
        )
        if report.approved == expect_approved:
            gated_correct += 1
        for rank, doc_id in enumerate(report.approved_doc_ids, start=1):
            if doc_id in expected_ids:
                gated_rr_sum += 1.0 / rank
                break

        details.append(
            {
                "case_id": case_id,
                "baseline_passed": naive_top_approved == expect_approved,
                "gated_passed": report.approved == expect_approved,
                "approved": report.approved,
                "approved_docs": list(report.approved_doc_ids),
                "blocked_docs": list(report.blocked_doc_ids),
                "blocked_reasons": list(report.blocked_reasons),
            }
        )

    total = len(cases) or 1
    return {
        "total": len(cases),
        "baseline_accuracy": round(baseline_correct / total, 4),
        "gated_accuracy": round(gated_correct / total, 4),
        "baseline_correct": baseline_correct,
        "gated_correct": gated_correct,
        "baseline_mrr": round(baseline_rr_sum / total, 4),
        "gated_mrr": round(gated_rr_sum / total, 4),
        "details": details,
    }
