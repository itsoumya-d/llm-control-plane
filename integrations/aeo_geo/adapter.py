"""HTTP adapter connecting llm-control-plane gateway verification with aeo_geo crawl/audit APIs."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from llm_control_plane.verify_repair import verify_gateway_output

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class AeoBridgeError(RuntimeError):
    """Typed error raised on invalid inputs or upstream aeo_geo failures."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class GroundedGatewayReport:
    gateway_score: int
    gateway_passed: bool
    matched_pages: int
    query_overlap: float
    approved: bool
    blocked_reasons: Tuple[str, ...]


class AeoGeoDocumentClient:
    """Client invoking aeo_geo's public POST /api/ai-audit and POST /api/crawl-site endpoints."""

    def __init__(self, base_url: str, timeout_s: float = 10.0) -> None:
        cleaned = (base_url or "").strip().rstrip("/")
        parsed = urllib.parse.urlparse(cleaned)
        if not cleaned or parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise AeoBridgeError("INVALID_INPUT", "base_url must be a valid http(s) URL.")
        self.base_url = cleaned
        self.timeout_s = timeout_s

    def _post_json(self, route: str, body: Dict[str, Any]) -> Any:
        url = f"{self.base_url}{route}"
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
        )
        host = urllib.parse.urlparse(url).hostname
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if host in {"127.0.0.1", "localhost"}
            else urllib.request.build_opener()
        )
        try:
            with opener.open(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise AeoBridgeError("API_ERROR", f"aeo_geo {route} returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AeoBridgeError("API_ERROR", f"aeo_geo {route} failed: {exc}") from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AeoBridgeError("MALFORMED_RESPONSE", f"aeo_geo {route} returned invalid JSON.") from exc

    def discover(self, website_url: str) -> List[Dict[str, Any]]:
        clean = (website_url or "").strip()
        if not clean:
            raise AeoBridgeError("INVALID_INPUT", "website_url must be non-empty.")
        data = self._post_json("/api/ai-audit", {"action": "DISCOVER", "payload": {"url": clean}})
        if not isinstance(data, list):
            raise AeoBridgeError("MALFORMED_RESPONSE", "Expected list from /api/ai-audit DISCOVER.")
        return data

    def scrape(self, page_url: str) -> str:
        clean = (page_url or "").strip()
        if not clean:
            raise AeoBridgeError("INVALID_INPUT", "page_url must be non-empty.")
        data = self._post_json("/api/crawl-site", {"action": "SCRAPE", "url": clean})
        if not isinstance(data, dict):
            raise AeoBridgeError("MALFORMED_RESPONSE", "Expected object from /api/crawl-site SCRAPE.")
        inner = data.get("data") if isinstance(data.get("data"), dict) else data
        return str(inner.get("markdown", ""))


def verify_grounded_response(
    website_url: str,
    query: str,
    gateway_payload: Dict[str, Any],
    client: AeoGeoDocumentClient,
    min_overlap: float = 0.25,
) -> GroundedGatewayReport:
    """Verify gateway output rubric and check grounding against discovered/scraped aeo_geo pages."""
    clean_q = (query or "").strip()
    if not clean_q or not (website_url or "").strip() or not isinstance(gateway_payload, dict):
        raise AeoBridgeError("INVALID_INPUT", "website_url, query, and gateway_payload are required.")

    pages = client.discover(website_url)
    q_tokens = set(_TOKEN_RE.findall(clean_q.lower()))
    matched = 0
    best_overlap = 0.0
    for p in pages[:2]:
        md = client.scrape(str(p.get("url", website_url)))
        p_tokens = set(_TOKEN_RE.findall(md.lower()))
        overlap = len(q_tokens & p_tokens) / max(len(q_tokens), 1)
        best_overlap = max(best_overlap, overlap)
        if overlap >= min_overlap:
            matched += 1

    gw = verify_gateway_output(gateway_payload)
    blocked: List[str] = []
    if not gw.passed:
        blocked.append(f"GATEWAY_VERIFY_FAILED:{gw.score}<{gw.threshold}")
    if matched == 0:
        blocked.append("NO_GROUNDED_PAGES")

    return GroundedGatewayReport(
        gateway_score=gw.score,
        gateway_passed=gw.passed,
        matched_pages=matched,
        query_overlap=round(best_overlap, 4),
        approved=(len(blocked) == 0),
        blocked_reasons=tuple(blocked),
    )


def evaluate_retrieval_and_gate_suite(judged_queries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Measure unverified keyword ranking vs citation-grounded ranking on recall@1 and MRR."""
    base_r1 = 0.0
    base_mrr = 0.0
    gr_r1 = 0.0
    gr_mrr = 0.0

    for item in judged_queries:
        q_toks = set(_TOKEN_RE.findall(str(item.get("query", "")).lower()))
        expected = str(item.get("expected_doc_url", ""))
        cands = list(item.get("candidates", []))

        def kw_score(c: Dict[str, Any], qt: set[str] = q_toks) -> float:
            toks = set(_TOKEN_RE.findall(f"{c.get('title', '')} {c.get('text', '')}".lower()))
            return len(toks & qt) / max(len(qt), 1)

        base_ranked = sorted(cands, key=kw_score, reverse=True)
        gr_ranked = sorted(
            cands, key=lambda c: kw_score(c) + (1.0 if c.get("citation_verified") else 0.0), reverse=True
        )
        b_idx = next((i for i, c in enumerate(base_ranked, 1) if c.get("url") == expected), 0)
        g_idx = next((i for i, c in enumerate(gr_ranked, 1) if c.get("url") == expected), 0)
        if b_idx == 1:
            base_r1 += 1.0
        if b_idx:
            base_mrr += 1.0 / b_idx
        if g_idx == 1:
            gr_r1 += 1.0
        if g_idx:
            gr_mrr += 1.0 / g_idx

    n = len(judged_queries)
    return {
        "total_queries": n,
        "baseline_recall_at_1": round(base_r1 / n, 4) if n else 0.0,
        "grounded_recall_at_1": round(gr_r1 / n, 4) if n else 0.0,
        "baseline_mrr": round(base_mrr / n, 4) if n else 0.0,
        "grounded_mrr": round(gr_mrr / n, 4) if n else 0.0,
    }
