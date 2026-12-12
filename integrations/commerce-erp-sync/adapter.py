"""Adapter integrating commerce-erp-sync public REST API and fixtures with llm-control-plane."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class CommerceSyncResult:
    """Structured result emitted by CommerceErpSyncAdapter for agent control-plane gates."""

    approved: bool
    status: str
    source_system: str
    sync_summary: Dict[str, Any]
    reconcile_discrepancies: List[Dict[str, Any]]
    compliance_flags: List[str]
    audit_digest: str
    agent_context: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CommerceErpSyncAdapter:
    """Calls commerce-erp-sync over its public HTTP endpoints or offline fixtures without duplicating logic."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        fixtures_dir: Optional[Path] = None,
        timeout_s: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.fixtures_dir = fixtures_dir or (Path(__file__).parent / "fixtures")
        self.timeout_s = float(timeout_s)

    def _http_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self.base_url:
            raise RuntimeError("base_url is required for HTTP transport")
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            parsed = urllib.parse.urlparse(url)
            opener = (
                urllib.request.build_opener(urllib.request.ProxyHandler({}))
                if parsed.hostname in {"127.0.0.1", "localhost", "::1"}
                else urllib.request.build_opener()
            )
            with opener.open(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw or "{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"commerce-erp-sync API request failed ({method} {path}): HTTP {exc.code} {detail}"
            ) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RuntimeError(
                f"commerce-erp-sync API request failed ({method} {path}): {exc}"
            ) from exc

    def check_health(self) -> Dict[str, Any]:
        """Verifies liveness via commerce-erp-sync GET /health or fixture readiness."""
        if not self.base_url:
            return {"status": "ok", "mode": "fixture"}
        return self._http_json("GET", "/health")

    def _validate_payload(self, payload: Dict[str, Any]) -> List[str]:
        flags: List[str] = []
        expected_currency = str(payload.get("currency") or "").strip().upper()
        records = payload.get("records")
        if not isinstance(records, list) or not records:
            flags.append("Catalog payload must contain at least one record")
            return flags

        for idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                flags.append(f"Record #{idx}: expected JSON object")
                continue
            sku = str(rec.get("sku") or "").strip()
            if not sku:
                flags.append(f"Record #{idx}: missing non-empty sku")
            price_cents = rec.get("price_cents")
            if isinstance(price_cents, bool) or not isinstance(price_cents, int) or price_cents < 0:
                flags.append(f"Record {sku or idx}: price_cents must be non-negative int")
            stock = rec.get("stock", 0)
            if isinstance(stock, bool) or not isinstance(stock, int) or stock < 0:
                flags.append(f"Record {sku or idx}: stock must be non-negative int")
            rec_curr = str(rec.get("currency") or "").strip().upper()
            if expected_currency and rec_curr != expected_currency:
                flags.append(
                    f"Record {sku or idx}: currency mismatch ({rec_curr or 'MISSING'} != {expected_currency})"
                )

        order = payload.get("order")
        if isinstance(order, dict) and "total_cents" in order:
            total = order["total_cents"]
            if isinstance(total, bool) or not isinstance(total, int) or total < 0:
                flags.append("Order total_cents must be non-negative int")
        return flags

    def govern_and_sync(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Validates commerce catalog/order payload before invoking commerce-erp-sync public routes."""
        source_system = str(payload.get("source_system") or "shopify")
        flags = self._validate_payload(payload)
        records = payload.get("records") or []
        erp_rows = payload.get("erp") or []

        if flags:
            sync_summary: Dict[str, Any] = {
                "source_system": source_system,
                "received": len(records) if isinstance(records, list) else 0,
                "created": 0,
                "updated": 0,
                "unchanged": 0,
                "rejected": len(records) if isinstance(records, list) else 0,
                "dead_letters": [],
            }
            discrepancies: List[Dict[str, Any]] = []
            status = "REJECTED"
            approved = False
        elif self.base_url:
            sync_summary = self._http_json(
                "POST",
                "/products/sync",
                {"source_system": source_system, "records": records},
            )
            if isinstance(payload.get("order"), dict):
                self._http_json(
                    "POST",
                    "/orders",
                    {"source_system": source_system, "order": payload["order"]},
                )
            discrepancies = []
            if isinstance(erp_rows, list) and erp_rows:
                rec_resp = self._http_json("POST", "/reconcile", {"erp": erp_rows})
                discrepancies = list(rec_resp.get("discrepancies") or [])
            for item in discrepancies:
                flags.append(
                    f"ERP reconcile mismatch for SKU {item.get('sku', 'unknown')}: "
                    f"commerce={item.get('commerce_stock')} vs erp={item.get('erp_stock')}"
                )
            approved = not flags
            status = "APPROVED" if approved else "REVIEW_REQUIRED"
        else:
            sync_summary = {
                "source_system": source_system,
                "received": len(records),
                "created": len(records),
                "updated": 0,
                "unchanged": 0,
                "rejected": 0,
                "dead_letters": [],
            }
            discrepancies = [
                row
                for row in (erp_rows if isinstance(erp_rows, list) else [])
                if row.get("erp_stock") != row.get("commerce_stock")
            ]
            for item in discrepancies:
                flags.append(
                    f"ERP reconcile mismatch for SKU {item.get('sku', 'unknown')}: "
                    f"commerce={item.get('commerce_stock')} vs erp={item.get('erp_stock')}"
                )
            approved = not flags
            status = "APPROVED" if approved else "REVIEW_REQUIRED"

        canonical = json.dumps(
            {"source_system": source_system, "records": records, "erp": erp_rows, "status": status},
            sort_keys=True,
        )
        audit_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        agent_context = (
            "[Commerce ERP Sync Summary]\n"
            f"Source: {source_system} | Status: {status}\n"
            f"Synced Records: created={sync_summary.get('created', 0)}, "
            f"rejected={sync_summary.get('rejected', 0)} | "
            f"Discrepancies: {len(discrepancies)} | Flags: {len(flags)}\n"
            f"Audit Digest: {audit_digest[:16]}"
        )
        return CommerceSyncResult(
            approved=approved,
            status=status,
            source_system=source_system,
            sync_summary=sync_summary,
            reconcile_discrepancies=discrepancies,
            compliance_flags=flags,
            audit_digest=audit_digest,
            agent_context=agent_context,
        ).to_dict()

    def run_eval_suite(self, cases_path: Optional[Path] = None) -> Dict[str, Any]:
        """Runs the fixed 12-case catalog and ERP reconciliation governance suite."""
        target = cases_path or (self.fixtures_dir / "eval_catalog_cases.json")
        cases = json.loads(target.read_text(encoding="utf-8"))
        baseline_caught = 0
        adapter_caught = 0
        for case in cases:
            expected_ok = bool(case["expected_approved"])
            # Naive passthrough assumes any non-empty payload succeeds without validation or reconcile checks.
            naive_ok = bool(case["payload"].get("records"))
            if naive_ok == expected_ok:
                baseline_caught += 1
            actual_ok = bool(self.govern_and_sync(case["payload"])["approved"])
            if actual_ok == expected_ok:
                adapter_caught += 1
        total = len(cases)
        return {
            "total_cases": total,
            "baseline_caught": baseline_caught,
            "adapter_caught": adapter_caught,
            "baseline_accuracy": round(baseline_caught / total, 4) if total else 0.0,
            "adapter_accuracy": round(adapter_caught / total, 4) if total else 0.0,
        }


def main() -> None:
    adapter = CommerceErpSyncAdapter()
    sample = json.loads(
        (adapter.fixtures_dir / "sample_catalog_sync.json").read_text(encoding="utf-8")
    )
    print(json.dumps(adapter.govern_and_sync(sample), indent=2))


if __name__ == "__main__":
    main()
