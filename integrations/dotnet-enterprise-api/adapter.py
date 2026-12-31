"""HTTP adapter gating dotnet-enterprise-api dead-letter replays with llm-control-plane."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from llm_control_plane.verify_repair import verify_gateway_output

_SECRET_RE = re.compile(r"\b(sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]{8,})\b", re.IGNORECASE)


class DotnetBridgeError(RuntimeError):
    """Typed error raised on invalid inputs or upstream dotnet-enterprise-api failures."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ReplayGateReport:
    events_in: int
    approved_ids: Tuple[str, ...]
    replayed_ids: Tuple[str, ...]
    quarantined: Tuple[Dict[str, Any], ...]
    dry_run: bool
    conservation_ok: bool


class DotnetEnterpriseApiClient:
    """Client invoking dotnet-enterprise-api's public dead-letter REST endpoints."""

    def __init__(self, base_url: str, api_key: str, timeout_s: float = 10.0) -> None:
        cleaned = (base_url or "").strip().rstrip("/")
        parsed = urllib.parse.urlparse(cleaned)
        if not cleaned or parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise DotnetBridgeError("INVALID_INPUT", "base_url must be a valid http(s) URL.")
        if not isinstance(api_key, str) or not api_key.strip():
            raise DotnetBridgeError("INVALID_INPUT", "api_key must be non-empty.")
        self.base_url = cleaned
        self.api_key = api_key.strip()
        self.timeout_s = timeout_s

    def _request_json(self, method: str, route: str, body: Dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{route}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"X-Api-Key": self.api_key, "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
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
            raise DotnetBridgeError("API_ERROR", f"dotnet-enterprise-api {route} returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise DotnetBridgeError("API_ERROR", f"dotnet-enterprise-api {route} failed: {exc}") from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DotnetBridgeError(
                "MALFORMED_RESPONSE",
                f"dotnet-enterprise-api {route} returned invalid JSON.",
            ) from exc

    def list_dead_letters(self) -> List[Dict[str, Any]]:
        data = self._request_json("GET", "/api/integrations/events/dead-letters")
        if not isinstance(data, list):
            raise DotnetBridgeError("MALFORMED_RESPONSE", "Expected JSON list from dead-letters endpoint.")
        return data

    def replay_dead_letters(self, event_ids: List[str]) -> Dict[str, Any]:
        data = self._request_json("POST", "/api/integrations/events/dead-letters/replay", {"eventIds": event_ids})
        if not isinstance(data, dict):
            raise DotnetBridgeError("MALFORMED_RESPONSE", "Expected JSON object from replay endpoint.")
        return data


def _redact(text: str) -> Tuple[str, bool]:
    return _SECRET_RE.sub("[REDACTED]", text), bool(_SECRET_RE.search(text))


def gate_and_replay_dead_letters(
    client: DotnetEnterpriseApiClient,
    max_replay_batch: int = 20,
    dry_run: bool = True,
) -> ReplayGateReport:
    """Gate dead-letter events through verify_gateway_output before replaying approved IDs."""
    if isinstance(max_replay_batch, bool) or max_replay_batch < 1:
        raise DotnetBridgeError("INVALID_INPUT", "max_replay_batch must be an integer >= 1.")
    events = client.list_dead_letters()
    approved: List[str] = []
    quarantined: List[Dict[str, Any]] = []

    for ev in events:
        eid = str(ev.get("id", "")).strip() if isinstance(ev, dict) else ""
        if not isinstance(ev, dict) or not eid or not str(ev.get("tenantId", "")).strip():
            quarantined.append({"id": eid or "unknown", "reason": "MALFORMED_EVENT"})
            continue
        raw_err, has_secret = _redact(str(ev.get("lastError", "")))
        gw_out = ev.get("gatewayOutput")
        if has_secret:
            quarantined.append({"id": eid, "reason": "SECRET_LEAK_DETECTED", "lastError": raw_err})
            continue
        if not isinstance(gw_out, dict):
            quarantined.append({"id": eid, "reason": "MISSING_GATEWAY_OUTPUT"})
            continue
        verdict = verify_gateway_output(gw_out)
        if not verdict.passed:
            quarantined.append({"id": eid, "reason": f"RUBRIC_FAILED:{verdict.score}<{verdict.threshold}"})
            continue
        if len(approved) >= max_replay_batch:
            quarantined.append({"id": eid, "reason": f"BATCH_CAP_EXCEEDED:{max_replay_batch}"})
            continue
        approved.append(eid)

    replayed: List[str] = []
    if approved and not dry_run:
        client.replay_dead_letters(approved)
        replayed = list(approved)

    return ReplayGateReport(
        events_in=len(events),
        approved_ids=tuple(approved),
        replayed_ids=tuple(replayed),
        quarantined=tuple(quarantined),
        dry_run=dry_run,
        conservation_ok=(len(approved) + len(quarantined) == len(events)),
    )
