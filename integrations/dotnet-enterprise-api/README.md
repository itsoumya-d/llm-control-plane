# Design — `llm-control-plane` + `dotnet-enterprise-api` Integration

## GOAL
After this, operations and AI-platform engineers can fetch dead-lettered integration events from `dotnet-enterprise-api`'s public REST API, gate each event through `llm-control-plane`'s `verify_gateway_output` rubric with secret redaction and batch bounds, and replay only approved IDs with one command (`python3 integrations/dotnet-enterprise-api/example.py`).
Measured number: dead-letter replay cases safely classified on `fixtures/dead_letters.json`: blind-replay baseline `3 / 6` safe -> guarded adapter `6 / 6` (`3` approved, `3` quarantined, `events_in == approved + quarantined`).

## FILES
- `integrations/dotnet-enterprise-api/__init__.py`
- `integrations/dotnet-enterprise-api/adapter.py`: `DotnetBridgeError`, `DotnetEnterpriseApiClient`, `gate_and_replay_dead_letters`.
- `integrations/dotnet-enterprise-api/fixtures/dead_letters.json`: 6 fixture events matching `GET /api/integrations/events/dead-letters`.
- `integrations/dotnet-enterprise-api/example.py`: runnable end-to-end demo using stdlib local stub (or `--api-url` for live API).
- `tests/test_dotnet_enterprise_api_integration.py`: 6 integration tests using real loopback HTTP server.
- `README.md`: 3-line integration section with command.

## DATA
Calls public REST routes `GET /api/integrations/events/dead-letters` and `POST /api/integrations/events/dead-letters/replay` with `X-Api-Key`.

## CODE
Zero copied code from `dotnet-enterprise-api`. Reuses `llm_control_plane.verify_repair.verify_gateway_output` and `llm_control_plane.audit.AuditLog`.

## TESTS
1. Normal batch replays only rubric-approved IDs and quarantines unsafe events.
2. Empty dead-letter list skips replay POST and returns zero report.
3. Invalid base URL, missing API key, and malformed upstream JSON raise `DotnetBridgeError`.
4. `max_replay_batch` boundary caps approved IDs per replay call.
5. Upstream HTTP 500 / unreachable endpoint raises `DotnetBridgeError("API_ERROR", ...)`.
6. Conservation invariant holds and `dry_run=True` never issues POST replay.

## RISKS
- Live `dotnet-enterprise-api` requires .NET 10 runtime; tests exercise the identical REST contract over a loopback stdlib HTTP server.
