# flux-social Integration Adapter

`llm-control-plane` validates ticket bounds, redacts secrets, and chains SHA-256 audit receipts around `flux-social`'s public `lib/support-escalation.ts` (`triageSupportTicket`) export invoked via Node subprocess.
Measured on the 10-case fixture suite (`integrations/flux-social/fixtures/triage_cases.json`): naive auto-resolve baseline scores **`4 / 10`** -> combined adapter + `flux-social` scores **`10 / 10`** (`7 / 7` integration tests passing).
Run end to end: `python3 integrations/flux-social/adapter.py --eval --flux-social-dir ../flux-social` (tests: `pytest tests/test_flux_social_integration.py -v`).
