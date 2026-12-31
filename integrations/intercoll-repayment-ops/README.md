# intercoll-repayment-ops Integration

Combines `llm-control-plane` evaluation and guardrails with `intercoll-repayment-ops`'s public HTTP API (`GET /health`, `GET /api/accounts/{id}`, `POST /api/accounts/{id}/plan`, `GET /api/audit`) so AI-proposed repayment plans are checked against affordability caps and breathing-space status before submission.

## Run

```bash
python integrations/intercoll-repayment-ops/example.py
```

Measured on the 8-case fixture (`fixtures/eval_cases.json`): naive auto-approve baseline matches **2/8**; the gated adapter matches **8/8**.

## Limits

- Calls only the public HTTP interface of `intercoll-repayment-ops`; no domain logic is duplicated.
- Does not cover authentication headers, TLS client certificates, or retries with backoff.
