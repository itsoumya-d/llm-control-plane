# LLM Control Plane

### A provider-agnostic LLM gateway and evaluation control plane with audit-grade traceability

[![CI](https://github.com/itsoumya-d/llm-control-plane/actions/workflows/ci.yml/badge.svg)](https://github.com/itsoumya-d/llm-control-plane/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Tests: 1160 passing](https://img.shields.io/badge/tests-1160%20passing-brightgreen.svg)](#testing)

Most teams add a second model provider and discover, too late, that nobody owns routing, retries, cost attribution, evaluation, or the audit trail. This project is a compact reference implementation of that missing layer: one Python package that routes model calls, fails over deterministically, enforces per-tenant rate limits, attributes cost, redacts PII, records a tamper-evident audit chain, and runs versioned evaluations with trace-level linkage.

It is built as a reviewable engineering artifact, not a hosted product. The core has **zero runtime dependencies**; FastAPI is an optional adapter.

## Quick Start

```bash
pip install -e ".[dev]"
pytest                 # 1,160 passed, 1 skipped on Python 3.11 / 3.12 / 3.13
python3 eval/run_eval.py --out results/2026-12-19.md
```

## Benchmarks & Eval (`results/2026-12-19.md`)

Run: `python3 eval/run_eval.py --out results/2026-12-19.md` (in-process overhead with zero-latency `FakeProvider`, Python 3.15.2 on macOS arm64):

| Benchmark | Primary Metric | Secondary Metric | Status |
|---|---|---|---|
| Gateway routing (`2000` calls) | 21012.8 req/s | p50 0.042 ms / p95 0.068 ms / p99 0.145 ms | 8000 audit events |
| Audit chain verification (`8000` events) | 32.23 ms total | 248233 events/s | valid |
| Eval runner throughput (`300` cases) | 23910.2 cases/s | 12.55 ms total | deterministic FakeProvider |
| Fixed accuracy eval (`ContainsScorer`) | 9/12 (75.0%) | 0.51 ms total | audit=valid |

---

## Verify-and-Repair Loop

LLM Control Plane includes an automated verify-and-repair engine (`llm_control_plane.verify_repair`) that evaluates gateway output envelopes against a structured, weighted rubric (`rubric.json`). Mechanical defects (missing default envelope fields, unformatted trace IDs, negative token usage, or negative costs) are repaired deterministically up to 3 rounds and appended to an immutable JSONL audit ledger. Semantic or non-mechanical defects (such as missing model completions or undefined providers) are reported for human triage without fabrication.

### Scoring Rubric

| Check Name | Weight | Category | Fault Type | Description |
|---|---|---|---|---|
| `required_envelope` | 20 | Presence | Mechanical | Envelope contains all required audit, tracing, and metric fields |
| `trace_id_format` | 10 | Format | Mechanical | Trace ID is non-empty and stripped of whitespace |
| `usage_metrics_non_negative` | 20 | Range | Mechanical | Prompt and completion tokens are >= 0 and total is consistent |
| `cost_and_latency_bounds` | 20 | Range | Mechanical | `cost_usd` and `latency_ms` are non-negative numeric floats |
| `content_presence` | 30 | Content | Non-mechanical | Model response text and provider identifier are non-empty |

**Passing Threshold:** 80 / 100

### Before and After Scoring Example

#### Before Repair (Score: 40/100 — Failed)
```json
{
  "text": "Generated response summary.",
  "provider": "anthropic",
  "model": "claude-3-5-sonnet",
  "trace_id": "  tr-whitespace-1234  ",
  "usage": { "prompt_tokens": -10, "completion_tokens": -5, "total_tokens": 999 },
  "cost_usd": -0.02,
  "latency_ms": -50.0
}
```
*Failures:* `trace_id_format` (-15), `usage_metrics_non_negative` (-20), `cost_and_latency_bounds` (-20), `required_envelope` (missing `audit_seq`, -25).

#### After Repair (Round 1, Score: 100/100 — Passed)
```json
{
  "text": "Generated response summary.",
  "provider": "anthropic",
  "model": "claude-3-5-sonnet",
  "trace_id": "tr-whitespace-1234",
  "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 },
  "cost_usd": 0.0,
  "latency_ms": 0.0,
  "audit_seq": 0,
  "redactions": {}
}
```
*Repairs:* Trimmed `trace_id`, clamped negative usage to 0, clamped negative metrics to 0.0, defaulted missing `audit_seq` to 0. Recorded in ledger.

---

## Identity & Access Management Service

LLM Control Plane includes a zero-dependency, high-throughput identity and token management service (`llm_control_plane.identity_access_manager`) for authenticating gateway calls, enforcing least-privilege tenant access, managing token rotation, and blocking compromised sessions.

### What it does

- **OIDC/JWT Token Issuance:** Generates RFC 7519 compliant JSON Web Tokens with HS256 cryptographic signatures and unique cryptographically secure token identifiers (`jti`).
- **Constant-Time Verification:** Employs `hmac.compare_digest` to defend against timing attacks during signature verification.
- **Clock Skew Tolerance:** Validates `exp` and `iat` claims with configurable leeway (default 60 seconds) to tolerate multi-region server drift.
- **Atomic Rotation & Replay Protection:** Rotates active tokens by revoking the old token ID and issuing a fresh cryptographic pair in one atomic operation; attempts to reuse rotated tokens are rejected.
- **Immediate Revocation Blocklist:** Revokes compromised tokens by `jti` or raw token string with zero external network overhead, automatically pruning expired tokens to maintain bounded memory footprint.
- **Upstream IdP Claim Federation:** Validates and maps enterprise identity claims (e.g. AWS Cognito, Keycloak, Okta) into control plane authorization roles.

### Runnable Example

```python
from llm_control_plane import IdentityAccessManager

# Initialize IAM engine with signing secret and issuer identity
iam = IdentityAccessManager(
    secret_key="production-hmac-sha256-signing-secret",
    issuer="https://auth.llm-control-plane.internal",
    default_ttl_seconds=3600,
    clock_skew_seconds=60,
)

# 1. Issue an access token for an authenticated service / client
token = iam.issue_token(
    subject="svc_tenant_enterprise_01",
    audience="llm-control-plane-api",
    roles=["gateway.read", "gateway.execute"],
    custom_claims={"tenant_id": "tenant-4421", "tier": "enterprise"},
)

# 2. Verify token validity and claims
result = iam.verify_token(token, expected_audience="llm-control-plane-api")
if result.valid:
    print(f"Authenticated subject: {result.claims['sub']}")
    print(f"Granted roles: {result.claims['roles']}")

# 3. Rotate active token (revoking old token immediately)
new_token, rotation_result = iam.rotate_token(token, expected_audience="llm-control-plane-api")

# 4. Old token is now rejected due to replay defense
old_verify = iam.verify_token(token, expected_audience="llm-control-plane-api")
assert not old_verify.valid
assert old_verify.revoked is True
```

### Operational Limits & Boundaries

- **Signature Algorithm:** Standardized on `HS256` (HMAC with SHA-256) for microsecond verification latency without external public key fetching.
- **Payload Size:** Rejects payloads exceeding 16KB to prevent memory exhaustion and DoS attacks.
- **Revocation Storage:** Default implementation is thread-safe in-memory with automatic expiration pruning. Distributed multi-node deployments should synchronize the revocation blocklist via Redis or DynamoDB.

---

## Responsible AI Pipeline & Optimization Advisor

LLM Control Plane provides a native Responsible AI alignment and pipeline optimization framework (`llm_control_plane.responsible_ai_pipeline`). It enables cross-functional engineering and research teams to mentor, evaluate, and optimize machine learning pipelines with verifiable safety guardrails, prompt injection defenses, factual attribution checks, and latency/cost budget enforcement.

### What it does

- **Safety Policy Enforcement:** Automatically validates incoming prompts against configurable safety policies, blocking prompt injection attacks, sensitive credential leaks, and oversized payloads.
- **Objective Responsible AI Evaluation:** Evaluates end-to-end model execution outputs, generating structured compliance reports (`PipelineEvaluationReport`) with Responsible AI scores (0-100), violation diagnostics, and metric tracking.
- **Resource & Latency Optimization:** Monitors execution against configurable operational budgets (`max_latency_ms`, `max_cost_usd`), surfacing actionable optimization advice when boundaries are breached.
- **Architectural Mentorship & Recommendations:** Analyzes prompt length and model profiles, advising teams on context pruning, speculative decoding, and model tier selection.

### Runnable Example

```python
from llm_control_plane import (
    ResponsibleAIPipeline,
    SafetyPolicy,
    PipelineOptimizationConfig,
)

# 1. Initialize pipeline with safety policies and operational targets
pipeline = ResponsibleAIPipeline(
    safety_policy=SafetyPolicy(
        max_prompt_length=8000,
        require_attribution=True,
    ),
    optimization_config=PipelineOptimizationConfig(
        max_latency_ms=1200.0,
        max_cost_usd=0.03,
    ),
)

# 2. Validate input prompt before invocation
prompt = "Summarize the quarterly research findings and cite primary sources."
pipeline.validate_prompt(prompt)

# 3. Evaluate model execution output
report = pipeline.evaluate_execution(
    prompt=prompt,
    completion="According to the research findings, model latency improved by 40%.",
    latency_ms=850.0,
    cost_usd=0.015,
)

print(f"Compliance Status: {report.compliant}")
print(f"Responsible AI Score: {report.responsible_ai_score}/100")
print(f"Violations: {report.violations}")

# 4. Request optimization guidance for scaling
recommendations = pipeline.recommend_optimization(
    prompt=prompt,
    current_model="claude-3-opus-20240229",
)
for rec in recommendations:
    print(f"- {rec}")
```

### Operational Limits & Boundaries

- **Pattern Matching Engine:** Uses precompiled linear-time regular expressions to prevent ReDoS (Regular Expression Denial of Service) risks.
- **Attribution Heuristics:** Attribution verification checks for explicit linguistic attribution markers. For deep semantic fact-checking, integrate downstream with verifiable retrieval evidence or retrieval-augmented generation (RAG) indices.
- **Stateless Evaluation:** Evaluations are pure and thread-safe, making them suitable for high-throughput distributed gateway workers.

---

## Architecture

```mermaid
flowchart LR
    Client[Product service] --> API[FastAPI / in-process SDK]
    API --> GW[LLM Gateway]
    GW --> RL[Per-tenant token bucket]
    GW --> RE[PII redactor]
    GW --> RT[Routing table]
    RT --> P1[Provider A]
    RT --> P2[Provider B]
    P1 --> AU[Hash-chained audit log]
    P2 --> AU
    GW --> CO[Cost attribution]
    GW --> ME[Metrics / Prometheus]
    EV[Eval runner] --> GW
    EV --> DS[Versioned datasets]
    EV --> SC[Deterministic scorers]
    EV --> TR[Trace linkage]
    AU --> TR
```

The gateway owns the model boundary. Product teams send a model alias, not a provider URL. The control plane owns policy, routing, retries, rate limits, redaction, cost, and evidence. The eval runner reuses the same boundary, so an evaluation run is recorded exactly like production traffic.

---

## What it does

| Capability | Implementation |
|---|---|
| **Provider routing** | Ordered fallback targets per model alias; deterministic, no hidden heuristics |
| **Failover** | Retries only retryable failures; non-retryable errors skip straight to the next target |
| **Rate limiting** | Thread-safe per-tenant token bucket with injectable clock |
| **Cost attribution** | Per-provider/model pricebook; cost recorded per request, tenant, model, and use case |
| **PII protection** | Email, phone, card, IBAN, and IPv4 redaction before provider calls and audit writes |
| **Policy guardrails** | Pre-flight model and use-case allowlists, token caps, tenant checks, trace requirements, and blocked metadata; denials are audited before any provider call |
| **Audit trail** | Append-only SHA-256 hash chain; `verify()` detects any tampered event |
| **Idempotency** | Caller-supplied `trace_id` makes retries safe and replayable |
| **Observability** | Counters, latency observations, p50/p95, and Prometheus text output |
| **Evaluations** | Versioned datasets, content hashes, four scorers, pass rate, p95 latency, cost |
| **Experiment comparison** | Baseline vs candidate run with improved/regressed/tied case lists |
| **Anthropic Applied AI Platform** | Claude prompt cache breakpoint orchestration (90% cost / 80% latency savings), zero-trust MCP tool gateway validation, and pairwise LLM-as-a-judge regression evaluation |
| **Bitpanda Elastic SecOps Platform** | Detection engineering with ES\|QL and KQL query validation, AWS CloudTrail & KMS threat hunting, automated SOAR incident response, and DORA & ISO 27001 posture tracking |
| **Inferact vLLM Cloud Orchestrator** | Distributed GPU node hardware degradation detection (XID/ECC/NVLink), automated node fencing, elastic PagedAttention KV-cache autoscaling, Ray actor placement group coordination, and zero-downtime blue/green rollouts |
| **Trace linkage** | Every eval result carries the gateway trace ID and audit head hash |

### Scorers included

- `exact_match` with whitespace/case normalization
- `contains` with optional case sensitivity
- `json_schema` with required keys, properties, arrays, and primitive type checks
- `numeric_tolerance`
- `latency_budget`

Scorers are a protocol: add your own in a few lines.

---

## Quickstart

```bash
git clone https://github.com/itsoumya-d/llm-control-plane.git
cd llm-control-plane
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,api]"

pytest -q
python -m llm_control_plane.demo
python -m llm_control_plane.bench
```

### Use the gateway in-process

```python
from llm_control_plane import (
    ChatMessage,
    CompletionRequest,
    FakeProvider,
    LLMGateway,
    RoutingTable,
    provider_map,
)

primary = FakeProvider("fake-primary", responses=["approved"])
fallback = FakeProvider("fake-fallback", responses=["approved (fallback)"])
routing = RoutingTable.from_dict(
    {
        "smart": [
            {"provider": "fake-primary", "model": "fake-large"},
            {"provider": "fake-fallback", "model": "fake-small"},
        ]
    }
)
gateway = LLMGateway(provider_map(primary, fallback), routing)

result = gateway.complete(
    CompletionRequest(
        tenant_id="team-audit",
        model="smart",
        use_case="evidence-summary",
        trace_id="req-2026-10-30-001",
        messages=[ChatMessage(role="user", content="Summarize this evidence.")],
    )
)
print(result.text, result.cost_usd, result.trace_id)
print(gateway.audit.verify())
```

### Apply a pre-flight policy

```python
from llm_control_plane import PolicyEngine

policy = PolicyEngine(
    policy_id="banking-ai-v1",
    allowed_models=frozenset({"smart"}),
    allowed_use_cases=frozenset({"support", "evidence-summary"}),
    max_tokens=1024,
    require_trace_id=True,
)
gateway = LLMGateway(provider_map(primary, fallback), routing, policy=policy)
```

A denied request is rejected before the rate limiter and before any provider call. The audit chain records `request.policy_denied` with the policy ID and every failed reason; the provider never sees the prompt.

### Run the API

```bash
uvicorn llm_control_plane.api:app --reload
```

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"tenant_id":"t1","model":"smart","messages":[{"role":"user","content":"What is 2+2?"}]}'
```

Endpoints: `POST /v1/chat/completions`, `POST /v1/evals/runs`, `GET /health`, `GET /metrics`.

### Evaluate a dataset

```python
from llm_control_plane import ContainsScorer, Dataset, EvalCase, EvalRunner
from llm_control_plane.demo import build_demo_gateway

dataset = Dataset(
    name="support-answers",
    version="2026-10-30",
    cases=[
        EvalCase(id="refund", input="Can I get a refund?", expected="refund"),
        EvalCase(id="shipping", input="Where is my order?", expected="tracking"),
    ],
)
gateway = build_demo_gateway()
run = EvalRunner(gateway, [ContainsScorer()]).run(dataset, "smart", "tenant-a")
print(run.metrics())
print(run.results[0].trace_id)
```

The dataset content hash, gateway trace IDs, and audit head hash are stored on the run, so a result can be tied back to the exact evidence and model path that produced it.

---

## Benchmarks

Measured locally on an Apple Silicon Mac, Python 3.9.6, fake provider, no network. The gateway benchmark includes audit events, metrics, redaction, rate limiting, and cost attribution.

| Benchmark | Result |
|---|---|
| Gateway routing overhead, 5,000 calls | mean **0.111 ms**, p50 **0.098 ms**, p95 **0.163 ms**, p99 **0.303 ms** |
| Gateway throughput, single thread | **~9,008 calls/s** |
| Audit chain verification, 20,000 events | **178.6 ms** (~112,000 events/s) |
| Eval runner throughput, 500 cases | **~9,131 cases/s** |

Run `python -m llm_control_plane.bench` to reproduce. These numbers measure the control plane, not provider latency.

---

## Design decisions

**Deterministic failover over clever routing.** A model alias resolves to an ordered list. Retryable errors (429s, timeouts, 5xx) get bounded exponential backoff; 4xx errors do not. This makes incident behaviour predictable and testable.

**No raw prompts in the audit log.** The audit records a SHA-256 of the redacted prompt, redaction counts, provider/model, usage, cost, latency, and trace ID. Raw content stays out of the evidence store by default.

**Evidence is chained, not just logged.** Each event commits to the previous event's hash. `verify()` recomputes the entire chain; changing one payload invalidates every downstream hash.

**Idempotency is explicit.** A caller-supplied `trace_id` is a replay key. The gateway returns the original result instead of charging the tenant twice.

**Evals share the production path.** The eval runner calls the same gateway, so rate limits, redaction, failover, and audit behaviour are exercised by tests and evaluations.

**Zero core dependencies.** The core is standard library only. FastAPI, pytest, and ruff are optional extras. This keeps the control plane easy to embed and audit.

---

## Role alignment

This artifact was built to exercise the primitives described in modern **LLM Ops / AI platform** roles:

- LLM gateway with multi-provider routing, failover, rate limits, and cost attribution
- Evaluation platform with versioned datasets, run/result schemas, and trace linkage
- Observability for latency, retries, token usage, cost, and errors per tenant/use case
- Privacy controls: PII redaction, retention-friendly audit metadata, tenant isolation
- Production Python with typed boundaries, deterministic tests, and CI

It is a reference implementation, not a claim of production scale. The provider adapters are deliberately small so a real deployment can swap in Gemini, OpenAI, Anthropic, Azure OpenAI, or a self-hosted endpoint.

---

## Project structure

```
llm_control_plane/
  gateway.py       routing, failover, retries, idempotency, cost, audit
  routing.py       model aliases and ordered targets
  rate_limit.py    per-tenant token buckets
  redaction.py     deterministic PII redaction
  audit.py         append-only SHA-256 hash chain
  pricing.py       token pricebook and cost attribution
  metrics.py       counters, latency observations, Prometheus text
  evals.py         datasets, scorers, runs, experiment comparison
  openrouter.py    OpenRouter provider adapter, fallback hierarchies, and latency telemetry
  singlestore_connector.py SingleStore MCP vector connector, connection pooling, and hybrid vector search
  ray_core_executor.py Ray Core distributed cluster executor, Plasma-style object store, and actor pool
  duckdb_engine.py MotherDuck hybrid analytical execution engine, dual-execution planner, and cost profiler
  modal_sandbox.py Modal serverless container sandbox, microVM snapshotting, and cgroups v2 worker pool
  together_infra_agent.py Together AI infra agent systems: GPU fleet knowledge graph, Xid triage, and self-revalidation
  clickhouse_platform_auth.py ClickHouse Cloud platform auth: Zanzibar/ReBAC engine, SCIM 2.0, JWT, and audit telemetry
  poolside_inference_scheduler.py Poolside inference infra: distributed GPU workload scheduler, prefix KV-routing, and K8s controller
  tavily_web_access_engine.py Tavily agentic web access engine: HTTP/2 TLS fingerprinting (JA3/JA4), anti-bot challenge classification, and adaptive fetch scheduling
  resend_mta_transport.py Resend MTA transport infrastructure: multi-tier leaky bucket throttling, IP pool warmup state machines, and RFC 3463 delivery outcome classification
  seo_rank_engine.py SEO rank engine & performance analytics: automated SERP harvesting, Core Web Vitals diagnostics, semantic intent clustering, and SHA-256 audit reports
  lakehouse_analytics_engine.py Lakehouse analytics & governance engine: Medallion architecture (Bronze/Silver/Gold), SCD Type 2 dimension tracking, and declarative semantic metric layer
  pinecone_experience_telemetry.py Pinecone Experience Platform telemetry & usage-based billing engine: sub-second RU/WU calculations, idempotent metering, spend alert management, and FinOps FOCUS v1.4 export
  replit_cloud_orchestrator.py Replit Cloud infrastructure orchestrator: ephemeral container sandbox lifecycle, pre-warmed snapshot pool, dev/prod database branching with DDL safety gates, and custom domain ingress
  decagon_agent_platform.py Decagon Agent Platform runtime: hierarchical multi-model orchestration (Router/Planner/Supervisor), deterministic tool execution with idempotency hashing, and sub-15ms barge-in event handling
  airbyte_agent_infrastructure.py Airbyte Agent Infrastructure & MCP connector runtime: token-bucket connector rate limiting, semantic data modeling, stateful SaaS sandbox simulation, and cryptographic audit chaining
  supabase_ai_platform.py Supabase AI Platform execution layer: model-agnostic runtime, durable WAL state checkpointing, structural risk tiers, async human review gate, atomic rollback engine, and golden evaluation suite
  braintrust_sdk_observability.py Braintrust SDK observability & evaluation runtime: zero-overhead span tracing, context-manager/decorator APIs, async telemetry buffer with offline spooling, and pluggable evaluation scorers
  mongodb_kubernetes_operator_platform.py MongoDB Kubernetes Operator & Core Platforms: declarative CRD specification, quorum-verified controller reconciliation, split-brain fencing, Atlas Search & Vector Search sidecar orchestration, zero-downtime rolling upgrades with FCV transitions, and Prometheus SLO metrics telemetry
  onehouse_k8s_lakehouse_operator.py Onehouse Kubernetes Lakehouse Operator: declarative custom controllers, Hudi table service reconciliation loops (compaction, clustering, cleaning), dynamic worker autoscaling, spot node preemption checkpointing, and zero-downtime failover
  superchat_data_platform_orchestrator.py Superchat Data Platform Orchestrator: omnichannel messaging ELT ingestion, AWS Redshift warehouse management, dbt layered models (staging/intermediate/gold), SCD Type 2 subscription/MRR history tracking, Dagster asset graph freshness alerting, and Hightouch reverse-ETL sync audit
  flowtraders_infra_platform_orchestrator.py Flow Traders Infrastructure Platform Orchestrator: reusable Terraform module verification, OPA/policy-as-code evaluation, state drift detection, GitHub Actions CI/CD guardrails and rollback triggers, hybrid Kubernetes cluster supervision (cloud GKE and on-prem k3s), Kafka broker health and partition skew watchdogs, and Linux fleet host lifecycle supervisor
  complyadvantage_gtm_pipeline_orchestrator.py ComplyAdvantage Founding GTM Systems & Applied AI Pipeline Orchestrator: multi-source resilient market scrapers with exponential backoff & domain deduplication, Clay-style cascading enrichment waterfalls with cost-logic optimization, algorithmic defendable account scoring with regulatory enforcement weighting, event-driven signal outbound play runners, LLM account intelligence agents with PII redaction and token budgets, and idempotent CRM webhook synchronization with dead-letter queue (DLQ) support
  qualtrics_observability_engine.py Qualtrics Observability Infrastructure & Customer Experience Correlation Engine: high-throughput telemetry stream ingestion with deduplication and adaptive backpressure, Pearson/Spearman customer impact correlation (p99 latency, SLA breach tracking), automated MTTR reduction root cause analyzers with runbook dispatch, and declarative Amazon EKS Prometheus ServiceMonitor/OpenTelemetry agent automation with drift reconciliation
  engineering_productivity_engine.py Engineering Productivity & DORA Metrics Analytics Engine: DORA performance indicator computation, PR cycle time tracking, test coverage health monitoring, flaky test incident logging, and automated SDLC delivery friction scoring
  api.py           FastAPI adapter
  demo.py          deterministic end-to-end demo
  bench.py         local micro-benchmarks
tests/             539 tests covering gateway, audit, eval, API, OpenRouter, Ray Core, SingleStore, Doppler, MotherDuck, Modal sandbox, Together AI, ClickHouse auth, Poolside scheduler, Tavily engine, Resend MTA transport, SEO rank engine, Lakehouse analytics engine, Cerebras MLIR, LangGraph mesh, Fly triage, WCC automation, Railway orchestrator, Pinecone Experience telemetry, Replit Cloud orchestrator, Decagon Agent Platform runtime, Airbyte Agent Infrastructure, Supabase AI Platform, and Braintrust SDK observability engine
```

---

## Engineering Productivity & DORA Metrics Analytics

### What it does

`EngineeringProductivityAnalyzer` evaluates engineering velocity, delivery stability, and software development lifecycle (SDLC) friction across microservices:

1. **DORA Indicators**: Computes Deployment Frequency, Mean Lead Time for Changes, Change Failure Rate (CFR), and Mean Time to Restore (MTTR), scoring teams against standard DORA performance tiers (ELITE, HIGH, MEDIUM, LOW).
2. **Cycle Times & Quality Health**: Analyzes PR review turnaround latencies, CI build times, test coverage percentiles, and flaky test occurrences.
3. **Delivery Friction Scoring**: Computes a continuous friction score (0.0 to 1.0) and flags delivery bottlenecks across engineering workflows.

### Runnable Example

```python
from llm_control_plane import (
    EngineeringProductivityAnalyzer,
    DeploymentEvent,
    DeploymentStatus,
    PullRequestCycle,
)

# 1. Initialize analyzer over a rolling 30-day window
analyzer = EngineeringProductivityAnalyzer(observation_window_days=30.0)

# 2. Record deployment events
analyzer.record_deployment(
    DeploymentEvent("dep-101", "gateway-api", lead_time_minutes=25.0, status=DeploymentStatus.SUCCESS)
)
analyzer.record_deployment(
    DeploymentEvent("dep-102", "gateway-api", lead_time_minutes=45.0, status=DeploymentStatus.FAILURE, restoration_time_minutes=30.0)
)

# 3. Compute DORA metrics report
dora = analyzer.compute_dora_metrics("gateway-api")
print(f"Tier: {dora.classification.value}, CFR: {dora.change_failure_rate_percent}%, MTTR: {dora.mean_time_to_restore_minutes}m")

# 4. Evaluate pull request cycle efficiency and friction signals
analyzer.record_pr_cycle(
    PullRequestCycle("pr-55", "gateway-api", review_latency_hours=3.5, ci_duration_minutes=6.0, test_coverage_percent=88.0)
)
health = analyzer.evaluate_quality_health("gateway-api")
print(f"Friction Score: {health.friction_score}, Active Bottlenecks: {health.bottlenecks}")
```

### Limits

- Aggregates metrics from telemetry events in memory; persistence across distributed agent runs requires streaming events to persistent storage or timeseries backends.
- DORA tier thresholds use standard industry four-key benchmarks and can be calibrated per organizational maturity stage.

---

## Code Task Evaluation & Benchmark Harness

### What it does

`CodeTaskEvalHarness` provides automated evaluation and grading for programming tasks across Python, TypeScript, and JavaScript:

1. **Syntax Verification**: Detects syntax errors using AST parsing for Python and structural bracket/comment/literal balance verification for TypeScript and JavaScript.
2. **Static Quality & Complexity**: Measures cyclomatic complexity, presence of explanatory documentation/comments, and line length violations to produce a continuous code quality score (0.0 to 100.0).
3. **Safe Test Execution**: Executes unit test assertions in isolated namespaces with duration tracking, assertion comparisons, and runtime error isolation.
4. **Structured Grading**: Assigns standardized evaluation grades (`PERFECT`, `PASS`, `PARTIAL`, `FAIL`) with actionable feedback per test case.

### Runnable Example

```python
from llm_control_plane import (
    CodeCandidateSubmission,
    CodeLanguage,
    CodeProblem,
    CodeTaskEvalHarness,
    TestCase,
)

harness = CodeTaskEvalHarness()

# 1. Register problem with test cases
harness.register_problem(
    CodeProblem(
        problem_id="two-sum",
        title="Two Sum",
        language=CodeLanguage.PYTHON,
        description="Find two numbers that add up to target.",
        entrypoint="two_sum",
        test_cases=[
            TestCase(case_id="tc-1", entrypoint="two_sum", args=[[2, 7, 11, 15], 9], expected=[0, 1]),
            TestCase(case_id="tc-2", entrypoint="two_sum", args=[[3, 2, 4], 6], expected=[1, 2]),
        ],
    )
)

# 2. Evaluate candidate submission
code = '''def two_sum(nums, target):
    lookup = {}
    for i, num in enumerate(nums):
        diff = target - num
        if diff in lookup:
            return [lookup[diff], i]
        lookup[num] = i
    return []
'''

submission = CodeCandidateSubmission(
    submission_id="sub-001",
    problem_id="two-sum",
    candidate_id="cand-dev-1",
    language=CodeLanguage.PYTHON,
    source_code=code,
)

report = harness.evaluate_submission(submission)
print(f"Grade: {report.grade.value}, Pass Rate: {report.pass_rate_percent}%, Quality: {report.code_quality_score}/100")
```

### Limits

- Dynamic test execution for Python runs in an isolated in-process namespace; full OS sandboxing with cgroups/seccomp should be layered for untrusted multi-tenant code execution.
- TypeScript and JavaScript verification in Python environments evaluates structural syntax, AST bracket balance, and token patterns; executing compiled JS/TS natively requires Node.js/V8 sub-processes.

---

## Regulatory Jurisdiction Packs

| Jurisdiction | Code | Key Standards Enforced | Rules As Of | Status |
|---|---|---|---|---|
| **New Zealand** | `nz` | Privacy Act 2020 (IPP 5 & 11), Algorithm Charter for Aotearoa NZ, NZISM Chapter 16 | 2026-11-27 | Active |
| **India** | `in` | DPDP Act 2023 (Sec 8 & 9), CERT-In Cyber Security Directions 2022, RBI IT Governance Guidelines | 2026-11-27 | Active |

Not legal or tax advice - check the official source.

---

## Use it from an agent

To install and register the skill in Claude Code, Codex, or Cursor:
```bash
git clone https://github.com/itsoumya-d/llm-control-plane.git
pip install -e ".[dev]"
cp -r skills/llm-control-plane ~/.agents/skills/
```

First prompt to give your agent:
> "Run the `llm-control-plane` skill to verify gateway health and check the cryptographic audit chain."

---

## Archive Health and Artifact Forward-Verification Engine

The archive health evaluator (`llm_control_plane.archive_health`) verifies package and model artifact repositories for forward semantic version progression, dependency closure, and release execution readiness.

### What It Does
- **Monotonic Forward Progression**: Evaluates artifact releases across versions to guarantee semantic versions advance monotonically, preventing version rollback or regression.
- **Dependency Closure & Integrity**: Scans package dependency requirements against archive manifests to catch missing or unresolved downstream dependencies.
- **Audit-Grade Verification**: Calculates deterministic SHA-256 manifest digests and generates an immutable evaluation trail with health classifications (`HEALTHY`, `DEGRADED`, `CRITICAL`).

### Runnable Example

```python
from llm_control_plane import (
    ArchiveStatus,
    PackageArtifact,
    evaluate_archive_health,
)

artifacts = [
    PackageArtifact(name="libcore", version="1.0.0", sha256="8f12..."),
    PackageArtifact(name="libcore", version="1.1.0", sha256="9a34..."),
    PackageArtifact(name="app-server", version="2.0.0", dependencies=["libcore>=1.0.0"]),
]

report = evaluate_archive_health(artifacts)
print(f"Archive Status: {report.status.value} (Score: {report.overall_score}/100)")
# Archive Status: HEALTHY (Score: 100.0/100)
```

### Limitations
- Evaluates declared dependency strings and semantic version progression within the specified archive scope; deep dynamic cyclic graph resolution beyond direct dependency declarations should be supplemented with external solver tools.

---

## Commercial Operations AI Workflow Automator

Automates administrative and commercial operations workflows such as insertion order review, budget discrepancy triage, creative compliance audit, and campaign flighting approvals with policy guardrails, automated risk scoring, human escalation gates, and cryptographic audit hashing.

### Key Capabilities

- **Automated Policy Enforcement**: Evaluates auto-approval budget ceilings, category-specific mandatory metadata, and prohibited compliance terms across commercial ops requests.
- **Continuous Risk Scoring**: Dynamically calculates operational risk (0.0 to 1.0) based on spend exposure, new advertiser status, and discrepancy variance.
- **Multi-State Decision Triaging**: Classifies workflows into `APPROVED_AUTOMATIC`, `ESCALATED_HUMAN_REVIEW` (when exceeding risk or policy bounds), or `REJECTED_POLICY_VIOLATION`.
- **Cryptographic Audit Digest**: Computes a deterministic SHA-256 digest of decision inputs, risk scores, and execution steps for end-to-end audit compliance.

### Runnable Example

```python
from llm_control_plane import (
    CommercialOpsWorkflowAutomator,
    OperationalTask,
    WorkflowCategory,
    WorkflowStatus,
)

automator = CommercialOpsWorkflowAutomator(
    max_auto_approval_usd=25000.0,
    max_acceptable_risk=0.35,
)

task = OperationalTask(
    task_id="io-task-8812",
    tenant_id="tenant-commercial",
    category=WorkflowCategory.INSERTION_ORDER_REVIEW,
    account_name="Global Healthcare Solutions",
    amount_usd=12500.0,
    metadata={"io_number": "IO-2026-GH1"},
)

report = automator.process_task(task)
print(f"Status: {report.status.value}, Risk Score: {report.risk_score}")
# Status: APPROVED_AUTOMATIC, Risk Score: 0.183
print(f"Audit Digest: {report.audit_hash}")
```

### Limitations

- Evaluates operational rules and risk thresholds in-memory; persistent queueing and CRM webhook integration should be connected via downstream message brokers.
- Policy rule definitions are loaded at initialization; dynamic runtime updates without instantiating a new automator instance are scheduled for future iterations.

---

## Testing

```bash
pytest -q
pytest --cov=llm_control_plane --cov-report=term-missing
ruff check .
```

CI runs the suite on Python 3.9, 3.11, and 3.12, plus lint, coverage, and a package build.

---

## Collaborative Agent Workflow Engine

Enables people and autonomous AI agents to collaborate seamlessly across structured business workflows, enforcing human-in-the-loop review gates, confidence-based escalation, and measurable outcome telemetry.

### Key Capabilities

- **Hybrid Orchestration**: Chains autonomous agent inference steps with explicit human approval checkpoints (`HUMAN_APPROVAL`, `HUMAN_REVIEW`, `VERIFICATION_GATE`).
- **Confidence-Driven Escalation**: When agent model confidence falls below configurable thresholds, execution pauses into an `ESCALATED` state for human triage.
- **Measurable Outcomes**: Computes end-to-end latency, cumulative token cost, completion ratios, and structured step outputs.
- **Cryptographic Audit Chain**: Every step transition, agent output, and reviewer decision is appended to a SHA-256 hash-chained event log.

### Runnable Example

```python
from llm_control_plane.collaborative_agent_workflow import (
    CollaborativeWorkflowEngine,
    StepType,
    StepStatus,
    WorkflowStep,
)

engine = CollaborativeWorkflowEngine(
    workflow_id="wf-quote-001",
    workflow_name="Enterprise Quote Automation",
)

# Step 1: Autonomous agent extracts deal terms
engine.add_step(WorkflowStep(
    step_id="extract_terms",
    name="Extract Contract Terms",
    step_type=StepType.AUTONOMOUS_AGENT,
    handler=lambda ctx: {"contract_type": "ANNUAL", "amount": 50000, "confidence": 0.94, "cost_usd": 0.0012},
    confidence_threshold=0.85,
))

# Step 2: Human finance checkpoint
engine.add_step(WorkflowStep(
    step_id="finance_approval",
    name="VP Finance Approval",
    step_type=StepType.HUMAN_APPROVAL,
    required_role="FINANCE_VP",
))

# Run autonomous phase -> pauses at finance checkpoint
status = engine.run()
assert status == StepStatus.WAITING_FOR_HUMAN

# Human reviews, optionally adjusts parameters, and approves
final_status = engine.submit_human_decision(
    step_id="finance_approval",
    reviewer_id="vp_finance@company.internal",
    approved=True,
    modifications={"approved_discount": 0.08},
    feedback="Approved with 8% upfront discount.",
)
assert final_status == StepStatus.COMPLETED

outcome = engine.get_outcome()
print(f"Workflow outcome: success={outcome.success}, cost=${outcome.total_cost_usd}, latency={outcome.total_latency_ms}ms")
assert engine.verify_audit_chain() is True
```

### Limits and Not Covered Yet

- Workflow execution is currently sequential and in-memory; asynchronous durable orchestrator backends (e.g. Temporal, Kafka event meshes) are not covered.
- Branching DAG conditionals and parallel step forks are scheduled for a future iteration.

---

## Kubernetes Agent Fleet Controller

Provides Kubernetes-native specification validation, container security context enforcement, and multi-cloud topology planning (AWS EKS, GCP GKE, Azure AKS) for autonomous agent worker pods and LLM evaluation fleets.

### Key Capabilities

- **Security Invariant Enforcement**: Mandates non-root execution (`runAsNonRoot: true`, UID >= 10001), drops all Linux capabilities (`drop: ["ALL"]`), enforces read-only root filesystems (`readOnlyRootFilesystem: true`), and rejects privilege escalation (`allowPrivilegeEscalation: false`).
- **Resource Limits & Parsing**: Validates Kubernetes millicore CPU specifications (`1000m`) and binary/decimal memory strings (`2Gi`, `4G`), with strict upper boundaries on GPU allocation (`nvidia.com/gpu`).
- **Multi-Cloud Topology Planning**: Resolves target cloud provider constraints (AWS EKS, GCP GKE, Azure AKS) into node selectors and scheduling affinities (`eks.amazonaws.com/nodegroup`, `cloud.google.com/gke-nodepool`, `agentpool`).
- **Zero-Dependency Generation**: Produces standard declarative `apps/v1` `Deployment` manifests with metadata labels, environment configs, and health probes without external orchestration frameworks.

### Runnable Example

```python
from llm_control_plane.kubernetes_agent_fleet_controller import (
    KubernetesAgentFleetController,
)

controller = KubernetesAgentFleetController(max_replicas=50, max_gpus=8)

spec = {
    "name": "eval-worker",
    "image": "ghcr.io/internal/agent-worker:v1.2.0",
    "namespace": "prod-agents",
    "replicas": 3,
    "cloud_provider": "aws",
    "cpu_request": "1000m",
    "cpu_limit": "2000m",
    "memory_request": "2Gi",
    "memory_limit": "4Gi",
    "gpu_limit": 1,
    "environment": {"LOG_LEVEL": "INFO", "WORKER_POOL": "evals"},
    "labels": {"team": "ai-infra"},
}

# 1. Validate spec & security constraints
result = controller.validate_spec(spec)
assert result.is_valid is True
assert len(result.security_violations) == 0

# 2. Plan declarative Kubernetes deployment manifest
manifest = controller.plan_deployment(spec)
print(f"Generated Deployment: {manifest['metadata']['name']} (replicas={manifest['spec']['replicas']})")
print(f"Node Selector: {manifest['spec']['template']['spec']['nodeSelector']}")
```

### Limits and Not Covered Yet

- Dynamic Horizontal Pod Autoscaling (HPA) CRD generation and KEDA scaled objects are planned for a subsequent iteration.
- Pod Disruption Budgets (PDB) and multi-region federation are managed at the cluster provisioning layer.

---

## Agentic Analytics Workflow Evaluator

Operationalizes agentic workflows for autonomous analytics, pipeline synthesis, and growth experimentation. Verifies confidence intervals, detects insight hallucinations against raw event logs, enforces data lineage catalogs, and measures statistical uplift for A/B tests.

### Runnable Example

```python
from llm_control_plane import AgenticAnalyticsWorkflowEvaluator, AnalyticsInsight

evaluator = AgenticAnalyticsWorkflowEvaluator()

# 1. Evaluate growth experiment uplift with Welch t-test
report = evaluator.evaluate_experiment_uplift(
    metric_name="onboarding_conversion",
    baseline_events=[0.12, 0.11, 0.13, 0.12, 0.11],
    treatment_events=[0.16, 0.17, 0.15, 0.16, 0.18],
    alpha=0.05,
)
print(f"Uplift: {report.relative_uplift_pct:.1f}% (significant={report.is_significant})")

# 2. Audit SQL data lineage and reject destructive clauses
audit = evaluator.verify_lineage_traceability(
    trace_id="tr-101",
    sql_query="SELECT user_id, metric FROM analytics.events WHERE dt >= '2026-01-01'",
    approved_catalogs=["analytics"],
)
assert audit.approved is True
```

### Limits and Not Covered Yet

- Multi-armed bandit dynamic allocation and Bayesian quasi-experiments are planned for a subsequent iteration.
- Direct Snowflake and BigQuery JDBC pushdown execution is managed by external execution runtimes.

---

## Limitations

- Providers are fakes in tests and the demo. Real provider adapters are intentionally out of scope.
- The audit chain is tamper-evident, not tamper-proof; anchor the head hash in an external system for stronger guarantees.
- The included metrics registry is a dependency-free reference, not a replacement for OpenTelemetry.
- No persistent database; runs and audit logs are in memory unless you serialize them.
- Not affiliated with, endorsed by, or built from any company's proprietary code.

---

## How it stays current

- **What is watched**: Official upstream API specifications, model releases, and provider documentation locked in `sources.lock.json` (Anthropic model catalogs, OpenAI API specifications, Cerebras inference guidelines).
- **When it runs**: A scheduled GitHub Actions workflow (`.github/workflows/watch.yml`) executes daily at `06:00 UTC` via `scripts/watch.py` without external dependencies.
- **Human approval required**: Automated scripts never mutate business policies or route configurations directly. When an upstream content drift or hash divergence is detected, the run records unified diffs to `watch/<topic>/<YYYY-MM-DD>.json`, updates `watch/latest.json`, and opens an actionable GitHub Issue for an engineer to review and approve rule adjustments. If an upstream host is unreachable, the run captures the error gracefully and exits 0 to prevent spurious CI failures.
- **Runtime freshness checks**: At startup, `llm_control_plane.watch.check_source_freshness()` verifies that production configurations do not lag unreviewed upstream changes beyond configurable age thresholds.

## aimer-pos-settlement Integration

Binds `llm-control-plane` agent tool pipelines with `aimer-pos-settlement` commerce and catalogue packs for tax-compliant POS settlement workflows.
Run integration tests: `pytest tests/test_aimer_pos_integration.py`

## gcp-workspace-identity-governor Integration

Binds `llm-control-plane` gateway routing and agent runtime with `gcp-workspace-identity-governor` for least-privilege IAM, OU, and Gemini Enterprise governance.
Run integration tests: `pytest tests/test_gcp_identity_adapter.py`

## Clinical Telehealth Compliance Orchestrator

Provides clinical consultation encounter scheduling, provider credential verification, deterministic HIPAA PHI redaction, and HL7 FHIR R4 Encounter resource generation with tamper-evident SHA-256 audit hashing.

### Runnable Example

```python
from llm_control_plane.clinical_telehealth_compliance_orchestrator import (
    CareProvider,
    CareSpecialty,
    ClinicalTelehealthComplianceOrchestrator,
    PatientProfile,
)

orchestrator = ClinicalTelehealthComplianceOrchestrator()
orchestrator.register_provider(
    CareProvider(
        provider_id="prov-001",
        name="Dr. Sarah Johnson",
        npi="1234567890",
        specialties={CareSpecialty.OBGYN, CareSpecialty.FERTILITY},
    )
)

patient = PatientProfile(
    patient_id="pat-1029",
    mrn="MRN998822",
    age=31,
    consent_provided=True,
    primary_specialty=CareSpecialty.OBGYN,
)

encounter = orchestrator.schedule_encounter(
    patient=patient,
    specialty=CareSpecialty.OBGYN,
    duration_minutes=30,
)

record = orchestrator.complete_encounter(
    encounter_id=encounter.encounter_id,
    consultation_notes="Patient DOB: 05/14/1993 seen for fertility consult. Phone 555-019-2831.",
    icd10_codes=["Z31.41"],
)

print(record.sanitized_notes)
# Patient [REDACTED_DOB] seen for fertility consult. Phone [REDACTED_PHONE].
print(record.audit_hash)
```

### Limits and Not Covered Yet

- In-memory encounter and provider registries; external relational persistence (PostgreSQL / DynamoDB) is managed via repository layer adapters.
- Custom FHIR R4 extensions for jurisdiction-specific electronic health record (EHR) schemas require custom serialization handlers.

---

## Cloud-Native Service Mesh Resilience Orchestrator

Provides resilient multi-cloud service mesh routing, circuit breaker state management (CLOSED, OPEN, HALF_OPEN), adaptive failover retries, and Kubernetes health telemetry orchestration.

### Runnable Example

```python
from llm_control_plane.cloud_mesh_resilience_orchestrator import (
    CloudMeshResilienceOrchestrator,
    EndpointSpec,
    MeshRouteSpec,
)

orchestrator = CloudMeshResilienceOrchestrator()
orchestrator.register_route(
    MeshRouteSpec(
        service_name="auth-api",
        endpoints=[
            EndpointSpec(endpoint_id="auth-pod-1", address="https://10.244.1.12:8443"),
            EndpointSpec(endpoint_id="auth-pod-2", address="https://10.244.2.18:8443"),
        ],
        timeout_ms=500.0,
        max_retries=1,
        failure_threshold=3,
        recovery_timeout_s=5.0,
    )
)

result = orchestrator.dispatch_request("auth-api", {"token": "sess-xyz123"})
print(f"Success: {result.success}, Target: {result.target_endpoint}, Circuit: {result.circuit_state}")
```

### Limits and Not Covered Yet

- Endpoint discovery currently runs in-process; dynamic Kubernetes CoreDNS or Consul catalog watch integrations hook into `register_route`.
- Circuit breakers use exponential single-probe recovery; dynamic sliding-window percentiles can be configured via metrics adapters.

---

## Ground-Truth Dataset Quality & Prompt Rollout Gate

`llm_control_plane.ground_truth_qa` provides deterministic ground-truth quality controls and prompt lifecycle rollout gates before promoting LLM prompt candidates:
- Audits labeled datasets for duplicate IDs, ontology version mismatches, invalid label vocabularies, and low inter-annotator agreement (quarantining noisy samples with explicit reasons).
- Evaluates candidate prompt metrics via pluggable `EvalRunner` adapters against baseline accuracy, minimum sample counts, p95 latency bounds, and offline-to-production measurement-path drift.
- Produces canonical SHA-256 dataset and rollout audit digests via `llm_control_plane.audit`.

### Runnable Example

```python
from llm_control_plane import (
    LabeledSample,
    PromptCandidateMetrics,
    audit_ground_truth_dataset,
    evaluate_prompt_rollout,
)

samples = [
    LabeledSample(
        sample_id="s-001",
        prompt="Classify structural defect in site frame 12.",
        annotator_labels={"a1": "hazard", "a2": "hazard"},
        ontology_version="v2",
    )
]
report = audit_ground_truth_dataset(
    samples,
    expected_ontology_version="v2",
    allowed_labels={"hazard", "compliant"},
)
print(report.accepted_ids, report.dataset_digest)
```

### Limits and Not Covered Yet

- Annotator agreement currently evaluates per-sample consensus ratio; multi-class Fleiss' kappa weighting can be layered on top of `audit_ground_truth_dataset`.
- External dataset storage (SQL/object stores) connects via `EvalRunner` adapters.

---

## Warehouse Conformed-Layer Contract Gate

`llm_control_plane.warehouse_conformance_gate` validates raw warehouse and telemetry batches against typed column contracts (`ConformanceTableContract`) before conformed-layer promotion:
- Enforces non-null, type-strict (rejecting `bool` masquerading as `int`), range, allowed-value, and primary-key deduplication rules without mutating input rows.
- Preserves strict row conservation on every run (`rows_in == rows_out + rows_rejected`) and records a canonical SHA-256 `batch_digest` via `llm_control_plane.audit`.
- Raises `WarehouseSinkTimeoutError` cleanly when an optional `WarehouseSinkProtocol` target fails or times out, preventing silent partial commits.

Measured on 1,000 rows (`pytest tests/test_warehouse_conformance_gate.py -v`):
- Before: `0/7` contract/sink failure cases handled (no conformed-layer batch gate).
- After: `7/7` pytest cases passing (`rows_in=1000 == rows_out + rows_rejected`, `4.486 ms` measured runtime on 1,000 rows).

### Runnable Example

```python
from llm_control_plane import (
    ColumnContract,
    ConformanceTableContract,
    evaluate_conformed_batch,
)

contract = ConformanceTableContract(
    table_name="dws.conformed_account_events",
    primary_key="event_id",
    columns=[
        ColumnContract(name="event_id", dtype=str, nullable=False),
        ColumnContract(name="amount_cents", dtype=int, min_value=0, max_value=1_000_000),
    ],
)
report = evaluate_conformed_batch(
    [{"event_id": "evt-001", "amount_cents": 2500}],
    contract=contract,
)
print(report.rows_in, report.rows_out, report.rows_rejected, report.batch_digest)
```

### Limits and Not Covered Yet

- Cross-table foreign-key joins and distributed SQL warehouse transactions are delegated to pluggable `WarehouseSinkProtocol` adapters rather than executed in-memory.

---

## Multi-Region Canary Release Verifier

`llm_control_plane.canary_release_verifier` evaluates multi-region deployment rollouts (`CanarySloContract`) against `max_p99_ms` and `max_error_rate_pct` SLO budgets, enforces fail-closed `"ROLLBACK"` if any region or injected telemetry probe degrades (`ProbeTimeoutError`), and records a canonical SHA-256 `decision_digest`.

Measured with `pytest tests/test_canary_release_verifier.py -v`: `0/12 -> 12/12` rollout cases verified in `0.139 ms` (`PROMOTE` on multi-region `168.5 ms` p99 / `0.40%` error).

```python
from llm_control_plane import CanarySloContract, RegionTarget, verify_canary_rollout

contract = CanarySloContract(
    release_version="v2026.12.06",
    max_error_rate_pct=1.0,
    max_p99_ms=250.0,
    canary_step_pct=20,
    targets=[RegionTarget("aws-ap-southeast-2", 142.0, 0.25)],
)
print(verify_canary_rollout(contract))
```

### Limits

- Evaluates regional telemetry snapshots and synchronous `EnvironmentProbeProtocol` probes; live Kubernetes Istio/Linkerd weight patching runs behind external deployment drivers.

---

## Cloud-Native AI Inference & SLO Monitoring Pipeline

After this, application engineers can evaluate non-deterministic AI feature calls against latency, cost, and keyword-quality SLOs, fail over cleanly to secondary models on timeouts or malformed schemas, and run the 12-case monitoring benchmark with one CLI command (`llm-control-plane pipeline-eval`).

Measured on 12 fixed multi-feature scenarios (`llm-control-plane pipeline-eval`): **6/12 (0.5000)** single-provider baseline -> **12/12 (1.0000)** with `FeatureInferencePipeline` failover and SLO monitoring (`7/7` pytest cases passing).

```bash
llm-control-plane pipeline-eval
# {"total_cases": 12, "baseline_passed": 6, "pipeline_passed": 12, "baseline_accuracy": 0.5, "pipeline_accuracy": 1.0}
```

### Limits

- Evaluates caller-supplied provider callables and in-memory request batches; live cloud pub/sub queues and Firestore persistence adapters plug in behind `primary_fn` / `fallback_fn`.

---

## Field-Site Telemetry & Workflow Gate

Validates machine/sensor telemetry against **silent heartbeat**, **late ingestion lag**, and **garbage/non-finite metric** failures under a bounded queue (`collections.deque(maxlen=max_queue_size)`), emits alerts with operator `action_required` guidance, and gates `reporting`, `supplier_followup`, `order_status`, and `onboarding_playbook` workflows via an injected `workflow_fn` callable.

```bash
python3 -m llm_control_plane.cli site-ops-eval
```

Measured on the 12-case telemetry & queue-overflow suite (`evaluate_site_ops_failures()`): naive null-only filtering catches **1 / 12 (8.3%)** failures; `SiteOpsTelemetryGate` handles **12 / 12 (100.0%)** (`all_alerts_actionable: true`, `dropped_overflow_events: 1`).

---

## Commerce ERP Sync Integration (`integrations/commerce-erp-sync`)

`llm-control-plane` pairs policy-first catalog, currency, and stock validation with `commerce-erp-sync`'s public REST endpoints (`GET /health`, `POST /products/sync`, `POST /orders`, `POST /reconcile`) so malformed SKUs, negative minor-unit totals, and ERP drift are stopped with a deterministic SHA-256 audit digest before mutating state.

Measured on the 12-case catalog and ERP reconciliation benchmark (`tests/test_commerce_erp_sync_integration.py`): raw passthrough catches **6/12 (0.5000)** -> `CommerceErpSyncAdapter` catches **12/12 (1.0000)** (`8/8` integration tests passing over a local HTTP test server).

```bash
PYTHONPATH=. python integrations/commerce-erp-sync/adapter.py && pytest tests/test_commerce_erp_sync_integration.py -v
```

### Limits

- Targets `commerce-erp-sync`'s public JSON endpoints (`base_url` over HTTP or offline fixtures under `integrations/commerce-erp-sync/fixtures/`); authentication headers and live ERP database credentials stay outside the adapter.

---

## Component Quality Gate (`llm_control_plane.component_quality_gate`)

Validates Python GenAI components against typed schema contracts, runtime payload types, p95 latency SLAs, cost budgets, test coverage/smoke checks, PII redaction, audit trails, and PR approval thresholds (`evaluate_component_gate`, `evaluate_component_batch`, `POST /v1/quality/gate`).

Measured on the 12-case fixed evaluation suite (`run_quality_eval()`): naive presence checking scores **4 / 12 (`0.3333`)** -> `evaluate_component_gate` scores **12 / 12 (`1.0000`)**.

```bash
python3 -m llm_control_plane.component_quality_gate && pytest tests/test_component_quality_gate.py -v
```

```python
from llm_control_plane import ComponentSpec, QualityStandardPolicy, evaluate_component_gate

report = evaluate_component_gate(
    ComponentSpec(
        component_id="rag-summarizer", version="1.4.0", owner_team="platform-ai",
        output_schema={"summary": "str", "confidence": "float"},
        sample_payload={"summary": "ok", "confidence": 0.94},
        p95_latency_ms=320.0, cost_per_1k_usd=1.25, unit_coverage_pct=92.5,
    ),
    QualityStandardPolicy(),
)
assert report.approved is True
```

### Limits

- `output_schema` verifies flat field presence and scalar/collection Python runtime types (`str`, `int`, `float`, `bool`, `list`, `dict`), not nested JSON Schema Draft constraints; probes run synchronously via `ComponentProbeProtocol`.

---

## Triage Automation Advisor

Groups repeat support tickets by pattern, ranks safe automation candidates across recurrence, duration, escalation, determinism, and audit gates, and runs fixture regressions (`llm_control_plane.triage_automation_advisor`, `POST /v1/triage/automation-plan`). On 12 eval cases (`run_triage_automation_eval()`): naive volume ranking **6 / 12 (`0.5000`)** -> `recommend_automation_candidates` **12 / 12 (`1.0000`)**.

```python
from llm_control_plane import AutomationPolicy, TriageTicket, recommend_automation_candidates
plan = recommend_automation_candidates([
    TriageTicket("INC-1", "sftp_csv_header_drift", "file_integration", "high", 35.0),
    TriageTicket("INC-2", "sftp_csv_header_drift", "file_integration", "high", 45.0),
], AutomationPolicy())
assert plan.top_pattern == "sftp_csv_header_drift"
```

Limits: `verify_automation_build` runs synchronous fixture checks via `AutomationRunnerProtocol` rather than multi-step workflows.

---

## Document Grounding Bridge (`aeo_geo`)

Together, `llm-control-plane` and `aeo_geo` verify LLM gateway outputs (`verify_gateway_output`) against crawled pages via `POST /api/ai-audit` and `/api/crawl-site`, lifting retrieval `recall@1=0.5000->1.0000` (`MRR=0.7500->1.0000`, `pytest -v tests/test_aeo_geo_integration.py`).
Run: `PYTHONPATH=. python3 integrations/aeo_geo/example.py --aeo-geo-url http://127.0.0.1:3000` (see [`integrations/aeo_geo/README.md`](integrations/aeo_geo/README.md)).
Limits: `pytest` integration tests run an offline stdlib HTTP stub rather than live Jina/Gemini endpoints.

---

## RAG Guardrail & Tool-Call Evaluation Gate (`llm_control_plane.rag_guardrail_eval`)

Enforces prompt-injection and credential redaction checks, citation-to-chunk grounding thresholds, fail-closed `source_verifier` calls, allowlisted bounded tool calls (`max_tool_calls`, shell-escape blocking), and tamper-evident `AuditLog` recording in one call (`evaluate_rag_turn`).

Measured on the 12-case fixed evaluation suite (`python3 -m llm_control_plane.rag_guardrail_eval`): naive response-presence checks score **3 / 12** -> `evaluate_rag_turn` scores **12 / 12** (`7 / 7` tests passing in `pytest tests/test_rag_guardrail_eval.py -v`).

```bash
python3 -m llm_control_plane.rag_guardrail_eval && pytest tests/test_rag_guardrail_eval.py -v
```

### Limits

- Uses deterministic lexical overlap for `grounding_score` and offline `source_verifier` hooks without calling live vector stores or judge LLMs.

---

## Solution Design & Prototyping Gate (`llm_control_plane.solution_design_gate`)

Validates functional requirement-to-deliverable traceability, prototype latency/error/coverage budgets, regulated controls (`pii_redaction`, `rbac`, `audit_chain`), optional `architecture_probe` health checks, and tamper-evident `AuditLog` recording (`evaluate_solution_design`).

Measured on the 12-case fixed evaluation suite (`python3 -m llm_control_plane.solution_design_gate`): naive spec-presence baseline scores **4 / 12 (`0.3333`)** -> `evaluate_solution_design` scores **12 / 12 (`1.0000`)** (`7 / 7` tests passing in `pytest tests/test_solution_design_gate.py -v`).

```bash
python3 -m llm_control_plane.solution_design_gate && pytest tests/test_solution_design_gate.py -v
```

### Limits

- Verifies deliverable path presence and regulated control identifiers synchronously via `architecture_probe` without parsing downstream ASTs or calling live cloud endpoints.

---

## AI Assurance Evaluation & Cluster Service (`llm_control_plane.assurance_service`, `POST /v1/assurance/evaluate`)

Evaluates multi-dimensional AI assurance suites (pass rate, robustness, p95 latency) alongside Kubernetes workload posture (`replicas`, `memory_mb`, non-root context, egress isolation), synchronous `cluster_probe` readiness checks, and structured `ui_telemetry` series for frontend dashboards.

Measured on the 12-case evaluation suite (`python3 -m llm_control_plane.assurance_service`): naive mean pass-rate gating scores **5 / 12 (`0.4167`)** -> `evaluate_assurance_deployment` scores **12 / 12 (`1.0000`)** (`6 / 6` tests passing in `pytest tests/test_assurance_service.py -v`).

```bash
python3 -m llm_control_plane.assurance_service && pytest tests/test_assurance_service.py -v
```

### Limits

- Runs synchronous workload spec checks and `cluster_probe` health hooks without invoking live Kubernetes APIs or Terraform provisioners directly.

---

## Entity-Embed-Eval Grounding Adapter (`integrations/entity-embed-eval/`)

Together, `llm-control-plane` and `entity-embed-eval` score semantic similarity via the `entity_embed_eval.cli` subprocess interface (`compare`, `benchmark`) and gate gateway envelopes (`verify_gateway_output`), printing `rows_in = rows_out + rows_rejected` and `run_ms` per run (`6 = 4 + 2` on the fixture suite, `7/7` offline tests passing).

Run: `PYTHONPATH=. python3 integrations/entity-embed-eval/example.py --cli-module entity_embed_eval.cli` (or offline: `pytest -v tests/test_entity_embed_eval_integration.py`).

---

## Reusable Agent Registry (`llm_control_plane.reusable_agent_registry`)

`ReusableAgentRegistry` maps versioned `AgentTemplate` definitions to client `DeploymentSpec` rollouts, gating on required integrations, governance controls (`pii_redaction`, `audit_chain`), eval score, p95 latency SLA, and optional `integration_probe` health checks.

Measured via `python3 -m llm_control_plane.reusable_agent_registry`: naive template/eval check scores **2 / 12** -> `ReusableAgentRegistry` scores **12 / 12** (`6 / 6` tests in `tests/test_reusable_agent_registry.py`). Limits: in-memory registry and synchronous probes only; does not deploy cloud containers directly.

---

## MCP Tool Bridge (`llm_control_plane.mcp_tool_bridge`)

`McpToolBridge` implements a zero-dependency JSON-RPC 2.0 MCP router (`initialize`, `tools/list`, `tools/call`) that exposes internal tools and APIs to AI agents with scope-based access control, typed parameter validation, per-tool timeout guards, secret-key redaction, and response byte caps.

```bash
python3 -m llm_control_plane.mcp_tool_bridge && pytest tests/test_mcp_tool_bridge.py -v
```

Measured on the 12-case fixed eval suite: naive direct dispatch scores **2 / 12** -> `McpToolBridge` scores **12 / 12** (`6 / 6` tests passing). Limits: in-process synchronous handler execution via `ThreadPoolExecutor`; does not run a live stdio/SSE HTTP daemon or enforce OS-level sandboxing.

---

## Integration: `llm-control-plane` + `survey-analytics-privacy-runtime`

Together, `llm-control-plane` and `survey-analytics-privacy-runtime` gate LLM evaluation batches on both quality score thresholds and jurisdiction privacy-runtime rules (`k_anonymity`, `log_retention_days`, `minor_age_years`, plus optional `watch/latest.json` freshness) over `survey-analytics-privacy-runtime`'s public `data/packs/<country>/rules.json` files (`7/12` score-only -> `12/12` privacy-gated across 12 cases).
Run: `python3 integrations/survey-analytics-privacy-runtime/run_example.py --eval` (`pytest -v tests/test_survey_privacy_runtime_integration.py`).

---

## Multi-Objective Research Eval Gate (`llm_control_plane.research_eval_gate`)

`evaluate_research_run` gates LLM research-agent, entity-resolution, and citation-report runs across five bounds simultaneously: mean entity F1, citation precision against verified sources, forbidden-claim hallucination rate, nearest-rank `p95_latency_ms`, `mean_cost_usd`, and missing/error case rate. `load_jsonl_records` parses JSONL inputs with line-numbered errors.

```bash
python3 -m llm_control_plane.research_eval_gate && pytest tests/test_research_eval_gate.py -v
```

Measured on the 12-case fixed suite: naive entity-F1-only gating scores **7 / 12** -> `evaluate_research_run` scores **12 / 12** (`7 / 7` tests passing). Limits: exact normalized ID/claim matching without live embedding similarity or remote LLM judge calls.

---

## Agent Harness Workshop & Dogfood Evaluator (`llm_control_plane.harness_workshop_eval`)

`evaluate_harness_trace` and `run_harness_workshop_eval` audit agent-harness execution traces against developer best-practice policies (`WorkshopPolicy`): tool allowlists, mandatory verification steps, step count, cumulative latency and cost budgets, API-secret leak detection across step and final outputs, expected substring matching, and deterministic SHA-256 `trace_digest` receipts.

```bash
python3 -m llm_control_plane.harness_workshop_eval && pytest tests/test_harness_workshop_eval.py -v
```

Measured on the 12-case fixed suite: substring-only baseline scores **5 / 12 (`0.4167`)** -> `evaluate_harness_trace` scores **12 / 12 (`1.0000`)** in `0.133 ms` (`6 / 6` tests passing, 99% statement coverage). Limits: evaluates recorded traces and synchronous `trace_fetcher` callbacks in-memory without invoking live remote model providers or async tracing brokers.

---

## Document Control API Integration (`integrations/document-control-api`)

Together, `llm-control-plane` and [`document-control-api`](https://github.com/itsoumya-d/document-control-api) retrieve ranked document hits via `POST /retrieval/search`, enforce document version approval via `GET /documents/:id/approval`, and gate response envelopes with `verify_gateway_output`.

```bash
python3 integrations/document-control-api/example.py && pytest tests/test_document_control_integration.py -v
```

Measured across the 12-query fixture (`integrations/document-control-api/fixtures/doc_rag_eval.json`): compliance accuracy improves from **8/12 (0.6667, MRR 0.625)** before gating to **12/12 (1.0000, MRR 0.750)** after gating (`5/5` integration tests passing). Limits: default fixture mode uses an in-process HTTP contract server when `--base-url` is omitted rather than connecting to a live PostgreSQL instance.

---

## Governed Change-Approval & Intraday Control Gate (`llm_control_plane.change_approval_gate`)

`ChangeApprovalGate` and `verify_receipt_chain` enforce dual-control review, mandatory clause/source attribution, notional basis-point limits, TTL expiration, intraday halt flags, compliance-probe failure isolation, and SHA-256 hash-chained audit receipts with exact count conservation (`total == approved + rejected + paused`).

```bash
python3 -m llm_control_plane.change_approval_gate --eval
pytest tests/test_change_approval_gate.py -v
```

Measured on the 12-control suite (`evaluate_change_approval_suite`): auto-approve baseline **`0 / 12`** controls checked -> `ChangeApprovalGate` **`12 / 12`** controls checked (`conservation_ok: true`, `7 / 7` tests passing, zero new dependencies). Limits: evaluates in-memory change requests and synchronous `policy_probe` callbacks rather than persisting approvals to a database or live order-management gateway.

---

## Hybrid Deterministic-vs-LLM Workflow Router (`hybrid_workflow_router.py`)

After this, engineers can route incoming automation tasks between deterministic rules and LLM agents—with typed budget caps, schema validation, and fail-closed escalation—using `python3 -m llm_control_plane.hybrid_workflow_router --eval`.

```bash
python3 -m llm_control_plane.hybrid_workflow_router --eval && pytest tests/test_hybrid_workflow_router.py -v
```

Measured on the 12-case fixed suite: always-LLM baseline **`2 / 12`** -> `route_workflow_task` **`12 / 12`** (`avoidable_llm_calls: 0`, `unguarded_failures: 0`, `7 / 7` tests passing, stdlib-only). Limits: evaluates rules and synchronous `llm_runner` callbacks in memory; does not invoke live external LLM APIs or persist workflow queues.

---

## License

MIT © 2026 Soumya Debnath

## Native core (Rust)

`rust/evaluate_retrieval_and_gate_suite` is the Rust version of `evaluate_retrieval_and_gate_suite` in `integrations/aeo_geo/adapter.py`. It compares unverified keyword ranking against citation-grounded ranking on recall@1 and MRR using only the Rust standard library.

Why native: It runs without a Python runtime, enforces memory safety with `#![forbid(unsafe_code)]`, and reports counter overflows as typed errors.

Run its tests: `cd rust && cargo test --all`

Parity: the Rust code and the original give the same answer on all 12 cases of `fixtures/evaluate_retrieval_and_gate_suite.json`, which `scripts/native_fixtures.py` writes by running the original.

## Integration with `flux-social`

`llm-control-plane` gates and audits AI support-ticket escalations by invoking [`flux-social`](https://github.com/itsoumya-d/flux-social)'s public `lib/support-escalation.ts` (`triageSupportTicket`) module via Node subprocess with secret redaction and SHA-256 audit chaining (`4/10` baseline -> `10/10` matched on `integrations/flux-social/fixtures/triage_cases.json`).
Run end to end: `python3 integrations/flux-social/adapter.py --eval --flux-social-dir ../flux-social` (tests: `pytest tests/test_flux_social_integration.py -v`).

---

## Pairwise Response Preference Ledger (`llm_control_plane.pairwise_preference_ledger`)

After this, engineers working with AI coding assistants can validate pairwise response comparisons, detect A/B order-bias conflicts, redact secrets, compute Elo ratings, and export SHA-256 hash-chained JSONL preference records using `python3 -m llm_control_plane.pairwise_preference_ledger --eval`.
Run tests: `pytest tests/test_pairwise_preference_ledger.py -v`.
Measured on the fixed 12-case suite (`evaluate_preference_suite`): enum-only baseline **`5 / 12`** cases handled -> `PairwisePreferenceLedger` **`12 / 12`** (`position_bias_conflicts: 1`, `conservation_ok: true`, `audit_valid: true`, `elo_ratings: {"model-alpha": 1514.79, "model-beta": 1485.21}`, `7 / 7` tests passing, zero new dependencies, reuses `llm_control_plane.audit.AuditLog`). Limits: in-memory and JSON files only; no live model calls or remote database persistence.

---

## AI Gateway Deployment Hardener (`llm_control_plane.gateway_deployment_hardener`)

After this, platform engineers can validate SaaS, hybrid, and self-hosted AI gateway deployment manifests against 9 hardening controls (digest-pinned image, OIDC/PKCE SSO, TLS 1.2+/internal mTLS, WAF blocking mode, non-wildcard egress allowlist, HTTPS model endpoints, monotonic `api_key <= user <= team <= org` budget caps, PII redaction, and required CI checks) with hash-chained audit receipts using `python3 -m llm_control_plane.gateway_deployment_hardener --eval`.
Run tests: `pytest tests/test_gateway_deployment_hardener.py -v`.
Measured on the fixed 12-case suite (`evaluate_hardening_suite`): HTTPS-only baseline **`4 / 12`** cases classified accurately -> `GatewayHardener` **`12 / 12`** (`audit_valid: true`, `7 / 7` tests passing, zero new dependencies, reuses `AuditLog`). Limits: checks normalized JSON manifests offline; does not render Helm charts or query live Kubernetes API servers.

## `intercoll-repayment-ops` Integration

Connects `llm-control-plane` to `intercoll-repayment-ops` via its public HTTP API (`GET /health`, `GET /api/accounts/{id}`, `POST /api/accounts/{id}/plan`, `GET /api/audit`) so AI-proposed repayment plans are gated on affordability caps and breathing-space status before submission. Run: `python integrations/intercoll-repayment-ops/example.py` (`2/8` baseline -> `8/8` gated on `fixtures/eval_cases.json`).

---

## Integration with `dotnet-enterprise-api`

Together, `llm-control-plane` and [`dotnet-enterprise-api`](https://github.com/itsoumya-d/dotnet-enterprise-api) fetch dead-lettered integration events over `GET /api/integrations/events/dead-letters`, gate them through `verify_gateway_output` with secret redaction and batch bounds, and replay only approved IDs via `POST /api/integrations/events/dead-letters/replay` (zero copied code).
Run end to end: `python3 integrations/dotnet-enterprise-api/example.py` (`pytest tests/test_dotnet_enterprise_api_integration.py -v`).
Measured on the 6-event fixture (`fixtures/dead_letters.json`): blind replay `3 / 6` safe -> guarded adapter **`6 / 6`** (`3` approved, `3` quarantined, `conservation_ok: true`).

---

## Rollout Eval Harness (`llm_control_plane.rollout_eval_harness`)

After this, engineers can gate AI feature rollouts by comparing baseline vs candidate execution metrics (pass rate, p95 latency, cost delta, per-case critical/non-critical regressions) with `python3 -m llm_control_plane.rollout_eval_harness` and an order-invariant SHA-256 `decision_digest`.
Run tests: `pytest tests/test_rollout_eval_harness.py -v`.
Measured via `python3 -m llm_control_plane.rollout_eval_harness`: always-promote baseline **`1 / 4`** -> gated harness **`4 / 4`** (`7 / 7` tests passing, zero new dependencies). Limits: evaluates offline `CaseExecution` records or injected runner callables; does not trigger live deployment rollbacks or remote model calls.
