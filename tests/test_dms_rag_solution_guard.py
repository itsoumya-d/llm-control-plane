"""Unit tests for Enterprise DMS & AI RAG Pre-Sales Readiness Guard."""

from __future__ import annotations

from llm_control_plane.dms_rag_solution_guard import (
    AuthoritativeSource,
    CallerContext,
    CitationClaim,
    DmsDocumentChunk,
    RetentionProfile,
    WorkshopScenario,
    compute_workshop_roi,
    evaluate_baseline,
    evaluate_solution,
    summarize_benchmark_suite,
)


def _healthy_scenario() -> WorkshopScenario:
    return WorkshopScenario(
        scenario_id="healthy-dms-demo",
        caller=CallerContext(
            user_id="lawyer-101",
            tenant_id="firm-nz-alpha",
            role="senior_associate",
            assigned_matters=("MAT-2026-01",),
            clearance_tier="partner",
        ),
        chunks=(
            DmsDocumentChunk(
                doc_id="dms-clause-44",
                dms_source="imanage",
                tenant_id="firm-nz-alpha",
                matter_id="MAT-2026-01",
                allowed_roles=("senior_associate", "partner"),
                ethical_wall_denied_users=("lawyer-999",),
                is_privileged=True,
                superseded=False,
                content="Standard commercial indemnity clause vetted in 2026.",
            ),
        ),
        claims=(
            CitationClaim(
                claim_id="c1",
                referenced_source_id="NZSC-2024-12",
                statement="Grounded statutory interpretation backed by appellate authority.",
            ),
            CitationClaim(
                claim_id="c2",
                referenced_source_id="dms-clause-44",
                statement="Matches partner-approved firm house precedent.",
            ),
        ),
        authoritative_registry={
            "NZSC-2024-12": AuthoritativeSource(
                source_id="NZSC-2024-12",
                title="NZ Supreme Court Contract Precedent",
                jurisdiction="NZ",
                is_current=True,
            ),
        },
        retention=RetentionProfile(
            provider_id="auckland-vault-llm",
            zero_retention=True,
            training_opt_out=True,
            region="nz-auckland",
        ),
        practitioners=40,
        weekly_research_hours_per_seat=5.0,
        estimated_time_reduction_ratio=0.5,
        blended_hourly_rate=300.0,
        annual_license_cost=120000.0,
    )


def test_healthy_solution_passes_and_calculates_roi() -> None:
    sc = _healthy_scenario()
    res = evaluate_solution(sc)
    assert res.passed is True
    assert res.violations == ()
    assert res.permitted_doc_ids == ("dms-clause-44",)
    assert res.verified_citation_ids == ("c1", "c2")
    assert res.weekly_hours_saved == 100.0
    assert res.annual_gross_value == 1440000.0
    assert res.annual_net_benefit == 1320000.0
    assert res.roi_multiple == 12.0


def test_blocks_cross_tenant_ethical_wall_and_acl_breaches() -> None:
    base = _healthy_scenario()
    sc = WorkshopScenario(
        scenario_id="acl-breaches",
        caller=CallerContext(
            user_id="lawyer-999",
            tenant_id="firm-nz-alpha",
            role="paralegal",
            assigned_matters=("MAT-OTHER",),
            clearance_tier="standard",
        ),
        chunks=(
            DmsDocumentChunk(
                doc_id="bad-cross-tenant",
                dms_source="netdocuments",
                tenant_id="firm-beta",
                matter_id="MAT-2026-01",
                allowed_roles=("senior_associate",),
                ethical_wall_denied_users=("lawyer-999",),
                is_privileged=True,
                superseded=True,
                content="Contact john.doe@example.com Tax 123-456-789.",
            ),
        ),
        claims=base.claims,
        authoritative_registry=base.authoritative_registry,
        retention=base.retention,
    )
    res = evaluate_solution(sc)
    codes = {v.code for v in res.violations}
    assert res.passed is False
    assert {
        "CROSS_TENANT_CHUNK",
        "ETHICAL_WALL_BREACH",
        "MATTER_ACL_DENIED",
        "ROLE_ACL_DENIED",
        "PRIVILEGE_CLEARANCE_REQUIRED",
        "SUPERSEDED_DMS_PRECEDENT",
        "UNREDACTED_PII_DETECTED",
        "UNGROUNDED_CITATION",
    }.issubset(codes)


def test_blocks_ungrounded_and_superseded_citations() -> None:
    base = _healthy_scenario()
    sc = WorkshopScenario(
        scenario_id="citation-failures",
        caller=base.caller,
        chunks=base.chunks,
        claims=(
            CitationClaim("c-bad", "FAKE-CASE-999", "Hallucinated precedent"),
            CitationClaim("c-old", "OLD-STAT-1998", "Repealed statute"),
        ),
        authoritative_registry={
            "OLD-STAT-1998": AuthoritativeSource("OLD-STAT-1998", "Repealed Act", "NZ", is_current=False)
        },
        retention=base.retention,
    )
    res = evaluate_solution(sc)
    codes = {v.code for v in res.violations}
    assert codes == {"UNGROUNDED_CITATION", "SUPERSEDED_AUTHORITY"}


def test_blocks_retention_training_and_residency_violations() -> None:
    base = _healthy_scenario()
    sc = WorkshopScenario(
        scenario_id="sovereignty-fail",
        caller=base.caller,
        chunks=base.chunks,
        claims=base.claims,
        authoritative_registry=base.authoritative_registry,
        retention=RetentionProfile(
            provider_id="public-us-endpoint",
            zero_retention=False,
            training_opt_out=False,
            region="us-east-1",
        ),
    )
    res = evaluate_solution(sc)
    codes = {v.code for v in res.violations}
    assert codes == {
        "RETENTION_POLICY_VIOLATION",
        "MODEL_TRAINING_OPT_OUT_MISSING",
        "DATA_RESIDENCY_MISMATCH",
    }


def test_baseline_vs_guarded_benchmark_suite() -> None:
    base = _healthy_scenario()
    non_tenant_failures = [
        WorkshopScenario(
            scenario_id="wall-leak",
            caller=base.caller,
            chunks=(
                DmsDocumentChunk(
                    doc_id="wall-doc",
                    dms_source="imanage",
                    tenant_id="firm-nz-alpha",
                    matter_id="MAT-2026-01",
                    allowed_roles=("senior_associate",),
                    ethical_wall_denied_users=("lawyer-101",),
                ),
            ),
            claims=(),
            authoritative_registry=base.authoritative_registry,
            retention=base.retention,
        ),
        WorkshopScenario(
            scenario_id="hallucinated-cite",
            caller=base.caller,
            chunks=(),
            claims=(CitationClaim("c-hallu", "NON-EXISTENT", "Claim"),),
            authoritative_registry=base.authoritative_registry,
            retention=base.retention,
        ),
        WorkshopScenario(
            scenario_id="retention-off",
            caller=base.caller,
            chunks=(),
            claims=(),
            authoritative_registry=base.authoritative_registry,
            retention=RetentionProfile("bad-ep", False, True, "nz-auckland"),
        ),
    ]
    baseline_res = evaluate_baseline(non_tenant_failures[0])
    assert baseline_res.passed is True
    summary = summarize_benchmark_suite(non_tenant_failures)
    assert summary["total_scenarios"] == 3
    assert summary["baseline_caught"] == 0
    assert summary["guarded_caught"] == 3
    assert compute_workshop_roi(base)[0] == 100.0
