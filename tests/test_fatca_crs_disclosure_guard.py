"""Tests for FATCA/CRS regulatory disclosure validation and audit chaining."""

from __future__ import annotations

import pytest

from llm_control_plane.fatca_crs_disclosure_guard import (
    AccountDisclosureRecord,
    EvidenceCitation,
    validate_disclosure_batch,
)

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64
PERMITTED = ("core_banking_kyc", "tax_self_cert_vault", "entity_registry")


def _self_cert(source_id: str = "tax_self_cert_vault", digest: str = DIGEST_A) -> EvidenceCitation:
    return EvidenceCitation(
        source_id=source_id,
        doc_type="self_certification",
        sha256_digest=digest,
        verified_by="compliance-officer-1",
        as_of_date="2026-12-01",
    )


def _controlling_person_cert() -> EvidenceCitation:
    return EvidenceCitation(
        source_id="entity_registry",
        doc_type="controlling_person",
        sha256_digest=DIGEST_B,
        verified_by="compliance-officer-2",
        as_of_date="2026-12-01",
    )


def test_clean_fatca_and_crs_batch_is_approved_and_hash_chained() -> None:
    records = [
        AccountDisclosureRecord(
            stable_account_id="ACC-1001",
            scheme="FATCA",
            residence_jurisdictions=("US",),
            tin_present=True,
            is_entity_account=False,
            controlling_persons=(),
            balance_cents=125_000,
            payments_cents=5_000,
            currency="NZD",
            citations=(_self_cert(),),
        ),
        AccountDisclosureRecord(
            stable_account_id="ACC-1002",
            scheme="CRS",
            residence_jurisdictions=("AU",),
            tin_present=True,
            is_entity_account=True,
            controlling_persons=("CP-01",),
            balance_cents=275_000,
            payments_cents=12_000,
            currency="NZD",
            citations=(_self_cert(), _controlling_person_cert()),
        ),
    ]

    report = validate_disclosure_batch(
        records,
        expected_control_total_cents=400_000,
        permitted_sources=PERMITTED,
        approved_rule_version="nz-crs-fatca-2026.2",
    )

    assert report.batch_status == "APPROVED_FOR_DISCLOSURE"
    assert report.approved_count == 2
    assert report.held_count == 0
    assert report.reconciliation_variance_cents == 0
    assert report.batch_exceptions == ()
    assert all(r.reportable for r in report.results)
    assert report.results[0].chain_digest != report.results[1].chain_digest
    assert len(report.envelope_digest) == 64

    # Deterministic repeatability check.
    repeat = validate_disclosure_batch(
        records,
        expected_control_total_cents=400_000,
        permitted_sources=PERMITTED,
        approved_rule_version="nz-crs-fatca-2026.2",
    )
    assert repeat.envelope_digest == report.envelope_digest


def test_holds_unpermitted_evidence_missing_tin_and_controlling_person_gap() -> None:
    records = [
        AccountDisclosureRecord(
            stable_account_id="ACC-2001",
            scheme="CRS",
            residence_jurisdictions=("GB",),
            tin_present=False,
            is_entity_account=True,
            controlling_persons=("CP-99",),
            balance_cents=50_000,
            payments_cents=0,
            currency="NZD",
            citations=(
                EvidenceCitation(
                    source_id="unapproved_spreadsheet",
                    doc_type="bad_type",
                    sha256_digest="not-a-sha",
                    verified_by="",
                    as_of_date="2026-12-01",
                ),
            ),
        ),
    ]

    report = validate_disclosure_batch(
        records,
        expected_control_total_cents=50_000,
        permitted_sources=PERMITTED,
        approved_rule_version="nz-crs-fatca-2026.2",
    )

    ex = set(report.results[0].exceptions)
    assert report.batch_status == "HELD_FOR_HUMAN_REVIEW"
    assert "unpermitted_evidence_source:unapproved_spreadsheet" in ex
    assert "invalid_doc_type:bad_type" in ex
    assert "invalid_evidence_digest:unapproved_spreadsheet" in ex
    assert "missing_evidence_verifier:unapproved_spreadsheet" in ex
    assert "missing_self_certification_evidence" in ex
    assert "missing_controlling_person_evidence" in ex
    assert "missing_reportable_tin" in ex


def test_correction_lineage_duplicates_and_reconciliation_mismatch() -> None:
    records = [
        AccountDisclosureRecord(
            stable_account_id="ACC-3001",
            scheme="FATCA",
            residence_jurisdictions=("NZ",),
            tin_present=False,
            is_entity_account=False,
            controlling_persons=(),
            balance_cents=100_000,
            payments_cents=0,
            currency="NZD",
            citations=(_self_cert(),),
            version=1,
            previous_digest=DIGEST_C,
        ),
        AccountDisclosureRecord(
            stable_account_id="ACC-3001",
            scheme="FATCA",
            residence_jurisdictions=("US",),
            tin_present=True,
            is_entity_account=False,
            controlling_persons=(),
            balance_cents=100_000,
            payments_cents=0,
            currency="NZD",
            citations=(_self_cert(),),
            version=2,
            previous_digest=None,
            correction_reason="",
        ),
    ]

    report = validate_disclosure_batch(
        records,
        expected_control_total_cents=250_000,
        permitted_sources=PERMITTED,
        approved_rule_version="",
    )

    assert report.batch_status == "HELD_FOR_HUMAN_REVIEW"
    assert "missing_approved_rule_version" in report.batch_exceptions
    assert "control_total_mismatch" in report.batch_exceptions
    assert report.reconciliation_variance_cents == -50_000
    assert "unexpected_previous_digest_for_v1" in report.results[0].exceptions
    assert report.results[0].reportable is False
    ex_v2 = set(report.results[1].exceptions)
    assert "duplicate_stable_account_id" in ex_v2
    assert "invalid_or_missing_previous_digest" in ex_v2
    assert "missing_correction_reason" in ex_v2


@pytest.mark.parametrize(
    ("account_id", "scheme", "balance", "currency", "version", "citations", "expected_code"),
    [
        ("", "CRS", 10, "NZD", 1, (_self_cert(),), "missing_stable_account_id"),
        ("ACC-4", "UNKNOWN", 10, "NZD", 1, (_self_cert(),), "unsupported_scheme:UNKNOWN"),
        ("ACC-5", "CRS", -1, "NZD", 1, (_self_cert(),), "negative_monetary_amount"),
        ("ACC-6", "CRS", 10, "12", 1, (_self_cert(),), "invalid_currency_code"),
        ("ACC-7", "CRS", 10, "NZD", 0, (_self_cert(),), "invalid_version"),
        ("ACC-8", "CRS", 10, "NZD", 1, (), "missing_evidence_citations"),
    ],
)
def test_field_level_validation_guards(
    account_id: str,
    scheme: str,
    balance: int,
    currency: str,
    version: int,
    citations: tuple[EvidenceCitation, ...],
    expected_code: str,
) -> None:
    report = validate_disclosure_batch(
        [
            AccountDisclosureRecord(
                stable_account_id=account_id,
                scheme=scheme,
                residence_jurisdictions=("NZ",),
                tin_present=True,
                is_entity_account=False,
                controlling_persons=(),
                balance_cents=balance,
                payments_cents=0,
                currency=currency,
                citations=citations,
                version=version,
            )
        ],
        expected_control_total_cents=balance,
        permitted_sources=PERMITTED,
        approved_rule_version="nz-crs-fatca-2026.2",
    )

    assert report.batch_status == "HELD_FOR_HUMAN_REVIEW"
    assert expected_code in report.results[0].exceptions
