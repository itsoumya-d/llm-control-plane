"""FATCA and CRS regulatory disclosure validation and grounded-evidence audit guard.

Enforces stable account identity, permitted-source evidence grounding, explicit
approved-rule checks, exact minor-unit integer control-total reconciliation,
correction-chain lineage, and SHA-256 hash-chained audit envelopes for reviewable
regulatory disclosures.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_SCHEMES = frozenset({"FATCA", "CRS"})
_VALID_DOC_TYPES = frozenset(
    {"self_certification", "tax_residency", "controlling_person", "kyc_record"}
)


@dataclass(frozen=True)
class EvidenceCitation:
    """Grounded source record backing a regulatory classification decision."""

    source_id: str
    doc_type: str
    sha256_digest: str
    verified_by: str
    as_of_date: str


@dataclass(frozen=True)
class AccountDisclosureRecord:
    """Single reportable or assessed financial account disclosure entry."""

    stable_account_id: str
    scheme: str
    residence_jurisdictions: tuple[str, ...]
    tin_present: bool
    is_entity_account: bool
    controlling_persons: tuple[str, ...]
    balance_cents: int
    payments_cents: int
    currency: str
    citations: tuple[EvidenceCitation, ...]
    version: int = 1
    previous_digest: str | None = None
    correction_reason: str | None = None
    home_jurisdiction: str = "NZ"


@dataclass(frozen=True)
class RecordAuditResult:
    """Validation decision and tamper-evident digest for one disclosure record."""

    stable_account_id: str
    scheme: str
    status: str
    reportable: bool
    exceptions: tuple[str, ...]
    record_digest: str
    chain_digest: str


@dataclass(frozen=True)
class DisclosureBatchReport:
    """Reconciled batch validation envelope ready for sign-off or human review."""

    approved_rule_version: str
    batch_status: str
    record_count: int
    approved_count: int
    held_count: int
    total_balance_cents: int
    expected_control_total_cents: int
    reconciliation_variance_cents: int
    batch_exceptions: tuple[str, ...] = field(default_factory=tuple)
    results: tuple[RecordAuditResult, ...] = field(default_factory=tuple)
    envelope_digest: str = ""


def _sha256_json(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_single_record(
    record: AccountDisclosureRecord,
    permitted_sources: frozenset[str],
    seen_ids: set[tuple[str, str]],
) -> tuple[bool, list[str]]:
    exceptions: list[str] = []

    if not record.stable_account_id.strip():
        exceptions.append("missing_stable_account_id")

    scheme = record.scheme.upper()
    if scheme not in _VALID_SCHEMES:
        exceptions.append(f"unsupported_scheme:{record.scheme}")

    key = (record.stable_account_id, scheme)
    if key in seen_ids:
        exceptions.append("duplicate_stable_account_id")
    seen_ids.add(key)

    if record.balance_cents < 0 or record.payments_cents < 0:
        exceptions.append("negative_monetary_amount")

    if len(record.currency.strip()) != 3 or not record.currency.isalpha():
        exceptions.append("invalid_currency_code")

    if record.version < 1:
        exceptions.append("invalid_version")
    elif record.version == 1 and record.previous_digest is not None:
        exceptions.append("unexpected_previous_digest_for_v1")
    elif record.version > 1:
        if not record.previous_digest or not _SHA256_RE.match(record.previous_digest):
            exceptions.append("invalid_or_missing_previous_digest")
        if not record.correction_reason or not record.correction_reason.strip():
            exceptions.append("missing_correction_reason")

    if not record.citations:
        exceptions.append("missing_evidence_citations")

    covered_types: set[str] = set()
    for citation in record.citations:
        if citation.source_id not in permitted_sources:
            exceptions.append(f"unpermitted_evidence_source:{citation.source_id}")
        if citation.doc_type not in _VALID_DOC_TYPES:
            exceptions.append(f"invalid_doc_type:{citation.doc_type}")
        if not _SHA256_RE.match(citation.sha256_digest):
            exceptions.append(f"invalid_evidence_digest:{citation.source_id}")
        if not citation.verified_by.strip():
            exceptions.append(f"missing_evidence_verifier:{citation.source_id}")
        covered_types.add(citation.doc_type)

    if "self_certification" not in covered_types:
        exceptions.append("missing_self_certification_evidence")

    if record.is_entity_account and record.controlling_persons and "controlling_person" not in covered_types:
        exceptions.append("missing_controlling_person_evidence")

    jurisdictions = {j.strip().upper() for j in record.residence_jurisdictions if j.strip()}
    home = record.home_jurisdiction.strip().upper()
    if scheme == "FATCA":
        reportable = "US" in jurisdictions
    elif scheme == "CRS":
        reportable = any(j != home for j in jurisdictions)
    else:
        reportable = False

    if reportable and not record.tin_present:
        exceptions.append("missing_reportable_tin")

    return reportable, exceptions


def validate_disclosure_batch(
    records: Sequence[AccountDisclosureRecord],
    *,
    expected_control_total_cents: int,
    permitted_sources: Iterable[str],
    approved_rule_version: str,
) -> DisclosureBatchReport:
    """Validate a FATCA/CRS disclosure batch and emit a hash-chained audit report."""
    permitted = frozenset(permitted_sources)
    batch_exceptions: list[str] = []
    if not approved_rule_version or not approved_rule_version.strip():
        batch_exceptions.append("missing_approved_rule_version")

    seen_ids: set[tuple[str, str]] = set()
    results: list[RecordAuditResult] = []
    total_balance_cents = 0
    approved_count = 0
    held_count = 0
    prev_chain = "0" * 64

    for record in records:
        reportable, exceptions = _validate_single_record(record, permitted, seen_ids)
        total_balance_cents += record.balance_cents
        status = "APPROVED_FOR_DISCLOSURE" if not exceptions else "HELD_FOR_HUMAN_REVIEW"
        if exceptions:
            held_count += 1
        else:
            approved_count += 1

        record_payload = {
            "stable_account_id": record.stable_account_id,
            "scheme": record.scheme.upper(),
            "version": record.version,
            "previous_digest": record.previous_digest,
            "correction_reason": record.correction_reason,
            "residence_jurisdictions": sorted(j.upper() for j in record.residence_jurisdictions),
            "tin_present": record.tin_present,
            "is_entity_account": record.is_entity_account,
            "controlling_persons": list(record.controlling_persons),
            "balance_cents": record.balance_cents,
            "payments_cents": record.payments_cents,
            "currency": record.currency.upper(),
            "citations": [
                {
                    "source_id": c.source_id,
                    "doc_type": c.doc_type,
                    "sha256_digest": c.sha256_digest,
                    "verified_by": c.verified_by,
                    "as_of_date": c.as_of_date,
                }
                for c in record.citations
            ],
            "reportable": reportable,
            "status": status,
            "exceptions": exceptions,
            "approved_rule_version": approved_rule_version,
        }
        record_digest = _sha256_json(record_payload)
        chain_digest = _sha256_json({"prev_chain": prev_chain, "record_digest": record_digest})
        prev_chain = chain_digest

        results.append(
            RecordAuditResult(
                stable_account_id=record.stable_account_id,
                scheme=record.scheme.upper(),
                status=status,
                reportable=reportable,
                exceptions=tuple(exceptions),
                record_digest=record_digest,
                chain_digest=chain_digest,
            )
        )

    variance_cents = total_balance_cents - expected_control_total_cents
    if variance_cents != 0:
        batch_exceptions.append("control_total_mismatch")

    batch_status = (
        "APPROVED_FOR_DISCLOSURE"
        if not batch_exceptions and held_count == 0
        else "HELD_FOR_HUMAN_REVIEW"
    )
    envelope_digest = _sha256_json(
        {
            "approved_rule_version": approved_rule_version,
            "batch_status": batch_status,
            "record_count": len(records),
            "total_balance_cents": total_balance_cents,
            "expected_control_total_cents": expected_control_total_cents,
            "reconciliation_variance_cents": variance_cents,
            "batch_exceptions": batch_exceptions,
            "tail_chain_digest": prev_chain,
        }
    )

    return DisclosureBatchReport(
        approved_rule_version=approved_rule_version,
        batch_status=batch_status,
        record_count=len(records),
        approved_count=approved_count,
        held_count=held_count,
        total_balance_cents=total_balance_cents,
        expected_control_total_cents=expected_control_total_cents,
        reconciliation_variance_cents=variance_cents,
        batch_exceptions=tuple(batch_exceptions),
        results=tuple(results),
        envelope_digest=envelope_digest,
    )
