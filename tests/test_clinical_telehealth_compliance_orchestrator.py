"""Tests for ClinicalTelehealthComplianceOrchestrator."""

import pytest

from llm_control_plane.clinical_telehealth_compliance_orchestrator import (
    CareProvider,
    CareSpecialty,
    ClinicalComplianceError,
    ClinicalTelehealthComplianceOrchestrator,
    EncounterStatus,
    InvalidCredentialError,
    InvalidEncounterStateError,
    PatientConsentMissingError,
    PatientProfile,
    ProviderNotFoundError,
)


@pytest.fixture
def orchestrator() -> ClinicalTelehealthComplianceOrchestrator:
    orc = ClinicalTelehealthComplianceOrchestrator()
    provider_obgyn = CareProvider(
        provider_id="prov-101",
        name="Dr. Jane Doe",
        npi="1234567890",
        specialties={CareSpecialty.OBGYN, CareSpecialty.FERTILITY},
        active=True,
    )
    provider_peds = CareProvider(
        provider_id="prov-102",
        name="Dr. Alex Smith",
        npi="9876543210",
        specialties={CareSpecialty.PEDIATRICS},
        active=True,
    )
    orc.register_provider(provider_obgyn)
    orc.register_provider(provider_peds)
    return orc


@pytest.fixture
def consenting_patient() -> PatientProfile:
    return PatientProfile(
        patient_id="pat-990011",
        mrn="MRN882200",
        age=32,
        consent_provided=True,
        primary_specialty=CareSpecialty.OBGYN,
    )


def test_telehealth_encounter_lifecycle_normal(
    orchestrator: ClinicalTelehealthComplianceOrchestrator, consenting_patient: PatientProfile
) -> None:
    """1. Normal case: schedule encounter, redact consultation PHI, complete and verify FHIR."""
    encounter = orchestrator.schedule_encounter(
        patient=consenting_patient,
        specialty=CareSpecialty.OBGYN,
        provider_id="prov-101",
        duration_minutes=45,
    )
    assert encounter.status == EncounterStatus.SCHEDULED
    assert encounter.provider_id == "prov-101"
    assert encounter.duration_minutes == 45

    notes = (
        "Patient DOB: 04/12/1992 presented with mild nausea. Contact at 555-123-4567 or jane@example.com. "
        "SSN is 000-12-3456. Recommend routine prenatal ultrasound."
    )
    record = orchestrator.complete_encounter(
        encounter_id=encounter.encounter_id,
        consultation_notes=notes,
        icd10_codes=["Z34.00", "R11.0"],
    )

    assert record.encounter_id == encounter.encounter_id
    assert encounter.status == EncounterStatus.COMPLETED
    assert "[REDACTED_DOB]" in record.sanitized_notes
    assert "[REDACTED_PHONE]" in record.sanitized_notes
    assert "[REDACTED_EMAIL]" in record.sanitized_notes
    assert "[REDACTED_SSN]" in record.sanitized_notes
    assert record.redacted_phi_counts["dob"] >= 1
    assert record.redacted_phi_counts["phone"] >= 1
    assert record.redacted_phi_counts["email"] >= 1
    assert record.redacted_phi_counts["ssn"] >= 1

    fhir = record.fhir_encounter
    assert fhir["resourceType"] == "Encounter"
    assert fhir["status"] == "finished"
    assert fhir["class"]["code"] == "VR"
    assert fhir["subject"]["reference"] == f"Patient/{consenting_patient.patient_id}"
    assert len(fhir["diagnosis"]) == 2


def test_telehealth_encounter_empty_notes_and_codes(
    orchestrator: ClinicalTelehealthComplianceOrchestrator, consenting_patient: PatientProfile
) -> None:
    """2. Empty input: empty consultation notes and no diagnostic codes."""
    encounter = orchestrator.schedule_encounter(
        patient=consenting_patient,
        specialty=CareSpecialty.OBGYN,
    )
    record = orchestrator.complete_encounter(
        encounter_id=encounter.encounter_id,
        consultation_notes="",
        icd10_codes=None,
    )
    assert record.sanitized_notes == ""
    assert record.redacted_phi_counts == {}
    assert record.fhir_encounter["diagnosis"] == []
    assert len(record.audit_hash) == 64


def test_telehealth_provider_malformed_npi(
    orchestrator: ClinicalTelehealthComplianceOrchestrator,
) -> None:
    """3. Malformed input: non-10 digit NPI or empty specialty set rejected with InvalidCredentialError."""
    with pytest.raises(InvalidCredentialError, match="NPI must be a 10-digit string"):
        orchestrator.register_provider(
            CareProvider(
                provider_id="prov-bad-1",
                name="Dr. Bad NPI",
                npi="12345",  # Too short
                specialties={CareSpecialty.PRIMARY_CARE},
            )
        )

    with pytest.raises(InvalidCredentialError, match="must have at least one specialty"):
        orchestrator.register_provider(
            CareProvider(
                provider_id="prov-bad-2",
                name="Dr. No Specialty",
                npi="1234567890",
                specialties=set(),
            )
        )


def test_telehealth_encounter_duration_boundary(
    orchestrator: ClinicalTelehealthComplianceOrchestrator, consenting_patient: PatientProfile
) -> None:
    """4. Boundary value: zero or negative duration rejected; minimum 1 minute accepted."""
    with pytest.raises(ClinicalComplianceError, match="Encounter duration must be positive"):
        orchestrator.schedule_encounter(
            patient=consenting_patient,
            specialty=CareSpecialty.OBGYN,
            duration_minutes=0,
        )

    with pytest.raises(ClinicalComplianceError, match="Encounter duration must be positive"):
        orchestrator.schedule_encounter(
            patient=consenting_patient,
            specialty=CareSpecialty.OBGYN,
            duration_minutes=-15,
        )

    valid_enc = orchestrator.schedule_encounter(
        patient=consenting_patient,
        specialty=CareSpecialty.OBGYN,
        duration_minutes=1,
    )
    assert valid_enc.duration_minutes == 1


def test_telehealth_missing_consent_or_inactive_provider_fails(
    orchestrator: ClinicalTelehealthComplianceOrchestrator,
) -> None:
    """5. Failure cases: missing consent, non-existent provider, mismatch specialty, invalid state transitions."""
    non_consenting_patient = PatientProfile(
        patient_id="pat-unconsented",
        mrn="MRN112233",
        age=28,
        consent_provided=False,
        primary_specialty=CareSpecialty.OBGYN,
    )
    with pytest.raises(PatientConsentMissingError, match="not provided consent"):
        orchestrator.schedule_encounter(
            patient=non_consenting_patient,
            specialty=CareSpecialty.OBGYN,
        )

    consenting = PatientProfile(
        patient_id="pat-ok",
        mrn="MRN112244",
        age=29,
        consent_provided=True,
        primary_specialty=CareSpecialty.MENTAL_HEALTH,
    )
    with pytest.raises(ProviderNotFoundError, match="No active provider available"):
        orchestrator.schedule_encounter(
            patient=consenting,
            specialty=CareSpecialty.MENTAL_HEALTH,
        )

    with pytest.raises(ProviderNotFoundError, match="not found or inactive"):
        orchestrator.schedule_encounter(
            patient=consenting,
            specialty=CareSpecialty.OBGYN,
            provider_id="prov-nonexistent",
        )

    # State transition: cannot cancel completed encounter
    enc = orchestrator.schedule_encounter(patient=consenting, specialty=CareSpecialty.OBGYN)
    orchestrator.complete_encounter(enc.encounter_id, "Completed notes.")
    with pytest.raises(InvalidEncounterStateError, match="Cannot cancel an already completed encounter"):
        orchestrator.cancel_encounter(enc.encounter_id)

    with pytest.raises(InvalidEncounterStateError, match="Cannot complete encounter in state"):
        orchestrator.complete_encounter(enc.encounter_id, "Attempt duplicate completion")


def test_telehealth_phi_redaction_and_audit_hash_invariant(
    orchestrator: ClinicalTelehealthComplianceOrchestrator, consenting_patient: PatientProfile
) -> None:
    """6. Invariant property: all PHI identifiers stripped and audit hash is deterministic SHA-256."""
    enc = orchestrator.schedule_encounter(patient=consenting_patient, specialty=CareSpecialty.OBGYN)
    text = (
        "Patient MRN: MRN998811 reported symptoms. Call +1 (555) 234-5678 or write to test.user@mavenclinic.test. "
        "SSN is 111-22-3333. DOB: 11/23/1985."
    )
    record = orchestrator.complete_encounter(enc.encounter_id, text)

    assert "MRN998811" not in record.sanitized_notes
    assert "555" not in record.sanitized_notes
    assert "test.user@mavenclinic.test" not in record.sanitized_notes
    assert "111-22-3333" not in record.sanitized_notes
    assert "11/23/1985" not in record.sanitized_notes

    assert len(record.audit_hash) == 64
    assert all(c in "0123456789abcdef" for c in record.audit_hash)
