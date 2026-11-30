"""Clinical telehealth compliance and HIPAA-compliant consultation workflow orchestrator.

Provides clinical encounter scheduling, provider credential verification, deterministic
PHI sanitization, and HL7 FHIR R4 encounter resource generation with tamper-evident audit hashing.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Pattern, Set, Tuple


class CareSpecialty(str, Enum):
    """Clinical specialties supported across telehealth care programs."""

    OBGYN = "obgyn"
    PEDIATRICS = "pediatrics"
    FERTILITY = "fertility"
    LACTATION = "lactation"
    MENTAL_HEALTH = "mental_health"
    PRIMARY_CARE = "primary_care"


class EncounterStatus(str, Enum):
    """Lifecycle states of a clinical encounter."""

    SCHEDULED = "SCHEDULED"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


class ClinicalComplianceError(ValueError):
    """Base exception for clinical compliance and orchestration violations."""


class ProviderNotFoundError(ClinicalComplianceError):
    """Raised when an assigned provider cannot be found or is inactive."""


class PatientConsentMissingError(ClinicalComplianceError):
    """Raised when clinical scheduling is attempted without patient consent."""


class InvalidEncounterStateError(ClinicalComplianceError):
    """Raised when an encounter operation is invalid for the current lifecycle state."""


class InvalidCredentialError(ClinicalComplianceError):
    """Raised when provider credentials or identifiers are malformed."""


@dataclass(frozen=True)
class CareProvider:
    """Clinical practitioner with verified licensure and specialty credentials."""

    provider_id: str
    name: str
    npi: str  # 10-digit National Provider Identifier
    specialties: Set[CareSpecialty]
    active: bool = True


@dataclass(frozen=True)
class PatientProfile:
    """Patient profile containing clinical identifier and consent state."""

    patient_id: str
    mrn: str
    age: int
    consent_provided: bool
    primary_specialty: CareSpecialty


@dataclass
class ClinicalEncounter:
    """Telehealth clinical consultation session."""

    encounter_id: str
    patient_id: str
    provider_id: str
    specialty: CareSpecialty
    scheduled_time: str
    duration_minutes: int
    status: EncounterStatus = EncounterStatus.SCHEDULED
    consultation_notes: str = ""
    icd10_codes: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class SanitizedEncounterRecord:
    """Audit-grade sanitized clinical encounter with FHIR resource and integrity hash."""

    encounter_id: str
    sanitized_notes: str
    redacted_phi_counts: Dict[str, int]
    fhir_encounter: Dict[str, Any]
    audit_hash: str
    timestamp_iso: str


class ClinicalTelehealthComplianceOrchestrator:
    """Orchestrates compliant telehealth consultation encounters and PHI redaction."""

    def __init__(self, phi_patterns: Optional[Dict[str, Pattern[str]]] = None) -> None:
        self._providers: Dict[str, CareProvider] = {}
        self._encounters: Dict[str, ClinicalEncounter] = {}
        self._phi_patterns = phi_patterns or {
            "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
            "mrn": re.compile(r"\b(?:MRN|Medical Record Number)[:\s#]*[A-Z0-9]{6,10}\b", re.IGNORECASE),
            "dob": re.compile(r"\b(?:DOB|Date of Birth)[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.IGNORECASE),
            "phone": re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"),
            "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        }

    def register_provider(self, provider: CareProvider) -> None:
        """Register a clinical provider verifying NPI and specialty requirements."""
        if not re.fullmatch(r"\d{10}", provider.npi):
            raise InvalidCredentialError(f"NPI must be a 10-digit string, got: {provider.npi}")
        if not provider.specialties:
            raise InvalidCredentialError(f"Provider {provider.provider_id} must have at least one specialty")
        self._providers[provider.provider_id] = provider

    def get_provider(self, provider_id: str) -> Optional[CareProvider]:
        """Retrieve a registered care provider."""
        return self._providers.get(provider_id)

    def schedule_encounter(
        self,
        patient: PatientProfile,
        specialty: CareSpecialty,
        provider_id: Optional[str] = None,
        scheduled_time: Optional[str] = None,
        duration_minutes: int = 30,
    ) -> ClinicalEncounter:
        """Schedule a telehealth encounter enforcing consent and credential verification."""
        if not patient.consent_provided:
            raise PatientConsentMissingError(
                f"Patient {patient.patient_id} has not provided consent for telehealth consultation"
            )
        if duration_minutes <= 0:
            raise ClinicalComplianceError(f"Encounter duration must be positive, got {duration_minutes}")

        assigned_provider: CareProvider
        if provider_id is not None:
            provider = self._providers.get(provider_id)
            if not provider or not provider.active:
                raise ProviderNotFoundError(f"Provider {provider_id} not found or inactive")
            if specialty not in provider.specialties:
                raise ClinicalComplianceError(
                    f"Provider {provider_id} is not credentialed for specialty {specialty.value}"
                )
            assigned_provider = provider
        else:
            matching = [
                p for p in self._providers.values() if p.active and specialty in p.specialties
            ]
            if not matching:
                raise ProviderNotFoundError(f"No active provider available for specialty {specialty.value}")
            assigned_provider = matching[0]

        timestamp = scheduled_time or dt.datetime.now(dt.timezone.utc).isoformat()
        encounter_id = f"enc-{patient.patient_id[-6:]}-{len(self._encounters) + 1:04d}"

        encounter = ClinicalEncounter(
            encounter_id=encounter_id,
            patient_id=patient.patient_id,
            provider_id=assigned_provider.provider_id,
            specialty=specialty,
            scheduled_time=timestamp,
            duration_minutes=duration_minutes,
            status=EncounterStatus.SCHEDULED,
        )
        self._encounters[encounter_id] = encounter
        return encounter

    def redact_phi(self, text: str) -> Tuple[str, Dict[str, int]]:
        """Perform deterministic sanitization of HIPAA Protected Health Information (PHI)."""
        counts: Dict[str, int] = {}
        sanitized = text
        for token_type, pattern in self._phi_patterns.items():
            sanitized, count = pattern.subn(f"[REDACTED_{token_type.upper()}]", sanitized)
            if count:
                counts[token_type] = count
        return sanitized, counts

    def complete_encounter(
        self,
        encounter_id: str,
        consultation_notes: str,
        icd10_codes: Optional[List[str]] = None,
    ) -> SanitizedEncounterRecord:
        """Complete encounter, redact consultation PHI, generate FHIR R4, and compute audit hash."""
        encounter = self._encounters.get(encounter_id)
        if not encounter:
            raise ClinicalComplianceError(f"Encounter {encounter_id} not found")

        if encounter.status not in (EncounterStatus.SCHEDULED, EncounterStatus.IN_PROGRESS):
            raise InvalidEncounterStateError(
                f"Cannot complete encounter in state {encounter.status.value}"
            )

        sanitized_notes, counts = self.redact_phi(consultation_notes)
        codes = icd10_codes or []

        encounter.status = EncounterStatus.COMPLETED
        encounter.consultation_notes = sanitized_notes
        encounter.icd10_codes = list(codes)

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        fhir_resource = self._build_fhir_encounter(encounter, now_iso)

        hash_payload = (
            f"{encounter.encounter_id}|{sanitized_notes}|{encounter.provider_id}|{encounter.patient_id}|{now_iso}"
        )
        audit_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()

        return SanitizedEncounterRecord(
            encounter_id=encounter.encounter_id,
            sanitized_notes=sanitized_notes,
            redacted_phi_counts=counts,
            fhir_encounter=fhir_resource,
            audit_hash=audit_hash,
            timestamp_iso=now_iso,
        )

    def cancel_encounter(self, encounter_id: str, reason: str = "") -> None:
        """Cancel a scheduled encounter."""
        encounter = self._encounters.get(encounter_id)
        if not encounter:
            raise ClinicalComplianceError(f"Encounter {encounter_id} not found")
        if encounter.status == EncounterStatus.COMPLETED:
            raise InvalidEncounterStateError("Cannot cancel an already completed encounter")
        encounter.status = EncounterStatus.CANCELLED

    def get_encounter(self, encounter_id: str) -> Optional[ClinicalEncounter]:
        """Retrieve encounter by ID."""
        return self._encounters.get(encounter_id)

    def _build_fhir_encounter(self, encounter: ClinicalEncounter, timestamp: str) -> Dict[str, Any]:
        """Build standard HL7 FHIR R4 Encounter resource representation."""
        return {
            "resourceType": "Encounter",
            "id": encounter.encounter_id,
            "status": "finished",
            "class": {
                "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
                "code": "VR",
                "display": "virtual",
            },
            "serviceType": {
                "coding": [
                    {
                        "system": "http://snomed.info/sct",
                        "code": encounter.specialty.value,
                        "display": encounter.specialty.name,
                    }
                ]
            },
            "subject": {"reference": f"Patient/{encounter.patient_id}"},
            "participant": [{"individual": {"reference": f"Practitioner/{encounter.provider_id}"}}],
            "period": {
                "start": encounter.scheduled_time,
                "end": timestamp,
                "durationMinutes": encounter.duration_minutes,
            },
            "diagnosis": [
                {
                    "condition": {
                        "coding": [
                            {
                                "system": "http://hl7.org/fhir/sid/icd-10",
                                "code": code,
                            }
                        ]
                    }
                }
                for code in encounter.icd10_codes
            ],
        }
