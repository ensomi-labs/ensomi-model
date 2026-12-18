# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Machine-readable ground-truth provenance schema and acceptance gates (Guardrail #12)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any, Literal

GTAuthorType = Literal["human", "agent"]
GTVerificationStatus = Literal["human_accepted", "human_rejected", "unverified_agent_draft"]

VALID_GT_AUTHOR_TYPES: frozenset[str] = frozenset({"human", "agent"})
VALID_GT_VERIFICATION_STATUSES: frozenset[str] = frozenset(
    {"human_accepted", "human_rejected", "unverified_agent_draft"}
)

_IR_VERSION_RE = re.compile(r"^rhythm-grammar-ir\.v[1-9][0-9]*(?:[-.][a-zA-Z0-9_]+)*$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_REQUIRED_KEYS: frozenset[str] = frozenset({"ir_version", "author_type", "listen_skill_version", "verification_status"})
_ALL_KEYS: frozenset[str] = _REQUIRED_KEYS | {"author_model", "human_audit_ref", "source_audio_sha256", "notes"}


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    if value != value.strip():
        raise ValueError(f"{field_name} must not have leading or trailing whitespace: {value!r}")
    return value


def _validate_optional_str(value: Any, field_name: str) -> str | None:
    return None if value is None else _require_non_empty_str(value, field_name)


@dataclass(frozen=True)
class GTProvenance:
    """Provenance record required on every musical rhythm ground-truth artifact."""

    ir_version: str
    author_type: GTAuthorType
    author_model: str | None = None
    listen_skill_version: str = ""
    verification_status: GTVerificationStatus = ""  # type: ignore[assignment]
    human_audit_ref: str | None = None
    source_audio_sha256: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        validate_gt_provenance(self)

    def to_dict(self) -> dict[str, str | None]:
        """Serialize validated provenance to a JSON-compatible dictionary."""
        validate_gt_provenance(self)
        return {
            "ir_version": self.ir_version, "author_type": self.author_type, "author_model": self.author_model,
            "listen_skill_version": self.listen_skill_version, "verification_status": self.verification_status,
            "human_audit_ref": self.human_audit_ref, "source_audio_sha256": self.source_audio_sha256, "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GTProvenance:
        """Parse and validate a GTProvenance record from a decoded JSON mapping."""
        if not isinstance(data, Mapping):
            raise ValueError(f"GTProvenance payload must be a mapping, got {type(data).__name__}")
        missing = sorted(_REQUIRED_KEYS - set(data.keys()))
        if missing:
            raise ValueError(f"GTProvenance missing required field(s): {', '.join(missing)}")
        unknown = sorted(set(data.keys()) - _ALL_KEYS)
        if unknown:
            raise ValueError(f"GTProvenance received unknown field(s): {', '.join(unknown)}")
        return cls(
            ir_version=data["ir_version"], author_type=data["author_type"], author_model=data.get("author_model"),
            listen_skill_version=data["listen_skill_version"], verification_status=data["verification_status"],
            human_audit_ref=data.get("human_audit_ref"), source_audio_sha256=data.get("source_audio_sha256"),
            notes=data.get("notes"),
        )


def validate_gt_provenance(prov: GTProvenance) -> None:
    """Validate structural and cross-field epistemic invariants on `prov`."""
    if not isinstance(prov, GTProvenance):
        raise ValueError(f"Expected GTProvenance instance, got {type(prov).__name__}")
    if _IR_VERSION_RE.match(_require_non_empty_str(prov.ir_version, "ir_version")) is None:
        raise ValueError(f"ir_version must match 'rhythm-grammar-ir.v<N>', got {prov.ir_version!r}")
    if not isinstance(prov.author_type, str) or prov.author_type not in VALID_GT_AUTHOR_TYPES:
        raise ValueError(f"author_type must be one of {sorted(VALID_GT_AUTHOR_TYPES)}, got {prov.author_type!r}")
    author_model = _validate_optional_str(prov.author_model, "author_model")
    if prov.author_type == "agent" and author_model is None:
        raise ValueError("author_model is required when author_type == 'agent'")
    if prov.author_type == "human" and author_model is not None:
        raise ValueError("author_model must be None when author_type == 'human'")
    _require_non_empty_str(prov.listen_skill_version, "listen_skill_version")
    if not isinstance(prov.verification_status, str) or prov.verification_status not in VALID_GT_VERIFICATION_STATUSES:
        raise ValueError(f"verification_status must be one of {sorted(VALID_GT_VERIFICATION_STATUSES)}, got {prov.verification_status!r}")
    if prov.author_type == "human" and prov.verification_status == "unverified_agent_draft":
        raise ValueError("verification_status cannot be 'unverified_agent_draft' when author_type == 'human'")
    audit_ref = _validate_optional_str(prov.human_audit_ref, "human_audit_ref")
    if prov.verification_status in ("human_accepted", "human_rejected") and audit_ref is None:
        raise ValueError(f"human_audit_ref is required when verification_status == {prov.verification_status!r}")
    if prov.verification_status == "unverified_agent_draft" and audit_ref is not None:
        raise ValueError("human_audit_ref must be None when verification_status == 'unverified_agent_draft'")
    sha = _validate_optional_str(prov.source_audio_sha256, "source_audio_sha256")
    if sha is not None and _SHA256_HEX_RE.match(sha) is None:
        raise ValueError(f"source_audio_sha256 must be a 64-character hex SHA-256 digest, got {prov.source_audio_sha256!r}")
    _validate_optional_str(prov.notes, "notes")


def require_accepted_gt(
    prov: GTProvenance, *, allow_unverified: bool = False, expected_ir_version: str | None = None
) -> None:
    """Refuse rejected, unverified, or version-mismatched GT artifacts at evaluation/training gates."""
    validate_gt_provenance(prov)
    if expected_ir_version is not None and prov.ir_version != expected_ir_version:
        raise ValueError(f"GT ir_version {prov.ir_version!r} does not match expected {expected_ir_version!r}")
    if prov.verification_status == "human_rejected":
        raise ValueError(f"GT artifact was rejected by human audit ({prov.human_audit_ref!r}) and cannot be used")
    if prov.verification_status == "unverified_agent_draft" and not allow_unverified:
        raise ValueError("GT artifact has verification_status='unverified_agent_draft'; human_accepted is required")
