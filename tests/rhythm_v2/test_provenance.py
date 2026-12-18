# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Unit tests for machine-readable GT provenance schema and acceptance gates."""

from __future__ import annotations

import json

import pytest

from ensomi_model.rhythm_v2.ir import (
    VALID_GT_AUTHOR_TYPES,
    VALID_GT_VERIFICATION_STATUSES,
    GTProvenance,
    require_accepted_gt,
    validate_gt_provenance,
)

VALID_SHA256 = "a" * 64


def test_valid_human_and_agent_provenance_json_round_trip() -> None:
    human = GTProvenance(
        ir_version="rhythm-grammar-ir.v1",
        author_type="human",
        listen_skill_version="tempo-audition-20261218",
        verification_status="human_accepted",
        human_audit_ref="relay-notes:audit-2026-12-18-track-01",
        source_audio_sha256=VALID_SHA256,
        notes="L1 accepted, L2 mechanical v1",
    )
    payload = json.dumps(human.to_dict())
    restored_human = GTProvenance.from_dict(json.loads(payload))
    assert restored_human == human
    require_accepted_gt(restored_human, expected_ir_version="rhythm-grammar-ir.v1")

    agent_draft = GTProvenance(
        ir_version="rhythm-grammar-ir.v2",
        author_type="agent",
        author_model="gemini-4-carbon",
        listen_skill_version="listen-skill@948b802",
        verification_status="unverified_agent_draft",
        notes="Cold L1+L2 draft awaiting human ear review",
    )
    restored_draft = GTProvenance.from_dict(json.loads(json.dumps(agent_draft.to_dict())))
    assert restored_draft == agent_draft

    agent_accepted = GTProvenance(
        ir_version="rhythm-grammar-ir.v2",
        author_type="agent",
        author_model="gemini-4-carbon",
        listen_skill_version="listen-skill@948b802",
        verification_status="human_accepted",
        human_audit_ref="tempo-session:audit-07",
    )
    assert GTProvenance.from_dict(agent_accepted.to_dict()) == agent_accepted
    require_accepted_gt(agent_accepted, expected_ir_version="rhythm-grammar-ir.v2")
    assert VALID_GT_AUTHOR_TYPES == frozenset({"human", "agent"})
    assert VALID_GT_VERIFICATION_STATUSES == frozenset(
        {"human_accepted", "human_rejected", "unverified_agent_draft"}
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "ir_version": "",
                "author_type": "human",
                "listen_skill_version": "v1",
                "verification_status": "human_accepted",
                "human_audit_ref": "audit-1",
            },
            "ir_version",
        ),
        (
            {
                "ir_version": "v1",
                "author_type": "human",
                "listen_skill_version": "v1",
                "verification_status": "human_accepted",
                "human_audit_ref": "audit-1",
            },
            "rhythm-grammar-ir.v<N>",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "mapper",
                "listen_skill_version": "v1",
                "verification_status": "human_accepted",
                "human_audit_ref": "audit-1",
            },
            "author_type",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "agent",
                "author_model": None,
                "listen_skill_version": "v1",
                "verification_status": "unverified_agent_draft",
            },
            "author_model is required",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "agent",
                "author_model": "   ",
                "listen_skill_version": "v1",
                "verification_status": "unverified_agent_draft",
            },
            "author_model",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "human",
                "author_model": "gemini-4-carbon",
                "listen_skill_version": "v1",
                "verification_status": "human_accepted",
                "human_audit_ref": "audit-1",
            },
            "author_model must be None",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "human",
                "listen_skill_version": "",
                "verification_status": "human_accepted",
                "human_audit_ref": "audit-1",
            },
            "listen_skill_version",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "human",
                "listen_skill_version": "v1",
                "verification_status": "auto_verified",
                "human_audit_ref": "audit-1",
            },
            "verification_status",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "human",
                "listen_skill_version": "v1",
                "verification_status": "unverified_agent_draft",
            },
            "unverified_agent_draft",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "agent",
                "author_model": "gemini-4-carbon",
                "listen_skill_version": "v1",
                "verification_status": "human_accepted",
                "human_audit_ref": None,
            },
            "human_audit_ref is required",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "agent",
                "author_model": "gemini-4-carbon",
                "listen_skill_version": "v1",
                "verification_status": "human_rejected",
                "human_audit_ref": "",
            },
            "human_audit_ref",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "agent",
                "author_model": "gemini-4-carbon",
                "listen_skill_version": "v1",
                "verification_status": "unverified_agent_draft",
                "human_audit_ref": "forged-ref",
            },
            "human_audit_ref must be None",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "human",
                "listen_skill_version": "v1",
                "verification_status": "human_accepted",
                "human_audit_ref": "audit-1",
                "source_audio_sha256": "not-a-sha256",
            },
            "source_audio_sha256",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "human",
                "listen_skill_version": "v1",
                "verification_status": "human_accepted",
                "human_audit_ref": "audit-1",
                "notes": "   ",
            },
            "notes",
        ),
        (
            {
                "ir_version": "rhythm-grammar-ir.v1",
                "author_type": "human",
                "listen_skill_version": " v1 ",
                "verification_status": "human_accepted",
                "human_audit_ref": "audit-1",
            },
            "leading or trailing whitespace",
        ),
    ],
)
def test_invalid_provenance_fields_rejected(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        GTProvenance(**kwargs)  # type: ignore[arg-type]


def test_from_dict_rejects_non_mapping_missing_and_unknown_fields() -> None:
    with pytest.raises(ValueError, match="mapping"):
        GTProvenance.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]

    base = {
        "ir_version": "rhythm-grammar-ir.v1",
        "author_type": "human",
        "listen_skill_version": "v1",
        "verification_status": "human_accepted",
        "human_audit_ref": "audit-1",
    }
    for req_key in ("ir_version", "author_type", "listen_skill_version", "verification_status"):
        incomplete = {k: v for k, v in base.items() if k != req_key}
        with pytest.raises(ValueError, match=f"missing required.*{req_key}"):
            GTProvenance.from_dict(incomplete)

    with pytest.raises(ValueError, match="unknown field.*extra_field"):
        GTProvenance.from_dict({**base, "extra_field": "unexpected"})

    with pytest.raises(ValueError, match="Expected GTProvenance"):
        validate_gt_provenance(base)  # type: ignore[arg-type]


def test_require_accepted_gt_refuses_unverified_rejected_and_stale_versions() -> None:
    draft = GTProvenance(
        ir_version="rhythm-grammar-ir.v1",
        author_type="agent",
        author_model="gemini-4-carbon",
        listen_skill_version="listen-v1",
        verification_status="unverified_agent_draft",
    )
    with pytest.raises(ValueError, match="unverified_agent_draft"):
        require_accepted_gt(draft)

    # Explicit opt-in permits unverified drafts for exploratory inspection only.
    require_accepted_gt(draft, allow_unverified=True)

    rejected = GTProvenance(
        ir_version="rhythm-grammar-ir.v1",
        author_type="agent",
        author_model="gemini-4-carbon",
        listen_skill_version="listen-v1",
        verification_status="human_rejected",
        human_audit_ref="audit-reject-04",
        notes="Missed swung 16th pocket in bars 9-16",
    )
    with pytest.raises(ValueError, match="rejected by human audit"):
        require_accepted_gt(rejected)
    # Even allow_unverified=True must never admit human_rejected artifacts.
    with pytest.raises(ValueError, match="rejected by human audit"):
        require_accepted_gt(rejected, allow_unverified=True)

    accepted_v1 = GTProvenance(
        ir_version="rhythm-grammar-ir.v1",
        author_type="human",
        listen_skill_version="tempo-v2",
        verification_status="human_accepted",
        human_audit_ref="audit-accept-09",
    )
    with pytest.raises(ValueError, match="does not match expected 'rhythm-grammar-ir.v2'"):
        require_accepted_gt(accepted_v1, expected_ir_version="rhythm-grammar-ir.v2")
