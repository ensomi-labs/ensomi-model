# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibration fixture (EXPECTED FAIL): rhythm-v2/no-nominal-instrument-taxonomy.

Ephemeral probe workflow: copy or reference this fixture from a temporary config
in `.alint/_ephemeral/` (ignored by `.alint/**` in `alint.config.ts`) and run:
  pnpm exec alint -c .alint/_ephemeral/probe.config.ts --no-cache .alint/fixtures
"""

from __future__ import annotations

from enum import Enum


# Violation 1: closed nominal instrument enum inside inference/IR logic.
class InstrumentKind(str, Enum):
    KICK = "kick"
    SNARE = "snare"
    HIHAT = "hihat"
    GUITAR = "guitar"
    VOCAL = "vocal"


# Violation 2: privileged nominal subset and special-case dropout promotion branch.
def promote_solo_instrument_on_drum_dropout(
    active_classes: dict[str, bool],
    is_drum: dict[str, bool],
) -> list[str]:
    drums_active = any(active and is_drum.get(cid, False) for cid, active in active_classes.items())
    if not drums_active:
        return [cid for cid, active in active_classes.items() if active and not is_drum.get(cid, False)]
    return [cid for cid, active in active_classes.items() if active and is_drum.get(cid, False)]


# Violation 3: instrument-keyed prior lookup and nominal exclusion gate.
SWING_PRIOR: dict[str, float] = {
    "hihat": 0.62,
    "snare": 0.15,
    "guitar": 0.25,
}


def allow_swing_inference(voice_kind: str) -> tuple[bool, float]:
    if voice_kind == "vocal":
        return False, 0.0
    return True, SWING_PRIOR.get(voice_kind, 0.0)


# Violation 4: downstream logic branching on hardcoded instrument string IDs.
def assign_metrical_weight(sound_id: str, base_energy: float) -> float:
    if sound_id == "kick":
        return base_energy * 2.5
    return base_energy
