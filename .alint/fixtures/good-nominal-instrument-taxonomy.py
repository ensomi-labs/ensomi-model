# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibration fixture (EXPECTED PASS): rhythm-v2/no-nominal-instrument-taxonomy.

Ephemeral probe workflow: run from a temporary config under `.alint/_ephemeral/`
using `--no-cache` against `.alint/fixtures/` to verify zero false positives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SoundClassState:
    """Song-local anonymous equivalence class for a rhythm-contributing sound.

    Illustrative example: a musician might later label a recurring low-band
    class as "kick" or "left-hand bass" in the UI, but inference uses only
    the anonymous `sound_id` and continuous acoustic descriptors.
    """

    sound_id: str
    sub_150hz: float
    air_5khz: float
    transient_flux: float
    observability: float
    activity: Literal["Active", "Tacet"]
    structural_role: Literal["anchor", "subdivision", "counter_layer"]
    display_label: str | None = None


def update_class_regime(
    classes: list[SoundClassState],
    periodicity_coherence: dict[str, float],
    active_threshold: float = 0.25,
) -> dict[str, Literal["Active", "Tacet"]]:
    """Apply uniform class-anonymous activity/tacet updates to every sound_id."""
    next_state: dict[str, Literal["Active", "Tacet"]] = {}
    for cls in classes:
        effective_salience = (
            (cls.sub_150hz + cls.air_5khz + cls.transient_flux)
            * cls.observability
            * periodicity_coherence.get(cls.sound_id, 0.0)
        )
        next_state[cls.sound_id] = "Active" if effective_salience >= active_threshold else "Tacet"
    return next_state


def apply_hitl_merge(
    equivalence_map: dict[str, str],
    source_sound_id: str,
    target_sound_id: str,
) -> dict[str, str]:
    """Merge two anonymous open-vocabulary sound_id classes uniformly."""
    merged = dict(equivalence_map)
    for sid, canonical in equivalence_map.items():
        if canonical == source_sound_id:
            merged[sid] = target_sound_id
    merged[source_sound_id] = target_sound_id
    return merged
