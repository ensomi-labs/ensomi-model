# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibration fixture (EXPECTED PASS): rhythm-v2/no-silent-seam-or-dead-fallback.

Demonstrates strict wire-schema allowlist validation with fail-fast ValueError,
legitimate cache-miss None returns, optional display metadata defaults, and
observability-calibrated continuous fallback likelihood scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

ALLOWED_TX_OPS = frozenset({"tap_pos", "tap_neg", "retract"})
ALLOWED_TX_KEYS = frozenset({"txId", "op", "slotIdx", "displayLabel"})


@dataclass(frozen=True)
class ValidatedTx:
    tx_id: str
    op: str
    slot_idx: int
    display_label: str | None = None


# Compliant 1: fail-fast wire contract validation on discriminator & unknown keys.
def compile_wire_tx(raw_tx: dict[str, Any]) -> ValidatedTx:
    unknown_keys = set(raw_tx.keys()) - ALLOWED_TX_KEYS
    if unknown_keys:
        raise ValueError(f"Unknown wire transaction keys: {sorted(unknown_keys)}")

    tx_id = raw_tx.get("txId")
    if not isinstance(tx_id, str) or not tx_id.strip():
        raise ValueError("Wire transaction requires non-empty string 'txId'")

    op = raw_tx.get("op")
    if not isinstance(op, str) or op not in ALLOWED_TX_OPS:
        raise ValueError(f"Unsupported wire transaction op: {op!r}")

    slot_idx = raw_tx.get("slotIdx")
    if not isinstance(slot_idx, int) or slot_idx < 0:
        raise ValueError("Wire transaction requires non-negative integer 'slotIdx'")

    raw_label = raw_tx.get("displayLabel")
    display_label = str(raw_label) if raw_label is not None else None
    return ValidatedTx(tx_id=tx_id, op=op, slot_idx=slot_idx, display_label=display_label)


# Compliant 2: legitimate None return for a genuine cache miss.
def lookup_cached_score(cache: dict[str, float], key: str) -> float | None:
    return cache.get(key)


# Compliant 3: continuous observability-calibrated fallback anchor likelihood
# (no unconditional hard-death constant killing non-peak fallback anchors).
def score_fallback_anchors(
    is_peak: np.ndarray,
    acoustic_margin: np.ndarray,
    observability: np.ndarray,
    censored_llr: np.ndarray,
    fallback_prior_llr: float = -0.35,
) -> np.ndarray:
    peak_llr = 4.2 * acoustic_margin
    fallback_llr = fallback_prior_llr + 1.5 * np.clip(acoustic_margin, -1.5, 1.5)
    uncensored = np.where(is_peak, peak_llr, fallback_llr)
    obs = np.clip(observability, 0.0, 1.0)
    return obs * uncensored + (1.0 - obs) * censored_llr
