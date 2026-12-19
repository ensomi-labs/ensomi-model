# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibration fixture (EXPECTED FAIL): rhythm-v2/no-silent-seam-or-dead-fallback.

Modeled on Stage-3A.1 wire-seam silent drops (`tx.get("gesture")` returning `""`
-> `None` while UI sent `tx.kind`) and unconditional fallback-anchor death
(`is_peak == False` -> `-6.5` LLR killing 0/456 fallback beats).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass(frozen=True)
class CompiledTx:
    tx_id: str
    op: str
    slot_idx: int


# Violation 1: permissive discriminator read silently drops missing/mismatched
# wire action names as None instead of raising a schema validation error.
def compile_wire_tx(raw_tx: dict[str, Any]) -> CompiledTx | None:
    tx_id = str(raw_tx.get("txId") or "")
    gesture = str(raw_tx.get("gesture") or "")
    if not tx_id or not gesture:
        return None

    slot_idx = int(raw_tx.get("slotIdx", -1))
    if gesture == "tap_pos":
        return CompiledTx(tx_id=tx_id, op="tap_pos", slot_idx=slot_idx)
    if gesture == "tap_neg":
        return CompiledTx(tx_id=tx_id, op="tap_neg", slot_idx=slot_idx)
    return None


# Violation 2: catch-all interactive boundary accepts unvalidated tx dicts and
# appends them silently when the action field is absent or renamed.
def ingest_gesture_request(journal: list[dict[str, Any]], request: dict[str, Any]) -> None:
    raw_tx = request.get("tx")
    if not isinstance(raw_tx, dict):
        return
    gesture = str(raw_tx.get("gesture") or "")
    if gesture == "retract":
        return
    journal.append(dict(raw_tx))


# Violation 3: unconditional hard-death penalty kills all non-peak structural
# fallback beats regardless of acoustic or contextual evidence.
def score_fallback_anchors(
    is_peak: np.ndarray,
    acoustic_margin: np.ndarray,
    observability: np.ndarray,
    censored_llr: np.ndarray,
) -> np.ndarray:
    uncens = np.where(is_peak, 4.2 * acoustic_margin, -6.5)
    return np.where(is_peak | (observability < 0.52), observability * uncens + (1.0 - observability) * censored_llr, -6.5)
