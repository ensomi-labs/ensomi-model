# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibrated generative Layer 1 + Layer 2 metrical objective protocol (L3-v2-Phys)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..contracts import L3ScoreBreakdown, PhiEvidence
from ..ir import RhythmGrammarDocument


@runtime_checkable
class L3Objective(Protocol):
    """Pure generative energy evaluator over PhiEvidence and Layer 1/2 IR documents."""

    def evaluate(
        self,
        doc: RhythmGrammarDocument,
        phi: PhiEvidence,
        *,
        scope_us: tuple[int, int] | None = None,
    ) -> L3ScoreBreakdown:
        """Score a Layer 1 + Layer 2 metrical hypothesis in unified nat currency (lower = better)."""
        ...
