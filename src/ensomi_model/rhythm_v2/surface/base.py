# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Conditional post-L1/L2 bar-by-bar Layer 3 surface accent decoder protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..contracts import Layer3SurfaceResult, PhiEvidence
from ..ir import RhythmGrammarDocument


@runtime_checkable
class Layer3SurfaceDecoder(Protocol):
    """Decodes optional bar-varying GroupingSpec stepRoles/activeStepMask conditioned on locked L1+L2."""

    def decode_surface(
        self,
        doc: RhythmGrammarDocument,
        phi: PhiEvidence,
        *,
        scope_us: tuple[int, int] | None = None,
    ) -> Layer3SurfaceResult:
        """Transcribe bar-by-bar surface accents without altering Layer 1 macro-tempo or Layer 2 tatum."""
        ...
