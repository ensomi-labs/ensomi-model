# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Phase A deterministic acoustic grounding front-end protocol (Phi_0-v2)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..contracts import PhiEvidence


@runtime_checkable
class PhiExtractor(Protocol):
    """Stateless audio-only front-end extracting an immutable PhiEvidence bundle."""

    backend_name: str

    def extract(
        self,
        audio_pcm: np.ndarray,
        sr: int,
        *,
        start_s: float = 0.0,
    ) -> PhiEvidence:
        """Extract uncensored 200/400/50 Hz streams and alignment caches from PCM audio."""
        ...
