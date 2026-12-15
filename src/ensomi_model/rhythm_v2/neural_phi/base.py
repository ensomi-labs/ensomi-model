# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Phase B learned unfolded multi-task neural front-end protocol (N1 Phi_theta)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ..contracts import PhiEvidence, assert_not_holdout


@dataclass(frozen=True)
class NeuralPhiConfig:
    """Configuration for the unfolded N1 Phi_theta front-end."""

    model_path: str | None = None
    device: str = "cpu"
    sample_rate_hz: int = 44100
    use_fp16: bool = True
    batch_chunk_s: float = 60.0
    backend_name: str = "n1_phi_theta"


def verify_neural_train_split(track_ids: Iterable[str] | str) -> None:
    """Guard ensuring no blind 4-track holdout IDs enter N1 training or hyperparameter tuning."""
    assert_not_holdout(track_ids)


@runtime_checkable
class NeuralPhiExtractor(Protocol):
    """Stateless learned unfolded front-end emitting the frozen PhiEvidence tensor schema."""

    config: NeuralPhiConfig

    def extract(
        self,
        audio_pcm: np.ndarray,
        sr: int,
        *,
        start_s: float = 0.0,
    ) -> PhiEvidence:
        """Run one-time whole-song N1 inference and return a validated PhiEvidence bundle."""
        ...
