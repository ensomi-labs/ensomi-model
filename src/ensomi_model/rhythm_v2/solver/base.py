# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Exact bidirectional compositional solver protocol (Layer 1 + Layer 2)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..contracts import Layer12Proposal, PhiEvidence, SolverV2Config
from ..intent import IntentCompiler, RepeatGraph
from ..ir import ActiveKernelDoors, RhythmGrammarDocument
from ..objective import L3Objective


@runtime_checkable
class CompositionalSolver(Protocol):
    """Three-stage exact compositional solver (Bidirectional DP -> L2 Structural Decoder -> Sparse Knot Polish)."""

    config: SolverV2Config

    def solve(
        self,
        doc: RhythmGrammarDocument,
        phi: PhiEvidence,
        *,
        doors: ActiveKernelDoors | None = None,
        objective: L3Objective | None = None,
        intent_compiler: IntentCompiler | None = None,
        repeat_graph: RepeatGraph | None = None,
    ) -> tuple[Layer12Proposal, ...]:
        """Produce top-K structurally diverse, lock-satisfying Layer 1 + Layer 2 proposals."""
        ...
