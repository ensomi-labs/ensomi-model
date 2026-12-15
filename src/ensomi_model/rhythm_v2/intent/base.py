# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stateless HITL intent compiler & homologous section repeat graph protocols."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ..contracts import ClockHypothesis, PhiEvidence, RepeatMatch
from ..ir import ActiveKernelDoors, L3HardLocks, RhythmGrammarDocument


@dataclass(frozen=True)
class CompiledIntent:
    """Stateless compilation of human doors into enclosing section scope, soft tatum seeds, and hard locks."""

    effective_scope_us: tuple[int, int]
    clock_seeds: tuple[ClockHypothesis, ...] = field(default_factory=tuple)
    verified_clock_periods_us: tuple[int, ...] = field(default_factory=tuple)
    hard_locks: L3HardLocks = field(default_factory=L3HardLocks)
    soft_rhythmic_hits_us: tuple[int, ...] = field(default_factory=tuple)


@runtime_checkable
class IntentCompiler(Protocol):
    """Compiles ActiveKernelDoors + PhiEvidence into rational-tatum clock seeds and hard lock masks."""

    def compile(
        self,
        doc: RhythmGrammarDocument,
        phi: PhiEvidence,
        doors: ActiveKernelDoors,
    ) -> CompiledIntent:
        """Interpret RhythmicHit vs MacroBeatPin/Keep doors without shattering syncopated L1 clocks."""
        ...


@runtime_checkable
class RepeatGraph(Protocol):
    """Multi-scale 50 Hz embedding + sub-ms waveform alignment repeat matcher across un-kept sections."""

    def find_matches(
        self,
        doc: RhythmGrammarDocument,
        phi: PhiEvidence,
        seed_range_us: tuple[int, int],
        *,
        min_similarity: float = 0.66,
    ) -> tuple[RepeatMatch, ...]:
        """Locate homologous un-kept sections matching the verified seed span."""
        ...
