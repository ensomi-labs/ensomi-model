# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""HITL intent compilation and repeat propagation subpackage."""

from __future__ import annotations

from .base import CompiledIntent, IntentCompiler, RepeatGraph
from .compiler import StatelessIntentCompiler
from .rational_comb import (
    AcousticCombContext,
    RationalTatumComb,
    build_acoustic_comb_context,
    discover_bidirectional_clocks,
    infer_meter_numerator,
    query_onset_ac_lag,
    query_onset_phase_comb,
    query_ssm_lag,
)
from .repeat_graph import SongRepeatGraph, extract_verified_digital_clocks

__all__ = [
    "AcousticCombContext",
    "CompiledIntent",
    "IntentCompiler",
    "RationalTatumComb",
    "RepeatGraph",
    "SongRepeatGraph",
    "StatelessIntentCompiler",
    "build_acoustic_comb_context",
    "discover_bidirectional_clocks",
    "extract_verified_digital_clocks",
    "infer_meter_numerator",
    "query_onset_ac_lag",
    "query_onset_phase_comb",
    "query_ssm_lag",
]
