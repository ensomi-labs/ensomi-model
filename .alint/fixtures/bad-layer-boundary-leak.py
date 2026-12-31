# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibration fixture (EXPECTED FAIL): rhythm-v2/no-architecture-or-objective-cheat (layer-boundary-leak)."""

from __future__ import annotations


def score_coarse_metrical_grid(
    coarse_energy: float,
    per_bar_surface_accent_weights: list[list[float]],
    soft_user_taps_s: list[float],
) -> tuple[float, list[tuple[str, float]]]:
    # Violation 1: per-bar surface accent transcription leaked into coarse structural scoring.
    surface_mdl = sum(len(bar_weights) for bar_weights in per_bar_surface_accent_weights) * 0.75
    # Violation 2: soft user taps unconditionally promoted into rigid hard structural locks.
    hard_locks = [("hard_snap_lock", t) for t in soft_user_taps_s]
    return coarse_energy + surface_mdl, hard_locks
