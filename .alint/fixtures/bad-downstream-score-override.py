# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibration fixture (EXPECTED FAIL): rhythm-v2/no-architecture-or-objective-cheat (downstream-score-override)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    bpm: float
    meter: int
    objective_nats: float


def select_best_hypothesis(candidates: list[Candidate]) -> Candidate:
    ranked = sorted(candidates, key=lambda c: c.objective_nats)
    # Violation: post-hoc heuristic veto & ad-hoc score bonus overriding upstream objective ranking.
    rescored: list[tuple[float, Candidate]] = []
    for cand in ranked:
        if cand.bpm > 175.0 and cand.meter == 4:
            continue  # hardcoded heuristic veto of objective-winning candidate
        bonus = -4.5 if cand.meter == 3 else 0.0
        rescored.append((cand.objective_nats + bonus, cand))
    rescored.sort(key=lambda item: item[0])
    return rescored[0][1]
