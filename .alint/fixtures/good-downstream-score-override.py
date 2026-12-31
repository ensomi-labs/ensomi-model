# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibration fixture (EXPECTED PASS): rhythm-v2/no-architecture-or-objective-cheat (downstream-score-override)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    signature: str
    objective_nats: float
    satisfies_hard_locks: bool


def select_diverse_feasible_offers(
    candidates: list[Candidate],
    rejected_signatures: set[str],
    top_k: int = 3,
) -> list[Candidate]:
    """Filter strictly by hard feasibility/rejection and preserve upstream objective order."""
    feasible = [
        c for c in candidates
        if c.satisfies_hard_locks and c.signature not in rejected_signatures
    ]
    feasible.sort(key=lambda c: c.objective_nats)
    seen: set[str] = set()
    offers: list[Candidate] = []
    for cand in feasible:
        if cand.signature in seen:
            continue
        seen.add(cand.signature)
        offers.append(cand)
        if len(offers) >= top_k:
            break
    return offers
