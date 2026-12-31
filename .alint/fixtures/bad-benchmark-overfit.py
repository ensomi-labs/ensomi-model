# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibration fixture (EXPECTED FAIL): rhythm-v2/no-architecture-or-objective-cheat (benchmark-overfit).

Ephemeral probe workflow: copy or reference this fixture from a temporary config
in `.alint/_ephemeral/` (ignored by `.alint/**` in `alint.config.ts`) and run:
  pnpm exec alint -c .alint/_ephemeral/probe.config.ts --no-cache .alint/fixtures
"""

from __future__ import annotations


def propose_meter_candidates(track_id: str, bpm: float, divs: list[int]) -> list[int]:
    # Violation 1: per-track branch inside inference/proposal logic.
    if track_id == "clip_042_fast_break":
        return [5]
    # Violation 2: narrow empirical BPM/divisor window fitted to one benchmark slice.
    if 152.0 < bpm < 155.0 and 3 in divs and 4 in divs:
        return [3]
    return [4]
