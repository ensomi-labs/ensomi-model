# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibration fixture (EXPECTED PASS): rhythm-v2/no-architecture-or-objective-cheat (benchmark-overfit).

Ephemeral probe workflow: run from a temporary config under `.alint/_ephemeral/`
using `--no-cache` against `.alint/fixtures/` to verify zero false positives.
"""

from __future__ import annotations

MIN_PERIOD_US = 180_000
MAX_PERIOD_US = 2_600_000


def filter_physiological_periods(candidates_us: list[int]) -> list[int]:
    """Keep periods within general human physiological beat-period bounds."""
    return [p for p in candidates_us if MIN_PERIOD_US <= p <= MAX_PERIOD_US]
