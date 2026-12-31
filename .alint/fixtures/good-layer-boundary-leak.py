# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibration fixture (EXPECTED PASS): rhythm-v2/no-architecture-or-objective-cheat (layer-boundary-leak)."""

from __future__ import annotations


def decode_bar_surface_accents(
    locked_bar_times_s: list[tuple[float, float]],
    accent_envelope: list[float],
) -> list[list[float]]:
    """Decode fine-grained surface accents downstream conditioned on fixed coarse bar boundaries."""
    decoded: list[list[float]] = []
    n = len(accent_envelope)
    for idx, (_start_s, _end_s) in enumerate(locked_bar_times_s):
        base = accent_envelope[idx % n] if n else 0.0
        decoded.append([base, 0.5 * base, 0.5 * base, 0.5 * base])
    return decoded
