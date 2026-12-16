# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stateless HITL Intent Compiler (`StatelessIntentCompiler`).

Compiles `ActiveKernelDoors` + `PhiEvidence` into an immutable `CompiledIntent`:
1. Regular `coarseBeats` (`observe` / `rhythmic_hit`) remain soft rational-tatum
   observations (`soft_rhythmic_hits_us`), feeding `RationalTatumComb` `clock_seeds`
   without shattering syncopated L1 clocks into infeasible `CueSnapLock`s.
2. Explicit `FreePin`, `Keep`, `CueSnap`, `Unbeat`, and `clampedBoundaries` doors
   compile into exact `L3HardLocks` feasibility masks.
3. Enclosing Un-Kept Musical Section `C5` scope expands narrow sliding windows
   (`+-8 s`) to structural `bar_novelty_50` / `Keep` / track boundaries (`[12, 36] s`)
   while strictly respecting `PhiEvidence` bounds and `0 us` `Keep` invariants.
4. Strictly stateless & order/ID-independent (`0.0` `C4` undo/retract contamination).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..contracts import ClockHypothesis, PhiEvidence, SolverV2Config
from ..ir import (
    ActiveKernelDoors,
    CueSnapLock,
    FreePinLock,
    L3HardLocks,
    L3KeepLock,
    RhythmGrammarDocument,
    UnbeatLock,
)
from .base import CompiledIntent
from .rational_comb import RationalTatumComb
from .repeat_graph import extract_verified_digital_clocks

_HARD_PIN_INTENTS = frozenset({"macro_beat_pin", "downbeat_pin", "free_pin", "pin"})


def _merge_keep_locks(
    doc_keeps: list[L3KeepLock],
    door_keeps: list[L3KeepLock],
) -> list[L3KeepLock]:
    """Merge document and door Keep locks with authoritative latest-wins door precedence on overlap."""
    if not door_keeps:
        return sorted(doc_keeps, key=lambda kl: (int(kl.rangeUs[0]), int(kl.rangeUs[1]), str(kl.id)))
    merged: list[L3KeepLock] = []
    for dk in doc_keeps:
        d_lo, d_hi = int(dk.rangeUs[0]), int(dk.rangeUs[1])
        if not any(int(lk.rangeUs[0]) < d_hi and int(lk.rangeUs[1]) > d_lo for lk in door_keeps):
            merged.append(dk)
    merged.extend(door_keeps)
    return sorted(merged, key=lambda kl: (int(kl.rangeUs[0]), int(kl.rangeUs[1]), str(kl.id)))


def _find_structural_boundary_near(
    phi: PhiEvidence,
    target_us: int,
    bound_lo_us: int,
    bound_hi_us: int,
    *,
    prefer_track_edge_us: int | None = None,
) -> int:
    """Snap an unconstrained narrow-scope edge outward to a track edge or `bar_novelty_50` peak."""
    if prefer_track_edge_us is not None and abs(target_us - prefer_track_edge_us) <= 6_500_000:
        if bound_lo_us <= prefer_track_edge_us <= bound_hi_us:
            return prefer_track_edge_us

    lo_s = bound_lo_us * 1e-6
    hi_s = bound_hi_us * 1e-6
    mask = (phi.times_50 >= lo_s) & (phi.times_50 <= hi_s)
    if not bool(np.any(mask)):
        return max(bound_lo_us, min(bound_hi_us, target_us))

    t_sub = phi.times_50[mask]
    nov_sub = phi.bar_novelty_50[mask].astype(np.float64)
    # Mild distance regularization around target_us so we pick nearby phrase boundaries
    dist_s = np.abs(t_sub - (target_us * 1e-6))
    score = nov_sub - 0.04 * dist_s
    best_s = float(t_sub[int(np.argmax(score))])
    return max(bound_lo_us, min(bound_hi_us, int(round(best_s * 1_000_000.0))))


def _compute_enclosing_section_scope(
    doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    doors: ActiveKernelDoors,
    keep_locks: list[L3KeepLock],
    hint_times_us: list[int],
) -> tuple[int, int]:
    """Compute enclosing un-kept musical section scope bounded by `phi` coverage and `Keep` spans."""
    dur_us = int(doc.durationUs)
    phi_lo_us = max(0, int(round(phi.start_s * 1_000_000.0)))
    phi_hi_us = min(dur_us, int(round((phi.start_s + phi.duration_s) * 1_000_000.0)))
    if phi_hi_us <= phi_lo_us:
        return (0, dur_us)

    req_lo, req_hi = int(doors.scopeUs[0]), int(doors.scopeUs[1])
    if req_hi <= req_lo:
        req_lo, req_hi = phi_lo_us, min(phi_hi_us, phi_lo_us + 24_000_000)
    else:
        req_lo = max(phi_lo_us, min(phi_hi_us, req_lo))
        req_hi = max(req_lo, min(phi_hi_us, req_hi))

    valid_keeps = sorted(
        (int(kl.rangeUs[0]), int(kl.rangeUs[1]))
        for kl in keep_locks
        if kl.validity == "valid" and kl.rangeUs[1] > kl.rangeUs[0]
    )

    # Determine bounding Keep walls around the requested center / hints
    anchor_us = int(round(float(np.median(hint_times_us)))) if hint_times_us else ((req_lo + req_hi) // 2)
    wall_lo = phi_lo_us
    wall_hi = phi_hi_us
    for k0, k1 in valid_keeps:
        if k1 <= anchor_us:
            wall_lo = max(wall_lo, k1)
        elif k0 >= anchor_us:
            wall_hi = min(wall_hi, k0)

    # If the caller passed an explicit >= 20 s section window (e.g. 24-28 s evaluation slice), honor it within Keep/phi bounds
    if (req_hi - req_lo) >= 20_000_000:
        lo_c = max(wall_lo, req_lo)
        hi_c = min(wall_hi, req_hi)
        return (lo_c, hi_c) if hi_c > lo_c else (req_lo, req_hi)

    # For narrow sliding tap windows (< 20 s, e.g. legacy +-8 s), expand to enclosing phrase boundaries in [12 s, 36 s]
    min_hint = min(hint_times_us) if hint_times_us else req_lo
    max_hint = max(hint_times_us) if hint_times_us else req_hi
    target_lo = max(wall_lo, min(req_lo, min_hint - 6_000_000))
    target_hi = min(wall_hi, max(req_hi, max_hint + 10_000_000))

    lo_search_min = max(wall_lo, target_lo - 8_000_000)
    lo_out = _find_structural_boundary_near(
        phi,
        target_lo,
        lo_search_min,
        min_hint,
        prefer_track_edge_us=0 if wall_lo == 0 else None,
    )
    max_allowed_hi = min(wall_hi, lo_out + 36_000_000)
    hi_search_min = min(max_allowed_hi, max(max_hint, lo_out + 12_000_000))
    hi_out = _find_structural_boundary_near(
        phi,
        min(max_allowed_hi, max(target_hi, lo_out + 24_000_000)),
        hi_search_min,
        max_allowed_hi,
        prefer_track_edge_us=dur_us if wall_hi == dur_us else None,
    )
    if hi_out <= lo_out:
        return (req_lo, max(req_lo + 1, req_hi))
    return (lo_out, hi_out)


def _extract_locks_and_hits(
    doc: RhythmGrammarDocument,
    doors: ActiveKernelDoors,
) -> tuple[L3HardLocks, tuple[int, ...], list[int]]:
    keep_locks = _merge_keep_locks(doc.l3HardLocks.keepLocks, doors.keepLocks)

    pin_by_us: dict[int, FreePinLock] = {int(p.atUs): p for p in doc.l3HardLocks.freePins}
    for raw_p in doors.freePins:
        at_us = int(raw_p["atUs"])
        bid = str(raw_p.get("beatId", f"fp_{at_us}"))
        pin_by_us[at_us] = FreePinLock(beatId=bid, atUs=at_us)

    soft_hits: set[int] = set()
    for raw_cb in doors.coarseBeats:
        if isinstance(raw_cb, (int, np.integer)):
            soft_hits.add(int(raw_cb))
            continue
        if not isinstance(raw_cb, dict) or "atUs" not in raw_cb:
            continue
        at_us = int(raw_cb["atUs"])
        intent_kind = str(raw_cb.get("intent", "observe") or "observe").strip().lower()
        if intent_kind in _HARD_PIN_INTENTS:
            bid = str(raw_cb.get("beatId", f"fp_{at_us}"))
            pin_by_us[at_us] = FreePinLock(beatId=bid, atUs=at_us)
        else:
            soft_hits.add(at_us)

    cue_by_us: dict[int, CueSnapLock] = {int(c.atUs): c for c in doc.l3HardLocks.cueSnaps}
    for raw_c in doors.cueSnaps:
        at_us = int(raw_c["atUs"])
        cue_by_us[at_us] = CueSnapLock(
            beatId=str(raw_c.get("beatId", f"cs_{at_us}")),
            atUs=at_us,
            role=str(raw_c.get("role", "transient")),
            soundId=str(raw_c["soundId"]) if raw_c.get("soundId") is not None else None,
        )

    ub_by_us: dict[int, UnbeatLock] = {int(u.atUs): u for u in doc.l3HardLocks.unbeatLocks}
    for raw_u in doors.unbeats:
        at_us = int(raw_u["atUs"])
        ub_by_us[at_us] = UnbeatLock(
            unbeatId=str(raw_u.get("unbeatId", f"ub_{at_us}")),
            atUs=at_us,
            hardRadiusUs=int(raw_u.get("hardRadiusUs", 35_000)),
        )

    clamped: set[int] = {int(x) for x in doc.l3HardLocks.clampedBoundariesUs}
    for raw_b in doors.clampedBoundaries:
        if isinstance(raw_b, dict) and "atUs" in raw_b:
            clamped.add(int(raw_b["atUs"]))
        elif isinstance(raw_b, (int, np.integer)):
            clamped.add(int(raw_b))

    hard_locks = L3HardLocks(
        keepLocks=keep_locks,
        freePins=[pin_by_us[t] for t in sorted(pin_by_us.keys())],
        cueSnaps=[cue_by_us[t] for t in sorted(cue_by_us.keys())],
        unbeatLocks=[ub_by_us[t] for t in sorted(ub_by_us.keys())],
        clampedBoundariesUs=sorted(clamped),
    )
    all_hint_times = sorted(soft_hits | set(pin_by_us.keys()) | set(cue_by_us.keys()))
    return hard_locks, tuple(sorted(soft_hits)), all_hint_times


def _pins_to_clock_seeds(
    pin_times_us: list[int],
    config: SolverV2Config,
) -> list[ClockHypothesis]:
    """Derive exact integer-division macro-beat clock seeds from explicit `FreePin`/`CueSnap` pairs."""
    if len(pin_times_us) < 2:
        return []
    seeds: list[ClockHypothesis] = []
    ordered = sorted(pin_times_us)
    for i in range(len(ordered) - 1):
        gap = ordered[i + 1] - ordered[i]
        if gap <= 0:
            continue
        for k_beats in range(1, 9):
            p_cand = int(round(float(gap) / float(k_beats)))
            if config.min_period_us <= p_cand <= config.max_period_us:
                p_s = float(p_cand) * 1e-6
                anchor_s = float(ordered[i]) * 1e-6
                seeds.append(
                    ClockHypothesis(
                        period_us=p_cand,
                        phase01=float(((anchor_s % p_s) / p_s) % 1.0),
                        anchor_us=ordered[i],
                        meter_numerator=4,
                        meter_denominator=4,
                        tatum_division=1,
                        joint_score=10.0 / float(k_beats),
                        source="explicit_pin_interval",
                    )
                )
    return seeds


@dataclass(frozen=True)
class StatelessIntentCompiler:
    """Stateless HITL intent compiler implementing `IntentCompiler`."""

    config: SolverV2Config = field(default_factory=SolverV2Config)

    def compile(
        self,
        doc: RhythmGrammarDocument,
        phi: PhiEvidence,
        doors: ActiveKernelDoors,
    ) -> CompiledIntent:
        """Compile `ActiveKernelDoors` into `CompiledIntent` with zero `C4` undo contamination."""
        hard_locks, soft_hits_us, all_hint_times = _extract_locks_and_hits(doc, doors)
        eff_scope_us = _compute_enclosing_section_scope(
            doc,
            phi,
            doors,
            hard_locks.keepLocks,
            all_hint_times,
        )

        comb = RationalTatumComb(config=self.config)
        unbeats_us = tuple(u.atUs for u in hard_locks.unbeatLocks)
        pin_times = sorted({p.atUs for p in hard_locks.freePins} | {c.atUs for c in hard_locks.cueSnaps})

        # Combine soft RhythmicHit observations and any explicit pins when inferring candidate clock modes
        combined_obs = tuple(sorted(set(soft_hits_us) | set(pin_times)))
        comb_seeds = list(
            comb.infer_clocks(
                phi,
                combined_obs,
                unbeats_us=unbeats_us,
                scope_us=eff_scope_us,
                top_k=self.config.top_k_l1_beam,
            )
        )
        for p_seed in _pins_to_clock_seeds(pin_times, self.config):
            if all(abs(p_seed.period_us - s.period_us) / max(s.period_us, 1) >= 0.02 for s in comb_seeds):
                comb_seeds.append(p_seed)

        # Build temporary doc view including door keepLocks for digital-clock extraction
        if doors.keepLocks and not doc.l3HardLocks.keepLocks:
            doc_view = RhythmGrammarDocument(
                durationUs=doc.durationUs,
                sampleRateHz=doc.sampleRateHz,
                l0Gauges=doc.l0Gauges,
                l1Timeline=doc.l1Timeline,
                l2MicroSpans=doc.l2MicroSpans,
                l3HardLocks=hard_locks,
            )
        else:
            doc_view = doc
        verified_periods = extract_verified_digital_clocks(doc_view)

        return CompiledIntent(
            effective_scope_us=eff_scope_us,
            clock_seeds=tuple(comb_seeds[: max(8, self.config.top_k_l1_beam + 2)]),
            verified_clock_periods_us=verified_periods,
            hard_locks=hard_locks,
            soft_rhythmic_hits_us=soft_hits_us,
        )
