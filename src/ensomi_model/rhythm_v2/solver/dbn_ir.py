# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Constraint extraction, multi-regime jump splitting, and `C5` IR splicing for `UnifiedSwitchingDBN`."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from ..contracts import ClockHypothesis, PhiEvidence
from ..intent import build_acoustic_comb_context, infer_meter_numerator
from ..intent.compiler import _extract_locks_and_hits
from ..ir import (
    MAX_UNFOLDED_PERIOD_US,
    MIN_UNFOLDED_PERIOD_US,
    ActiveKernelDoors,
    L3HardLocks,
    RhythmGrammarDocument,
)
from ..ir.render import _render_grammar_unchecked
from .rubato_fit import compress_beats_hermite_v1
from .skeleton_builder import (
    SegmentHypothesis,
    assemble_skeleton_document,
    prepare_base_and_free_intervals,
)

_JUMP_MATCH_TOL_S, _JUMP_RATIO_MIN, _STEP_RATIO_MIN = 0.045, 1.18, 1.45
_HERMITE_MAX_DEV_US: float = 3000.0


@dataclass(frozen=True)
class DBNConstraints:
    """Resolved hard/soft constraints for one `UnifiedSwitchingDBN.solve` scope."""

    lo_us: int
    hi_us: int
    break_ranges: tuple[tuple[int, int], ...]
    unbeats: tuple[tuple[int, int], ...]
    pins_by_us: tuple[tuple[int, str, str], ...]
    keep_spans: tuple[tuple[int, int, tuple[int, ...]], ...]
    soft_taps_us: tuple[int, ...]
    merged_hard_locks: L3HardLocks


@dataclass(frozen=True)
class DBNOffer:
    """Single decoded Switching-DBN macro trajectory and schema-valid IR document."""

    beats_us: list[int]
    break_ranges_us: list[tuple[int, int]]
    score: float
    median_bpm: float
    rubato_frac: float
    document: RhythmGrammarDocument


def extract_constraints(
    doc: RhythmGrammarDocument, doors: ActiveKernelDoors | None, phi: PhiEvidence
) -> DBNConstraints:
    """Resolve hard locks, `Keep` spans, explicit breaks, and soft taps inside `doors.scopeUs`."""
    phi_lo = max(0, int(round(phi.start_s * 1e6)))
    phi_hi = min(int(doc.durationUs), int(round((phi.start_s + phi.duration_s) * 1e6)))
    eff_doors = doors if doors is not None else ActiveKernelDoors(scopeUs=(phi_lo, phi_hi))
    has_sc = eff_doors.scopeUs[1] > eff_doors.scopeUs[0]
    lo_us = max(phi_lo, min(phi_hi, int(eff_doors.scopeUs[0]))) if has_sc else phi_lo
    hi_us = max(lo_us, max(phi_lo, min(phi_hi, int(eff_doors.scopeUs[1])))) if has_sc else phi_hi

    merged_locks, raw_taps, _ = _extract_locks_and_hits(doc, eff_doors)
    taps = tuple(t for t in raw_taps if lo_us <= t <= hi_us)
    brks = sorted(
        (max(lo_us, int(a)), min(hi_us, int(b)))
        for a, b in eff_doors.breakRanges
        if min(hi_us, int(b)) > max(lo_us, int(a))
    )
    ubs = [(int(u.atUs), int(u.hardRadiusUs)) for u in merged_locks.unbeatLocks if int(u.hardRadiusUs) > 0]

    pins_map: dict[int, tuple[str, str]] = {
        int(fp.atUs): (str(fp.beatId), "free_pin") for fp in merged_locks.freePins if lo_us <= int(fp.atUs) <= hi_us
    }
    for cs in merged_locks.cueSnaps:
        if lo_us <= int(cs.atUs) <= hi_us:
            pins_map[int(cs.atUs)] = (str(cs.beatId), "cue_snap")

    keeps: list[tuple[int, int, tuple[int, ...]]] = []
    rend = None
    for kl in merged_locks.keepLocks:
        if kl.validity != "valid" or "beats" not in kl.verifiedLayers:
            continue
        k0, k1 = max(lo_us, int(kl.rangeUs[0])), min(hi_us, int(kl.rangeUs[1]))
        if k1 <= k0:
            continue
        if kl.expectedBeatTimesUs is None and rend is None:
            rend = _render_grammar_unchecked(doc)
        src_b = kl.expectedBeatTimesUs if kl.expectedBeatTimesUs is not None else [b.atUs for b in rend.beats]  # type: ignore[union-attr]
        keeps.append((k0, k1, tuple(sorted(int(t) for t in src_b if k0 <= int(t) <= k1))))

    pins_tuple = tuple((t_u, pins_map[t_u][0], pins_map[t_u][1]) for t_u in sorted(pins_map))
    return DBNConstraints(lo_us, hi_us, tuple(brks), tuple(ubs), pins_tuple, tuple(sorted(keeps)), taps, merged_locks)


def _split_epoch_at_tempo_jumps(eb: list[int], jump_beats_s: set[float]) -> list[list[int]]:
    """Split a contiguous beat sequence at sustained Viterbi `STEADY` tempo jumps or `>= 1.45x` step shifts."""
    n = len(eb)
    if n < 7:
        return [eb]
    dts = np.diff(np.asarray(eb, dtype=np.float64))
    split_after: list[int] = []
    for j in range(3, n - 3):
        if split_after and (j - split_after[-1]) < 3:
            continue
        med_prev = float(np.median(dts[max(0, j - 3) : j]))
        med_next = float(np.median(dts[j : min(dts.shape[0], j + 3)]))
        ratio = max(med_next / max(med_prev, 1.0), med_prev / max(med_next, 1.0))
        near_jump = any(abs(eb[j] * 1e-6 - jb_s) <= _JUMP_MATCH_TOL_S for jb_s in jump_beats_s)
        if (near_jump and ratio >= _JUMP_RATIO_MIN) or ratio >= _STEP_RATIO_MIN:
            split_after.append(j)
    if not split_after:
        return [eb]
    sub_epochs: list[list[int]] = []
    start = 0
    for j in split_after:
        sub_epochs.append(eb[start : j + 1])
        start = j + 1
    sub_epochs.append(eb[start:])
    return [se for se in sub_epochs if se]


def _build_segments_for_free_interval(
    f_lo: int,
    f_hi: int,
    beats_us: list[int],
    brks_us: list[tuple[int, int]],
    jump_beats_s: set[float],
    locks_by_us: dict[int, tuple[str | None, str]],
    unbeats_us: tuple[tuple[int, int], ...],
    phi: PhiEvidence,
    comb_ctx: object | None = None,
) -> list[SegmentHypothesis]:
    iv_beats = sorted(b for b in beats_us if f_lo <= b <= f_hi)
    raw_epochs: list[list[int]] = []
    cur: list[int] = []
    for bt in iv_beats:
        has_brk = bool(cur) and any(b0 > cur[-1] and b1 < bt and (b1 - b0) >= 150_000 for b0, b1 in brks_us)
        out_bounds = bool(cur) and not (MIN_UNFOLDED_PERIOD_US <= (bt - cur[-1]) <= MAX_UNFOLDED_PERIOD_US)
        if cur and (out_bounds or has_brk):
            if len(cur) >= 2 or (len(cur) == 1 and cur[0] in locks_by_us):
                raw_epochs.extend(_split_epoch_at_tempo_jumps(cur, jump_beats_s))
            cur = [bt]
        else:
            cur.append(bt)
    if len(cur) >= 2 or (len(cur) == 1 and cur[0] in locks_by_us):
        raw_epochs.extend(_split_epoch_at_tempo_jumps(cur, jump_beats_s))
    if not raw_epochs:
        return [SegmentHypothesis(kind="break", start_us=f_lo, end_us=f_hi)]

    eff_comb = comb_ctx if comb_ctx is not None else build_acoustic_comb_context(phi, (f_lo, f_hi))
    segs: list[SegmentHypothesis] = []
    cursor = f_lo
    for ei, eb in enumerate(raw_epochs):
        ep_lo = max(cursor, eb[0])
        half_tail = (eb[-1] - eb[-2]) // 2 if len(eb) >= 2 else 250_000
        tail_ext = min(MAX_UNFOLDED_PERIOD_US // 2, max(1, half_tail))
        if ei + 1 < len(raw_epochs):
            nxt_b0 = raw_epochs[ei + 1][0]
            has_gap_brk = any(eb[-1] <= b0 < nxt_b0 and (b1 - b0) >= 150_000 for b0, b1 in brks_us)
            if not has_gap_brk and (nxt_b0 - eb[-1]) <= MAX_UNFOLDED_PERIOD_US:
                ep_hi = eb[-1] + max(1, min(50_000, (nxt_b0 - eb[-1]) // 3))
            else:
                ep_hi = min(f_hi, nxt_b0, eb[-1] + tail_ext)
        else:
            ep_hi = min(f_hi, eb[-1] + tail_ext)

        brk_cuts = [b0 for b0, _b1 in brks_us if eb[-1] < b0 < ep_hi]
        if brk_cuts:
            ep_hi = min(ep_hi, min(brk_cuts))
        if ep_hi <= ep_lo:
            ep_hi = min(f_hi, ep_lo + 1000)
        if ep_lo > cursor:
            segs.append(SegmentHypothesis(kind="break", start_us=cursor, end_us=ep_lo))
        if ep_hi <= ep_lo:
            continue

        eb_arr = np.asarray(eb, dtype=np.int64)
        kfs = compress_beats_hermite_v1(eb_arr, locks_by_us, unbeats_us, max_dev_us=_HERMITE_MAX_DEV_US)
        med_p = int(round(float(np.median(np.diff(eb_arr))))) if eb_arr.shape[0] >= 2 else 500_000
        med_p = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, med_p))
        m_num = infer_meter_numerator(eff_comb, float(med_p) * 1e-6)  # type: ignore[arg-type]
        clk = ClockHypothesis(period_us=med_p, phase01=0.0, anchor_us=int(eb[0]), meter_numerator=m_num, meter_denominator=4, source="switching_dbn")
        segs.append(SegmentHypothesis(kind="clock", start_us=ep_lo, end_us=ep_hi, clock=clk, keyframes=tuple(kfs), meter_num=m_num, meter_den=4))
        cursor = ep_hi

    if cursor < f_hi:
        segs.append(SegmentHypothesis(kind="break", start_us=cursor, end_us=f_hi))
    return segs


def build_ir_document(
    base_doc: RhythmGrammarDocument,
    beats_us: list[int],
    brks_us: list[tuple[int, int]],
    cons: DBNConstraints,
    phi: PhiEvidence,
    *,
    jump_beats_s: set[float] | None = None,
    variant_tag: str = "dbn0",
    prepared_and_ivs: tuple[RhythmGrammarDocument, list[tuple[int, int]]] | None = None,
    comb_by_iv: dict[tuple[int, int], object] | None = None,
) -> RhythmGrammarDocument:
    """Splice compressed multi-regime DBN segments into `base_doc` preserving `C5` exterior & `Keep` spans."""
    scope_us = (cons.lo_us, cons.hi_us)
    prepared, free_ivs = prepared_and_ivs or prepare_base_and_free_intervals(base_doc, scope_us, cons.merged_hard_locks)
    if not free_ivs:
        out_locked = copy.deepcopy(prepared)
        out_locked.l3HardLocks = copy.deepcopy(prepared.l3HardLocks)
        return out_locked

    locks_by_us: dict[int, tuple[str | None, str]] = {int(p_u): (pid, pk) for p_u, pid, pk in cons.pins_by_us}
    jumps = jump_beats_s if jump_beats_s is not None else set()
    segs_by_iv = [
        ((f_lo, f_hi), _build_segments_for_free_interval(f_lo, f_hi, beats_us, brks_us, jumps, locks_by_us, cons.unbeats, phi, (comb_by_iv or {}).get((f_lo, f_hi))))
        for f_lo, f_hi in free_ivs
    ]
    eff_locks = L3HardLocks(
        keepLocks=prepared.l3HardLocks.keepLocks,
        freePins=cons.merged_hard_locks.freePins,
        cueSnaps=cons.merged_hard_locks.cueSnaps,
        unbeatLocks=cons.merged_hard_locks.unbeatLocks,
        clampedBoundariesUs=cons.merged_hard_locks.clampedBoundariesUs,
    )
    assembled = assemble_skeleton_document(prepared, scope_us, segs_by_iv, eff_locks, variant_tag)
    if assembled is not None:
        return assembled
    brk_only = [((f_lo, f_hi), [SegmentHypothesis(kind="break", start_us=f_lo, end_us=f_hi)]) for f_lo, f_hi in free_ivs]
    fallback = assemble_skeleton_document(prepared, scope_us, brk_only, eff_locks, f"{variant_tag}_fb")
    return fallback if fallback is not None else copy.deepcopy(prepared)
