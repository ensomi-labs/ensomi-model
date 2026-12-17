# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stage-1 segment keyframe builders, C5 bounded-scope pre-splitter, and IR document splicer."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math

from ..contracts import ClockHypothesis
from ..ir import (
    MAX_UNFOLDED_PERIOD_US,
    MIN_UNFOLDED_PERIOD_US,
    L0EpochGauge,
    L1BeatKeyframe,
    L1BreakSpan,
    L1PulseEpoch,
    L1TimelineElement,
    L3HardLocks,
    L3KeepLock,
    MeterSpec,
    RhythmGrammarDocument,
    lock_keep_span,
    validate_ir,
)
from ..ir.render import _render_grammar_unchecked


@dataclass(frozen=True)
class SegmentHypothesis:
    """Decoded Stage-1 segment covering `[start_us, end_us]`."""

    kind: str  # "break" | "clock"
    start_us: int
    end_us: int
    clock: ClockHypothesis | None = None
    keyframes: tuple[L1BeatKeyframe, ...] = ()
    meter_num: int = 4
    meter_den: int = 4


def det_elem_id(prefix: str, lo_us: int, hi_us: int, tag: str) -> str:
    digest = hashlib.sha256(f"{prefix}|{lo_us}|{hi_us}|{tag}".encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def violates_unbeats(beat_us: int, hard_locks: L3HardLocks) -> bool:
    return any(
        ub.hardRadiusUs > 0 and abs(beat_us - int(ub.atUs)) < int(ub.hardRadiusUs)
        for ub in hard_locks.unbeatLocks
    )


def build_clock_keyframes_for_segment(
    clock: ClockHypothesis,
    seg_lo_us: int,
    seg_hi_us: int,
    hard_locks: L3HardLocks,
) -> list[L1BeatKeyframe] | None:
    """Build lock-satisfying `L1BeatKeyframe`s for `clock` over `[seg_lo_us, seg_hi_us]` (None if infeasible)."""
    p_us = int(clock.period_us)
    pins: list[tuple[int, str, str]] = []
    for fp in hard_locks.freePins:
        if seg_lo_us <= int(fp.atUs) <= seg_hi_us:
            pins.append((int(fp.atUs), str(fp.beatId), "free_pin"))
    for cs in hard_locks.cueSnaps:
        if seg_lo_us <= int(cs.atUs) <= seg_hi_us:
            pins.append((int(cs.atUs), str(cs.beatId), "cue_snap"))
    pins.sort(key=lambda x: x[0])

    if not pins:
        k_first = int(math.ceil((seg_lo_us - int(clock.anchor_us)) / float(p_us)))
        t_first = int(clock.anchor_us) + k_first * p_us
        if t_first > seg_hi_us:
            t_first = max(seg_lo_us, min(seg_hi_us, (seg_lo_us + seg_hi_us) // 2))
        n_beats = max(0, (seg_hi_us - t_first) // p_us)
        t_last = t_first + n_beats * p_us
        for q_chk in range(n_beats + 1):
            if violates_unbeats(t_first + q_chk * p_us, hard_locks):
                return None
        if n_beats == 0:
            return [L1BeatKeyframe(qRef=0, atUs=t_first, interpToNext="linear", downbeat=True)]
        return [
            L1BeatKeyframe(qRef=0, atUs=t_first, interpToNext="linear", downbeat=True),
            L1BeatKeyframe(qRef=n_beats, atUs=t_last, interpToNext="linear"),
        ]

    kfs: list[L1BeatKeyframe] = []
    p0_t, p0_id, p0_kind = pins[0]
    n_lead = max(0, (p0_t - seg_lo_us) // p_us)
    q_cursor = 0
    if n_lead >= 1:
        t_head = p0_t - n_lead * p_us
        if not violates_unbeats(t_head, hard_locks):
            kfs.append(L1BeatKeyframe(qRef=0, atUs=t_head, interpToNext="linear", downbeat=True))
            q_cursor = n_lead

    kfs.append(L1BeatKeyframe(qRef=q_cursor, atUs=p0_t, interpToNext="linear", pinnedBeatId=p0_id, lockKind=p0_kind))
    for idx in range(1, len(pins)):
        pt, pid, pkind = pins[idx]
        dt = pt - kfs[-1].atUs
        if dt <= 0:
            continue
        dq = max(1, int(round(float(dt) / float(p_us))))
        mean_p = float(dt) / float(dq)
        if not (MIN_UNFOLDED_PERIOD_US <= mean_p <= MAX_UNFOLDED_PERIOD_US):
            return None
        q_cursor += dq
        kfs.append(L1BeatKeyframe(qRef=q_cursor, atUs=pt, interpToNext="linear", pinnedBeatId=pid, lockKind=pkind))

    n_tail = max(0, (seg_hi_us - kfs[-1].atUs) // p_us)
    if n_tail >= 1:
        t_end = kfs[-1].atUs + n_tail * p_us
        if not violates_unbeats(t_end, hard_locks):
            kfs.append(L1BeatKeyframe(qRef=q_cursor + n_tail, atUs=t_end, interpToNext="linear"))

    for ki in range(len(kfs) - 1):
        ka, kb = kfs[ki], kfs[ki + 1]
        dq_i = kb.qRef - ka.qRef
        for step in range(dq_i + 1):
            t_chk = int(round(ka.atUs + (kb.atUs - ka.atUs) * (float(step) / float(dq_i))))
            if violates_unbeats(t_chk, hard_locks):
                return None
    return kfs


def _presplit_straddling_scope_epochs(
    prepared: RhythmGrammarDocument,
    lo_us: int,
    hi_us: int,
) -> RhythmGrammarDocument:
    """Split unlocked `L1PulseEpoch`s straddling `(lo_us, hi_us)` so exterior spans stay `0 us` invariant."""
    real_keeps = copy.deepcopy(prepared.l3HardLocks.keepLocks)
    tmp_ids: set[str] = set()
    if lo_us > 1:
        for el in list(prepared.l1Timeline):
            if isinstance(el, L1PulseEpoch) and el.lockedByKeepSpanId is None and el.rangeUs[0] + 1 < lo_us < el.rangeUs[1] - 1:
                tid = f"__c5_pre_{el.id}"
                tmp_ids.add(tid)
                locked = lock_keep_span(prepared, el.rangeUs[0], lo_us - 1, verified_layers=("beats", "micro"), keep_id=tid)
                assert isinstance(locked, RhythmGrammarDocument)
                prepared = locked
    if hi_us + 1 < prepared.durationUs:
        for el in list(prepared.l1Timeline):
            if isinstance(el, L1PulseEpoch) and el.lockedByKeepSpanId is None and el.rangeUs[0] + 1 < hi_us < el.rangeUs[1] - 1:
                tid = f"__c5_post_{el.id}"
                tmp_ids.add(tid)
                locked = lock_keep_span(prepared, hi_us + 1, el.rangeUs[1], verified_layers=("beats", "micro"), keep_id=tid)
                assert isinstance(locked, RhythmGrammarDocument)
                prepared = locked
    if tmp_ids:
        prepared.l3HardLocks.keepLocks = real_keeps
        for el in prepared.l1Timeline:
            if el.lockedByKeepSpanId in tmp_ids:
                el.lockedByKeepSpanId = None
                if isinstance(el, L1PulseEpoch):
                    for kf in el.keyframes:
                        if kf.lockKind in ("keep_boundary", "keep_interior"):
                            kf.lockKind = "none"
                elif hasattr(el, "lockKind") and el.lockKind == "keep_interior":
                    el.lockKind = "none"
    return prepared


def _materialize_synthetic_keep_epoch(prepared: RhythmGrammarDocument, kl: L3KeepLock) -> None:
    """Splice an exact linear `L1PulseEpoch` for synthetic `expectedBeatTimesUs` Keep fixtures before `lock_keep_span`."""
    k0, k1 = int(kl.rangeUs[0]), int(kl.rangeUs[1])
    exp_b = sorted(int(t) for t in (kl.expectedBeatTimesUs or ()) if k0 <= int(t) <= k1)
    if not exp_b:
        return
    cur_b = sorted(b.atUs for b in _render_grammar_unchecked(prepared).beats if k0 <= b.atUs <= k1)
    if cur_b == exp_b:
        return
    new_tl: list[L1TimelineElement] = []
    for el in prepared.l1Timeline:
        if isinstance(el, L1BreakSpan) and el.lockedByKeepSpanId is None and not (el.rangeUs[1] <= k0 or el.rangeUs[0] >= k1):
            if el.rangeUs[0] < k0:
                new_tl.append(L1BreakSpan(id=det_elem_id("brk_kl", el.rangeUs[0], k0, kl.id), rangeUs=(el.rangeUs[0], k0)))
            if el.rangeUs[1] > k1:
                new_tl.append(L1BreakSpan(id=det_elem_id("brk_kr", k1, el.rangeUs[1], kl.id), rangeUs=(k1, el.rangeUs[1])))
        elif isinstance(el, L1PulseEpoch) and el.lockedByKeepSpanId is None and el.rangeUs[0] >= k0 and el.rangeUs[1] <= k1:
            continue
        else:
            new_tl.append(el)
    eid = det_elem_id("ep_keep", k0, k1, kl.id)
    kfs = [L1BeatKeyframe(qRef=idx, atUs=bt, interpToNext="linear", downbeat=(idx == 0)) for idx, bt in enumerate(exp_b)]
    p_est = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, (exp_b[-1] - exp_b[0]) // max(1, len(exp_b) - 1) if len(exp_b) >= 2 else 500_000))
    new_tl.append(L1PulseEpoch(id=eid, rangeUs=(k0, k1), keyframes=kfs, headBeatSpanUs=p_est, tailBeatSpanUs=p_est))
    new_tl.sort(key=lambda el: (el.atUs, el.atUs) if hasattr(el, "atUs") else el.rangeUs)
    prepared.l1Timeline = new_tl
    prepared.l0Gauges[eid] = L0EpochGauge(epochId=eid, meter=MeterSpec(4, 4), downbeatModQ=0)


def prepare_base_and_free_intervals(
    base_doc: RhythmGrammarDocument,
    scope_us: tuple[int, int],
    hard_locks: L3HardLocks,
) -> tuple[RhythmGrammarDocument, list[tuple[int, int]]]:
    """Materialize any unsplit or layer-updated `Keep` spans on `base_doc` and compute editable intervals in `scope_us`."""
    prepared = copy.deepcopy(base_doc)
    locked_ids_in_tl = {el.lockedByKeepSpanId for el in prepared.l1Timeline if el.lockedByKeepSpanId is not None}
    unmaterialized_ids = {kl.id for kl in prepared.l3HardLocks.keepLocks if kl.id not in locked_ids_in_tl}
    if unmaterialized_ids:
        prepared.l3HardLocks.keepLocks = [kl for kl in prepared.l3HardLocks.keepLocks if kl.id not in unmaterialized_ids]

    existing_keep_specs = {(kl.rangeUs, tuple(kl.verifiedLayers)) for kl in prepared.l3HardLocks.keepLocks}
    for kl in hard_locks.keepLocks:
        spec = (kl.rangeUs, tuple(kl.verifiedLayers))
        if kl.validity == "valid" and (spec not in existing_keep_specs or kl.id in unmaterialized_ids):
            if "beats" in kl.verifiedLayers and kl.expectedBeatTimesUs:
                _materialize_synthetic_keep_epoch(prepared, kl)
            locked = lock_keep_span(
                prepared, kl.rangeUs[0], kl.rangeUs[1], verified_layers=kl.verifiedLayers, stage=kl.stage, keep_id=kl.id
            )
            assert isinstance(locked, RhythmGrammarDocument)
            prepared = locked
            existing_keep_specs = {(k.rangeUs, tuple(k.verifiedLayers)) for k in prepared.l3HardLocks.keepLocks}

    lo_us, hi_us = scope_us
    prepared = _presplit_straddling_scope_epochs(prepared, lo_us, hi_us)
    protected = sorted(
        (int(kl.rangeUs[0]), int(kl.rangeUs[1]))
        for kl in prepared.l3HardLocks.keepLocks
        if kl.validity == "valid" and kl.rangeUs[1] > lo_us and kl.rangeUs[0] < hi_us
    )
    merged_prot: list[tuple[int, int]] = []
    for p0, p1 in protected:
        c0, c1 = max(lo_us, p0), min(hi_us, p1)
        if merged_prot and c0 <= merged_prot[-1][1] + 1:
            merged_prot[-1] = (merged_prot[-1][0], max(merged_prot[-1][1], c1))
        else:
            merged_prot.append((c0, c1))

    free_ivs: list[tuple[int, int]] = []
    cur = lo_us
    for p0, p1 in merged_prot:
        if p0 - 1 > cur + 100_000:
            free_ivs.append((cur, p0 - 1))
        cur = p1 + 1
    if hi_us > cur + 100_000:
        free_ivs.append((cur, hi_us))
    return prepared, free_ivs


def assemble_skeleton_document(
    prepared_base: RhythmGrammarDocument,
    scope_us: tuple[int, int],
    segments_by_free_iv: list[tuple[tuple[int, int], list[SegmentHypothesis]]],
    hard_locks: L3HardLocks,
    variant_tag: str,
    *,
    validate: bool = True,
) -> RhythmGrammarDocument | None:
    """Splice decoded Stage-1 segments into `prepared_base` preserving exterior & `Keep` spans to `0 us`."""
    lo_us, hi_us = scope_us
    doc = copy.deepcopy(prepared_base)
    doc.l3HardLocks = L3HardLocks(
        keepLocks=copy.deepcopy(prepared_base.l3HardLocks.keepLocks),
        freePins=copy.deepcopy(hard_locks.freePins),
        cueSnaps=copy.deepcopy(hard_locks.cueSnaps),
        unbeatLocks=copy.deepcopy(hard_locks.unbeatLocks),
        clampedBoundariesUs=list(hard_locks.clampedBoundariesUs),
    )

    preserved_tl: list[L1TimelineElement] = []
    preserved_ep_ids: set[str] = set()
    for el in doc.l1Timeline:
        if isinstance(el, (L1BreakSpan, L1PulseEpoch)):
            r0, r1 = el.rangeUs
            if el.lockedByKeepSpanId is not None or r1 <= lo_us or r0 >= hi_us:
                preserved_tl.append(copy.deepcopy(el))
                if isinstance(el, L1PulseEpoch):
                    preserved_ep_ids.add(el.id)
            else:
                if r0 < lo_us:
                    preserved_tl.append(L1BreakSpan(id=det_elem_id("brk_pre", r0, lo_us, variant_tag), rangeUs=(r0, lo_us)))
                if r1 > hi_us:
                    preserved_tl.append(L1BreakSpan(id=det_elem_id("brk_post", hi_us, r1, variant_tag), rangeUs=(hi_us, r1)))
        elif el.lockedByKeepSpanId is not None or el.atUs < lo_us or el.atUs > hi_us:
            preserved_tl.append(copy.deepcopy(el))

    new_gauges = {eid: copy.deepcopy(g) for eid, g in doc.l0Gauges.items() if eid in preserved_ep_ids}
    new_ms = [copy.deepcopy(ms) for ms in doc.l2MicroSpans if ms.epochId in preserved_ep_ids]

    emitted_els: list[L1TimelineElement] = []
    for (_f_lo, _f_hi), segs in segments_by_free_iv:
        for s_idx, seg in enumerate(segs):
            if seg.end_us <= seg.start_us:
                continue
            if seg.kind == "break":
                emitted_els.append(
                    L1BreakSpan(id=det_elem_id("brk", seg.start_us, seg.end_us, f"{variant_tag}_{s_idx}"), rangeUs=(seg.start_us, seg.end_us))
                )
            else:
                eid = det_elem_id("ep", seg.start_us, seg.end_us, f"{variant_tag}_{s_idx}")
                p_tail = int(seg.clock.period_us) if seg.clock is not None else 500_000
                if len(seg.keyframes) >= 2:
                    ka, kb = seg.keyframes[-2], seg.keyframes[-1]
                    if ka.pinnedNextLeftSlopeUsPerBeat is not None:
                        p_tail = int(round(float(ka.pinnedNextLeftSlopeUsPerBeat)))
                    else:
                        p_tail = int(round(float(kb.atUs - ka.atUs) / float(max(1, kb.qRef - ka.qRef))))
                p_tail = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, p_tail))

                p_head = p_tail
                if len(seg.keyframes) >= 2:
                    k0, k1 = seg.keyframes[0], seg.keyframes[1]
                    if k0.pinnedRightSlopeUsPerBeat is not None:
                        p_head = int(round(float(k0.pinnedRightSlopeUsPerBeat)))
                    else:
                        p_head = int(round(float(k1.atUs - k0.atUs) / float(max(1, k1.qRef - k0.qRef))))
                p_head = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, p_head))

                junc = (
                    "song_start"
                    if seg.start_us == 0
                    else ("post_break" if (s_idx > 0 and segs[s_idx - 1].kind == "break") else "phase_reset")
                )
                emitted_els.append(
                    L1PulseEpoch(
                        id=eid,
                        rangeUs=(seg.start_us, seg.end_us),
                        junctionFromPrev=junc,
                        keyframes=copy.deepcopy(list(seg.keyframes)),
                        tailBeatSpanUs=p_tail,
                        headBeatSpanUs=p_head,
                    )
                )
                new_gauges[eid] = L0EpochGauge(
                    epochId=eid,
                    meter=MeterSpec(numerator=seg.meter_num, denominator=seg.meter_den),
                    downbeatModQ=int(seg.keyframes[0].qRef % max(1, seg.meter_num)) if seg.keyframes else 0,
                )

    all_els = sorted(preserved_tl + emitted_els, key=lambda el: (el.atUs, el.atUs) if hasattr(el, "atUs") else el.rangeUs)
    doc.l1Timeline = all_els
    doc.l0Gauges = new_gauges
    doc.l2MicroSpans = new_ms
    doc.l3ObservationMasks = [m for m in doc.l3ObservationMasks if m.epochId in preserved_ep_ids]
    return (None if validate_ir(doc) else doc) if validate else doc
