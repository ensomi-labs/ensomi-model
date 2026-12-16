# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Exact Keep Span Locking (0 us drift, 0 keyframe shattering, 0 exterior over-lock)."""

from __future__ import annotations

import copy
from fractions import Fraction
import math
from typing import Any

from .canonicalize import (
    _canonicalize_epoch_to_identity_gauge,
    _intersect_clip_range,
    _reconcile_micro_span_to_reference,
    _resolve_split_bridges,
    _restrict_epoch_keyframes,
)
from .curve import _compute_epoch_pchip_params, _eval_epoch_ref_curve, _exact_linear_eval
from .invariants import check_invariants
from .render import _render_grammar_unchecked, render_grammar
from .serialization import L3KeepLock, RenderedGrammar, RhythmGrammarDocument
from .types import (
    MAX_UNFOLDED_PERIOD_US,
    MIN_UNFOLDED_PERIOD_US,
    VALID_STAGES,
    VALID_VERIFIED_LAYERS,
    IRValidationError,
    L0EpochGauge,
    L1BeatKeyframe,
    L1BreakSpan,
    L1PulseEpoch,
    L1StandaloneBeat,
    L1TimelineElement,
    L2MicroSpan,
    MicroOverride,
    Rational,
    _bounded_micro_id,
    _bounded_split_id,
    _floor_half_up,
)


def _split_break_span_for_keep(
    el: L1BreakSpan,
    lo: int,
    hi: int,
    kid: str,
    new_timeline: list[L1TimelineElement],
) -> None:
    if el.rangeUs[1] <= lo or el.rangeUs[0] >= hi or el.lockedByKeepSpanId is not None:
        new_timeline.append(el)
        return
    b_lo, b_hi = el.rangeUs
    if b_lo < lo:
        new_timeline.append(
            L1BreakSpan(id=_bounded_split_id(el.id, "pre", b_lo, lo, kid), rangeUs=(b_lo, lo), label=el.label)
        )
    keep_b_lo, keep_b_hi = max(b_lo, lo), min(b_hi, hi)
    if keep_b_lo < keep_b_hi:
        new_timeline.append(
            L1BreakSpan(
                id=_bounded_split_id(el.id, "kp", keep_b_lo, keep_b_hi, kid),
                rangeUs=(keep_b_lo, keep_b_hi),
                lockedByKeepSpanId=kid,
                label=el.label,
            )
        )
    if hi < b_hi:
        new_timeline.append(
            L1BreakSpan(id=_bounded_split_id(el.id, "post", hi, b_hi, kid), rangeUs=(hi, b_hi), label=el.label)
        )


def _reconcile_micro_span_with_eject(
    ep: L1PulseEpoch,
    gauge: L0EpochGauge,
    ms: L2MicroSpan,
    ref_events_by_q: dict[Rational, int],
    clip_range: tuple[int, int],
    duration_us: int,
    sr: int,
) -> None:
    """Reconcile in-clip micro events to `ref_events_by_q` (0 us) and eject unreferenced phantom events."""
    c_lo, c_hi = clip_range
    wide_dur = max(duration_us, ep.rangeUs[1])
    ep_wide = copy.deepcopy(ep)
    ep_wide.rangeUs = (0, wide_dur)
    ms_wide = copy.deepcopy(ms)
    ms_wide.clipRangeUs = None
    tmp_doc = RhythmGrammarDocument(
        durationUs=wide_dur,
        sampleRateHz=sr,
        l0Gauges={ep_wide.id: copy.deepcopy(gauge)},
        l1Timeline=[ep_wide],
        l2MicroSpans=[ms_wide],
    )
    tmp_rend = _render_grammar_unchecked(tmp_doc)
    kf_active_qs = {Rational(kf.qRef, 1) * gauge.scale_ratio + gauge.phaseOffset for kf in ep.keyframes}
    existing_ov = {ms.qStart + ov.qOffset: ov for ov in ms.microOverrides}
    eject_us = (c_lo - 10_000) if c_lo >= 10_000 else (c_hi + 10_000)
    seen_qs: set[tuple[int, int]] = set()
    for tm in tmp_rend.microEvents:
        qr = tm.qRational
        q_key = (qr.num, qr.den)
        if q_key in seen_qs:
            continue
        seen_qs.add(q_key)
        in_clip = c_lo <= int(tm.atUs) <= c_hi
        ref_at = ref_events_by_q.get(qr)
        if ref_at is not None:
            target_at: int | None = int(ref_at) if ((c_lo <= ref_at <= c_hi) or in_clip) else None
        else:
            target_at = eject_us if in_clip else None
        if target_at is not None and not qr.is_integer() and qr not in kf_active_qs and (ms.qStart <= qr < ms.qEnd):
            diff = target_at - int(tm.atUs)
            if diff != 0:
                if qr in existing_ov:
                    existing_ov[qr].deltaUs += diff
                else:
                    ov_new = MicroOverride(qOffset=qr - ms.qStart, deltaUs=diff)
                    ms.microOverrides.append(ov_new)
                    existing_ov[qr] = ov_new
    ms.microOverrides = [ov for ov in ms.microOverrides if ov.deltaUs != 0]


_CARRIER_PRIME_PHASES: tuple[tuple[int, int], ...] = ((50, 101), (51, 103), (53, 107), (54, 109), (56, 113))
_MAX_CARRIER_SPAN_US: int = 2_300_000


def _split_wide_carrier_ranges(seg_lo: int, seg_hi: int) -> list[tuple[int, int]]:
    """Recursively halve ranges wider than `_MAX_CARRIER_SPAN_US` so 0-beat carriers never clamp `span_ref`."""
    if seg_hi - seg_lo <= _MAX_CARRIER_SPAN_US:
        return [(seg_lo, seg_hi)]
    mid = (seg_lo + seg_hi) // 2
    return _split_wide_carrier_ranges(seg_lo, mid) + _split_wide_carrier_ranges(mid + 1, seg_hi)


def _choose_carrier_phase(q_floor: int, seg_micros: list[Any], attached_ms: list[L2MicroSpan]) -> Rational:
    """Pick a prime-denominator phase offset disjoint from all attached micro grids (never power-of-2)."""
    used_dens: set[int] = {int(m.qRational.den) for m in seg_micros}
    for ms in attached_ms:
        used_dens.update(int(d) for d in ms.divisions)
        if ms.grouping is not None:
            used_dens.add(int(ms.grouping.baseDivision))
        for st in ms.spanTuplets:
            used_dens.add(int(st.count))
            used_dens.add(int(st.span_beats_rational.den))
    for p_num, p_den in _CARRIER_PRIME_PHASES:
        if not any(d > 0 and d % p_den == 0 for d in used_dens):
            cand = Rational(p_num, p_den)
            if not any(m.qRational == Rational(q_floor * p_den + p_num, p_den) for m in seg_micros):
                return cand
    return Rational(50, 101)


def _make_zero_beat_carrier(
    ep_id_orig: str,
    ep: L1PulseEpoch,
    ep_gauge: L0EpochGauge,
    seg_lo: int,
    seg_hi: int,
    seg_micros: list[Any],
    attached_ms: list[L2MicroSpan],
    role_tag: str,
    kid: str,
    junc: str,
    locked_kid: str | None,
    q_floor_fallback: int | None = None,
) -> tuple[L1PulseEpoch, L0EpochGauge]:
    carrier_id = _bounded_split_id(ep_id_orig, role_tag, seg_lo, seg_hi, kid)
    q_floor = (
        min(m.qRational.num // m.qRational.den for m in seg_micros)
        if seg_micros
        else (q_floor_fallback if q_floor_fallback is not None else ep.keyframes[0].qRef)
    )
    mid_us = (seg_lo + seg_hi) // 2
    half_span = (seg_hi - seg_lo) / 2.0
    phase = _choose_carrier_phase(q_floor, seg_micros, attached_ms)
    min_gap_frac = min(phase.num, phase.den - phase.num) / float(phase.den)
    span_ref = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, int(math.ceil((half_span + 10_000.0) / min_gap_frac))))
    ep_c = L1PulseEpoch(
        id=carrier_id, rangeUs=(seg_lo, seg_hi), regime=ep.regime, junctionFromPrev=junc,
        keyframes=[L1BeatKeyframe(qRef=q_floor, atUs=mid_us, lockKind=("keep_interior" if locked_kid else "none"))],
        tailBeatSpanUs=span_ref, headBeatSpanUs=span_ref, lockedByKeepSpanId=locked_kid, label=ep.label,
    )
    g_c = L0EpochGauge(
        epochId=carrier_id, scaleNum=1, scaleDen=1, phaseOffset=phase,
        meter=copy.deepcopy(ep_gauge.meter), downbeatModQ=ep_gauge.downbeatModQ,
    )
    return ep_c, g_c


def _build_zero_beat_gap_entries(
    before_rendered: RenderedGrammar,
    ep_id_orig: str,
    ep: L1PulseEpoch,
    ep_gauge: L0EpochGauge,
    attached_ms: list[L2MicroSpan],
    gap_lo: int,
    gap_hi: int,
    side: str,
    kid: str,
    junc_first: str,
    emit_break_if_empty: bool,
) -> list[tuple[str, L1TimelineElement, L0EpochGauge | None]]:
    """Preserve real micro events in an unlocked 0-beat gap via <=2.3s carrier epoch(s), else optional BreakSpan."""
    gap_micros = [m for m in before_rendered.microEvents if m.epochId == ep_id_orig and gap_lo <= m.atUs <= gap_hi]
    if not gap_micros:
        if not emit_break_if_empty:
            return []
        b_tag = "preb" if side == "left" else "postb"
        return [("break", L1BreakSpan(id=_bounded_split_id(ep_id_orig, b_tag, gap_lo, gap_hi, kid), rangeUs=(gap_lo, gap_hi)), None)]
    q_fallback = min(m.qRational.num // m.qRational.den for m in gap_micros)
    entries: list[tuple[str, L1TimelineElement, L0EpochGauge | None]] = []
    for sub_idx, (c_lo, c_hi) in enumerate(_split_wide_carrier_ranges(gap_lo, gap_hi)):
        sub_micros = [m for m in gap_micros if c_lo <= m.atUs <= c_hi]
        c_junc = junc_first if sub_idx == 0 else "phase_reset"
        tag = f"{side[0]}z" if sub_idx == 0 else f"{side[0]}z{sub_idx}"
        ep_c, g_c = _make_zero_beat_carrier(
            ep_id_orig, ep, ep_gauge, c_lo, c_hi, sub_micros, attached_ms, tag, kid, c_junc, None, q_fallback
        )
        entries.append((f"{side}_zero", ep_c, g_c))
    return entries


def _attach_split_entries(
    doc: RhythmGrammarDocument,
    before_rendered: RenderedGrammar,
    ep_id_orig: str,
    entries: list[tuple[str, L1TimelineElement, L0EpochGauge | None]],
    keep_range: tuple[int, int],
    attached_ms: list[L2MicroSpan],
    new_timeline: list[L1TimelineElement],
    new_gauges: dict[str, L0EpochGauge],
    new_micro_spans: list[L2MicroSpan],
) -> list[L2MicroSpan]:
    new_gauges.pop(ep_id_orig, None)
    out_ms = [ms for ms in new_micro_spans if ms.epochId != ep_id_orig]
    ref_by_ms_id: dict[str, dict[Rational, int]] = {}
    for m in before_rendered.microEvents:
        if m.epochId == ep_id_orig:
            ref_by_ms_id.setdefault(m.microSpanId, {})[m.qRational] = int(m.atUs)

    for role, el_sub, g_sub in entries:
        new_timeline.append(el_sub)
        if not isinstance(el_sub, L1PulseEpoch) or g_sub is None:
            continue
        new_gauges[el_sub.id] = g_sub
        is_zero_carrier = role in ("left_zero", "right_zero", "keep_zero")
        if role == "left":
            target_clip = (el_sub.rangeUs[0], keep_range[0] - 1)
        elif role == "right":
            target_clip = (keep_range[1] + 1, el_sub.rangeUs[1])
        else:
            target_clip = (el_sub.rangeUs[0], el_sub.rangeUs[1])

        for ms_idx, ms in enumerate(attached_ms):
            eff_clip = _intersect_clip_range(ms.clipRangeUs, target_clip)
            if eff_clip[0] > eff_clip[1]:
                continue
            ref_all_ms = ref_by_ms_id.get(ms.id, {})
            if is_zero_carrier and not any(eff_clip[0] <= t <= eff_clip[1] for t in ref_all_ms.values()):
                continue
            ms_copy = copy.deepcopy(ms)
            ms_copy.id = _bounded_micro_id(el_sub.id, ms.id, ms.qStart, ms.qEnd, ms.divisions, f"{role}_{ms_idx}")
            ms_copy.epochId = el_sub.id
            _reconcile_micro_span_with_eject(
                el_sub, g_sub, ms_copy, ref_all_ms, eff_clip, doc.durationUs, doc.sampleRateHz
            )
            ms_copy.clipRangeUs = eff_clip
            out_ms.append(ms_copy)
    return out_ms


def _build_zero_beat_sub_epochs(
    before_rendered: RenderedGrammar,
    ep_id_orig: str,
    ep: L1PulseEpoch,
    ep_gauge: L0EpochGauge,
    attached_ms: list[L2MicroSpan],
    orig_pchip: dict[int, tuple[float, float, float, float]],
    beat_t_by_q: dict[int, int],
    ep_lo: int,
    ep_hi: int,
    kid: str,
) -> tuple[list[tuple[str, L1TimelineElement, L0EpochGauge | None]], tuple[int, int]]:
    q_first, q_last = ep.keyframes[0].qRef, ep.keyframes[-1].qRef
    hold_by_q = {kf.qRef: int(kf.holdUs) for kf in ep.keyframes if int(kf.holdUs) > 0}
    left_qs_0 = sorted(q for q, tu in beat_t_by_q.items() if tu < ep_lo)
    right_qs_0 = sorted(q for q, tu in beat_t_by_q.items() if tu > ep_hi)
    entries: list[tuple[str, L1TimelineElement, L0EpochGauge | None]] = []

    if left_qs_0 and ep.rangeUs[0] < ep_lo - 1:
        left_id_0 = _bounded_split_id(ep_id_orig, "pre", ep.rangeUs[0], ep_lo - 1, kid)
        q_ll = left_qs_0[-1]
        kfs_l0 = _restrict_epoch_keyframes(ep, orig_pchip, q_first, q_ll, freeze_slopes_and_locks=False)
        next_ref_t = beat_t_by_q[right_qs_0[0]] if right_qs_0 else (beat_t_by_q[q_ll] + (ep.tailBeatSpanUs or 500_000))
        tail_l0 = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, next_ref_t - beat_t_by_q[q_ll] - kfs_l0[-1].holdUs))
        hb_l0, tb_l0 = _resolve_split_bridges(ep, orig_pchip, kfs_l0, need_head=(ep.headBridgeSpan is not None), need_tail=True)
        ep_l0 = L1PulseEpoch(
            id=left_id_0, rangeUs=(ep.rangeUs[0], ep_lo - 1), regime=ep.regime, junctionFromPrev=ep.junctionFromPrev,
            keyframes=kfs_l0, tailBeatSpanUs=tail_l0, headBeatSpanUs=ep.headBeatSpanUs,
            headBridgeSpan=hb_l0, tailBridgeSpan=tb_l0, label=ep.label,
        )
        entries.append(("left", ep_l0, L0EpochGauge(epochId=left_id_0, meter=copy.deepcopy(ep_gauge.meter), downbeatModQ=ep_gauge.downbeatModQ)))
    elif (not left_qs_0) and ep.rangeUs[0] < ep_lo - 1:
        entries.extend(_build_zero_beat_gap_entries(before_rendered, ep_id_orig, ep, ep_gauge, attached_ms, ep.rangeUs[0], ep_lo - 1, "left", kid, ep.junctionFromPrev, False))

    keep_micros = [m for m in before_rendered.microEvents if m.epochId == ep_id_orig and ep_lo <= m.atUs <= ep_hi]
    q_keep_fallback = min(m.qRational.num // m.qRational.den for m in keep_micros) if keep_micros else (left_qs_0[-1] if left_qs_0 else q_first)
    for k_idx, (k_lo, k_hi) in enumerate(_split_wide_carrier_ranges(ep_lo, ep_hi)):
        sub_km = [m for m in keep_micros if k_lo <= m.atUs <= k_hi]
        junc_k = (
            "post_break"
            if (k_idx == 0 and entries and isinstance(entries[-1][1], L1BreakSpan))
            else (ep.junctionFromPrev if (k_idx == 0 and not entries) else "phase_reset")
        )
        k_tag = "kp" if k_idx == 0 else f"kp{k_idx}"
        ep_k, g_k = _make_zero_beat_carrier(
            ep_id_orig, ep, ep_gauge, k_lo, k_hi, sub_km, attached_ms, k_tag, kid, junc_k, kid, q_keep_fallback
        )
        entries.append(("keep_zero", ep_k, g_k))

    if right_qs_0 and ep_hi + 1 < ep.rangeUs[1]:
        right_id_0 = _bounded_split_id(ep_id_orig, "post", ep_hi + 1, ep.rangeUs[1], kid)
        q_rf = right_qs_0[0]
        kfs_r0 = _restrict_epoch_keyframes(ep, orig_pchip, q_rf, q_last, freeze_slopes_and_locks=False)
        prev_held = bool(left_qs_0) and hold_by_q.get(q_rf - 1, 0) > 0
        prev_ref_t = (
            beat_t_by_q[left_qs_0[-1]]
            if left_qs_0
            else (beat_t_by_q[q_rf] - (ep.headBeatSpanUs or ep.tailBeatSpanUs or 500_000))
        )
        span_r0 = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, beat_t_by_q[q_rf] - prev_ref_t - hold_by_q.get(q_rf - 1, 0)))
        head_r0 = None if prev_held else span_r0
        tail_r0 = span_r0 if (len(kfs_r0) == 1 and ep.tailBeatSpanUs is None) else ep.tailBeatSpanUs
        hb_r0, tb_r0 = _resolve_split_bridges(ep, orig_pchip, kfs_r0, need_head=(head_r0 is not None), need_tail=(ep.tailBridgeSpan is not None))
        ep_r0 = L1PulseEpoch(
            id=right_id_0, rangeUs=(ep_hi + 1, ep.rangeUs[1]), regime=ep.regime, junctionFromPrev="phase_reset",
            keyframes=kfs_r0, tailBeatSpanUs=tail_r0, headBeatSpanUs=head_r0,
            headBridgeSpan=hb_r0, tailBridgeSpan=tb_r0, label=ep.label,
        )
        entries.append(("right", ep_r0, L0EpochGauge(epochId=right_id_0, meter=copy.deepcopy(ep_gauge.meter), downbeatModQ=ep_gauge.downbeatModQ)))
    elif (not right_qs_0) and ep_hi + 1 < ep.rangeUs[1]:
        entries.extend(_build_zero_beat_gap_entries(before_rendered, ep_id_orig, ep, ep_gauge, attached_ms, ep_hi + 1, ep.rangeUs[1], "right", kid, "phase_reset", False))

    return entries, (ep_lo, ep_hi)


def _build_enclosed_keep_epoch(
    ep_id_orig: str,
    ep: L1PulseEpoch,
    orig_pchip: dict[int, tuple[float, float, float, float]],
    beat_t_by_q: dict[int, int],
    q_min: int,
    q_max: int,
    left_qs: list[int],
    left_bnd_slope: float,
    right_bnd_slope: float,
    has_leading_locked_micro: bool,
    keep_lo_us: int,
    keep_hi_us: int,
    junc_keep: str,
    kid: str,
) -> L1PulseEpoch:
    keep_ep_id = _bounded_split_id(ep_id_orig, "kp", keep_lo_us, keep_hi_us, kid)
    hold_by_q = {kf.qRef: int(kf.holdUs) for kf in ep.keyframes if int(kf.holdUs) > 0}
    kfs_keep = _restrict_epoch_keyframes(
        ep, orig_pchip, q_min, q_max, freeze_slopes_and_locks=True,
        boundary_lock_left="keep_boundary", boundary_lock_right="keep_boundary",
    )
    tail_keep: int | None = (
        (beat_t_by_q[q_max + 1] - beat_t_by_q[q_max] - kfs_keep[-1].holdUs)
        if (q_max + 1 in beat_t_by_q)
        else (ep.tailBeatSpanUs or int(round(right_bnd_slope)))
    )
    if tail_keep is not None:
        tail_keep = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, tail_keep))

    head_keep: int | None = None
    if left_qs:
        if hold_by_q.get(q_min - 1, 0) == 0:
            head_keep = (
                (beat_t_by_q[q_min] - beat_t_by_q[q_min - 1])
                if (q_min - 1 in beat_t_by_q)
                else (ep.headBeatSpanUs or int(round(left_bnd_slope)))
            )
    elif has_leading_locked_micro:
        head_keep = ep.headBeatSpanUs or int(round(left_bnd_slope))
    elif ep.headBeatSpanUs is not None:
        head_keep = ep.headBeatSpanUs
    if head_keep is not None:
        head_keep = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, head_keep))

    hb_keep, tb_keep = _resolve_split_bridges(
        ep, orig_pchip, kfs_keep, need_head=(head_keep is not None), need_tail=(tail_keep is not None)
    )
    return L1PulseEpoch(
        id=keep_ep_id, rangeUs=(keep_lo_us, keep_hi_us), regime=ep.regime, junctionFromPrev=junc_keep,
        keyframes=kfs_keep, tailBeatSpanUs=tail_keep, headBeatSpanUs=head_keep,
        headBridgeSpan=hb_keep, tailBridgeSpan=tb_keep, lockedByKeepSpanId=kid, label=ep.label,
    )


def _build_enclosed_sub_epochs(
    before_rendered: RenderedGrammar,
    ep_id_orig: str,
    ep: L1PulseEpoch,
    ep_gauge: L0EpochGauge,
    attached_ms: list[L2MicroSpan],
    orig_pchip: dict[int, tuple[float, float, float, float]],
    beat_t_by_q: dict[int, int],
    q_min: int,
    q_max: int,
    left_bnd_slope: float,
    right_bnd_slope: float,
    has_leading_locked_micro: bool,
    ep_lo: int,
    ep_hi: int,
    kid: str,
) -> tuple[list[tuple[str, L1TimelineElement, L0EpochGauge | None]], L1PulseEpoch]:
    q_first, q_last = ep.keyframes[0].qRef, ep.keyframes[-1].qRef
    hold_by_q = {kf.qRef: int(kf.holdUs) for kf in ep.keyframes if int(kf.holdUs) > 0}
    t_qmin, t_qmax = beat_t_by_q[q_min], beat_t_by_q[q_max]
    left_qs = sorted(q for q in beat_t_by_q if q < q_min)
    right_qs = sorted(q for q in beat_t_by_q if q > q_max)

    has_left_sub = bool(left_qs) and ep.rangeUs[0] < ep_lo - 1
    has_right_sub = bool(right_qs) and ep_hi + 1 < ep.rangeUs[1]
    has_left_gap = (not left_qs) and ep.rangeUs[0] < ep_lo - 1
    has_right_gap = (not right_qs) and ep_hi + 1 < ep.rangeUs[1]

    keep_lo_us = max(ep.rangeUs[0], min(ep_lo if (has_left_sub or has_left_gap) else ep.rangeUs[0], t_qmin))
    keep_hi_us = min(ep.rangeUs[1], max(ep_hi if (has_right_sub or has_right_gap) else ep.rangeUs[1], t_qmax))
    if keep_lo_us == keep_hi_us:
        keep_hi_us = min(ep.rangeUs[1], ep_hi)
        if keep_lo_us == keep_hi_us:
            keep_lo_us = max(ep.rangeUs[0], ep_lo)

    entries: list[tuple[str, L1TimelineElement, L0EpochGauge | None]] = []
    if has_left_sub:
        left_hi_us = max(ep.rangeUs[0] + 1, keep_lo_us - 1)
        left_id = _bounded_split_id(ep_id_orig, "pre", ep.rangeUs[0], left_hi_us, kid)
        q_left_last = left_qs[-1]
        kfs_left = _restrict_epoch_keyframes(ep, orig_pchip, q_first, q_left_last, freeze_slopes_and_locks=False)
        tail_l = beat_t_by_q[q_min] - beat_t_by_q[q_left_last] - kfs_left[-1].holdUs
        hb_l, tb_l = _resolve_split_bridges(ep, orig_pchip, kfs_left, need_head=(ep.headBridgeSpan is not None), need_tail=True)
        ep_l = L1PulseEpoch(
            id=left_id, rangeUs=(ep.rangeUs[0], left_hi_us), regime=ep.regime, junctionFromPrev=ep.junctionFromPrev,
            keyframes=kfs_left, tailBeatSpanUs=max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, tail_l)),
            headBeatSpanUs=ep.headBeatSpanUs, headBridgeSpan=hb_l, tailBridgeSpan=tb_l, label=ep.label,
        )
        entries.append(("left", ep_l, L0EpochGauge(epochId=left_id, meter=copy.deepcopy(ep_gauge.meter), downbeatModQ=ep_gauge.downbeatModQ)))
    elif has_left_gap and ep.rangeUs[0] < keep_lo_us - 1:
        entries.extend(_build_zero_beat_gap_entries(before_rendered, ep_id_orig, ep, ep_gauge, attached_ms, ep.rangeUs[0], keep_lo_us - 1, "left", kid, ep.junctionFromPrev, True))

    junc_keep = "post_break" if (entries and isinstance(entries[-1][1], L1BreakSpan)) else (ep.junctionFromPrev if not entries else "phase_reset")
    ep_keep = _build_enclosed_keep_epoch(
        ep_id_orig, ep, orig_pchip, beat_t_by_q, q_min, q_max, left_qs,
        left_bnd_slope, right_bnd_slope, has_leading_locked_micro, keep_lo_us, keep_hi_us, junc_keep, kid,
    )
    entries.append(("keep", ep_keep, L0EpochGauge(epochId=ep_keep.id, meter=copy.deepcopy(ep_gauge.meter), downbeatModQ=ep_gauge.downbeatModQ)))

    if has_right_sub:
        right_lo_us = min(ep.rangeUs[1] - 1, keep_hi_us + 1)
        right_id = _bounded_split_id(ep_id_orig, "post", right_lo_us, ep.rangeUs[1], kid)
        q_right_first = right_qs[0]
        kfs_right = _restrict_epoch_keyframes(ep, orig_pchip, q_right_first, q_last, freeze_slopes_and_locks=False)
        prev_held = hold_by_q.get(q_right_first - 1, 0) > 0
        span_r = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, beat_t_by_q[q_right_first] - beat_t_by_q[q_max] - hold_by_q.get(q_max, 0)))
        head_r = None if prev_held else span_r
        tail_r = span_r if (len(kfs_right) == 1 and ep.tailBeatSpanUs is None) else ep.tailBeatSpanUs
        hb_r, tb_r = _resolve_split_bridges(ep, orig_pchip, kfs_right, need_head=(head_r is not None), need_tail=(ep.tailBridgeSpan is not None))
        ep_r = L1PulseEpoch(
            id=right_id, rangeUs=(right_lo_us, ep.rangeUs[1]), regime=ep.regime, junctionFromPrev="phase_reset",
            keyframes=kfs_right, tailBeatSpanUs=tail_r, headBeatSpanUs=head_r,
            headBridgeSpan=hb_r, tailBridgeSpan=tb_r, label=ep.label,
        )
        entries.append(("right", ep_r, L0EpochGauge(epochId=right_id, meter=copy.deepcopy(ep_gauge.meter), downbeatModQ=ep_gauge.downbeatModQ)))
    elif has_right_gap and keep_hi_us + 1 < ep.rangeUs[1]:
        entries.extend(_build_zero_beat_gap_entries(before_rendered, ep_id_orig, ep, ep_gauge, attached_ms, keep_hi_us + 1, ep.rangeUs[1], "right", kid, "phase_reset", True))

    return entries, ep_keep


def _apply_full_coverage_keep_postpass(doc: RhythmGrammarDocument, kid: str) -> None:
    raw_keep_ivs = sorted(
        (int(kl.rangeUs[0]), int(kl.rangeUs[1]))
        for kl in doc.l3HardLocks.keepLocks
        if kl.stage in VALID_STAGES
    )
    merged_keep_ivs: list[tuple[int, int]] = []
    for k_lo, k_hi in raw_keep_ivs:
        if merged_keep_ivs and k_lo <= merged_keep_ivs[-1][1] + 1:
            merged_keep_ivs[-1] = (merged_keep_ivs[-1][0], max(merged_keep_ivs[-1][1], k_hi))
        else:
            merged_keep_ivs.append((k_lo, k_hi))

    def _covered(r_lo: int, r_hi: int) -> bool:
        return any(m_lo <= r_lo and r_hi <= m_hi for m_lo, m_hi in merged_keep_ivs)

    for el_n3 in doc.l1Timeline:
        if el_n3.lockedByKeepSpanId is not None:
            continue
        if isinstance(el_n3, L1BreakSpan) and _covered(int(el_n3.rangeUs[0]), int(el_n3.rangeUs[1])):
            el_n3.lockedByKeepSpanId = kid
        elif isinstance(el_n3, L1StandaloneBeat) and _covered(int(el_n3.atUs), int(el_n3.atUs)):
            if el_n3.lockKind == "none":
                el_n3.lockKind = "keep_interior"
            el_n3.lockedByKeepSpanId = kid
        elif isinstance(el_n3, L1PulseEpoch) and _covered(int(el_n3.rangeUs[0]), int(el_n3.rangeUs[1])):
            el_n3.lockedByKeepSpanId = kid
            for kf_n3 in el_n3.keyframes:
                if kf_n3.lockKind == "none":
                    kf_n3.lockKind = "keep_interior"


def _process_pulse_epoch_for_keep(
    doc: RhythmGrammarDocument,
    before_rendered: RenderedGrammar,
    el: L1PulseEpoch,
    lo: int,
    hi: int,
    layers: tuple[str, ...],
    kid: str,
    prev_locked_spans: list[tuple[int, int]],
    new_timeline: list[L1TimelineElement],
    new_gauges: dict[str, L0EpochGauge],
    new_micro_spans: list[L2MicroSpan],
    *,
    force_split_zero_beat: bool = False,
) -> tuple[list[L2MicroSpan], float | None, float | None]:
    orig_gauge = doc.gauge_for(el.id)
    ep_id_orig = el.id
    ep, ep_gauge = _canonicalize_epoch_to_identity_gauge(el, orig_gauge)
    orig_pchip = _compute_epoch_pchip_params(ep.keyframes, prev_locked_spans)
    is_identity_gauge = ep_gauge.scaleNum == 1 and ep_gauge.scaleDen == 1 and ep_gauge.phaseOffset == Rational(0, 1)

    beat_t_by_q: dict[int, int] = {}
    beat_deriv_by_q: dict[int, float] = {}
    if is_identity_gauge:
        for q in range(ep.keyframes[0].qRef, ep.keyframes[-1].qRef + 1):
            ev = _eval_epoch_ref_curve(ep, orig_pchip, float(q))
            if ev is not None:
                exact_lin = _exact_linear_eval(ep, Fraction(q, 1))
                tu = (exact_lin[0] + exact_lin[1]) if exact_lin is not None else (ev[0] + _floor_half_up(ev[1]))
                if ep.rangeUs[0] <= tu <= ep.rangeUs[1]:
                    beat_t_by_q[q] = tu
                    beat_deriv_by_q[q] = ev[2]

    ep_lo, ep_hi = max(lo, ep.rangeUs[0]), min(hi, ep.rangeUs[1])
    enclosed_qs = sorted(q for q, tu in beat_t_by_q.items() if lo <= tu <= hi)
    epoch_micro_events = [m for m in before_rendered.microEvents if m.epochId == ep_id_orig and lo <= m.atUs <= hi]
    attached_ms = [copy.deepcopy(ms) for ms in new_micro_spans if ms.epochId == ep_id_orig]

    orig_is_identity = orig_gauge.scaleNum == 1 and orig_gauge.scaleDen == 1 and orig_gauge.phaseOffset == Rational(0, 1)
    if is_identity_gauge and not orig_is_identity:
        for ms_att in attached_ms:
            ref_all = {m.qRational: m.atUs for m in before_rendered.microEvents if m.microSpanId == ms_att.id}
            _reconcile_micro_span_to_reference(ep, ep_gauge, ms_att, ref_all, doc.durationUs, doc.sampleRateHz)

    if not enclosed_qs:
        full_carrier_cover = (not is_identity_gauge) and ep_lo == ep.rangeUs[0] and ep_hi == ep.rangeUs[1] and (ep_hi - ep_lo) <= _MAX_CARRIER_SPAN_US
        if full_carrier_cover or (not force_split_zero_beat and ("micro" not in layers or not epoch_micro_events)):
            if full_carrier_cover:
                ep.lockedByKeepSpanId = kid
                for kf_z in ep.keyframes:
                    if kf_z.lockKind == "none":
                        kf_z.lockKind = "keep_interior"
            new_gauges[ep.id] = ep_gauge
            new_timeline.append(ep)
            out_ms = [ms for ms in new_micro_spans if ms.epochId != ep_id_orig] + attached_ms
            return out_ms, None, None
        entries_0, keep_range_0 = _build_zero_beat_sub_epochs(
            before_rendered, ep_id_orig, ep, ep_gauge, attached_ms, orig_pchip, beat_t_by_q, ep_lo, ep_hi, kid
        )
        out_ms = _attach_split_entries(
            doc, before_rendered, ep_id_orig, entries_0, keep_range_0, attached_ms, new_timeline, new_gauges, new_micro_spans
        )
        return out_ms, None, None

    q_min, q_max = enclosed_qs[0], enclosed_qs[-1]
    left_bnd_slope = beat_deriv_by_q[q_min]
    right_bnd_slope = beat_deriv_by_q[q_max]
    has_leading_locked_micro = "micro" in layers and any(m.atUs < beat_t_by_q[q_min] for m in epoch_micro_events)
    entries, ep_keep = _build_enclosed_sub_epochs(
        before_rendered, ep_id_orig, ep, ep_gauge, attached_ms, orig_pchip, beat_t_by_q,
        q_min, q_max, left_bnd_slope, right_bnd_slope, has_leading_locked_micro, ep_lo, ep_hi, kid,
    )
    out_ms = _attach_split_entries(
        doc, before_rendered, ep_id_orig, entries, ep_keep.rangeUs, attached_ms, new_timeline, new_gauges, new_micro_spans
    )
    return out_ms, left_bnd_slope, right_bnd_slope


def _slice_keep_lock(
    base: L3KeepLock,
    kid: str,
    r_lo: int,
    r_hi: int,
    rendered: RenderedGrammar,
    left_slope: float | None,
    right_slope: float | None,
) -> L3KeepLock:
    eb = tuple(b.atUs for b in rendered.beats if r_lo <= b.atUs <= r_hi)
    em = tuple((m.atUs, m.kind) for m in rendered.microEvents if r_lo <= m.atUs <= r_hi) if "micro" in base.verifiedLayers else None
    return L3KeepLock(
        id=kid, rangeUs=(r_lo, r_hi), stage=base.stage, verifiedLayers=base.verifiedLayers,
        uncertaintyUs=base.uncertaintyUs, validity=base.validity,
        leftBoundarySlopeUsPerBeat=left_slope, rightBoundarySlopeUsPerBeat=right_slope,
        expectedBeatTimesUs=eb, expectedMicroTimesUs=em,
    )


def _reconcile_keep_locks_partition(
    doc: RhythmGrammarDocument,
    before_rendered: RenderedGrammar,
    new_lock: L3KeepLock,
) -> None:
    """Enforce disjoint, coalesced, latest-wins `L3KeepLock` partition and rebind timeline tags."""
    lo, hi = int(new_lock.rangeUs[0]), int(new_lock.rangeUs[1])
    surviving: list[L3KeepLock] = []
    for kl in doc.l3HardLocks.keepLocks:
        k_lo, k_hi = int(kl.rangeUs[0]), int(kl.rangeUs[1])
        if k_hi <= lo or k_lo >= hi:
            surviving.append(kl)
            continue
        if k_lo < lo:
            surviving.append(_slice_keep_lock(kl, f"{kl.id}_l_{k_lo}_{lo}", k_lo, lo, before_rendered, kl.leftBoundarySlopeUsPerBeat, None))
        if hi < k_hi:
            surviving.append(_slice_keep_lock(kl, f"{kl.id}_r_{hi}_{k_hi}", hi, k_hi, before_rendered, None, kl.rightBoundarySlopeUsPerBeat))

    surviving.append(new_lock)
    surviving.sort(key=lambda k: (int(k.rangeUs[0]), int(k.rangeUs[1]), k.id))

    coalesced: list[L3KeepLock] = []
    for kl in surviving:
        if (
            coalesced
            and int(coalesced[-1].rangeUs[1]) == int(kl.rangeUs[0])
            and coalesced[-1].verifiedLayers == kl.verifiedLayers
            and coalesced[-1].stage == kl.stage
            and coalesced[-1].validity == kl.validity
        ):
            prev = coalesced[-1]
            coalesced[-1] = _slice_keep_lock(
                prev, prev.id, int(prev.rangeUs[0]), int(kl.rangeUs[1]), before_rendered,
                prev.leftBoundarySlopeUsPerBeat, kl.rightBoundarySlopeUsPerBeat,
            )
        else:
            coalesced.append(kl)

    doc.l3HardLocks.keepLocks = coalesced
    valid_ids = {kl.id for kl in coalesced}
    for el in doc.l1Timeline:
        if el.lockedByKeepSpanId is None or el.lockedByKeepSpanId in valid_ids:
            continue
        r_lo, r_hi = (int(el.atUs), int(el.atUs)) if isinstance(el, L1StandaloneBeat) else (int(el.rangeUs[0]), int(el.rangeUs[1]))
        hit = next((k.id for k in coalesced if int(k.rangeUs[0]) <= r_lo and r_hi <= int(k.rangeUs[1])), None)
        el.lockedByKeepSpanId = hit or next((k.id for k in coalesced if int(k.rangeUs[0]) < r_hi and int(k.rangeUs[1]) > r_lo), None)


def _split_existing_locked_epoch_if_mixed(
    doc: RhythmGrammarDocument,
    before_rendered: RenderedGrammar,
    el: L1PulseEpoch,
    lo: int,
    hi: int,
    layers: tuple[str, ...],
    kid: str,
    prior_keep: L3KeepLock | None,
    prev_locked_spans: list[tuple[int, int]],
    new_timeline: list[L1TimelineElement],
    new_gauges: dict[str, L0EpochGauge],
    new_micro_spans: list[L2MicroSpan],
) -> tuple[list[L2MicroSpan], float | None, float | None]:
    prior_layers = prior_keep.verifiedLayers if prior_keep is not None else layers
    strictly_partial = (el.rangeUs[0] < lo < el.rangeUs[1]) or (el.rangeUs[0] < hi < el.rangeUs[1])
    if strictly_partial and prior_layers != layers:
        prior_kid = el.lockedByKeepSpanId
        el_unlocked = copy.deepcopy(el)
        el_unlocked.lockedByKeepSpanId = None
        before_len = len(new_timeline)
        out_ms, lbs, rbs = _process_pulse_epoch_for_keep(
            doc, before_rendered, el_unlocked, lo, hi, layers, kid, prev_locked_spans,
            new_timeline, new_gauges, new_micro_spans, force_split_zero_beat=True,
        )
        for added_el in new_timeline[before_len:]:
            if added_el.lockedByKeepSpanId is None:
                added_el.lockedByKeepSpanId = prior_kid
        return out_ms, lbs, rbs
    c_el = copy.deepcopy(el)
    if lo <= c_el.rangeUs[0] and c_el.rangeUs[1] <= hi:
        c_el.lockedByKeepSpanId = kid
    new_timeline.append(c_el)
    return new_micro_spans, None, None


def lock_keep_span(
    doc_or_dict: RhythmGrammarDocument | dict[str, Any],
    start_us: int,
    end_us: int,
    verified_layers: tuple[str, ...] | list[str] = ("beats",),
    *,
    stage: str = "harness_verified",
    uncertainty_us: int = 0,
    validity: str = "valid",
    keep_id: str | None = None,
) -> RhythmGrammarDocument | dict[str, Any]:
    """Lock [start_us, end_us] as an L3KeepLock with exact 0 us invariance, disjoint coalescing, and latest-wins layers."""
    is_raw_dict = isinstance(doc_or_dict, dict)
    doc = RhythmGrammarDocument.from_dict(doc_or_dict)
    before_rendered = render_grammar(doc)

    lo, hi, dur = int(start_us), int(end_us), int(doc.durationUs)
    if not (0 <= lo < hi <= dur):
        raise IRValidationError(f"Keep range [{lo}, {hi}] out of [0, {dur}]")
    if stage not in VALID_STAGES:
        raise IRValidationError(f"Invalid Keep stage: {stage!r}")
    layers = tuple(dict.fromkeys(str(x) for x in verified_layers))
    if not layers or any(x not in VALID_VERIFIED_LAYERS for x in layers):
        raise IRValidationError(f"Invalid verified_layers: {verified_layers!r}")

    existing_ids = {kl.id for kl in doc.l3HardLocks.keepLocks}
    seq = len(doc.l3HardLocks.keepLocks) + 1
    kid = keep_id or f"keep_{seq}_{lo}_{hi}"
    while keep_id is None and kid in existing_ids:
        seq += 1
        kid = f"keep_{seq}_{lo}_{hi}"

    prev_keep_by_id = {kl.id: kl for kl in doc.l3HardLocks.keepLocks}
    prev_locked_spans = [kl.rangeUs for kl in doc.l3HardLocks.keepLocks if kl.stage in VALID_STAGES]
    left_bnd_slope: float | None = None
    right_bnd_slope: float | None = None
    new_timeline: list[L1TimelineElement] = []
    new_gauges: dict[str, L0EpochGauge] = dict(doc.l0Gauges)
    new_micro_spans: list[L2MicroSpan] = list(doc.l2MicroSpans)

    for el in doc.l1Timeline:
        if isinstance(el, L1BreakSpan):
            _split_break_span_for_keep(el, lo, hi, kid, new_timeline)
        elif isinstance(el, L1StandaloneBeat):
            c = copy.deepcopy(el) if lo <= el.atUs <= hi else el
            if lo <= el.atUs <= hi:
                c.lockKind = "keep_interior" if c.lockKind == "none" else c.lockKind
                c.lockedByKeepSpanId = kid
            new_timeline.append(c)
        elif el.rangeUs[1] <= lo or el.rangeUs[0] >= hi:
            new_timeline.append(el)
        elif el.lockedByKeepSpanId is not None:
            new_micro_spans, lbs, rbs = _split_existing_locked_epoch_if_mixed(
                doc, before_rendered, el, lo, hi, layers, kid, prev_keep_by_id.get(el.lockedByKeepSpanId),
                prev_locked_spans, new_timeline, new_gauges, new_micro_spans,
            )
            left_bnd_slope = lbs if lbs is not None else left_bnd_slope
            right_bnd_slope = rbs if rbs is not None else right_bnd_slope
        else:
            new_micro_spans, lbs, rbs = _process_pulse_epoch_for_keep(
                doc, before_rendered, el, lo, hi, layers, kid, prev_locked_spans, new_timeline, new_gauges, new_micro_spans
            )
            left_bnd_slope = lbs if lbs is not None else left_bnd_slope
            right_bnd_slope = rbs if rbs is not None else right_bnd_slope

    doc.l1Timeline, doc.l0Gauges, doc.l2MicroSpans = new_timeline, new_gauges, new_micro_spans
    seed_kl = L3KeepLock(id=kid, rangeUs=(lo, hi), stage=stage, verifiedLayers=layers, uncertaintyUs=int(uncertainty_us), validity=validity)
    new_lock = _slice_keep_lock(seed_kl, kid, lo, hi, before_rendered, left_bnd_slope, right_bnd_slope)
    _reconcile_keep_locks_partition(doc, before_rendered, new_lock)
    _apply_full_coverage_keep_postpass(doc, kid)

    inv = check_invariants(doc_or_dict, doc, check_shift_us=None)
    if not inv["ok"]:
        raise IRValidationError(f"lock_keep_span internal G10 invariant failure: {inv['violations']}")
    return doc.to_dict() if is_raw_dict else doc
