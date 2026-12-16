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
    _restrict_epoch_keyframes,
)
from .curve import _compute_epoch_pchip_params, _eval_epoch_ref_curve, _exact_linear_eval
from .invariants import check_invariants
from .render import render_grammar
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


def _build_zero_beat_sub_epochs(
    ep_id_orig: str,
    ep: L1PulseEpoch,
    ep_gauge: L0EpochGauge,
    orig_pchip: dict[int, tuple[float, float, float, float]],
    beat_t_by_q: dict[int, int],
    ep_lo: int,
    ep_hi: int,
    kid: str,
) -> tuple[list[tuple[str, L1PulseEpoch, L0EpochGauge]], L1PulseEpoch]:
    q_first, q_last = ep.keyframes[0].qRef, ep.keyframes[-1].qRef
    left_qs_0 = sorted(q for q, tu in beat_t_by_q.items() if tu < ep_lo)
    right_qs_0 = sorted(q for q, tu in beat_t_by_q.items() if tu > ep_hi)
    sub_epochs_0: list[tuple[str, L1PulseEpoch, L0EpochGauge]] = []

    if left_qs_0 and ep.rangeUs[0] < ep_lo - 1:
        left_id_0 = _bounded_split_id(ep_id_orig, "pre", ep.rangeUs[0], ep_lo - 1, kid)
        q_ll = left_qs_0[-1]
        kfs_l0 = _restrict_epoch_keyframes(ep, orig_pchip, q_first, q_ll, freeze_slopes_and_locks=False)
        next_ref_t = beat_t_by_q[right_qs_0[0]] if right_qs_0 else (beat_t_by_q[q_ll] + (ep.tailBeatSpanUs or 500_000))
        tail_l0 = max(
            MIN_UNFOLDED_PERIOD_US,
            min(MAX_UNFOLDED_PERIOD_US, next_ref_t - beat_t_by_q[q_ll] - kfs_l0[-1].holdUs),
        )
        ep_l0 = L1PulseEpoch(
            id=left_id_0,
            rangeUs=(ep.rangeUs[0], ep_lo - 1),
            regime=ep.regime,
            junctionFromPrev=ep.junctionFromPrev,
            keyframes=kfs_l0,
            tailBeatSpanUs=tail_l0,
            headBeatSpanUs=ep.headBeatSpanUs,
            label=ep.label,
        )
        g_l0 = L0EpochGauge(epochId=left_id_0, meter=copy.deepcopy(ep_gauge.meter), downbeatModQ=ep_gauge.downbeatModQ)
        sub_epochs_0.append(("left", ep_l0, g_l0))

    keep_ep_id_0 = _bounded_split_id(ep_id_orig, "kp", ep_lo, ep_hi, kid)
    mid_us_0 = (ep_lo + ep_hi) // 2
    min_req_span = int(math.ceil((ep_hi - ep_lo + 20_000) / 0.45))
    s_den_0 = 1 if min_req_span <= MAX_UNFOLDED_PERIOD_US else 2
    span_ref_0 = (
        max(MIN_UNFOLDED_PERIOD_US, min_req_span)
        if s_den_0 == 1
        else max(MIN_UNFOLDED_PERIOD_US * 2, min(MAX_UNFOLDED_PERIOD_US * 2, min_req_span))
    )
    q_ref_0 = (left_qs_0[-1] if left_qs_0 else q_first) * s_den_0
    ep_k0 = L1PulseEpoch(
        id=keep_ep_id_0,
        rangeUs=(ep_lo, ep_hi),
        regime=ep.regime,
        junctionFromPrev=(ep.junctionFromPrev if not sub_epochs_0 else "phase_reset"),
        keyframes=[L1BeatKeyframe(qRef=q_ref_0, atUs=mid_us_0, lockKind="keep_interior")],
        tailBeatSpanUs=span_ref_0,
        headBeatSpanUs=span_ref_0,
        lockedByKeepSpanId=kid,
        label=ep.label,
    )
    g_k0 = L0EpochGauge(
        epochId=keep_ep_id_0,
        scaleNum=1,
        scaleDen=s_den_0,
        phaseOffset=Rational(17, 32),
        meter=copy.deepcopy(ep_gauge.meter),
        downbeatModQ=ep_gauge.downbeatModQ,
    )
    sub_epochs_0.append(("keep", ep_k0, g_k0))

    if right_qs_0 and ep_hi + 1 < ep.rangeUs[1]:
        right_id_0 = _bounded_split_id(ep_id_orig, "post", ep_hi + 1, ep.rangeUs[1], kid)
        q_rf = right_qs_0[0]
        kfs_r0 = _restrict_epoch_keyframes(ep, orig_pchip, q_rf, q_last, freeze_slopes_and_locks=False)
        prev_ref_t = (
            beat_t_by_q[left_qs_0[-1]]
            if left_qs_0
            else (beat_t_by_q[q_rf] - (ep.headBeatSpanUs or ep.tailBeatSpanUs or 500_000))
        )
        head_r0 = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, beat_t_by_q[q_rf] - prev_ref_t))
        tail_r0 = head_r0 if (len(kfs_r0) == 1 and ep.tailBeatSpanUs is None) else ep.tailBeatSpanUs
        ep_r0 = L1PulseEpoch(
            id=right_id_0,
            rangeUs=(ep_hi + 1, ep.rangeUs[1]),
            regime=ep.regime,
            junctionFromPrev="phase_reset",
            keyframes=kfs_r0,
            tailBeatSpanUs=tail_r0,
            headBeatSpanUs=head_r0,
            label=ep.label,
        )
        g_r0 = L0EpochGauge(epochId=right_id_0, meter=copy.deepcopy(ep_gauge.meter), downbeatModQ=ep_gauge.downbeatModQ)
        sub_epochs_0.append(("right", ep_r0, g_r0))

    return sub_epochs_0, ep_k0


def _lock_zero_beat_micro_epoch(
    doc: RhythmGrammarDocument,
    before_rendered: RenderedGrammar,
    ep_id_orig: str,
    ep: L1PulseEpoch,
    ep_gauge: L0EpochGauge,
    orig_pchip: dict[int, tuple[float, float, float, float]],
    beat_t_by_q: dict[int, int],
    attached_ms: list[L2MicroSpan],
    ep_lo: int,
    ep_hi: int,
    kid: str,
    new_timeline: list[L1TimelineElement],
    new_gauges: dict[str, L0EpochGauge],
    new_micro_spans: list[L2MicroSpan],
) -> list[L2MicroSpan]:
    sub_epochs_0, ep_k0 = _build_zero_beat_sub_epochs(
        ep_id_orig, ep, ep_gauge, orig_pchip, beat_t_by_q, ep_lo, ep_hi, kid
    )
    new_gauges.pop(ep_id_orig, None)
    out_ms = [ms for ms in new_micro_spans if ms.epochId != ep_id_orig]
    for role_0, sep_0, g_0 in sub_epochs_0:
        new_gauges[sep_0.id] = g_0
        new_timeline.append(sep_0)
        for ms_idx_0, ms in enumerate(attached_ms):
            ms_copy = copy.deepcopy(ms)
            ms_copy.id = _bounded_micro_id(sep_0.id, ms.id, ms.qStart, ms.qEnd, ms.divisions, f"{role_0}_{ms_idx_0}")
            ms_copy.epochId = sep_0.id
            if role_0 == "left":
                target_clip = (sep_0.rangeUs[0], ep_k0.rangeUs[0] - 1)
            elif role_0 == "keep":
                target_clip = (ep_k0.rangeUs[0], ep_k0.rangeUs[1])
                ref_all_ms = {m.qRational: m.atUs for m in before_rendered.microEvents if m.microSpanId == ms.id}
                _reconcile_micro_span_to_reference(sep_0, g_0, ms_copy, ref_all_ms, doc.durationUs, doc.sampleRateHz)
            else:
                target_clip = (ep_k0.rangeUs[1] + 1, sep_0.rangeUs[1])
            ms_copy.clipRangeUs = _intersect_clip_range(ms.clipRangeUs, target_clip)
            if ms_copy.clipRangeUs[0] <= ms_copy.clipRangeUs[1]:
                out_ms.append(ms_copy)
    return out_ms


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
    kfs_keep = _restrict_epoch_keyframes(
        ep,
        orig_pchip,
        q_min,
        q_max,
        freeze_slopes_and_locks=True,
        boundary_lock_left="keep_boundary",
        boundary_lock_right="keep_boundary",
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

    return L1PulseEpoch(
        id=keep_ep_id,
        rangeUs=(keep_lo_us, keep_hi_us),
        regime=ep.regime,
        junctionFromPrev=junc_keep,
        keyframes=kfs_keep,
        tailBeatSpanUs=tail_keep,
        headBeatSpanUs=head_keep,
        lockedByKeepSpanId=kid,
        label=ep.label,
    )


def _build_enclosed_sub_epochs(
    ep_id_orig: str,
    ep: L1PulseEpoch,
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
) -> tuple[list[tuple[str, L1PulseEpoch]], L1PulseEpoch, bool, bool]:
    q_first, q_last = ep.keyframes[0].qRef, ep.keyframes[-1].qRef
    t_qmin, t_qmax = beat_t_by_q[q_min], beat_t_by_q[q_max]
    left_qs = sorted(q for q in beat_t_by_q if q < q_min)
    right_qs = sorted(q for q in beat_t_by_q if q > q_max)

    has_left_sub = bool(left_qs) and ep.rangeUs[0] < ep_lo - 1
    has_right_sub = bool(right_qs) and ep_hi + 1 < ep.rangeUs[1]
    has_left_break = (not left_qs) and ep.rangeUs[0] < ep_lo - 1
    has_right_break = (not right_qs) and ep_hi + 1 < ep.rangeUs[1]

    keep_lo_us = max(ep.rangeUs[0], min(ep_lo if (has_left_sub or has_left_break) else ep.rangeUs[0], t_qmin))
    keep_hi_us = min(ep.rangeUs[1], max(ep_hi if (has_right_sub or has_right_break) else ep.rangeUs[1], t_qmax))
    if keep_lo_us == keep_hi_us:
        keep_hi_us = min(ep.rangeUs[1], ep_hi)
        if keep_lo_us == keep_hi_us:
            keep_lo_us = max(ep.rangeUs[0], ep_lo)

    sub_epochs: list[tuple[str, L1PulseEpoch]] = []
    if has_left_sub:
        left_hi_us = max(ep.rangeUs[0] + 1, keep_lo_us - 1)
        left_id = _bounded_split_id(ep_id_orig, "pre", ep.rangeUs[0], left_hi_us, kid)
        q_left_last = left_qs[-1]
        kfs_left = _restrict_epoch_keyframes(ep, orig_pchip, q_first, q_left_last, freeze_slopes_and_locks=False)
        tail_l = beat_t_by_q[q_min] - beat_t_by_q[q_left_last] - kfs_left[-1].holdUs
        sub_epochs.append(
            (
                "left",
                L1PulseEpoch(
                    id=left_id,
                    rangeUs=(ep.rangeUs[0], left_hi_us),
                    regime=ep.regime,
                    junctionFromPrev=ep.junctionFromPrev,
                    keyframes=kfs_left,
                    tailBeatSpanUs=max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, tail_l)),
                    headBeatSpanUs=ep.headBeatSpanUs,
                    label=ep.label,
                ),
            )
        )

    emit_left_break = has_left_break and ep.rangeUs[0] < keep_lo_us - 1
    emit_right_break = has_right_break and keep_hi_us + 1 < ep.rangeUs[1]
    junc_keep = "post_break" if emit_left_break else (ep.junctionFromPrev if not sub_epochs else "phase_reset")
    ep_keep = _build_enclosed_keep_epoch(
        ep_id_orig,
        ep,
        orig_pchip,
        beat_t_by_q,
        q_min,
        q_max,
        left_qs,
        left_bnd_slope,
        right_bnd_slope,
        has_leading_locked_micro,
        keep_lo_us,
        keep_hi_us,
        junc_keep,
        kid,
    )
    sub_epochs.append(("keep", ep_keep))

    if has_right_sub:
        right_lo_us = min(ep.rangeUs[1] - 1, keep_hi_us + 1)
        right_id = _bounded_split_id(ep_id_orig, "post", right_lo_us, ep.rangeUs[1], kid)
        q_right_first = right_qs[0]
        kfs_right = _restrict_epoch_keyframes(ep, orig_pchip, q_right_first, q_last, freeze_slopes_and_locks=False)
        head_r = max(
            MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, beat_t_by_q[q_right_first] - beat_t_by_q[q_max])
        )
        tail_r = head_r if (len(kfs_right) == 1 and ep.tailBeatSpanUs is None) else ep.tailBeatSpanUs
        sub_epochs.append(
            (
                "right",
                L1PulseEpoch(
                    id=right_id,
                    rangeUs=(right_lo_us, ep.rangeUs[1]),
                    regime=ep.regime,
                    junctionFromPrev="phase_reset",
                    keyframes=kfs_right,
                    tailBeatSpanUs=tail_r,
                    headBeatSpanUs=head_r,
                    label=ep.label,
                ),
            )
        )

    return sub_epochs, ep_keep, emit_left_break, emit_right_break


def _reattach_enclosed_sub_epochs(
    doc: RhythmGrammarDocument,
    before_rendered: RenderedGrammar,
    ep_id_orig: str,
    ep: L1PulseEpoch,
    ep_gauge: L0EpochGauge,
    sub_epochs: list[tuple[str, L1PulseEpoch]],
    ep_keep: L1PulseEpoch,
    emit_left_break: bool,
    emit_right_break: bool,
    attached_ms: list[L2MicroSpan],
    kid: str,
    new_timeline: list[L1TimelineElement],
    new_gauges: dict[str, L0EpochGauge],
    new_micro_spans: list[L2MicroSpan],
) -> list[L2MicroSpan]:
    new_gauges.pop(ep_id_orig, None)
    out_ms = [ms for ms in new_micro_spans if ms.epochId != ep_id_orig]

    if emit_left_break:
        lb_hi = ep_keep.rangeUs[0] - 1
        new_timeline.append(
            L1BreakSpan(id=_bounded_split_id(ep_id_orig, "preb", ep.rangeUs[0], lb_hi, kid), rangeUs=(ep.rangeUs[0], lb_hi))
        )

    for role, sep in sub_epochs:
        new_gauges[sep.id] = L0EpochGauge(
            epochId=sep.id,
            scaleNum=1,
            scaleDen=1,
            phaseOffset=Rational(0, 1),
            meter=copy.deepcopy(ep_gauge.meter),
            downbeatModQ=ep_gauge.downbeatModQ,
        )
        new_timeline.append(sep)

        for ms_idx, ms in enumerate(attached_ms):
            ms_copy = copy.deepcopy(ms)
            ms_copy.id = _bounded_micro_id(sep.id, ms.id, ms.qStart, ms.qEnd, ms.divisions, f"{role}_{ms_idx}")
            ms_copy.epochId = sep.id
            if role == "left":
                target_clip = (sep.rangeUs[0], ep_keep.rangeUs[0] - 1)
            elif role == "keep":
                target_clip = (ep_keep.rangeUs[0], ep_keep.rangeUs[1])
            else:
                target_clip = (ep_keep.rangeUs[1] + 1, sep.rangeUs[1])
            eff_clip = _intersect_clip_range(ms.clipRangeUs, target_clip)
            if eff_clip[0] <= eff_clip[1]:
                ref_ms = {
                    m.qRational: m.atUs
                    for m in before_rendered.microEvents
                    if m.microSpanId == ms.id and eff_clip[0] <= m.atUs <= eff_clip[1]
                }
                _reconcile_micro_span_to_reference(
                    sep, new_gauges[sep.id], ms_copy, ref_ms, doc.durationUs, doc.sampleRateHz
                )
                ms_copy.clipRangeUs = eff_clip
                out_ms.append(ms_copy)

    if emit_right_break:
        rb_lo = ep_keep.rangeUs[1] + 1
        new_timeline.append(
            L1BreakSpan(id=_bounded_split_id(ep_id_orig, "postb", rb_lo, ep.rangeUs[1], kid), rangeUs=(rb_lo, ep.rangeUs[1]))
        )

    return out_ms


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
) -> tuple[list[L2MicroSpan], float | None, float | None]:
    orig_gauge = doc.gauge_for(el.id)
    ep_id_orig = el.id
    ep, ep_gauge = _canonicalize_epoch_to_identity_gauge(el, orig_gauge)
    orig_pchip = _compute_epoch_pchip_params(ep.keyframes, prev_locked_spans)

    beat_t_by_q: dict[int, int] = {}
    beat_deriv_by_q: dict[int, float] = {}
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

    if not (orig_gauge.scaleNum == 1 and orig_gauge.scaleDen == 1 and orig_gauge.phaseOffset == Rational(0, 1)):
        for ms_att in attached_ms:
            ref_all = {m.qRational: m.atUs for m in before_rendered.microEvents if m.microSpanId == ms_att.id}
            _reconcile_micro_span_to_reference(ep, ep_gauge, ms_att, ref_all, doc.durationUs, doc.sampleRateHz)

    if not enclosed_qs:
        if "micro" not in layers or not epoch_micro_events:
            new_gauges[ep.id] = ep_gauge
            new_timeline.append(ep)
            out_ms = [ms for ms in new_micro_spans if ms.epochId != ep_id_orig] + attached_ms
            return out_ms, None, None
        out_ms = _lock_zero_beat_micro_epoch(
            doc,
            before_rendered,
            ep_id_orig,
            ep,
            ep_gauge,
            orig_pchip,
            beat_t_by_q,
            attached_ms,
            ep_lo,
            ep_hi,
            kid,
            new_timeline,
            new_gauges,
            new_micro_spans,
        )
        return out_ms, None, None

    q_min, q_max = enclosed_qs[0], enclosed_qs[-1]
    left_bnd_slope = beat_deriv_by_q[q_min]
    right_bnd_slope = beat_deriv_by_q[q_max]
    has_leading_locked_micro = "micro" in layers and any(m.atUs < beat_t_by_q[q_min] for m in epoch_micro_events)
    sub_epochs, ep_keep, emit_left_break, emit_right_break = _build_enclosed_sub_epochs(
        ep_id_orig,
        ep,
        orig_pchip,
        beat_t_by_q,
        q_min,
        q_max,
        left_bnd_slope,
        right_bnd_slope,
        has_leading_locked_micro,
        ep_lo,
        ep_hi,
        kid,
    )
    out_ms = _reattach_enclosed_sub_epochs(
        doc,
        before_rendered,
        ep_id_orig,
        ep,
        ep_gauge,
        sub_epochs,
        ep_keep,
        emit_left_break,
        emit_right_break,
        attached_ms,
        kid,
        new_timeline,
        new_gauges,
        new_micro_spans,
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
            doc, before_rendered, el_unlocked, lo, hi, layers, kid, prev_locked_spans, new_timeline, new_gauges, new_micro_spans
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
