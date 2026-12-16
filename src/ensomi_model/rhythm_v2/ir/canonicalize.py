# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Identity-gauge canonicalization, spline interval restriction, and micro-span reconciliation."""

from __future__ import annotations

import copy
from fractions import Fraction
import math

from .curve import (
    _clamp_sub_us_offset,
    _compute_epoch_pchip_params,
    _eval_epoch_ref_curve,
    _exact_linear_eval,
    _interval_dy_us,
    eval_hermite_deriv,
    exact_hermite_deriv_bounds,
)
from .render import _active_q_bounds, _render_grammar_unchecked
from .serialization import RhythmGrammarDocument
from .types import (
    DEFAULT_SAMPLE_RATE,
    MAX_UNFOLDED_PERIOD_US,
    MIN_UNFOLDED_PERIOD_US,
    EpochBoundaryBridgeSpan,
    IRValidationError,
    L0EpochGauge,
    L1BeatKeyframe,
    L1PulseEpoch,
    L2MicroSpan,
    MicroOverride,
    Rational,
    _floor_half_up,
)


def _intersect_clip_range(
    existing_clip: tuple[int, int] | None,
    new_clip: tuple[int, int],
) -> tuple[int, int]:
    if existing_clip is None:
        return (int(new_clip[0]), int(new_clip[1]))
    return (max(int(existing_clip[0]), int(new_clip[0])), min(int(existing_clip[1]), int(new_clip[1])))


def _reconcile_micro_span_to_reference(
    ep: L1PulseEpoch,
    gauge: L0EpochGauge,
    ms: L2MicroSpan,
    ref_events_by_q: dict[Rational, int],
    duration_us: int,
    sr: int = DEFAULT_SAMPLE_RATE,
) -> None:
    """Patch non-integer MicroOverrides on `ms` in-place so rendered timestamps match `ref_events_by_q` to 0 us."""
    if not ref_events_by_q:
        return
    ep_wide = copy.deepcopy(ep)
    ep_wide.rangeUs = (0, max(duration_us, ep.rangeUs[1]))
    ms_wide = copy.deepcopy(ms)
    ms_wide.clipRangeUs = None
    tmp_doc = RhythmGrammarDocument(
        durationUs=max(duration_us, ep_wide.rangeUs[1]),
        sampleRateHz=sr,
        l0Gauges={ep_wide.id: copy.deepcopy(gauge)},
        l1Timeline=[ep_wide],
        l2MicroSpans=[ms_wide],
    )
    tmp_rend = _render_grammar_unchecked(tmp_doc)
    kf_active_qs = {Rational(kf.qRef, 1) * gauge.scale_ratio + gauge.phaseOffset for kf in ep.keyframes}
    existing_ov = {ms.qStart + ov.qOffset: ov for ov in ms.microOverrides}
    seen_qs: set[tuple[int, int]] = set()
    for tm in tmp_rend.microEvents:
        qr = tm.qRational
        q_key = (qr.num, qr.den)
        if q_key in seen_qs:
            continue
        seen_qs.add(q_key)
        if qr in ref_events_by_q and not qr.is_integer() and qr not in kf_active_qs and (ms.qStart <= qr < ms.qEnd):
            diff = int(ref_events_by_q[qr]) - int(tm.atUs)
            if diff != 0:
                if qr in existing_ov:
                    existing_ov[qr].deltaUs += diff
                else:
                    ov_new = MicroOverride(qOffset=qr - ms.qStart, deltaUs=diff)
                    ms.microOverrides.append(ov_new)
                    existing_ov[qr] = ov_new


def _evaluate_active_beats_on_gauge(
    epoch: L1PulseEpoch,
    gauge: L0EpochGauge,
    pchip_params: dict[int, tuple[float, float, float, float]],
) -> dict[int, tuple[int, float, float, L1BeatKeyframe | None]]:
    s_rat = gauge.scale_ratio
    s_float = gauge.scale_float
    phi_rat = gauge.phaseOffset
    q_act_lo, q_act_hi = _active_q_bounds(epoch, s_float, phi_rat, phi_rat.to_float())
    kf_by_qref = {kf.qRef: kf for kf in epoch.keyframes}
    active_eval: dict[int, tuple[int, float, float, L1BeatKeyframe | None]] = {}

    for q in range(q_act_lo, q_act_hi + 1):
        q_tilde_rat = (Rational(q, 1) - phi_rat) / s_rat
        ev_res = _eval_epoch_ref_curve(epoch, pchip_params, q_tilde_rat.to_float())
        if ev_res is None:
            continue
        anchor_int, off_float, drv = ev_res
        exact_lin = _exact_linear_eval(epoch, Fraction(q_tilde_rat.num, q_tilde_rat.den))
        if exact_lin is not None:
            at_us = exact_lin[0] + exact_lin[1]
            sub_off = exact_lin[2]
        else:
            rounded_off = _floor_half_up(off_float)
            at_us = anchor_int + rounded_off
            sub_off = _clamp_sub_us_offset(float(off_float - float(rounded_off)))
        if not (epoch.rangeUs[0] <= at_us <= epoch.rangeUs[1]):
            continue
        orig_kf = kf_by_qref.get(q_tilde_rat.num) if q_tilde_rat.is_integer() else None
        active_eval[q] = (at_us, sub_off, drv, orig_kf)
    return active_eval


def _collect_canonical_knot_qs(
    epoch: L1PulseEpoch,
    gauge: L0EpochGauge,
    active_eval: dict[int, tuple[int, float, float, L1BeatKeyframe | None]],
) -> list[int]:
    valid_qs = sorted(active_eval.keys())
    valid_q_set = set(valid_qs)
    knot_qs: set[int] = {valid_qs[0], valid_qs[-1]}
    s_rat = gauge.scale_ratio
    phi_rat = gauge.phaseOffset

    for kf in epoch.keyframes:
        q_act_rat = Rational(kf.qRef, 1) * s_rat + phi_rat
        if q_act_rat.is_integer():
            if q_act_rat.num in valid_q_set:
                knot_qs.add(q_act_rat.num)
        else:
            qf = q_act_rat.to_float()
            for q_cand in (int(math.floor(qf)), int(math.ceil(qf))):
                if q_cand in valid_q_set:
                    knot_qs.add(q_cand)
    for q, (_at, _sub, _drv, okf) in active_eval.items():
        if okf is not None and (okf.lockKind != "none" or okf.holdUs > 0):
            knot_qs.add(q)
    return sorted(knot_qs)


def _fit_valid_hermite_pair(dy: float, dq: float, ma: float, mb: float) -> tuple[float, float]:
    """Ensure fallback cross-knot slopes satisfy exact H'(u) in [MIN_UNFOLDED_PERIOD_US, MAX_UNFOLDED_PERIOD_US]."""
    mn, mx = exact_hermite_deriv_bounds(dy, dq, ma, mb)
    if MIN_UNFOLDED_PERIOD_US <= mn and mx <= MAX_UNFOLDED_PERIOD_US:
        return ma, mb
    sec = dy / dq
    lo_t, hi_t = 0.0, 1.0
    for _ in range(24):
        mid = 0.5 * (lo_t + hi_t)
        ca = sec + mid * (ma - sec)
        cb = sec + mid * (mb - sec)
        cmn, cmx = exact_hermite_deriv_bounds(dy, dq, ca, cb)
        if MIN_UNFOLDED_PERIOD_US <= cmn and cmx <= MAX_UNFOLDED_PERIOD_US:
            lo_t = mid
        else:
            hi_t = mid
    return sec + lo_t * (ma - sec), sec + lo_t * (mb - sec)


def _restrict_bridge_subspan(
    bridge: EpochBoundaryBridgeSpan,
    alpha_a: float,
    alpha_b: float,
    dy_sub: float,
    s_float: float,
) -> EpochBoundaryBridgeSpan | None:
    """Restrict an existing 1-qRef-unit bridge span onto [alpha_a, alpha_b] in 1x active units."""
    if bridge.interp == "linear":
        return None
    if abs(alpha_a) <= 1e-9 and abs(alpha_b - 1.0) <= 1e-9 and abs(s_float - 1.0) <= 1e-12:
        return copy.deepcopy(bridge)
    if bridge.interp == "quad_ramp":
        s = float(bridge.rampSkew)
        denom = (1.0 - s) + s * (alpha_a + alpha_b)
        skew_sub = (s * (alpha_b - alpha_a) / denom) if abs(denom) > 1e-12 else 0.0
        if abs(skew_sub) < 1.0 and (1.0 - abs(skew_sub)) * dy_sub >= 100_500.0:
            return EpochBoundaryBridgeSpan(dyUs=dy_sub, interp="quad_ramp", rampSkew=skew_sub)
        return None
    dy_b = float(bridge.dyUs)
    m0_b = float(bridge.startSlopeUsPerBeat) if bridge.startSlopeUsPerBeat is not None else dy_b
    m1_b = float(bridge.endSlopeUsPerBeat) if bridge.endSlopeUsPerBeat is not None else dy_b
    ma = max(0.0, eval_hermite_deriv(alpha_a, dy_b, 1.0, m0_b, m1_b) / s_float)
    mb = max(0.0, eval_hermite_deriv(alpha_b, dy_b, 1.0, m0_b, m1_b) / s_float)
    return EpochBoundaryBridgeSpan(dyUs=dy_sub, interp="pchip", startSlopeUsPerBeat=ma, endSlopeUsPerBeat=mb)


def _build_boundary_bridge_span(
    orig_ep: L1PulseEpoch,
    orig_gauge: L0EpochGauge,
    orig_pchip: dict[int, tuple[float, float, float, float]],
    qa: int,
    qb: int,
    ta_int: int,
    sub_a: float,
    hold_a: int,
    tb_int: int,
    sub_b: float,
) -> EpochBoundaryBridgeSpan | None:
    """Build exact 1-active-beat boundary bridge span for [qa, qb] (returns None for linear or held beats)."""
    if hold_a > 0 or qb != qa + 1:
        return None
    dy_us = float(int(tb_int) - (int(ta_int) + int(hold_a))) + (float(sub_b) - float(sub_a))
    if dy_us <= 0.0 or not (MIN_UNFOLDED_PERIOD_US - 15.0 <= dy_us <= MAX_UNFOLDED_PERIOD_US + 15.0):
        return None

    s_float = orig_gauge.scale_float
    phi_float = orig_gauge.phaseOffset.to_float()
    qta = (float(qa) - phi_float) / s_float
    qtb = (float(qb) - phi_float) / s_float
    orig_kfs = orig_ep.keyframes
    for k_orig in range(len(orig_kfs) - 1):
        ok0, ok1 = orig_kfs[k_orig], orig_kfs[k_orig + 1]
        if ok0.qRef - 1e-9 <= qta and qtb <= ok1.qRef + 1e-9:
            if ok0.interpToNext == "linear":
                return None
            if ok0.interpToNext == "quad_ramp":
                s = float(ok0.rampSkew)
                ua = (qta - float(ok0.qRef)) / float(ok1.qRef - ok0.qRef)
                ub = (qtb - float(ok0.qRef)) / float(ok1.qRef - ok0.qRef)
                denom = (1.0 - s) + s * (ua + ub)
                skew_sub = (s * (ub - ua) / denom) if abs(denom) > 1e-12 else 0.0
                if abs(skew_sub) < 1.0 and (1.0 - abs(skew_sub)) * dy_us >= 100_500.0:
                    return EpochBoundaryBridgeSpan(dyUs=dy_us, interp="quad_ramp", rampSkew=skew_sub)
                return None
            dy_p, dq_p, m0_p, m1_p = orig_pchip[k_orig]
            alpha_a = max(0.0, min(1.0, (qta - float(ok0.qRef)) / dq_p))
            alpha_b = max(0.0, min(1.0, (qtb - float(ok0.qRef)) / dq_p))
            ma = max(0.0, eval_hermite_deriv(alpha_a, dy_p, dq_p, m0_p, m1_p) / s_float)
            mb = max(0.0, eval_hermite_deriv(alpha_b, dy_p, dq_p, m0_p, m1_p) / s_float)
            return EpochBoundaryBridgeSpan(dyUs=dy_us, interp="pchip", startSlopeUsPerBeat=ma, endSlopeUsPerBeat=mb)

    q0_first, q_last = float(orig_kfs[0].qRef), float(orig_kfs[-1].qRef)
    if orig_ep.headBridgeSpan is not None and q0_first - 1.0 - 1e-9 <= qta and qtb <= q0_first + 1e-9:
        alpha_a = max(0.0, min(1.0, 1.0 + (qta - q0_first)))
        alpha_b = max(0.0, min(1.0, 1.0 + (qtb - q0_first)))
        return _restrict_bridge_subspan(orig_ep.headBridgeSpan, alpha_a, alpha_b, dy_us, s_float)
    if orig_ep.tailBridgeSpan is not None and q_last - 1e-9 <= qta and qtb <= q_last + 1.0 + 1e-9:
        alpha_a = max(0.0, min(1.0, qta - q_last))
        alpha_b = max(0.0, min(1.0, qtb - q_last))
        return _restrict_bridge_subspan(orig_ep.tailBridgeSpan, alpha_a, alpha_b, dy_us, s_float)

    ev_a = _eval_epoch_ref_curve(orig_ep, orig_pchip, qta + 1e-7)
    ev_b = _eval_epoch_ref_curve(orig_ep, orig_pchip, qtb - 1e-7)
    if ev_a is None or ev_b is None:
        return None
    drv_a, drv_b = max(0.0, ev_a[2] / s_float), max(0.0, ev_b[2] / s_float)
    if abs(drv_a - dy_us) <= 1.0 and abs(drv_b - dy_us) <= 1.0:
        return None
    ma, mb = _fit_valid_hermite_pair(dy_us, 1.0, drv_a, drv_b)
    return EpochBoundaryBridgeSpan(dyUs=dy_us, interp="pchip", startSlopeUsPerBeat=ma, endSlopeUsPerBeat=mb)


def _transfer_canonical_interval_interp(
    epoch: L1PulseEpoch,
    gauge: L0EpochGauge,
    pchip_params: dict[int, tuple[float, float, float, float]],
    kfa: L1BeatKeyframe,
    kfb: L1BeatKeyframe,
) -> None:
    s_rat = gauge.scale_ratio
    s_float = gauge.scale_float
    phi_rat = gauge.phaseOffset
    qa, qb = kfa.qRef, kfb.qRef
    qta = ((Rational(qa, 1) - phi_rat) / s_rat).to_float()
    qtb = ((Rational(qb, 1) - phi_rat) / s_rat).to_float()
    orig_kfs = epoch.keyframes
    host_k: int | None = None
    for k_orig in range(len(orig_kfs) - 1):
        if orig_kfs[k_orig].qRef - 1e-9 <= qta and qtb <= orig_kfs[k_orig + 1].qRef + 1e-9:
            host_k = k_orig
            break

    dy_sub = _interval_dy_us(kfa, kfb)
    dq_sub = float(qb - qa)
    sec_sub = dy_sub / dq_sub
    if host_k is None:
        ev_a = _eval_epoch_ref_curve(epoch, pchip_params, qta + 1e-7)
        ev_b = _eval_epoch_ref_curve(epoch, pchip_params, qtb - 1e-7)
        drv_a = (ev_a[2] / s_float) if ev_a is not None else sec_sub
        drv_b = (ev_b[2] / s_float) if ev_b is not None else sec_sub
        if abs(drv_a - sec_sub) <= 1.0 and abs(drv_b - sec_sub) <= 1.0:
            kfa.interpToNext = "linear"
        else:
            kfa.interpToNext = "pchip"
            ma_f, mb_f = _fit_valid_hermite_pair(dy_sub, dq_sub, max(0.0, drv_a), max(0.0, drv_b))
            kfa.pinnedRightSlopeUsPerBeat = ma_f
            kfa.pinnedNextLeftSlopeUsPerBeat = mb_f
        return

    ok0, ok1 = orig_kfs[host_k], orig_kfs[host_k + 1]
    oqa, oqb = float(ok0.qRef), float(ok1.qRef)
    interp = ok0.interpToNext
    if interp == "linear":
        kfa.interpToNext = "linear"
    elif interp == "quad_ramp":
        s = float(ok0.rampSkew)
        ua = (qta - oqa) / (oqb - oqa)
        ub = (qtb - oqa) / (oqb - oqa)
        denom = (1.0 - s) + s * (ua + ub)
        skew_sub = (s * (ub - ua) / denom) if abs(denom) > 1e-12 else 0.0
        if abs(skew_sub) < 1.0 and (1.0 - abs(skew_sub)) * sec_sub >= 100_500.0:
            kfa.interpToNext = "quad_ramp"
            kfa.rampSkew = skew_sub
        else:
            kfa.interpToNext = "linear"
    elif interp == "pchip":
        dy_p, dq_p, m0, m1 = pchip_params[host_k]
        alpha_a = max(0.0, min(1.0, (qta - oqa) / dq_p))
        alpha_b = max(0.0, min(1.0, (qtb - oqa) / dq_p))
        ma = max(0.0, eval_hermite_deriv(alpha_a, dy_p, dq_p, m0, m1) / s_float)
        mb = max(0.0, eval_hermite_deriv(alpha_b, dy_p, dq_p, m0, m1) / s_float)
        kfa.interpToNext = "pchip"
        if abs(alpha_a) > 1e-9 or abs(alpha_b - 1.0) > 1e-9 or ok0.pinnedRightSlopeUsPerBeat is not None:
            kfa.pinnedRightSlopeUsPerBeat = ma
            kfa.pinnedNextLeftSlopeUsPerBeat = mb


def _canonicalize_epoch_to_identity_gauge(
    epoch: L1PulseEpoch,
    gauge: L0EpochGauge,
) -> tuple[L1PulseEpoch, L0EpochGauge]:
    """Canonicalize an epoch with non-identity L0 gauge into 1x phase=0 reference keyframes."""
    if gauge.scaleNum == 1 and gauge.scaleDen == 1 and gauge.phaseOffset == Rational(0, 1):
        return copy.deepcopy(epoch), L0EpochGauge(
            epochId=epoch.id,
            scaleNum=1,
            scaleDen=1,
            phaseOffset=Rational(0, 1),
            meter=copy.deepcopy(gauge.meter),
            downbeatModQ=gauge.downbeatModQ,
        )

    pchip_params = _compute_epoch_pchip_params(epoch.keyframes, [])
    active_eval = _evaluate_active_beats_on_gauge(epoch, gauge, pchip_params)
    if not active_eval:
        return copy.deepcopy(epoch), copy.deepcopy(gauge)

    sorted_knots = _collect_canonical_knot_qs(epoch, gauge, active_eval)
    new_kfs: list[L1BeatKeyframe] = []
    for q in sorted_knots:
        at_us, sub_off, _drv, orig_kf = active_eval[q]
        new_kfs.append(
            L1BeatKeyframe(
                qRef=q,
                atUs=at_us,
                holdUs=int(orig_kf.holdUs) if orig_kf is not None else 0,
                interpToNext="linear",
                rampSkew=0.0,
                subUsOffset=sub_off,
                pinnedBeatId=orig_kf.pinnedBeatId if orig_kf is not None else None,
                lockKind=orig_kf.lockKind if orig_kf is not None else "none",
                downbeat=orig_kf.downbeat if orig_kf is not None else None,
            )
        )

    for idx_i in range(len(new_kfs) - 1):
        _transfer_canonical_interval_interp(epoch, gauge, pchip_params, new_kfs[idx_i], new_kfs[idx_i + 1])

    s_float = gauge.scale_float
    phi_float = gauge.phaseOffset.to_float()
    qref_min = epoch.keyframes[0].qRef
    valid_qs_sorted = sorted(active_eval.keys())
    valid_q0, valid_qlast = valid_qs_sorted[0], valid_qs_sorted[-1]

    tail_us = int(round(epoch.tailBeatSpanUs / s_float)) if epoch.tailBeatSpanUs is not None else None
    if tail_us is not None:
        tail_us = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, tail_us))
    if len(new_kfs) == 1 and tail_us is None:
        tail_us = 500_000

    head_us = int(round(epoch.headBeatSpanUs / s_float)) if epoch.headBeatSpanUs is not None else None
    head_bridge: EpochBoundaryBridgeSpan | None = None
    tail_bridge: EpochBoundaryBridgeSpan | None = None
    ev_prev = _eval_epoch_ref_curve(epoch, pchip_params, (float(valid_q0 - 1) - phi_float) / s_float)
    if ev_prev is not None:
        p_rnd = _floor_half_up(ev_prev[1])
        head_bridge = _build_boundary_bridge_span(
            epoch, gauge, pchip_params, valid_q0 - 1, valid_q0,
            ev_prev[0] + p_rnd, _clamp_sub_us_offset(ev_prev[1] - float(p_rnd)), 0,
            new_kfs[0].atUs, new_kfs[0].subUsOffset,
        )
    ev_next = _eval_epoch_ref_curve(epoch, pchip_params, (float(valid_qlast + 1) - phi_float) / s_float)
    if ev_next is not None and new_kfs[-1].holdUs == 0:
        n_rnd = _floor_half_up(ev_next[1])
        tail_bridge = _build_boundary_bridge_span(
            epoch, gauge, pchip_params, valid_qlast, valid_qlast + 1,
            new_kfs[-1].atUs, new_kfs[-1].subUsOffset, new_kfs[-1].holdUs,
            ev_next[0] + n_rnd, _clamp_sub_us_offset(ev_next[1] - float(n_rnd)),
        )
    if head_us is None and (qref_min * s_float + phi_float < float(valid_q0) - 1e-9):
        q_start_orig = max(float(valid_q0) - 1.0, qref_min * s_float + phi_float)
        ev_lead = _eval_epoch_ref_curve(epoch, pchip_params, (q_start_orig - phi_float) / s_float)
        if ev_lead is not None:
            dt_lead_us = float(int(new_kfs[0].atUs) - int(ev_lead[0])) + (
                float(new_kfs[0].subUsOffset) - float(ev_lead[1])
            )
            dq_lead = float(valid_q0) - q_start_orig
            if dq_lead > 1e-6:
                est_head = int(round(dt_lead_us / dq_lead))
                head_us = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, est_head))
    elif head_us is not None:
        head_us = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, head_us))
    if head_bridge is not None and head_us is None:
        head_us = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, int(round(head_bridge.dyUs))))
    if tail_bridge is not None and tail_us is None:
        tail_us = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, int(round(tail_bridge.dyUs))))

    ep_out = L1PulseEpoch(
        id=epoch.id,
        rangeUs=epoch.rangeUs,
        regime=epoch.regime,
        junctionFromPrev=epoch.junctionFromPrev,
        keyframes=new_kfs,
        tailBeatSpanUs=tail_us,
        headBeatSpanUs=head_us,
        headBridgeSpan=head_bridge,
        tailBridgeSpan=tail_bridge,
        lockedByKeepSpanId=epoch.lockedByKeepSpanId,
        label=epoch.label,
    )
    g_out = L0EpochGauge(
        epochId=epoch.id,
        scaleNum=1,
        scaleDen=1,
        phaseOffset=Rational(0, 1),
        meter=copy.deepcopy(gauge.meter),
        downbeatModQ=gauge.downbeatModQ,
    )
    return ep_out, g_out


def _restrict_epoch_keyframes(
    orig_ep: L1PulseEpoch,
    orig_pchip: dict[int, tuple[float, float, float, float]],
    q_lo: int,
    q_hi: int,
    *,
    freeze_slopes_and_locks: bool,
    boundary_lock_left: str = "none",
    boundary_lock_right: str = "none",
) -> list[L1BeatKeyframe]:
    """Restrict an identity-gauge PulseEpoch's reference spline onto [q_lo, q_hi] with exact subUsOffset."""
    orig_kfs = orig_ep.keyframes
    n_orig = len(orig_kfs)
    kf_by_q: dict[int, L1BeatKeyframe] = {}

    for kf in orig_kfs:
        if q_lo <= kf.qRef <= q_hi:
            c = copy.deepcopy(kf)
            if freeze_slopes_and_locks and c.lockKind == "none":
                c.lockKind = "keep_interior"
            kf_by_q[c.qRef] = c

    def _find_host_interval(qa: int, qb: int) -> int:
        for idx in range(n_orig - 1):
            if orig_kfs[idx].qRef <= qa and qb <= orig_kfs[idx + 1].qRef:
                return idx
        raise IRValidationError(f"Cannot locate host keyframe interval for [{qa}, {qb}] in '{orig_ep.id}'")

    def _materialize_boundary(q_val: int, lock_kind: str) -> None:
        if q_val in kf_by_q:
            if lock_kind != "none" and kf_by_q[q_val].lockKind == "none":
                kf_by_q[q_val].lockKind = lock_kind
            return
        ev = _eval_epoch_ref_curve(orig_ep, orig_pchip, float(q_val))
        if ev is None:
            raise IRValidationError(f"Cannot evaluate q={q_val} on '{orig_ep.id}'")
        anchor_int, off_float, _ = ev
        host_k = _find_host_interval(q_val, q_val)
        exact_lin = _exact_linear_eval(orig_ep, Fraction(q_val, 1))
        if exact_lin is not None:
            at_us_val = exact_lin[0] + exact_lin[1]
            sub_off = exact_lin[2]
        else:
            rounded_off = _floor_half_up(off_float)
            at_us_val = anchor_int + rounded_off
            sub_off = _clamp_sub_us_offset(float(off_float - float(rounded_off)))
        kf_by_q[q_val] = L1BeatKeyframe(
            qRef=q_val,
            atUs=at_us_val,
            holdUs=0,
            interpToNext=orig_kfs[host_k].interpToNext,
            rampSkew=0.0,
            subUsOffset=sub_off,
            lockKind=lock_kind,
        )

    _materialize_boundary(q_lo, boundary_lock_left)
    _materialize_boundary(q_hi, boundary_lock_right)

    s_qs = sorted(kf_by_q.keys())
    for idx_i in range(len(s_qs) - 1):
        qa, qb = s_qs[idx_i], s_qs[idx_i + 1]
        k = _find_host_interval(qa, qb)
        ok0, ok1 = orig_kfs[k], orig_kfs[k + 1]
        oqa, oqb = float(ok0.qRef), float(ok1.qRef)
        interp = ok0.interpToNext
        kfa = kf_by_q[qa]
        kfa.interpToNext = interp

        if interp == "quad_ramp":
            s = float(ok0.rampSkew)
            ua = (float(qa) - oqa) / (oqb - oqa)
            ub = (float(qb) - oqa) / (oqb - oqa)
            denom = (1.0 - s) + s * (ua + ub)
            kfa.rampSkew = (s * (ub - ua) / denom) if abs(denom) > 1e-12 else 0.0
            kfa.pinnedRightSlopeUsPerBeat = None
            kfa.pinnedNextLeftSlopeUsPerBeat = None
        elif interp == "pchip":
            kfa.rampSkew = 0.0
            dy_p, dq_p, m0, m1 = orig_pchip[k]
            alpha_a = (float(qa) - oqa) / dq_p
            alpha_b = (float(qb) - oqa) / dq_p
            # Identity-gauge qRef coordinates: no s_float division and no 3*secant_sub clamp (exact cubic closure)
            ma = max(0.0, eval_hermite_deriv(alpha_a, dy_p, dq_p, m0, m1))
            mb = max(0.0, eval_hermite_deriv(alpha_b, dy_p, dq_p, m0, m1))
            kfa.pinnedRightSlopeUsPerBeat = ma
            kfa.pinnedNextLeftSlopeUsPerBeat = mb
        else:
            kfa.rampSkew = 0.0
            kfa.pinnedRightSlopeUsPerBeat = None
            kfa.pinnedNextLeftSlopeUsPerBeat = None

    last_kf = kf_by_q[s_qs[-1]]
    last_kf.pinnedRightSlopeUsPerBeat = None
    last_kf.pinnedNextLeftSlopeUsPerBeat = None
    return [kf_by_q[q] for q in s_qs]


def _resolve_split_bridges(
    ep: L1PulseEpoch,
    orig_pchip: dict[int, tuple[float, float, float, float]],
    sub_kfs: list[L1BeatKeyframe],
    *,
    need_head: bool,
    need_tail: bool,
) -> tuple[EpochBoundaryBridgeSpan | None, EpochBoundaryBridgeSpan | None]:
    """Compute `(headBridgeSpan, tailBridgeSpan)` for a restricted 1x sub-epoch, carrying forward on chained re-splits."""
    if not sub_kfs or not ep.keyframes:
        return None, None
    q_first_orig, q_last_orig = ep.keyframes[0].qRef, ep.keyframes[-1].qRef
    kf_first, kf_last = sub_kfs[0], sub_kfs[-1]
    q_lo, q_hi = kf_first.qRef, kf_last.qRef
    id_gauge = L0EpochGauge(epochId=ep.id)
    hold_by_q = {kf.qRef: int(kf.holdUs) for kf in ep.keyframes if int(kf.holdUs) > 0}

    head_bridge: EpochBoundaryBridgeSpan | None = None
    if need_head:
        if q_lo > q_first_orig:
            ev_prev = _eval_epoch_ref_curve(ep, orig_pchip, float(q_lo - 1))
            if ev_prev is not None:
                rnd_p = _floor_half_up(ev_prev[1])
                head_bridge = _build_boundary_bridge_span(
                    ep,
                    id_gauge,
                    orig_pchip,
                    q_lo - 1,
                    q_lo,
                    ev_prev[0] + rnd_p,
                    _clamp_sub_us_offset(ev_prev[1] - float(rnd_p)),
                    hold_by_q.get(q_lo - 1, 0),
                    kf_first.atUs,
                    kf_first.subUsOffset,
                )
        elif q_lo == q_first_orig and ep.headBridgeSpan is not None:
            head_bridge = copy.deepcopy(ep.headBridgeSpan)

    tail_bridge: EpochBoundaryBridgeSpan | None = None
    if need_tail and kf_last.holdUs == 0:
        if q_hi < q_last_orig:
            ev_next = _eval_epoch_ref_curve(ep, orig_pchip, float(q_hi + 1))
            if ev_next is not None:
                rnd_n = _floor_half_up(ev_next[1])
                tail_bridge = _build_boundary_bridge_span(
                    ep,
                    id_gauge,
                    orig_pchip,
                    q_hi,
                    q_hi + 1,
                    kf_last.atUs,
                    kf_last.subUsOffset,
                    kf_last.holdUs,
                    ev_next[0] + rnd_n,
                    _clamp_sub_us_offset(ev_next[1] - float(rnd_n)),
                )
        elif q_hi == q_last_orig and ep.tailBridgeSpan is not None:
            tail_bridge = copy.deepcopy(ep.tailBridgeSpan)

    return head_bridge, tail_bridge
