# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Deterministic L0 -> L1 -> L2 forward renderer (exact integer Us and smooth float64 seconds)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .curve import (
    _compute_epoch_pchip_params,
    _eval_epoch_int_us,
    _eval_epoch_ref_curve,
    _sub_offset_to_fraction,
    _swing_warp_int,
    swing_warp,
)
from .serialization import (
    RenderedBeat,
    RenderedGrammar,
    RenderedMicroEvent,
    RhythmGrammarDocument,
    SmoothRenderedGrammar,
)
from .types import (
    _ROLE_PRIORITY,
    VALID_STAGES,
    IRValidationError,
    L0EpochGauge,
    L1BreakSpan,
    L1PulseEpoch,
    L1StandaloneBeat,
    L2MicroSpan,
    Rational,
    _floor_half_up,
    _format_tuplet_kind,
    us_to_sample,
)


def _micro_kind_for_division(div_i: int, num_rem: int) -> str:
    if div_i <= 4:
        g = math.gcd(num_rem, div_i)
        eff_den = div_i // g
        if eff_den in (2, 3, 4):
            return f"sub_1_{eff_den}"
        return f"sub_1_{eff_den}"
    return f"sub_1_{int(div_i)}"


def _active_q_bounds(
    el: L1PulseEpoch,
    s_float: float,
    phi_rat: Rational,
    phi_float: float,
) -> tuple[int, int]:
    qref_min = el.keyframes[0].qRef
    qref_max = el.keyframes[-1].qRef
    has_head = el.headBeatSpanUs is not None or el.headBridgeSpan is not None
    has_tail = el.tailBeatSpanUs is not None or el.tailBridgeSpan is not None
    qref_lo_eff = (float(qref_min) - 1.0 + 1e-7) if has_head else float(qref_min)
    qref_hi_eff = (float(qref_max) + 1.0 - 1e-7) if (has_tail and phi_rat != Rational(0, 1)) else float(qref_max)
    q_act_lo = int(math.ceil(qref_lo_eff * s_float + phi_float - 1e-9))
    q_act_hi = int(math.floor(qref_hi_eff * s_float + phi_float + 1e-9))
    return q_act_lo, q_act_hi


def _render_standalone_beat(
    el: L1StandaloneBeat,
    obs_lookup: dict[tuple[str, int], Any],
    sr: int,
) -> RenderedBeat:
    obs = obs_lookup.get((el.id, 0))
    p_anc = float(obs.pAnchored) if obs is not None else 1.0
    real = "anchored" if p_anc >= 0.5 else "virtual"
    dom_ch = obs.dominantChannel if obs is not None else "transient_sharp"
    is_db = el.downbeat is True
    db_out = True if is_db else (False if el.downbeat is False else None)
    return RenderedBeat(
        epochId=el.id,
        q=0,
        atUs=int(el.atUs),
        sample=us_to_sample(el.atUs, sr),
        holdUs=int(el.holdUs),
        downbeat=db_out,
        realization=real,
        pAnchored=p_anc,
        dominantChannel=dom_ch,
        kind="downbeat" if is_db else f"beat_{real}",
        isStandalone=True,
        pinnedBeatId=el.pinnedBeatId,
        lockKind=el.lockKind,
    )


def _resolve_downbeat_flag(q: int, kf_match: Any, gauge: L0EpochGauge) -> bool | None:
    if kf_match is not None and kf_match.downbeat is not None:
        return bool(kf_match.downbeat)
    if gauge.meter is not None and gauge.downbeatModQ is not None:
        return ((q - int(gauge.downbeatModQ)) % int(gauge.meter.numerator)) == 0
    return None


def _render_pulse_epoch_beats(
    el: L1PulseEpoch,
    gauge: L0EpochGauge,
    locked_spans: list[tuple[int, int]],
    obs_lookup: dict[tuple[str, int], Any],
    sr: int,
    all_beats: list[RenderedBeat],
) -> tuple[dict[str, Any], dict[str, Any]]:
    s_rat = gauge.scale_ratio
    s_float = gauge.scale_float
    phi_rat = gauge.phaseOffset
    phi_float = phi_rat.to_float()

    pchip_params = _compute_epoch_pchip_params(el.keyframes, locked_spans)
    kf_by_qref = {kf.qRef: kf for kf in el.keyframes}
    q_act_lo, q_act_hi = _active_q_bounds(el, s_float, phi_rat, phi_float)

    epoch_beats_by_q: dict[int, int] = {}
    hold_act_by_q: dict[int, int] = {}
    emitted_count = 0

    s_num = int(gauge.scaleNum)
    s_den = int(gauge.scaleDen)
    phi_num = int(phi_rat.num)
    phi_den = int(phi_rat.den)
    qd_beat = phi_den * s_num

    for q in range(q_act_lo, q_act_hi + 1):
        qn_beat = (q * phi_den - phi_num) * s_den
        at_us = _eval_epoch_int_us(el, pchip_params, qn_beat, qd_beat)
        if at_us is None:
            continue
        if not (el.rangeUs[0] <= at_us <= el.rangeUs[1]):
            continue

        kf_match = kf_by_qref.get(qn_beat // qd_beat) if (qn_beat % qd_beat == 0) else None
        hold_q = int(kf_match.holdUs) if kf_match is not None else 0
        epoch_beats_by_q[q] = at_us
        hold_act_by_q[q] = hold_q

        if el.junctionFromPrev == "continuous" and all_beats and all_beats[-1].atUs == at_us:
            continue

        db_val = _resolve_downbeat_flag(q, kf_match, gauge)
        obs = obs_lookup.get((el.id, q))
        p_anc = float(obs.pAnchored) if obs is not None else 1.0
        real = "anchored" if p_anc >= 0.5 else "virtual"
        dom_ch = obs.dominantChannel if obs is not None else "transient_sharp"
        is_db = db_val is True

        all_beats.append(
            RenderedBeat(
                epochId=el.id,
                q=q,
                atUs=at_us,
                sample=us_to_sample(at_us, sr),
                holdUs=hold_q,
                downbeat=db_val,
                realization=real,
                pAnchored=p_anc,
                dominantChannel=dom_ch,
                kind="downbeat" if is_db else f"beat_{real}",
                isStandalone=False,
                pinnedBeatId=kf_match.pinnedBeatId if kf_match is not None else None,
                lockKind=kf_match.lockKind if kf_match is not None else "none",
            )
        )
        emitted_count += 1

    ordered_qs = sorted(epoch_beats_by_q.keys())
    for idx_q in range(len(ordered_qs) - 1):
        qa, qb = ordered_qs[idx_q], ordered_qs[idx_q + 1]
        span_eff = epoch_beats_by_q[qb] - epoch_beats_by_q[qa] - hold_act_by_q.get(qa, 0)
        if span_eff <= 0:
            raise IRValidationError(
                f"Non-positive effective beat span P_eff({qa})={span_eff} us in pulse_epoch '{el.id}'"
            )

    ctx = {
        "epoch": el,
        "gauge": gauge,
        "pchip_params": pchip_params,
        "beats_by_q": epoch_beats_by_q,
        "hold_by_q": hold_act_by_q,
        "q_min_act": ordered_qs[0] if ordered_qs else q_act_lo,
        "q_max_act": ordered_qs[-1] if ordered_qs else q_act_hi,
    }
    summary = {
        "id": el.id,
        "kind": "pulse_epoch",
        "rangeUs": list(el.rangeUs),
        "beatCount": emitted_count,
        "keyframeCount": len(el.keyframes),
    }
    return ctx, summary


def _eval_micro_pos_int(
    ms: L2MicroSpan,
    ctx: dict[str, Any],
    overrides_map: dict[Rational, int],
    dwell_windows: list[tuple[int, int]],
    epoch_beat_times_set: set[int],
    swing_params: tuple[int, int, int] | None,
    q_pos: Rational,
    apply_swing: bool,
    kind_str: str,
) -> int | None:
    el: L1PulseEpoch = ctx["epoch"]
    gauge: L0EpochGauge = ctx["gauge"]
    p_num = q_pos.num
    p_den = q_pos.den
    q_floor = p_num // p_den

    if p_den != 1 and ctx["hold_by_q"].get(q_floor, 0) > 0:
        return None
    if q_floor > ctx["q_max_act"] or q_floor < ctx["q_min_act"] - 1:
        return None

    if apply_swing and p_den != 1 and swing_params is not None:
        g_sw, r_num, r_den = swing_params
        wf_n, wf_d = _swing_warp_int(p_num - q_floor * p_den, p_den, g_sw, r_num, r_den)
        w_num = q_floor * wf_d + wf_n
        w_den = wf_d
        q_tilde_f: float | None = (
            float(q_floor) + swing_warp(float(p_num - q_floor * p_den) / float(p_den), ms.swing) - gauge.phaseOffset.to_float()
        ) / gauge.scale_float
    else:
        w_num = p_num
        w_den = p_den
        q_tilde_f = None

    phi_num = gauge.phaseOffset.num
    phi_den = gauge.phaseOffset.den
    qn = (w_num * phi_den - phi_num * w_den) * gauge.scaleDen
    qd = w_den * phi_den * gauge.scaleNum
    base_us = _eval_epoch_int_us(el, ctx["pchip_params"], qn, qd, q_tilde_f)
    if base_us is None:
        return None
    at_us = base_us + overrides_map.get(q_pos, 0)
    if not (el.rangeUs[0] <= at_us <= el.rangeUs[1]):
        return None
    if ms.clipRangeUs is not None and not (ms.clipRangeUs[0] <= at_us <= ms.clipRangeUs[1]):
        return None
    for d_lo, d_hi in dwell_windows:
        if d_lo <= at_us <= d_hi:
            if not (kind_str == "group_head" and at_us == d_lo and d_lo in epoch_beat_times_set):
                return None
    return at_us


def _emit_micro_subdivisions_int(
    ms: L2MicroSpan,
    ctx: dict[str, Any],
    sr: int,
    eval_fn: Any,
    all_micro: list[RenderedMicroEvent],
) -> None:
    if ms.grouping is not None and not ms.grouping.emitSubdivisions:
        return
    el: L1PulseEpoch = ctx["epoch"]
    q_iter_lo = max(ctx["q_min_act"] - 1, int(math.floor(ms.qStart.to_float())))
    q_iter_hi = min(ctx["q_max_act"], int(math.ceil(ms.qEnd.to_float())) - 1)
    seen_sub_coords: set[Rational] = set()
    for div_i in sorted(ms.divisions):
        if div_i <= 1:
            continue
        for q_int in range(q_iter_lo, q_iter_hi + 1):
            for j in range(1, div_i):
                q_pos = Rational(q_int * div_i + j, div_i)
                if not (ms.qStart <= q_pos < ms.qEnd) or q_pos in seen_sub_coords:
                    continue
                seen_sub_coords.add(q_pos)
                k_sub = _micro_kind_for_division(div_i, j)
                at_us = eval_fn(q_pos, True, k_sub)
                if at_us is not None:
                    all_micro.append(
                        RenderedMicroEvent(
                            microSpanId=ms.id,
                            epochId=el.id,
                            q=q_pos.to_float(),
                            qRational=q_pos,
                            atUs=at_us,
                            sample=us_to_sample(at_us, sr),
                            kind=k_sub,
                            division=div_i,
                        )
                    )


def _emit_micro_tuplets_int(
    ms: L2MicroSpan,
    ctx: dict[str, Any],
    sr: int,
    eval_fn: Any,
    all_micro: list[RenderedMicroEvent],
) -> None:
    el: L1PulseEpoch = ctx["epoch"]
    for st in ms.spanTuplets:
        span_rat = st.span_beats_rational
        k_tup = _format_tuplet_kind(st.count, st.spanBeats)
        win_start = ms.qStart
        while win_start < ms.qEnd:
            for j in range(0, st.count):
                q_pos = win_start + span_rat * Rational(j, st.count)
                if q_pos >= ms.qEnd:
                    break
                if q_pos.is_integer():
                    continue
                at_us = eval_fn(q_pos, False, k_tup)
                if at_us is not None:
                    all_micro.append(
                        RenderedMicroEvent(
                            microSpanId=ms.id,
                            epochId=el.id,
                            q=q_pos.to_float(),
                            qRational=q_pos,
                            atUs=at_us,
                            sample=us_to_sample(at_us, sr),
                            kind=k_tup,
                            division=st.count,
                        )
                    )
            win_start = win_start + span_rat


def _emit_micro_grouping_int(
    ms: L2MicroSpan,
    ctx: dict[str, Any],
    sr: int,
    eval_fn: Any,
    all_micro: list[RenderedMicroEvent],
) -> None:
    if ms.grouping is None:
        return
    el: L1PulseEpoch = ctx["epoch"]
    c_cells = 0
    step_idx = 0
    steps = ms.grouping.steps
    base_div = ms.grouping.baseDivision
    mask = ms.grouping.activeStepMask
    roles = ms.grouping.stepRoles
    weights = ms.grouping.stepWeights
    while True:
        q_pos = ms.qStart + Rational(c_cells, base_div)
        if q_pos >= ms.qEnd:
            break
        is_active = True if mask is None else bool(mask[step_idx % len(mask)])
        step_val = int(steps[step_idx % len(steps)])
        role_val = str(roles[step_idx % len(roles)]) if roles is not None else None
        weight_val = float(weights[step_idx % len(weights)]) if weights is not None else None
        if is_active:
            at_us = eval_fn(q_pos, True, "group_head")
            if at_us is not None:
                all_micro.append(
                    RenderedMicroEvent(
                        microSpanId=ms.id,
                        epochId=el.id,
                        q=q_pos.to_float(),
                        qRational=q_pos,
                        atUs=at_us,
                        sample=us_to_sample(at_us, sr),
                        kind="group_head",
                        groupStep=step_val,
                        role=role_val,
                        accentWeight=weight_val,
                    )
                )
        c_cells += step_val
        step_idx += 1


def _dedup_and_sort_micro_events(all_micro: list[RenderedMicroEvent]) -> list[RenderedMicroEvent]:
    dedup_by_at_kind: dict[tuple[int, str], RenderedMicroEvent] = {}
    for ev in all_micro:
        key = (ev.atUs, ev.kind)
        prev = dedup_by_at_kind.get(key)
        if prev is None:
            dedup_by_at_kind[key] = ev
        else:
            p_new = (
                _ROLE_PRIORITY.get(ev.role, 0),
                ev.accentWeight if ev.accentWeight is not None else -1.0,
            )
            p_old = (
                _ROLE_PRIORITY.get(prev.role, 0),
                prev.accentWeight if prev.accentWeight is not None else -1.0,
            )
            if p_new > p_old:
                dedup_by_at_kind[key] = ev
    return sorted(dedup_by_at_kind.values(), key=lambda e: (e.atUs, e.kind, e.q))


def _render_grammar_unchecked(doc: RhythmGrammarDocument) -> RenderedGrammar:
    sr = int(doc.sampleRateHz)
    locked_spans = [kl.rangeUs for kl in doc.l3HardLocks.keepLocks if kl.stage in VALID_STAGES]
    obs_lookup = {(m.epochId, m.q): m for m in doc.l3ObservationMasks}

    all_beats: list[RenderedBeat] = []
    all_micro: list[RenderedMicroEvent] = []
    break_ranges: list[tuple[int, int]] = []
    epoch_summaries: list[dict[str, Any]] = []
    epoch_eval_ctx: dict[str, dict[str, Any]] = {}

    for el in doc.l1Timeline:
        if isinstance(el, L1BreakSpan):
            break_ranges.append(el.rangeUs)
            epoch_summaries.append(
                {"id": el.id, "kind": "break_span", "rangeUs": list(el.rangeUs), "beatCount": 0, "keyframeCount": 0}
            )
        elif isinstance(el, L1StandaloneBeat):
            all_beats.append(_render_standalone_beat(el, obs_lookup, sr))
            epoch_summaries.append(
                {"id": el.id, "kind": "standalone_beat", "atUs": int(el.atUs), "beatCount": 1, "keyframeCount": 1}
            )
        else:
            ctx, summary = _render_pulse_epoch_beats(
                el, doc.gauge_for(el.id), locked_spans, obs_lookup, sr, all_beats
            )
            epoch_eval_ctx[el.id] = ctx
            epoch_summaries.append(summary)

    for ms in doc.l2MicroSpans:
        ctx = epoch_eval_ctx.get(ms.epochId)
        if ctx is None:
            continue
        el_ep: L1PulseEpoch = ctx["epoch"]
        overrides_map = {ms.qStart + ov.qOffset: int(ov.deltaUs) for ov in ms.microOverrides}
        dwell_windows = [
            (int(kf.atUs), int(kf.atUs) + int(kf.holdUs)) for kf in el_ep.keyframes if int(kf.holdUs) > 0
        ]
        epoch_beat_times_set = set(ctx["beats_by_q"].values())
        swing_params: tuple[int, int, int] | None = None
        if ms.swing is not None:
            g_sw = int(ms.swing.gridDiv)
            if g_sw < 1:
                raise IRValidationError(f"Invalid swing gridDiv: {g_sw}")
            r_sw = _sub_offset_to_fraction(ms.swing.ratio)
            swing_params = (g_sw, r_sw.numerator, r_sw.denominator)

        def _eval_fn(q_pos: Rational, apply_swing: bool, kind_str: str = "sub") -> int | None:
            return _eval_micro_pos_int(
                ms, ctx, overrides_map, dwell_windows, epoch_beat_times_set, swing_params, q_pos, apply_swing, kind_str
            )

        _emit_micro_subdivisions_int(ms, ctx, sr, _eval_fn, all_micro)
        _emit_micro_tuplets_int(ms, ctx, sr, _eval_fn, all_micro)
        _emit_micro_grouping_int(ms, ctx, sr, _eval_fn, all_micro)

    return RenderedGrammar(
        version=doc.version,
        durationUs=doc.durationUs,
        sampleRateHz=sr,
        beats=all_beats,
        microEvents=_dedup_and_sort_micro_events(all_micro),
        breakRangesUs=break_ranges,
        epochSummaries=epoch_summaries,
    )


def render_grammar(doc_or_dict: RhythmGrammarDocument | dict[str, Any]) -> RenderedGrammar:
    """Validate and deterministically forward-render L0 -> L1 -> L2 into exact int64 Us wire events."""
    from .validate import validate_ir

    doc = RhythmGrammarDocument.from_dict(doc_or_dict)
    errs = validate_ir(doc)
    if errs:
        raise IRValidationError("IR validation failed:\n- " + "\n- ".join(errs))
    return _render_grammar_unchecked(doc)


def _collect_grouping_integer_heads(
    doc: RhythmGrammarDocument,
) -> dict[str, list[tuple[Rational, Rational, set[int]]]]:
    grouping_covered_epochs: dict[str, list[tuple[Rational, Rational, set[int]]]] = {}
    for ms in doc.l2MicroSpans:
        if ms.grouping is None:
            continue
        heads_int: set[int] = set()
        c_cells = 0
        step_idx = 0
        steps = ms.grouping.steps
        mask = ms.grouping.activeStepMask
        while True:
            qp = ms.qStart + Rational(c_cells, ms.grouping.baseDivision)
            if qp >= ms.qEnd:
                break
            active = True if mask is None else bool(mask[step_idx % len(mask)])
            if active and qp.is_integer():
                heads_int.add(qp.num)
            c_cells += int(steps[step_idx % len(steps)])
            step_idx += 1
        grouping_covered_epochs.setdefault(ms.epochId, []).append((ms.qStart, ms.qEnd, heads_int))
    return grouping_covered_epochs


def _collect_smooth_curve_penalties(
    el: L1PulseEpoch,
    pchip_params: dict[int, tuple[float, float, float, float]],
    quad_rhos: list[float],
    pchip_log_ratios: list[float],
) -> None:
    for k in range(len(el.keyframes) - 1):
        kf0 = el.keyframes[k]
        if kf0.interpToNext == "quad_ramp":
            s_clamped = max(-0.999, min(0.999, float(kf0.rampSkew)))
            quad_rhos.append(math.log((1.0 + s_clamped) / (1.0 - s_clamped)))
        if k + 1 < len(el.keyframes) - 1:
            kf_mid = el.keyframes[k + 1]
            if kf0.interpToNext == "pchip" and kf_mid.interpToNext == "pchip" and kf_mid.holdUs == 0:
                m_left = pchip_params[k][3]
                m_right = pchip_params[k + 1][2]
                if m_left > 1.0 and m_right > 1.0:
                    pchip_log_ratios.append(math.log(m_right / m_left))


def _render_smooth_pulse_epoch(
    el: L1PulseEpoch,
    gauge: L0EpochGauge,
    locked_spans: list[tuple[int, int]],
    state: dict[str, Any],
) -> dict[str, Any]:
    s_rat = gauge.scale_ratio
    s_float = gauge.scale_float
    phi_rat = gauge.phaseOffset
    phi_float = phi_rat.to_float()
    pchip_params = _compute_epoch_pchip_params(el.keyframes, locked_spans)
    kf_by_qref = {kf.qRef: kf for kf in el.keyframes}

    _collect_smooth_curve_penalties(el, pchip_params, state["quad_rhos"], state["pchip_log_ratios"])
    q_act_lo, q_act_hi = _active_q_bounds(el, s_float, phi_rat, phi_float)

    ep_beats_s: dict[int, float] = {}
    ep_holds_s: dict[int, float] = {}
    ep_hold_us: dict[int, int] = {}

    for q in range(q_act_lo, q_act_hi + 1):
        q_tilde_rat = (Rational(q, 1) - phi_rat) / s_rat
        ev_res = _eval_epoch_ref_curve(el, pchip_params, q_tilde_rat.to_float())
        if ev_res is None:
            continue
        anchor_int, off_float, _ = ev_res
        t_us_f = float(anchor_int) + float(off_float)
        if not (el.rangeUs[0] - 0.5 <= t_us_f <= el.rangeUs[1] + 0.5):
            continue

        kf_match = kf_by_qref.get(q_tilde_rat.num) if q_tilde_rat.is_integer() else None
        h_us = int(kf_match.holdUs) if kf_match is not None else 0
        t_s = t_us_f * 1e-6
        h_s = float(h_us) * 1e-6
        ep_beats_s[q] = t_s
        ep_holds_s[q] = h_s
        ep_hold_us[q] = h_us

        if el.junctionFromPrev == "continuous" and state["beats_s"] and abs(state["beats_s"][-1] - t_s) < 1e-9:
            continue

        state["beats_s"].append(t_s)
        state["holds_s"].append(h_s)
        state["has_hold"].append(h_us > 0)
        state["beat_epoch_ids"].append(el.id)
        state["beat_qs"].append(q)
        state["beat_is_standalone"].append(False)

    ordered_qs = sorted(ep_beats_s.keys())
    periods_s_list: list[float] = state["periods_s"]
    start_p_idx = len(periods_s_list)
    for idx_q in range(len(ordered_qs) - 1):
        qa, qb = ordered_qs[idx_q], ordered_qs[idx_q + 1]
        p_s = max(1e-4, ep_beats_s[qb] - ep_beats_s[qa] - ep_holds_s[qa])
        periods_s_list.append(p_s)
        state["period_mids_s"].append(0.5 * (ep_beats_s[qa] + ep_holds_s[qa] + ep_beats_s[qb]))
    if len(periods_s_list) > start_p_idx:
        state["period_epoch_breaks"].append(len(periods_s_list))

    mean_p_us = (
        float(np.mean(periods_s_list[start_p_idx:]) * 1e6)
        if len(periods_s_list) > start_p_idx
        else float(el.tailBeatSpanUs or 500_000)
    )
    return {
        "epoch": el,
        "gauge": gauge,
        "pchip_params": pchip_params,
        "hold_by_q": ep_hold_us,
        "q_min_act": ordered_qs[0] if ordered_qs else q_act_lo,
        "q_max_act": ordered_qs[-1] if ordered_qs else q_act_hi,
        "mean_period_us": mean_p_us,
    }


def _eval_smooth_micro_pos(
    ms: L2MicroSpan,
    ctx: dict[str, Any],
    overrides_map: dict[Rational, int],
    dwell_windows_f: list[tuple[float, float]],
    q_pos: Rational,
    apply_swing: bool,
) -> float | None:
    el: L1PulseEpoch = ctx["epoch"]
    gauge: L0EpochGauge = ctx["gauge"]
    qf = q_pos.to_float()
    q_floor = int(math.floor(qf + 1e-11))
    u_frac = max(0.0, qf - float(q_floor))
    if not q_pos.is_integer() and ctx["hold_by_q"].get(q_floor, 0) > 0:
        return None
    if q_floor > ctx["q_max_act"] or q_floor < ctx["q_min_act"] - 1:
        return None
    q_warped = (float(q_floor) + swing_warp(u_frac, ms.swing)) if (apply_swing and not q_pos.is_integer()) else qf
    q_tilde = (q_warped - gauge.phaseOffset.to_float()) / gauge.scale_float
    ev_res = _eval_epoch_ref_curve(el, ctx["pchip_params"], q_tilde)
    if ev_res is None:
        return None
    anchor_int, off_float, _ = ev_res
    t_us_f = float(anchor_int) + float(off_float) + float(overrides_map.get(q_pos, 0))
    if not (el.rangeUs[0] - 0.5 <= t_us_f <= el.rangeUs[1] + 0.5):
        return None
    if ms.clipRangeUs is not None and not (ms.clipRangeUs[0] - 0.5 <= t_us_f <= ms.clipRangeUs[1] + 0.5):
        return None
    for d_lo_f, d_hi_f in dwell_windows_f:
        if d_lo_f - 0.5 <= t_us_f <= d_hi_f + 0.5:
            return None
    return t_us_f * 1e-6


def _emit_smooth_subdivisions(
    ms: L2MicroSpan,
    ctx: dict[str, Any],
    eval_fn: Any,
    micro_s_list: list[float],
    micro_roles: list[str],
) -> None:
    if ms.grouping is not None and not ms.grouping.emitSubdivisions:
        return
    q_iter_lo = max(ctx["q_min_act"] - 1, int(math.floor(ms.qStart.to_float())))
    q_iter_hi = min(ctx["q_max_act"], int(math.ceil(ms.qEnd.to_float())) - 1)
    seen_sub: set[Rational] = set()
    for div_i in sorted(ms.divisions):
        if div_i <= 1:
            continue
        for q_int in range(q_iter_lo, q_iter_hi + 1):
            for j in range(1, div_i):
                q_pos = Rational(q_int * div_i + j, div_i)
                if not (ms.qStart <= q_pos < ms.qEnd) or q_pos in seen_sub:
                    continue
                seen_sub.add(q_pos)
                ts = eval_fn(q_pos, True)
                if ts is not None:
                    micro_s_list.append(ts)
                    micro_roles.append(_micro_kind_for_division(div_i, j))


def _emit_smooth_tuplets_and_grouping(
    ms: L2MicroSpan,
    eval_fn: Any,
    micro_s_list: list[float],
    micro_roles: list[str],
) -> None:
    for st in ms.spanTuplets:
        span_rat = st.span_beats_rational
        k_tup = _format_tuplet_kind(st.count, st.spanBeats)
        win_start = ms.qStart
        while win_start < ms.qEnd:
            for j in range(0, st.count):
                q_pos = win_start + span_rat * Rational(j, st.count)
                if q_pos >= ms.qEnd:
                    break
                if not q_pos.is_integer():
                    ts = eval_fn(q_pos, False)
                    if ts is not None:
                        micro_s_list.append(ts)
                        micro_roles.append(k_tup)
            win_start = win_start + span_rat

    if ms.grouping is not None:
        c_cells = 0
        step_idx = 0
        steps = ms.grouping.steps
        mask = ms.grouping.activeStepMask
        while True:
            q_pos = ms.qStart + Rational(c_cells, ms.grouping.baseDivision)
            if q_pos >= ms.qEnd:
                break
            active = True if mask is None else bool(mask[step_idx % len(mask)])
            if active and not q_pos.is_integer():
                ts = eval_fn(q_pos, True)
                if ts is not None:
                    micro_s_list.append(ts)
                    micro_roles.append("group_head")
            c_cells += int(steps[step_idx % len(steps)])
            step_idx += 1


def _compute_beat_non_head_flags(
    state: dict[str, Any],
    grouping_covered_epochs: dict[str, list[tuple[Rational, Rational, set[int]]]],
) -> list[bool]:
    beat_non_head: list[bool] = []
    for eid, q_val, is_sa in zip(state["beat_epoch_ids"], state["beat_qs"], state["beat_is_standalone"]):
        if is_sa or eid not in grouping_covered_epochs:
            beat_non_head.append(False)
            continue
        q_rat = Rational(q_val, 1)
        is_nh = any(qs <= q_rat < qe and q_val not in heads for qs, qe, heads in grouping_covered_epochs[eid])
        beat_non_head.append(is_nh)
    return beat_non_head


def render_grammar_smooth(doc_or_dict: RhythmGrammarDocument | dict[str, Any]) -> SmoothRenderedGrammar:
    """Evaluate exact unrounded float64-seconds coordinates of a RhythmGrammarDocument."""
    doc = RhythmGrammarDocument.from_dict(doc_or_dict)
    locked_spans = [kl.rangeUs for kl in doc.l3HardLocks.keepLocks if kl.stage in VALID_STAGES]
    grouping_covered_epochs = _collect_grouping_integer_heads(doc)

    state: dict[str, Any] = {
        "beats_s": [],
        "holds_s": [],
        "has_hold": [],
        "beat_epoch_ids": [],
        "beat_qs": [],
        "beat_is_standalone": [],
        "periods_s": [],
        "period_mids_s": [],
        "period_epoch_breaks": [],
        "quad_rhos": [],
        "pchip_log_ratios": [],
    }
    micro_s_list: list[float] = []
    micro_roles: list[str] = []
    break_ranges_s: list[tuple[float, float]] = []
    swing_ratios: list[float] = []
    micro_override_rel_deltas: list[float] = []
    epoch_eval_ctx: dict[str, dict[str, Any]] = {}

    for el in doc.l1Timeline:
        if isinstance(el, L1BreakSpan):
            break_ranges_s.append((el.rangeUs[0] * 1e-6, el.rangeUs[1] * 1e-6))
        elif isinstance(el, L1StandaloneBeat):
            state["beats_s"].append(float(el.atUs) * 1e-6)
            state["holds_s"].append(float(el.holdUs) * 1e-6)
            state["has_hold"].append(el.holdUs > 0)
            state["beat_epoch_ids"].append(el.id)
            state["beat_qs"].append(0)
            state["beat_is_standalone"].append(True)
        else:
            epoch_eval_ctx[el.id] = _render_smooth_pulse_epoch(el, doc.gauge_for(el.id), locked_spans, state)

    for ms in doc.l2MicroSpans:
        ctx = epoch_eval_ctx.get(ms.epochId)
        if ctx is None:
            continue
        if ms.swing is not None:
            swing_ratios.append(float(ms.swing.ratio))
        el_ep: L1PulseEpoch = ctx["epoch"]
        mean_p_us = max(1.0, float(ctx["mean_period_us"]))
        overrides_map = {ms.qStart + ov.qOffset: int(ov.deltaUs) for ov in ms.microOverrides}
        for ov in ms.microOverrides:
            micro_override_rel_deltas.append(float(ov.deltaUs) / mean_p_us)
        dwell_windows_f = [
            (float(kf.atUs), float(kf.atUs + kf.holdUs)) for kf in el_ep.keyframes if int(kf.holdUs) > 0
        ]

        def _eval_s(q_pos: Rational, apply_swing: bool) -> float | None:
            return _eval_smooth_micro_pos(ms, ctx, overrides_map, dwell_windows_f, q_pos, apply_swing)

        _emit_smooth_subdivisions(ms, ctx, _eval_s, micro_s_list, micro_roles)
        _emit_smooth_tuplets_and_grouping(ms, _eval_s, micro_s_list, micro_roles)

    return SmoothRenderedGrammar(
        beats_s=np.asarray(state["beats_s"], dtype=np.float64),
        beat_holds_s=np.asarray(state["holds_s"], dtype=np.float64),
        beat_has_hold=state["has_hold"],
        beat_epoch_ids=state["beat_epoch_ids"],
        beat_qs=state["beat_qs"],
        beat_is_standalone=state["beat_is_standalone"],
        beat_non_head_in_grouping=_compute_beat_non_head_flags(state, grouping_covered_epochs),
        effective_periods_s=np.asarray(state["periods_s"], dtype=np.float64),
        period_midpoints_s=np.asarray(state["period_mids_s"], dtype=np.float64),
        period_epoch_breaks=state["period_epoch_breaks"],
        micro_events_s=np.asarray(micro_s_list, dtype=np.float64),
        micro_roles=micro_roles,
        break_ranges_s=break_ranges_s,
        quad_rhos=np.asarray(state["quad_rhos"], dtype=np.float64),
        pchip_slope_log_ratios=np.asarray(state["pchip_log_ratios"], dtype=np.float64),
        swing_ratios=np.asarray(swing_ratios, dtype=np.float64),
        micro_override_rel_deltas=micro_override_rel_deltas,
    )
