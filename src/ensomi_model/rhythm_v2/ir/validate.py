# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Strict Rhythm-Grammar IR v1 schema, Fritsch-Carlson slope, and lock validator."""

from __future__ import annotations

from typing import Any

from .curve import _compute_epoch_pchip_params, _interval_dy_us, exact_hermite_deriv_bounds
from .render import _render_grammar_unchecked
from .serialization import RenderedBeat, RenderedGrammar, RhythmGrammarDocument
from .types import (
    MAX_UNFOLDED_PERIOD_US,
    MIN_UNFOLDED_PERIOD_US,
    RHYTHM_GRAMMAR_IR_VERSION,
    VALID_INTERPS,
    VALID_JUNCTIONS,
    VALID_LOCK_KINDS,
    VALID_REGIMES,
    VALID_STAGES,
    VALID_STEP_ROLES,
    VALID_VALIDITIES,
    VALID_VERIFIED_LAYERS,
    EpochBoundaryBridgeSpan,
    GroupingSpec,
    IRValidationError,
    L0EpochGauge,
    L1BreakSpan,
    L1PulseEpoch,
    L1StandaloneBeat,
    Rational,
    _is_int,
    _is_num,
)


def _parse_root_document(
    doc_or_dict: RhythmGrammarDocument | dict[str, Any],
) -> tuple[RhythmGrammarDocument | None, list[str]]:
    errors: list[str] = []
    if isinstance(doc_or_dict, dict):
        if doc_or_dict.get("version") != RHYTHM_GRAMMAR_IR_VERSION:
            errors.append(f"version must be '{RHYTHM_GRAMMAR_IR_VERSION}', got {doc_or_dict.get('version')!r}")
        try:
            doc = RhythmGrammarDocument.from_dict(doc_or_dict)
        except Exception as exc:
            errors.append(f"Schema parse error: {exc}")
            return None, errors
    elif isinstance(doc_or_dict, RhythmGrammarDocument):
        doc = doc_or_dict
        if doc.version != RHYTHM_GRAMMAR_IR_VERSION:
            errors.append(f"version must be '{RHYTHM_GRAMMAR_IR_VERSION}', got {doc.version!r}")
    else:
        return None, ["IR root must be a RhythmGrammarDocument or dict"]

    if not _is_int(doc.durationUs) or doc.durationUs <= 0:
        errors.append(f"durationUs must be positive int, got {doc.durationUs!r}")
        return None, errors
    if not _is_int(doc.sampleRateHz) or doc.sampleRateHz <= 0:
        errors.append(f"sampleRateHz must be positive int, got {doc.sampleRateHz!r}")
    return doc, errors


def _validate_l0_gauges(doc: RhythmGrammarDocument, errors: list[str]) -> None:
    for eid, g in doc.l0Gauges.items():
        if g.epochId != eid:
            errors.append(f"l0Gauges['{eid}'].epochId='{g.epochId}' mismatch")
        if g.scaleNum <= 0 or g.scaleDen <= 0:
            errors.append(f"l0Gauges['{eid}'] scale {g.scaleNum}/{g.scaleDen} must be positive")
        if not (Rational(0, 1) <= g.phaseOffset < Rational(1, 1)):
            errors.append(f"l0Gauges['{eid}'] phaseOffset {g.phaseOffset} must lie in [0, 1)")
        if g.meter is not None and (g.meter.numerator < 1 or g.meter.denominator < 1):
            errors.append(f"l0Gauges['{eid}'] invalid meter {g.meter}")


def _validate_hard_locks_schema(
    doc: RhythmGrammarDocument,
    dur: int,
    ignore_point_locks: bool,
    errors: list[str],
) -> None:
    for idx, kl in enumerate(doc.l3HardLocks.keepLocks):
        lo, hi = kl.rangeUs
        if not (0 <= lo < hi <= dur):
            errors.append(f"keepLocks[{idx}] rangeUs [{lo}, {hi}] out of [0, {dur}]")
        if kl.stage not in VALID_STAGES:
            errors.append(f"keepLocks[{idx}] invalid stage {kl.stage!r}")
        if kl.validity not in VALID_VALIDITIES:
            errors.append(f"keepLocks[{idx}] invalid validity {kl.validity!r}")
        if not kl.verifiedLayers or any(x not in VALID_VERIFIED_LAYERS for x in kl.verifiedLayers):
            errors.append(f"keepLocks[{idx}] invalid verifiedLayers {kl.verifiedLayers!r}")
        if kl.uncertaintyUs < 0:
            errors.append(f"keepLocks[{idx}] uncertaintyUs must be >= 0")

    if not ignore_point_locks:
        for idx, fp in enumerate(doc.l3HardLocks.freePins):
            if not (0 <= fp.atUs <= dur):
                errors.append(f"freePins[{idx}].atUs={fp.atUs} out of [0, {dur}]")
        for idx, cs in enumerate(doc.l3HardLocks.cueSnaps):
            if not (0 <= cs.atUs <= dur):
                errors.append(f"cueSnaps[{idx}].atUs={cs.atUs} out of [0, {dur}]")
        for idx, ub in enumerate(doc.l3HardLocks.unbeatLocks):
            if not (0 <= ub.atUs <= dur) or ub.hardRadiusUs < 0:
                errors.append(f"unbeatLocks[{idx}] invalid atUs={ub.atUs} or hardRadiusUs={ub.hardRadiusUs}")


def _validate_epoch_keyframes(
    el: L1PulseEpoch,
    gauge: L0EpochGauge,
    errors: list[str],
) -> set[Rational]:
    lo, hi = el.rangeUs
    s_rat = gauge.scale_ratio
    kf_active_qs: set[Rational] = set()
    prev_q: int | None = None
    prev_t: int | None = None

    for k_idx, kf in enumerate(el.keyframes):
        if kf._invalid_delta_us is not None:
            errors.append(
                f"pulse_epoch '{el.id}' keyframes[{k_idx}] carries forbidden deltaUs (collinearity with keyframe atUs)"
            )
        if not (lo <= kf.atUs <= hi):
            errors.append(f"pulse_epoch '{el.id}' keyframes[{k_idx}].atUs={kf.atUs} outside rangeUs [{lo}, {hi}]")
        if prev_q is not None and kf.qRef <= prev_q:
            errors.append(f"pulse_epoch '{el.id}' keyframes[{k_idx}].qRef={kf.qRef} must be > {prev_q}")
        if prev_t is not None and kf.atUs <= prev_t:
            errors.append(f"pulse_epoch '{el.id}' keyframes[{k_idx}].atUs={kf.atUs} must be > {prev_t}")
        prev_q = kf.qRef
        prev_t = kf.atUs

        if kf.holdUs < 0:
            errors.append(f"pulse_epoch '{el.id}' keyframes[{k_idx}].holdUs={kf.holdUs} must be >= 0")
        if kf.interpToNext not in VALID_INTERPS:
            errors.append(f"pulse_epoch '{el.id}' keyframes[{k_idx}].interpToNext invalid: {kf.interpToNext!r}")
        if not _is_num(kf.rampSkew) or abs(float(kf.rampSkew)) >= 1.0:
            errors.append(f"pulse_epoch '{el.id}' keyframes[{k_idx}].rampSkew={kf.rampSkew} must satisfy |skew| < 1")
        if not _is_num(kf.subUsOffset) or not (-0.5 <= float(kf.subUsOffset) < 0.5 + 1e-9):
            errors.append(
                f"pulse_epoch '{el.id}' keyframes[{k_idx}].subUsOffset={kf.subUsOffset} must lie in [-0.5, 0.5)"
            )
        if kf.lockKind not in VALID_LOCK_KINDS:
            errors.append(f"pulse_epoch '{el.id}' keyframes[{k_idx}].lockKind invalid: {kf.lockKind!r}")

        kf_active_qs.add(Rational(kf.qRef, 1) * s_rat + gauge.phaseOffset)
    return kf_active_qs


def _validate_bridge_span(
    epoch_id: str,
    field_name: str,
    bridge: EpochBoundaryBridgeSpan | None,
    s_float: float,
    errors: list[str],
) -> None:
    if bridge is None:
        return
    if bridge.interp not in VALID_INTERPS:
        errors.append(f"pulse_epoch '{epoch_id}'.{field_name}.interp invalid: {bridge.interp!r}")
        return
    if not _is_num(bridge.dyUs) or float(bridge.dyUs) <= 0.0:
        errors.append(f"pulse_epoch '{epoch_id}'.{field_name}.dyUs={bridge.dyUs!r} must be positive finite number")
        return
    dy = float(bridge.dyUs)
    mean_p = dy / s_float
    if not (MIN_UNFOLDED_PERIOD_US - 15.0 <= mean_p <= MAX_UNFOLDED_PERIOD_US + 15.0):
        errors.append(
            f"pulse_epoch '{epoch_id}'.{field_name} mean active period {mean_p:.1f} us outside unfolded bounds "
            f"[{MIN_UNFOLDED_PERIOD_US}, {MAX_UNFOLDED_PERIOD_US}]"
        )
    if bridge.interp == "quad_ramp":
        if not _is_num(bridge.rampSkew) or abs(float(bridge.rampSkew)) >= 1.0:
            errors.append(f"pulse_epoch '{epoch_id}'.{field_name}.rampSkew={bridge.rampSkew} must satisfy |skew| < 1")
        elif (1.0 - abs(float(bridge.rampSkew))) * mean_p < 100_000.0:
            errors.append(
                f"pulse_epoch '{epoch_id}'.{field_name} quad_ramp skew={bridge.rampSkew} causes near-singular endpoint period"
            )
        if bridge.startSlopeUsPerBeat is not None or bridge.endSlopeUsPerBeat is not None:
            errors.append(f"pulse_epoch '{epoch_id}'.{field_name} slope set on non-pchip bridge span")
    elif bridge.interp == "linear":
        if bridge.startSlopeUsPerBeat is not None or bridge.endSlopeUsPerBeat is not None:
            errors.append(f"pulse_epoch '{epoch_id}'.{field_name} slope set on non-pchip bridge span")
    else:
        if bridge.startSlopeUsPerBeat is not None and not _is_num(bridge.startSlopeUsPerBeat):
            errors.append(f"pulse_epoch '{epoch_id}'.{field_name}.startSlopeUsPerBeat must be finite")
            return
        if bridge.endSlopeUsPerBeat is not None and not _is_num(bridge.endSlopeUsPerBeat):
            errors.append(f"pulse_epoch '{epoch_id}'.{field_name}.endSlopeUsPerBeat must be finite")
            return
        m0 = float(bridge.startSlopeUsPerBeat) if bridge.startSlopeUsPerBeat is not None else dy
        m1 = float(bridge.endSlopeUsPerBeat) if bridge.endSlopeUsPerBeat is not None else dy
        min_d, max_d = exact_hermite_deriv_bounds(dy, 1.0, m0, m1)
        min_eff, max_eff = min_d / s_float, max_d / s_float
        if min_eff < MIN_UNFOLDED_PERIOD_US - 15.0 or max_eff > MAX_UNFOLDED_PERIOD_US + 15.0:
            errors.append(
                f"pulse_epoch '{epoch_id}'.{field_name} instantaneous period [{min_eff:.1f}, {max_eff:.1f}] us "
                f"outside unfolded bounds [{MIN_UNFOLDED_PERIOD_US}, {MAX_UNFOLDED_PERIOD_US}]"
            )


def _validate_epoch_intervals(
    el: L1PulseEpoch,
    s_float: float,
    locked_spans: list[tuple[int, int]],
    errors: list[str],
) -> None:
    kfs = el.keyframes
    can_eval_pchip = True
    for k_idx in range(len(kfs) - 1):
        kf0, kf1 = kfs[k_idx], kfs[k_idx + 1]
        dy = _interval_dy_us(kf0, kf1)
        dq = float(kf1.qRef - kf0.qRef)
        if dq <= 0.0 or dy <= 0.0:
            errors.append(f"pulse_epoch '{el.id}' interval [{kf0.qRef}, {kf1.qRef}] non-positive active dy={dy:.3f} us")
            can_eval_pchip = False
            continue
        delta = dy / dq
        mean_active_period = delta / s_float
        if not (MIN_UNFOLDED_PERIOD_US - 10 <= mean_active_period <= MAX_UNFOLDED_PERIOD_US + 10):
            errors.append(
                f"pulse_epoch '{el.id}' interval [{kf0.qRef}, {kf1.qRef}] mean active period "
                f"{mean_active_period:.1f} us outside unfolded bounds [{MIN_UNFOLDED_PERIOD_US}, {MAX_UNFOLDED_PERIOD_US}]"
            )
        if kf0.interpToNext == "quad_ramp":
            min_inst_period = (1.0 - abs(float(kf0.rampSkew))) * mean_active_period
            if min_inst_period < 100_000.0:
                errors.append(
                    f"pulse_epoch '{el.id}' quad_ramp skew={kf0.rampSkew} causes near-singular endpoint period "
                    f"{min_inst_period:.1f} us (< 100,000 us)"
                )
        for slope_name, slope_val in (
            ("pinnedRightSlopeUsPerBeat", kf0.pinnedRightSlopeUsPerBeat),
            ("pinnedNextLeftSlopeUsPerBeat", kf0.pinnedNextLeftSlopeUsPerBeat),
        ):
            if slope_val is not None:
                if kf0.interpToNext != "pchip":
                    errors.append(f"pulse_epoch '{el.id}' keyframes[{k_idx}].{slope_name} set on non-pchip interval")
                elif not _is_num(slope_val):
                    errors.append(f"pulse_epoch '{el.id}' keyframes[{k_idx}].{slope_name}={slope_val!r} must be finite")
                    can_eval_pchip = False

    if not can_eval_pchip or not any(kf.interpToNext == "pchip" for kf in kfs[:-1]):
        return

    pchip_params = _compute_epoch_pchip_params(kfs, locked_spans)
    for k_idx in range(len(kfs) - 1):
        if kfs[k_idx].interpToNext != "pchip" or k_idx not in pchip_params:
            continue
        dy_p, dq_p, m0, m1 = pchip_params[k_idx]
        min_d, max_d = exact_hermite_deriv_bounds(dy_p, dq_p, m0, m1)
        min_eff, max_eff = min_d / s_float, max_d / s_float
        if min_eff < MIN_UNFOLDED_PERIOD_US - 15.0 or max_eff > MAX_UNFOLDED_PERIOD_US + 15.0:
            errors.append(
                f"pulse_epoch '{el.id}' interval [{kfs[k_idx].qRef}, {kfs[k_idx + 1].qRef}] instantaneous period "
                f"[{min_eff:.1f}, {max_eff:.1f}] us outside unfolded bounds "
                f"[{MIN_UNFOLDED_PERIOD_US}, {MAX_UNFOLDED_PERIOD_US}]"
            )


def _validate_pulse_epoch_header(
    doc: RhythmGrammarDocument,
    el: L1PulseEpoch,
    dur: int,
    prev_cursor: int,
    errors: list[str],
) -> int:
    if el.label is not None and (not isinstance(el.label, str) or not el.label.strip()):
        errors.append(f"pulse_epoch '{el.id}'.label must be non-empty after trim")
    lo, hi = el.rangeUs
    if not (0 <= lo < hi <= dur):
        errors.append(f"pulse_epoch '{el.id}' invalid rangeUs [{lo}, {hi}]")
    if lo < prev_cursor:
        errors.append(f"pulse_epoch '{el.id}' [{lo}, {hi}] overlaps previous element ending at {prev_cursor}")
    if el.regime not in VALID_REGIMES:
        errors.append(f"pulse_epoch '{el.id}' invalid regime {el.regime!r}")
    if el.junctionFromPrev not in VALID_JUNCTIONS:
        errors.append(f"pulse_epoch '{el.id}' invalid junctionFromPrev {el.junctionFromPrev!r}")
    if el._invalid_beat_overrides is not None:
        errors.append(
            f"pulse_epoch '{el.id}' carries forbidden beatOverrides (BeatOverride.deltaUs collinearity forbidden in v1)"
        )
    s_float = doc.gauge_for(el.id).scale_float
    if el.tailBeatSpanUs is not None:
        if el.tailBeatSpanUs <= 0:
            errors.append(f"pulse_epoch '{el.id}' tailBeatSpanUs={el.tailBeatSpanUs} must be > 0")
        else:
            eff_tail = el.tailBeatSpanUs / s_float
            if not (MIN_UNFOLDED_PERIOD_US - 10 <= eff_tail <= MAX_UNFOLDED_PERIOD_US + 10):
                errors.append(
                    f"pulse_epoch '{el.id}' active tail period {eff_tail:.1f} us outside unfolded bounds "
                    f"[{MIN_UNFOLDED_PERIOD_US}, {MAX_UNFOLDED_PERIOD_US}]"
                )
    if el.headBeatSpanUs is not None and el.headBeatSpanUs <= 0:
        errors.append(f"pulse_epoch '{el.id}' headBeatSpanUs={el.headBeatSpanUs} must be > 0")
    _validate_bridge_span(el.id, "headBridgeSpan", el.headBridgeSpan, s_float, errors)
    _validate_bridge_span(el.id, "tailBridgeSpan", el.tailBridgeSpan, s_float, errors)
    return max(prev_cursor, hi)


def _validate_l1_timeline(
    doc: RhythmGrammarDocument,
    dur: int,
    errors: list[str],
) -> tuple[dict[str, L1PulseEpoch], dict[str, set[Rational]]]:
    seen_elem_ids: set[str] = set()
    pulse_epochs_by_id: dict[str, L1PulseEpoch] = {}
    keyframe_active_qs_by_epoch: dict[str, set[Rational]] = {}
    prev_cursor = 0

    locked_spans = [kl.rangeUs for kl in doc.l3HardLocks.keepLocks if kl.stage in VALID_STAGES]
    for idx, el in enumerate(doc.l1Timeline):
        if not el.id:
            errors.append(f"l1Timeline[{idx}] empty id")
        elif el.id in seen_elem_ids:
            errors.append(f"Duplicate L1 timeline id '{el.id}'")
        seen_elem_ids.add(el.id)

        if isinstance(el, L1BreakSpan):
            if el.label is not None and (not isinstance(el.label, str) or not el.label.strip()):
                errors.append(f"break_span '{el.id}'.label must be non-empty after trim")
            lo, hi = el.rangeUs
            if not (0 <= lo < hi <= dur):
                errors.append(f"break_span '{el.id}' invalid rangeUs [{lo}, {hi}]")
            if lo < prev_cursor:
                errors.append(f"break_span '{el.id}' [{lo}, {hi}] overlaps previous element ending at {prev_cursor}")
            prev_cursor = max(prev_cursor, hi)
        elif isinstance(el, L1StandaloneBeat):
            if not (0 <= el.atUs <= dur):
                errors.append(f"standalone_beat '{el.id}' atUs={el.atUs} out of [0, {dur}]")
            if el.atUs < prev_cursor:
                errors.append(
                    f"standalone_beat '{el.id}' atUs={el.atUs} overlaps previous element ending at {prev_cursor}"
                )
            if el.holdUs < 0 or el.atUs + el.holdUs > dur:
                errors.append(f"standalone_beat '{el.id}' invalid holdUs={el.holdUs}")
            if el.lockKind not in VALID_LOCK_KINDS:
                errors.append(f"standalone_beat '{el.id}' invalid lockKind={el.lockKind!r}")
            prev_cursor = max(prev_cursor, el.atUs)
        elif isinstance(el, L1PulseEpoch):
            pulse_epochs_by_id[el.id] = el
            prev_cursor = _validate_pulse_epoch_header(doc, el, dur, prev_cursor, errors)
            if len(el.keyframes) == 0:
                errors.append(f"pulse_epoch '{el.id}' must have >= 1 keyframe")
                continue
            if len(el.keyframes) == 1 and el.tailBeatSpanUs is None:
                errors.append(f"pulse_epoch '{el.id}' with 1 keyframe requires non-null tailBeatSpanUs")
            gauge = doc.gauge_for(el.id)
            keyframe_active_qs_by_epoch[el.id] = _validate_epoch_keyframes(el, gauge, errors)
            _validate_epoch_intervals(el, gauge.scale_float, locked_spans, errors)

    return pulse_epochs_by_id, keyframe_active_qs_by_epoch


def _validate_grouping_spec(m_idx: int, grp: GroupingSpec, errors: list[str]) -> None:
    if grp.baseDivision < 1 or not grp.steps or any(s < 1 for s in grp.steps):
        errors.append(f"l2MicroSpans[{m_idx}].grouping invalid: {grp}")
    if grp.activeStepMask is not None and len(grp.activeStepMask) != len(grp.steps):
        errors.append(f"l2MicroSpans[{m_idx}].grouping.activeStepMask length must equal steps length")
    if grp.stepRoles is not None:
        if len(grp.stepRoles) != len(grp.steps):
            errors.append(f"l2MicroSpans[{m_idx}].grouping.stepRoles length must equal steps length")
        elif any(not isinstance(r, str) or r not in VALID_STEP_ROLES for r in grp.stepRoles):
            errors.append(f"l2MicroSpans[{m_idx}].grouping.stepRoles invalid values: {grp.stepRoles!r}")
    if grp.stepWeights is not None:
        if len(grp.stepWeights) != len(grp.steps):
            errors.append(f"l2MicroSpans[{m_idx}].grouping.stepWeights length must equal steps length")
        elif any(not _is_num(w) or float(w) < 0.0 or float(w) > 2.0 for w in grp.stepWeights):
            errors.append(f"l2MicroSpans[{m_idx}].grouping.stepWeights must lie in [0, 2]: {grp.stepWeights!r}")


def _validate_l2_micro_spans(
    doc: RhythmGrammarDocument,
    pulse_epochs_by_id: dict[str, L1PulseEpoch],
    keyframe_active_qs_by_epoch: dict[str, set[Rational]],
    errors: list[str],
) -> None:
    seen_ms_ids: set[str] = set()
    for m_idx, ms in enumerate(doc.l2MicroSpans):
        if not ms.id or ms.id in seen_ms_ids:
            errors.append(f"l2MicroSpans[{m_idx}] duplicate or empty id '{ms.id}'")
        seen_ms_ids.add(ms.id)
        if ms.label is not None and (not isinstance(ms.label, str) or not ms.label.strip()):
            errors.append(f"l2MicroSpans[{m_idx}].label must be non-empty after trim")
        if ms.epochId not in pulse_epochs_by_id:
            errors.append(
                f"l2MicroSpans[{m_idx}] references missing pulse_epoch '{ms.epochId}' (cannot attach to break_span)"
            )
            continue
        if not (ms.qStart < ms.qEnd):
            errors.append(f"l2MicroSpans[{m_idx}] requires qStart < qEnd, got [{ms.qStart}, {ms.qEnd}]")
        if not ms.divisions or any(not _is_int(d) or d < 1 for d in ms.divisions):
            errors.append(f"l2MicroSpans[{m_idx}].divisions must be non-empty positive ints, got {ms.divisions!r}")
        if sorted(set(ms.divisions)) != list(ms.divisions):
            errors.append(
                f"l2MicroSpans[{m_idx}].divisions must be strictly sorted unique positive ints, got {ms.divisions!r}"
            )
        if ms.swing is not None:
            if ms.swing.gridDiv < 1:
                errors.append(f"l2MicroSpans[{m_idx}].swing.gridDiv must be >= 1")
            if not (0.45 - 1e-9 <= float(ms.swing.ratio) <= 0.80 + 1e-9):
                errors.append(f"l2MicroSpans[{m_idx}].swing.ratio={ms.swing.ratio} must lie in [0.45, 0.80]")
        if ms.grouping is not None:
            _validate_grouping_spec(m_idx, ms.grouping, errors)
        for st in ms.spanTuplets:
            sb_rat = st.span_beats_rational
            if sb_rat.num <= 0 or sb_rat.den <= 0 or st.count < 2:
                errors.append(f"l2MicroSpans[{m_idx}].spanTuplets invalid: {st}")

        kf_qs = keyframe_active_qs_by_epoch.get(ms.epochId, set())
        for o_idx, ov in enumerate(ms.microOverrides):
            q_pos = ms.qStart + ov.qOffset
            if not (ms.qStart <= q_pos < ms.qEnd):
                errors.append(f"l2MicroSpans[{m_idx}].microOverrides[{o_idx}] qPos={q_pos} outside [qStart, qEnd)")
            if q_pos.is_integer() or q_pos in kf_qs:
                errors.append(
                    f"l2MicroSpans[{m_idx}].microOverrides[{o_idx}] deltaUs collinearity on integer beat / keyframe q={q_pos}"
                )


def _validate_rendered_beats_and_locks(
    doc: RhythmGrammarDocument,
    rendered: RenderedGrammar,
    ignore_point_locks: bool,
    errors: list[str],
) -> None:
    beats: list[RenderedBeat] = rendered.beats
    for i in range(1, len(beats)):
        if beats[i].atUs <= beats[i - 1].atUs:
            errors.append(f"Global beat non-monotonicity: beat[{i - 1}]={beats[i - 1].atUs} >= beat[{i}]={beats[i].atUs}")

    for i in range(len(beats) - 1):
        ba, bb = beats[i], beats[i + 1]
        if not ba.isStandalone and not bb.isStandalone and ba.epochId == bb.epochId and bb.q == ba.q + 1:
            p_eff = bb.atUs - ba.atUs - ba.holdUs
            if not (MIN_UNFOLDED_PERIOD_US - 15 <= p_eff <= MAX_UNFOLDED_PERIOD_US + 15):
                errors.append(
                    f"pulse_epoch '{ba.epochId}' per-beat active period P_eff({ba.q})={p_eff} us outside unfolded bounds "
                    f"[{MIN_UNFOLDED_PERIOD_US}, {MAX_UNFOLDED_PERIOD_US}]"
                )

    if not ignore_point_locks:
        _validate_rendered_point_locks(doc, beats, errors)
    _validate_rendered_keep_locks(doc, rendered, errors)


def _validate_rendered_point_locks(
    doc: RhythmGrammarDocument,
    beats: list[RenderedBeat],
    errors: list[str],
) -> None:
    by_pin_id = {b.pinnedBeatId: b.atUs for b in beats if b.pinnedBeatId is not None}
    all_beat_times = {b.atUs for b in beats}
    for fp in doc.l3HardLocks.freePins:
        if fp.beatId in by_pin_id:
            if by_pin_id[fp.beatId] != fp.atUs:
                errors.append(f"FreePin '{fp.beatId}' drifted from {fp.atUs} to {by_pin_id[fp.beatId]} us")
        elif fp.atUs not in all_beat_times:
            errors.append(f"FreePin '{fp.beatId}' at {fp.atUs} us missing from rendered beats")
    for cs in doc.l3HardLocks.cueSnaps:
        if cs.beatId in by_pin_id:
            if by_pin_id[cs.beatId] != cs.atUs:
                errors.append(f"CueSnap '{cs.beatId}' drifted from {cs.atUs} to {by_pin_id[cs.beatId]} us")
        elif cs.atUs not in all_beat_times:
            errors.append(f"CueSnap '{cs.beatId}' at {cs.atUs} us missing from rendered beats")
    for ub in doc.l3HardLocks.unbeatLocks:
        if ub.hardRadiusUs > 0:
            for b in beats:
                if abs(b.atUs - ub.atUs) < ub.hardRadiusUs:
                    errors.append(
                        f"Beat at {b.atUs} us violates UnbeatLock '{ub.unbeatId}' at {ub.atUs} +- {ub.hardRadiusUs} us"
                    )


def _validate_rendered_keep_locks(
    doc: RhythmGrammarDocument,
    rendered: RenderedGrammar,
    errors: list[str],
) -> None:
    for kl in doc.l3HardLocks.keepLocks:
        if kl.validity != "valid":
            continue
        lo, hi = kl.rangeUs
        got_beats = tuple(b.atUs for b in rendered.beats if lo <= b.atUs <= hi)
        if kl.expectedBeatTimesUs is not None and got_beats != kl.expectedBeatTimesUs:
            errors.append(
                f"KeepLock '{kl.id}' [{lo}, {hi}] beat violation / exterior invasion: "
                f"expected {list(kl.expectedBeatTimesUs)}, got {list(got_beats)}"
            )
        if "micro" in kl.verifiedLayers and kl.expectedMicroTimesUs is not None:
            got_micro = tuple((m.atUs, m.kind) for m in rendered.microEvents if lo <= m.atUs <= hi)
            if got_micro != kl.expectedMicroTimesUs:
                errors.append(
                    f"KeepLock '{kl.id}' [{lo}, {hi}] micro violation: "
                    f"expected {len(kl.expectedMicroTimesUs)} events, got {len(got_micro)}"
                )


def _validate_ir_with_render(
    doc_or_dict: RhythmGrammarDocument | dict[str, Any],
    *,
    ignore_point_locks: bool = False,
) -> tuple[list[str], RenderedGrammar | None]:
    """Internal strict validator returning (errors, rendered) to avoid redundant re-rendering in check_invariants."""
    doc, errors = _parse_root_document(doc_or_dict)
    if doc is None:
        return errors, None

    dur = int(doc.durationUs)
    _validate_l0_gauges(doc, errors)
    _validate_hard_locks_schema(doc, dur, ignore_point_locks, errors)
    pulse_epochs_by_id, keyframe_active_qs_by_epoch = _validate_l1_timeline(doc, dur, errors)
    _validate_l2_micro_spans(doc, pulse_epochs_by_id, keyframe_active_qs_by_epoch, errors)
    if errors:
        return errors, None

    try:
        rendered = _render_grammar_unchecked(doc)
    except IRValidationError as exc:
        errors.append(str(exc))
        return errors, None

    _validate_rendered_beats_and_locks(doc, rendered, ignore_point_locks, errors)
    return errors, rendered


def validate_ir(doc_or_dict: RhythmGrammarDocument | dict[str, Any]) -> list[str]:
    """Strictly validate a RhythmGrammarDocument against schema, Fritsch-Carlson, Keep anti-invasion, and P1-P8."""
    errs, _ = _validate_ir_with_render(doc_or_dict, ignore_point_locks=False)
    return errs
