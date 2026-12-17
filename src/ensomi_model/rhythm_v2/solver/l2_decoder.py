# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stage 2: Conditional Layer-2 Structural Decoder & Joint `L1 (+) L2` Beam Reranking."""

from __future__ import annotations

import copy
import math
from typing import Sequence

import numpy as np

from ..contracts import ClockHypothesis, L3ScoreBreakdown, PhiEvidence, SolverV2Config
from ..ir import (
    L1PulseEpoch,
    L2MicroSpan,
    Rational,
    RenderedBeat,
    RhythmGrammarDocument,
    SpanTupletSpec,
    validate_ir,
)
from ..ir.render import _render_grammar_unchecked
from ..objective import L3Objective
from ..objective.l3_cache import boxcar_smooth_1d
from .l2_screens import (
    L2DecoderParams,
    _golden_section_swing_search,
    _ms_id,
    _preserve_out_of_scope_micro_spans,
    _screen_epoch_substrate_candidates,
    is_epoch_l2_editable,
)

__all__ = [
    "L2DecoderParams",
    "_eval_obj",
    "_golden_section_swing_search",
    "_preserve_out_of_scope_micro_spans",
    "decode_and_rerank_l2",
    "decode_l2_for_skeleton",
    "is_epoch_l2_editable",
]

_CANDIDATE_TUPLETS: tuple[tuple[Rational, int], ...] = tuple(
    (Rational(span_b, 1), cnt)
    for span_b in range(1, 5)
    for cnt in range(3, 8)
    if math.gcd(span_b, cnt) == 1 and ((cnt & (cnt - 1)) != 0 or (span_b > 1 and span_b % 2 == 1))
)
_FAST_ROLL_DIVS: tuple[int, ...] = (6, 7, 8, 12, 14, 16, 24, 48)
_TUPLET_SEC_BLEND, _TUPLET_ATTACK_BLEND, _TUPLET_MIN_TICK_S, _TUPLET_SCREEN_FLOOR = 0.55, 0.45, 0.080, 4.50
_MAX_SCREENED_TUPLETS, _ROLL_BOXCAR_FRAMES_400, _ROLL_MAX_WINDOWS, _MAX_INDIVIDUAL_ROLL_PROBES = 2, 40, 6, 2
_ROLL_PEAK_BLEND, _ROLL_MIN_BURST_SCORE, _ROLL_SUSTAINED_LEVEL, _ROLL_IMPULSE_LEVEL = 0.20, 13.0, 9.0, 8.5
_ROLL_SUSTAINED_MIN_FRAMES, _ROLL_IMPULSE_MIN_FRAMES = 12, 4
_ROLL_MAX_TOTAL_S, _ROLL_MIN_TICK_S, _ROLL_MAX_TICK_S, _ROLL_SCREEN_FLOOR, _ROLL_TICK_RATE_PRIOR = 1.60, 0.010, 0.075, 5.50, 0.11


def _eval_obj(
    objective: L3Objective, doc: RhythmGrammarDocument, phi: PhiEvidence, scope_us: tuple[int, int], soft_hits_us: Sequence[int]
) -> L3ScoreBreakdown:
    try:
        return objective.evaluate(doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us)  # type: ignore[call-arg]
    except TypeError:
        return objective.evaluate(doc, phi, scope_us=scope_us)


def _select_epoch_substrate_and_swing(
    base_doc: RhythmGrammarDocument, ep: L1PulseEpoch, ep_beats: list[RenderedBeat], phi: PhiEvidence,
    objective: L3Objective, scope_us: tuple[int, int], soft_hits_us: Sequence[int], cur_score: L3ScoreBreakdown, prm: L2DecoderParams,
    max_cands: int | None = None,
) -> tuple[list[L2MicroSpan], L3ScoreBreakdown, list[tuple[list[L2MicroSpan], L3ScoreBreakdown]]]:
    """Choose best epoch-wide Layer-2 structural tatum/motif + swing strictly by `objective.evaluate`."""
    if len(ep_beats) < 2:
        return [], cur_score, []
    candidate_spans_sets = _screen_epoch_substrate_candidates(base_doc, ep, ep_beats, phi, scope_us, prm)
    if max_cands is not None and len(candidate_spans_sets) > max_cands:
        candidate_spans_sets = candidate_spans_sets[:max_cands]
    if not candidate_spans_sets:
        return [], cur_score, []
    best_set: list[L2MicroSpan] = []
    best_score = cur_score
    kept_other = _preserve_out_of_scope_micro_spans(base_doc.l2MicroSpans, ep, scope_us)
    ranked: list[tuple[list[L2MicroSpan], L3ScoreBreakdown]] = []
    for sp_set in candidate_spans_sets:
        probe = copy.copy(base_doc)
        probe.l2MicroSpans = [*kept_other, *sp_set]
        sc = _eval_obj(objective, probe, phi, scope_us, soft_hits_us)
        ranked.append((sp_set, sc))
        if sc.total_nats < best_score.total_nats:
            best_score, best_set = sc, sp_set
    ranked.sort(key=lambda item: item[1].total_nats)
    return copy.deepcopy(best_set), best_score, ranked


def _detect_localized_span_tuplets(
    doc: RhythmGrammarDocument, ep: L1PulseEpoch, ep_beats: list[RenderedBeat], phi: PhiEvidence,
    objective: L3Objective, scope_us: tuple[int, int], soft_hits_us: Sequence[int], cur_score: L3ScoreBreakdown, cfg: SolverV2Config,
) -> tuple[list[L2MicroSpan], L3ScoreBreakdown]:
    """Scan bar-aligned phrases for cross-beat `SpanTupletSpec`s via fast local screen + exact `L3Objective` check."""
    if len(ep_beats) < 4:
        return [], cur_score
    ordered_b = sorted(ep_beats, key=lambda x: x.q)
    gauge = doc.gauge_for(ep.id)
    m_num = int(gauge.meter.numerator) if gauge.meter is not None else 4
    min_p_s = float(cfg.min_period_us) * 1e-6

    m200 = (phi.times_200 >= scope_us[0] * 1e-6 - 0.05) & (phi.times_200 <= scope_us[1] * 1e-6 + 0.05)
    t200 = phi.times_200[m200]
    if t200.shape[0] < 16:
        return [], cur_score
    tup_env = _TUPLET_SEC_BLEND * phi.accent_sec[m200].astype(np.float64) + _TUPLET_ATTACK_BLEND * phi.pulse_attack[m200].astype(np.float64)
    med_env = float(np.median(tup_env))

    proposals: list[tuple[float, L2MicroSpan]] = []
    for idx in range(0, len(ordered_b) - 1, max(2, m_num)):
        q0, t0_s = ordered_b[idx].q, ordered_b[idx].atUs * 1e-6
        p_loc_s = (ordered_b[min(len(ordered_b) - 1, idx + 1)].atUs - ordered_b[idx].atUs) * 1e-6
        if p_loc_s < min_p_s:
            continue
        best_gain = _TUPLET_SCREEN_FLOOR
        best_cand: L2MicroSpan | None = None
        for sb_rat, cnt in _CANDIDATE_TUPLETS:
            sb_f = sb_rat.to_float()
            if sb_f > float(m_num) + _ROLL_MIN_TICK_S or (t0_s + sb_f * p_loc_s) > (scope_us[1] * 1e-6 + 2.0 * _ROLL_MIN_TICK_S):
                continue
            dt_t = (sb_f * p_loc_s) / float(cnt)
            if dt_t < _TUPLET_MIN_TICK_S:
                continue
            ticks = t0_s + np.arange(1, cnt, dtype=np.float64) * dt_t
            gain = float(np.mean(np.interp(ticks, t200, tup_env))) - med_env
            if gain > best_gain:
                best_gain = gain
                q_s, q_e = Rational(q0, 1), Rational(q0, 1) + sb_rat
                best_cand = L2MicroSpan(
                    id=_ms_id(ep.id, q_s, q_e, f"tup_{cnt}_{sb_rat.num}_{sb_rat.den}"),
                    epochId=ep.id,
                    qStart=q_s,
                    qEnd=q_e,
                    divisions=[1],
                    spanTuplets=[SpanTupletSpec(spanBeats=sb_rat, count=cnt)],
                    clipRangeUs=scope_us,
                )
        if best_cand is not None:
            proposals.append((best_gain, best_cand))

    if not proposals:
        return [], cur_score
    proposals.sort(key=lambda x: -x[0])
    accepted: list[L2MicroSpan] = []
    best_sc = cur_score
    for _gain, cand_ms in proposals[:_MAX_SCREENED_TUPLETS]:
        probe = copy.copy(doc)
        probe.l2MicroSpans = [*doc.l2MicroSpans, *accepted, cand_ms]
        new_sc = _eval_obj(objective, probe, phi, scope_us, soft_hits_us)
        if new_sc.total_nats < best_sc.total_nats:
            accepted.append(cand_ms)
            best_sc = new_sc
    return accepted, best_sc


def _detect_localized_fast_rolls(
    doc: RhythmGrammarDocument, ep: L1PulseEpoch, ep_beats: list[RenderedBeat], phi: PhiEvidence,
    objective: L3Objective, scope_us: tuple[int, int], soft_hits_us: Sequence[int], cur_score: L3ScoreBreakdown, cfg: SolverV2Config,
) -> tuple[list[L2MicroSpan], L3ScoreBreakdown]:
    """Detect localized `< 55 ms` `400 Hz` fast rolls via tempo-invariant `100 ms` burst screen + `L3Objective` check."""
    if len(ep_beats) < 2 or phi.times_400.shape[0] < 16:
        return [], cur_score
    ordered_b = sorted(ep_beats, key=lambda x: x.q)
    r_lo = max(ordered_b[0].atUs, scope_us[0]) * 1e-6 - _TUPLET_MIN_TICK_S
    r_hi = min(ordered_b[-1].atUs, scope_us[1]) * 1e-6 + float(cfg.max_period_us) * 1e-6
    j4_0 = int(np.searchsorted(phi.times_400, r_lo, side="left"))
    j4_1 = int(np.searchsorted(phi.times_400, r_hi, side="right"))
    t4_all, hf_all = phi.times_400[j4_0:j4_1], phi.hf_roll_density[j4_0:j4_1]
    if t4_all.shape[0] < 16:
        return [], cur_score
    hf_sm = boxcar_smooth_1d(hf_all, _ROLL_BOXCAR_FRAMES_400)
    min_p_s, max_p_s = float(cfg.min_period_us) * 1e-6, float(cfg.max_period_us) * 1e-6

    burst_windows: list[tuple[int, int, float, float, float]] = []
    for i in range(len(ordered_b) - 1):
        ba, bb = ordered_b[i], ordered_b[i + 1]
        if bb.q != ba.q + 1:
            continue
        ta_s, tb_s = ba.atUs * 1e-6, bb.atUs * 1e-6
        p_s = tb_s - ta_s
        if not (min_p_s <= p_s <= max_p_s):
            continue
        for half_idx in (0, 1):
            w0_s = ta_s + 0.5 * float(half_idx) * p_s
            i0, i1 = int(np.searchsorted(t4_all, w0_s, side="left")), int(np.searchsorted(t4_all, w0_s + 0.5 * p_s, side="right"))
            if i1 <= i0:
                continue
            sub_hf, sub_sm = hf_all[i0:i1], hf_sm[i0:i1]
            score_hf = float(np.max(sub_sm)) + _ROLL_PEAK_BLEND * float(np.max(sub_hf))
            if (
                score_hf >= _ROLL_MIN_BURST_SCORE
                and int(np.sum(sub_sm >= _ROLL_SUSTAINED_LEVEL)) >= _ROLL_SUSTAINED_MIN_FRAMES
                and int(np.sum(sub_hf > _ROLL_IMPULSE_LEVEL)) >= _ROLL_IMPULSE_MIN_FRAMES
            ):
                burst_windows.append((ba.q, half_idx, p_s, score_hf, w0_s))
    if not burst_windows:
        return [], cur_score

    burst_windows.sort(key=lambda x: -x[3])
    picked_bursts: list[tuple[int, int, float, float, float]] = []
    cum_roll_s = 0.0
    for bw in burst_windows:
        if cum_roll_s + 0.5 * bw[2] > _ROLL_MAX_TOTAL_S and picked_bursts:
            continue
        picked_bursts.append(bw)
        cum_roll_s += 0.5 * bw[2]
        if len(picked_bursts) >= _ROLL_MAX_WINDOWS:
            break

    candidates_per_win: list[L2MicroSpan] = []
    for q_base, h_idx, p_s, _sc, w0_s in sorted(picked_bursts, key=lambda x: (x[0], x[1])):
        i0 = int(np.searchsorted(t4_all, w0_s - _ROLL_MIN_TICK_S, side="left"))
        i1 = int(np.searchsorted(t4_all, w0_s + 0.5 * p_s + _ROLL_MIN_TICK_S, side="right"))
        t4, y4 = t4_all[i0:i1], hf_all[i0:i1].astype(np.float64)
        if t4.shape[0] < 4:
            continue
        best_div: int | None = None
        best_loc_sc = _ROLL_SCREEN_FLOOR
        for div_r in _FAST_ROLL_DIVS:
            dt_tick = p_s / float(div_r)
            if dt_tick < _ROLL_MIN_TICK_S or dt_tick >= _ROLL_MAX_TICK_S:
                continue
            ticks = w0_s + np.arange(max(2, int(round(0.5 * float(div_r)))), dtype=np.float64) * dt_tick
            hit_mean = float(np.mean(np.interp(ticks, t4, y4))) - _ROLL_TICK_RATE_PRIOR / dt_tick
            if hit_mean > best_loc_sc:
                best_loc_sc, best_div = hit_mean, div_r
        if best_div is not None:
            q_s, q_e = Rational(2 * q_base + h_idx, 2), Rational(2 * q_base + h_idx + 1, 2)
            candidates_per_win.append(L2MicroSpan(id=_ms_id(ep.id, q_s, q_e, f"r{best_div}"), epochId=ep.id, qStart=q_s, qEnd=q_e, divisions=[best_div], clipRangeUs=scope_us))

    if not candidates_per_win:
        return [], cur_score
    batch_probe = copy.copy(doc)
    batch_probe.l2MicroSpans = [*doc.l2MicroSpans, *candidates_per_win]
    batch_sc = _eval_obj(objective, batch_probe, phi, scope_us, soft_hits_us)
    if batch_sc.total_nats < cur_score.total_nats:
        return candidates_per_win, batch_sc

    accepted_rolls: list[L2MicroSpan] = []
    best_sc = cur_score
    for cand_ms in candidates_per_win[:_MAX_INDIVIDUAL_ROLL_PROBES]:
        probe = copy.copy(doc)
        probe.l2MicroSpans = [*doc.l2MicroSpans, *accepted_rolls, cand_ms]
        new_sc = _eval_obj(objective, probe, phi, scope_us, soft_hits_us)
        if new_sc.total_nats < best_sc.total_nats:
            accepted_rolls.append(cand_ms)
            best_sc = new_sc
    return accepted_rolls, best_sc


def _decode_l2_with_scores(
    skeleton_doc: RhythmGrammarDocument, phi: PhiEvidence, objective: L3Objective, scope_us: tuple[int, int],
    soft_hits_us: Sequence[int] = (), *, config: SolverV2Config | None = None, params: L2DecoderParams | None = None,
    validate_output: bool = True, fast_alt: bool = False,
) -> tuple[RhythmGrammarDocument, L3ScoreBreakdown, RhythmGrammarDocument, L3ScoreBreakdown, dict[str, list[tuple[list[L2MicroSpan], L3ScoreBreakdown]]]]:
    """Decode Layer 2 on editable epochs (unlocked or `"beats"`-only locked) while tracking exact `L3ScoreBreakdown`."""
    cfg = config or SolverV2Config()
    prm = params or L2DecoderParams()
    lo_us, hi_us = scope_us
    beats_by_ep: dict[str, list[RenderedBeat]] = {}
    for b in _render_grammar_unchecked(skeleton_doc).beats:
        if lo_us <= b.atUs <= hi_us:
            beats_by_ep.setdefault(b.epochId, []).append(b)

    editable_eps = [
        el for el in skeleton_doc.l1Timeline
        if isinstance(el, L1PulseEpoch) and is_epoch_l2_editable(skeleton_doc, el) and len(beats_by_ep.get(el.id, [])) >= 2
    ]
    if skeleton_doc.l2MicroSpans:
        clean_l1 = copy.deepcopy(skeleton_doc)
        for el in editable_eps:
            clean_l1.l2MicroSpans = _preserve_out_of_scope_micro_spans(clean_l1.l2MicroSpans, el, scope_us)
    else:
        clean_l1 = skeleton_doc

    l1_score = _eval_obj(objective, clean_l1, phi, scope_us, soft_hits_us)
    working = copy.copy(clean_l1)
    working.l2MicroSpans = list(clean_l1.l2MicroSpans)
    cur_score = l1_score
    ranked_by_ep: dict[str, list[tuple[list[L2MicroSpan], L3ScoreBreakdown]]] = {}

    for el in editable_eps:
        ep_beats = beats_by_ep[el.id]
        sub_spans, cur_score, ranked_subs = _select_epoch_substrate_and_swing(
            working, el, ep_beats, phi, objective, scope_us, soft_hits_us, cur_score, prm, 3 if fast_alt else None
        )
        if ranked_subs:
            ranked_by_ep[el.id] = ranked_subs
        if sub_spans:
            working.l2MicroSpans = _preserve_out_of_scope_micro_spans(working.l2MicroSpans, el, scope_us) + sub_spans
        if not fast_alt:
            tup_spans, cur_score = _detect_localized_span_tuplets(working, el, ep_beats, phi, objective, scope_us, soft_hits_us, cur_score, cfg)
            if tup_spans:
                working.l2MicroSpans.extend(tup_spans)
            roll_spans, cur_score = _detect_localized_fast_rolls(working, el, ep_beats, phi, objective, scope_us, soft_hits_us, cur_score, cfg)
            if roll_spans:
                working.l2MicroSpans.extend(roll_spans)

    if validate_output and validate_ir(working):
        return copy.deepcopy(clean_l1), l1_score, clean_l1, l1_score, {}
    return working, cur_score, clean_l1, l1_score, ranked_by_ep


def _expand_l2_runner_up_variants(
    best_doc: RhythmGrammarDocument, clean_l1: RhythmGrammarDocument, l1_score: L3ScoreBreakdown,
    ranked_by_ep: dict[str, list[tuple[list[L2MicroSpan], L3ScoreBreakdown]]], phi: PhiEvidence, objective: L3Objective,
    scope_us: tuple[int, int], soft_hits_us: Sequence[int], clk: ClockHypothesis | None, tag: str, max_variants: int,
) -> list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str]]:
    """Construct valid, scored runner-up L2 substrate/motif variants sharing identical L1 beats."""
    if not ranked_by_ep:
        return []
    dom_ep = max(
        (el for el in best_doc.l1Timeline if isinstance(el, L1PulseEpoch) and el.id in ranked_by_ep),
        key=lambda e: min(scope_us[1], e.rangeUs[1]) - max(scope_us[0], e.rangeUs[0]),
        default=None,
    )
    if dom_ep is None:
        return []
    out: list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str]] = []
    kept_other = _preserve_out_of_scope_micro_spans(clean_l1.l2MicroSpans, dom_ep, scope_us)
    for alt_idx, (alt_spans, _alt_sc) in enumerate(ranked_by_ep[dom_ep.id][:max_variants]):
        v_doc = copy.deepcopy(clean_l1)
        v_doc.l2MicroSpans = [*kept_other, *copy.deepcopy(alt_spans)]
        if not validate_ir(v_doc):
            out.append((v_doc, _eval_obj(objective, v_doc, phi, scope_us, soft_hits_us), clk, f"{tag}+l2alt{alt_idx}"))
    if not validate_ir(clean_l1):
        out.append((copy.deepcopy(clean_l1), l1_score, clk, f"{tag}+l1"))
    return out


def decode_l2_for_skeleton(
    skeleton_doc: RhythmGrammarDocument, phi: PhiEvidence, objective: L3Objective, scope_us: tuple[int, int], *,
    config: SolverV2Config | None = None, params: L2DecoderParams | None = None,
) -> RhythmGrammarDocument:
    """Decode Layer-2 structural tatum/motif, continuous swing, tuplets, and fast rolls on `skeleton_doc`."""
    return _decode_l2_with_scores(skeleton_doc, phi, objective, scope_us, (), config=config, params=params)[0]


def decode_and_rerank_l2(
    skeletons: Sequence[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]], phi: PhiEvidence,
    objective: L3Objective, scope_us: tuple[int, int], *, soft_hits_us: Sequence[int] = (),
    config: SolverV2Config | None = None, params: L2DecoderParams | None = None,
) -> list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str]]:
    """Decode conditional Layer 2 across all Stage-1 skeletons and rerank strictly by `L3Objective`."""
    cfg, prm = config or SolverV2Config(), params or L2DecoderParams()
    evaluated: list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str]] = []
    need_l2_variants = len(skeletons) < cfg.top_k_offers

    for idx_s, (skel_doc, clk, tag) in enumerate(skeletons):
        use_fast = (not need_l2_variants) and (idx_s >= 1)
        l12_doc, sc_l12, clean_l1, sc_l1, ranked_by_ep = _decode_l2_with_scores(
            skel_doc, phi, objective, scope_us, soft_hits_us, config=cfg, params=prm, validate_output=False, fast_alt=use_fast
        )
        evaluated.append((l12_doc, sc_l12, clk, f"{tag}+l2") if sc_l12.total_nats <= sc_l1.total_nats else (clean_l1, sc_l1, clk, f"{tag}+l1"))
        if need_l2_variants and idx_s < 2:
            evaluated.extend(_expand_l2_runner_up_variants(l12_doc, clean_l1, sc_l1, ranked_by_ep, phi, objective, scope_us, soft_hits_us, clk, tag, max(4, cfg.top_k_offers + 2)))
    evaluated.sort(key=lambda item: item[1].total_nats)
    return evaluated
