# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stage 2: Conditional Layer-2 Structural Decoder & Joint `L1 (+) L2` Beam Reranking.

Decodes Layer-2 structural microstructure conditioned on each Stage-1 `(L1 + MeterSpec)`
skeleton (zero Layer-3 bar-by-bar accent leakage, zero heuristic post-hoc score overrides):
1. Continuous `SwingSpec(gridDiv in {1, 2}, ratio)` via 1D golden-section search.
2. Epoch-level structural tatum substrate (`baseDivision in {1, 2, 3, 4}`) and recurring
   1-bar structural polymeter motifs (e.g. `3+3+2`, `3+3+3+3+4`, `5/4 3+2`).
3. Cross-beat `SpanTupletSpec in {(2,3), (4,3), (2,5), (5/2,7), (3,7), (4,13), (1,3)}`.
4. Localized sub-beat `400 Hz` SNR + `cPrev`-gated fast rolls (`div in {6,7,8,12,14,16,24,48}`).
5. Exact joint reranking of all `L1 (+) L2` candidates strictly under `L3Objective`.
"""

from __future__ import annotations

import copy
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
    "_golden_section_swing_search",
    "_preserve_out_of_scope_micro_spans",
    "decode_and_rerank_l2",
    "decode_l2_for_skeleton",
    "is_epoch_l2_editable",
]

_CANDIDATE_TUPLETS: tuple[tuple[Rational, int], ...] = (
    (Rational(2, 1), 3),
    (Rational(4, 1), 3),
    (Rational(2, 1), 5),
    (Rational(5, 2), 7),
    (Rational(3, 1), 7),
    (Rational(4, 1), 13),
    (Rational(1, 1), 3),
)

_FAST_ROLL_DIVS: tuple[int, ...] = (6, 7, 8, 12, 14, 16, 24, 48)


def _eval_obj(
    objective: L3Objective,
    doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    scope_us: tuple[int, int],
    soft_hits_us: Sequence[int],
) -> L3ScoreBreakdown:
    try:
        return objective.evaluate(doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us)  # type: ignore[call-arg]
    except TypeError:
        return objective.evaluate(doc, phi, scope_us=scope_us)


def _boxcar_400(arr: np.ndarray, size: int) -> np.ndarray:
    n = arr.shape[0]
    w = max(1, min(n, int(size)))
    if n < 2 or w <= 1:
        return arr.astype(np.float64, copy=False)
    pad_l = w // 2
    padded = np.pad(arr.astype(np.float64, copy=False), (pad_l, w - 1 - pad_l), mode="edge")
    csum = np.empty(padded.shape[0] + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(padded, out=csum[1:])
    return (csum[w : w + n] - csum[:n]) / float(w)


def _select_epoch_substrate_and_swing(
    base_doc: RhythmGrammarDocument,
    ep: L1PulseEpoch,
    ep_beats: list[RenderedBeat],
    phi: PhiEvidence,
    objective: L3Objective,
    scope_us: tuple[int, int],
    soft_hits_us: Sequence[int],
    cur_score: L3ScoreBreakdown,
    prm: L2DecoderParams,
) -> tuple[list[L2MicroSpan], L3ScoreBreakdown, list[tuple[list[L2MicroSpan], L3ScoreBreakdown]]]:
    """Choose best epoch-wide Layer-2 structural tatum/motif + swing strictly by `objective.evaluate`."""
    if len(ep_beats) < 2:
        return [], cur_score, []
    candidate_spans_sets = _screen_epoch_substrate_candidates(base_doc, ep, ep_beats, phi, scope_us, prm)
    if not candidate_spans_sets:
        return [], cur_score, []

    best_set: list[L2MicroSpan] = []
    best_score = cur_score
    kept_other_spans = _preserve_out_of_scope_micro_spans(base_doc.l2MicroSpans, ep, scope_us)
    ranked: list[tuple[list[L2MicroSpan], L3ScoreBreakdown]] = []
    for sp_set in candidate_spans_sets:
        probe = copy.copy(base_doc)
        probe.l2MicroSpans = [*kept_other_spans, *sp_set]
        sc = _eval_obj(objective, probe, phi, scope_us, soft_hits_us)
        ranked.append((sp_set, sc))
        if sc.total_nats < best_score.total_nats:
            best_score = sc
            best_set = sp_set
    ranked.sort(key=lambda item: item[1].total_nats)
    return copy.deepcopy(best_set), best_score, ranked


def _detect_localized_span_tuplets(
    doc: RhythmGrammarDocument,
    ep: L1PulseEpoch,
    ep_beats: list[RenderedBeat],
    phi: PhiEvidence,
    objective: L3Objective,
    scope_us: tuple[int, int],
    soft_hits_us: Sequence[int],
    cur_score: L3ScoreBreakdown,
    cfg: SolverV2Config,
    prm: L2DecoderParams,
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
    tup_env = prm.tuplet_sec_blend * phi.accent_sec[m200].astype(np.float64) + prm.tuplet_attack_blend * phi.pulse_attack[m200].astype(np.float64)
    med_env = float(np.median(tup_env))

    proposals: list[tuple[float, L2MicroSpan]] = []
    for idx in range(0, len(ordered_b) - 1, max(2, m_num)):
        q0 = ordered_b[idx].q
        t0_s = ordered_b[idx].atUs * 1e-6
        p_loc_s = (ordered_b[min(len(ordered_b) - 1, idx + 1)].atUs - ordered_b[idx].atUs) * 1e-6
        if p_loc_s < min_p_s:
            continue

        best_gain = prm.tuplet_screen_floor
        best_cand: L2MicroSpan | None = None
        for sb_rat, cnt in _CANDIDATE_TUPLETS:
            sb_f = sb_rat.to_float()
            if sb_f > float(m_num) + 0.01 or (t0_s + sb_f * p_loc_s) > (scope_us[1] * 1e-6 + 0.02):
                continue
            dt_t = (sb_f * p_loc_s) / float(cnt)
            if dt_t < prm.tuplet_min_tick_s:
                continue
            ticks = t0_s + np.arange(1, cnt, dtype=np.float64) * dt_t
            gain = float(np.mean(np.interp(ticks, t200, tup_env))) - med_env
            if gain > best_gain:
                best_gain = gain
                q_s = Rational(q0, 1)
                q_e = q_s + sb_rat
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
    for _gain, cand_ms in proposals[: prm.max_screened_tuplets]:
        probe = copy.copy(doc)
        probe.l2MicroSpans = [*doc.l2MicroSpans, *accepted, cand_ms]
        new_sc = _eval_obj(objective, probe, phi, scope_us, soft_hits_us)
        if new_sc.total_nats < best_sc.total_nats:
            accepted.append(cand_ms)
            best_sc = new_sc
    return accepted, best_sc


def _detect_localized_fast_rolls(
    doc: RhythmGrammarDocument,
    ep: L1PulseEpoch,
    ep_beats: list[RenderedBeat],
    phi: PhiEvidence,
    objective: L3Objective,
    scope_us: tuple[int, int],
    soft_hits_us: Sequence[int],
    cur_score: L3ScoreBreakdown,
    cfg: SolverV2Config,
    prm: L2DecoderParams,
) -> tuple[list[L2MicroSpan], L3ScoreBreakdown]:
    """Detect localized `< 55 ms` `400 Hz` fast rolls via tempo-invariant `100 ms` burst screen + `L3Objective` check."""
    if len(ep_beats) < 2 or phi.times_400.shape[0] < 16:
        return [], cur_score
    ordered_b = sorted(ep_beats, key=lambda x: x.q)
    t4_all = phi.times_400
    hf_all = phi.hf_roll_density
    hf_sm = _boxcar_400(hf_all, prm.roll_boxcar_frames_400)
    min_p_s = float(cfg.min_period_us) * 1e-6
    max_p_s = float(cfg.max_period_us) * 1e-6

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
            w1_s = w0_s + 0.5 * p_s
            i0 = int(np.searchsorted(t4_all, w0_s, side="left"))
            i1 = int(np.searchsorted(t4_all, w1_s, side="right"))
            if i1 <= i0:
                continue
            sub_hf = hf_all[i0:i1]
            sub_sm = hf_sm[i0:i1]
            score_hf = float(np.max(sub_sm)) + prm.roll_peak_blend * float(np.max(sub_hf))
            if (
                score_hf >= prm.roll_min_burst_score
                and int(np.sum(sub_sm >= prm.roll_sustained_level)) >= prm.roll_sustained_min_frames
                and int(np.sum(sub_hf > prm.roll_impulse_level)) >= prm.roll_impulse_min_frames
            ):
                burst_windows.append((ba.q, half_idx, p_s, score_hf, w0_s))

    if not burst_windows:
        return [], cur_score

    burst_windows.sort(key=lambda x: -x[3])
    picked_bursts: list[tuple[int, int, float, float, float]] = []
    cum_roll_s = 0.0
    for bw in burst_windows:
        if cum_roll_s + 0.5 * bw[2] > prm.roll_max_total_s and picked_bursts:
            continue
        picked_bursts.append(bw)
        cum_roll_s += 0.5 * bw[2]
        if len(picked_bursts) >= prm.roll_max_windows:
            break

    candidates_per_win: list[L2MicroSpan] = []
    for q_base, h_idx, p_s, _sc, w0_s in sorted(picked_bursts, key=lambda x: (x[0], x[1])):
        w1_s = w0_s + 0.5 * p_s
        i0 = int(np.searchsorted(t4_all, w0_s - 0.01, side="left"))
        i1 = int(np.searchsorted(t4_all, w1_s + 0.01, side="right"))
        t4, y4 = t4_all[i0:i1], hf_all[i0:i1].astype(np.float64)
        if t4.shape[0] < 4:
            continue

        best_div: int | None = None
        best_loc_sc = prm.roll_screen_floor
        for div_r in _FAST_ROLL_DIVS:
            dt_tick = p_s / float(div_r)
            if dt_tick < prm.roll_min_tick_s or dt_tick >= prm.roll_max_tick_s:
                continue
            ticks = w0_s + np.arange(max(2, int(round(0.5 * float(div_r)))), dtype=np.float64) * dt_tick
            hit_mean = float(np.mean(np.interp(ticks, t4, y4))) - prm.roll_tick_rate_prior / dt_tick
            if hit_mean > best_loc_sc:
                best_loc_sc = hit_mean
                best_div = div_r

        if best_div is not None:
            q_s, q_e = Rational(2 * q_base + h_idx, 2), Rational(2 * q_base + h_idx + 1, 2)
            candidates_per_win.append(
                L2MicroSpan(
                    id=_ms_id(ep.id, q_s, q_e, f"r{best_div}"),
                    epochId=ep.id,
                    qStart=q_s,
                    qEnd=q_e,
                    divisions=[best_div],
                    clipRangeUs=scope_us,
                )
            )

    if not candidates_per_win:
        return [], cur_score

    batch_probe = copy.copy(doc)
    batch_probe.l2MicroSpans = [*doc.l2MicroSpans, *candidates_per_win]
    batch_sc = _eval_obj(objective, batch_probe, phi, scope_us, soft_hits_us)
    if batch_sc.total_nats < cur_score.total_nats:
        return candidates_per_win, batch_sc

    accepted_rolls: list[L2MicroSpan] = []
    best_sc = cur_score
    for cand_ms in candidates_per_win[: prm.max_individual_roll_probes]:
        probe = copy.copy(doc)
        probe.l2MicroSpans = [*doc.l2MicroSpans, *accepted_rolls, cand_ms]
        new_sc = _eval_obj(objective, probe, phi, scope_us, soft_hits_us)
        if new_sc.total_nats < best_sc.total_nats:
            accepted_rolls.append(cand_ms)
            best_sc = new_sc
    return accepted_rolls, best_sc


def _decode_l2_with_scores(
    skeleton_doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    objective: L3Objective,
    scope_us: tuple[int, int],
    soft_hits_us: Sequence[int] = (),
    *,
    config: SolverV2Config | None = None,
    params: L2DecoderParams | None = None,
) -> tuple[
    RhythmGrammarDocument,
    L3ScoreBreakdown,
    RhythmGrammarDocument,
    L3ScoreBreakdown,
    dict[str, list[tuple[list[L2MicroSpan], L3ScoreBreakdown]]],
]:
    """Decode Layer 2 on editable epochs (unlocked or `"beats"`-only locked) while tracking exact `L3ScoreBreakdown`."""
    cfg = config or SolverV2Config()
    prm = params or L2DecoderParams()
    lo_us, hi_us = scope_us
    rend = _render_grammar_unchecked(skeleton_doc)
    beats_by_ep: dict[str, list[RenderedBeat]] = {}
    for b in rend.beats:
        if lo_us <= b.atUs <= hi_us:
            beats_by_ep.setdefault(b.epochId, []).append(b)

    editable_eps = [
        el
        for el in skeleton_doc.l1Timeline
        if isinstance(el, L1PulseEpoch) and is_epoch_l2_editable(skeleton_doc, el) and len(beats_by_ep.get(el.id, [])) >= 2
    ]

    if skeleton_doc.l2MicroSpans:
        clean_l1 = copy.deepcopy(skeleton_doc)
        for el in editable_eps:
            clean_l1.l2MicroSpans = _preserve_out_of_scope_micro_spans(clean_l1.l2MicroSpans, el, scope_us)
    else:
        clean_l1 = skeleton_doc

    l1_score = _eval_obj(objective, clean_l1, phi, scope_us, soft_hits_us)
    working = copy.deepcopy(clean_l1)
    cur_score = l1_score
    ranked_by_ep: dict[str, list[tuple[list[L2MicroSpan], L3ScoreBreakdown]]] = {}

    for el in editable_eps:
        ep_beats = beats_by_ep[el.id]
        sub_spans, cur_score, ranked_subs = _select_epoch_substrate_and_swing(
            working, el, ep_beats, phi, objective, scope_us, soft_hits_us, cur_score, prm
        )
        if ranked_subs:
            ranked_by_ep[el.id] = ranked_subs
        if sub_spans:
            working.l2MicroSpans = _preserve_out_of_scope_micro_spans(working.l2MicroSpans, el, scope_us) + sub_spans

        tup_spans, cur_score = _detect_localized_span_tuplets(
            working, el, ep_beats, phi, objective, scope_us, soft_hits_us, cur_score, cfg, prm
        )
        if tup_spans:
            working.l2MicroSpans.extend(tup_spans)

        roll_spans, cur_score = _detect_localized_fast_rolls(
            working, el, ep_beats, phi, objective, scope_us, soft_hits_us, cur_score, cfg, prm
        )
        if roll_spans:
            working.l2MicroSpans.extend(roll_spans)

    if validate_ir(working):
        return copy.deepcopy(clean_l1), l1_score, clean_l1, l1_score, {}
    return working, cur_score, clean_l1, l1_score, ranked_by_ep


def _expand_l2_runner_up_variants(
    best_doc: RhythmGrammarDocument,
    clean_l1: RhythmGrammarDocument,
    l1_score: L3ScoreBreakdown,
    ranked_by_ep: dict[str, list[tuple[list[L2MicroSpan], L3ScoreBreakdown]]],
    phi: PhiEvidence,
    objective: L3Objective,
    scope_us: tuple[int, int],
    soft_hits_us: Sequence[int],
    clk: ClockHypothesis | None,
    tag: str,
    max_variants: int,
) -> list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str]]:
    """Construct valid, scored runner-up L2 substrate/motif variants sharing identical L1 beats."""
    out: list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str]] = []
    if not ranked_by_ep:
        return out
    dom_ep = max(
        (el for el in best_doc.l1Timeline if isinstance(el, L1PulseEpoch) and el.id in ranked_by_ep),
        key=lambda e: min(scope_us[1], e.rangeUs[1]) - max(scope_us[0], e.rangeUs[0]),
        default=None,
    )
    if dom_ep is None:
        return out

    kept_other = _preserve_out_of_scope_micro_spans(clean_l1.l2MicroSpans, dom_ep, scope_us)
    for alt_idx, (alt_spans, _alt_sc) in enumerate(ranked_by_ep[dom_ep.id][:max_variants]):
        v_doc = copy.deepcopy(clean_l1)
        v_doc.l2MicroSpans = [*kept_other, *copy.deepcopy(alt_spans)]
        if validate_ir(v_doc):
            continue
        v_sc = _eval_obj(objective, v_doc, phi, scope_us, soft_hits_us)
        out.append((v_doc, v_sc, clk, f"{tag}+l2alt{alt_idx}"))

    if not validate_ir(clean_l1):
        out.append((copy.deepcopy(clean_l1), l1_score, clk, f"{tag}+l1"))
    return out


def decode_l2_for_skeleton(
    skeleton_doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    objective: L3Objective,
    scope_us: tuple[int, int],
    *,
    config: SolverV2Config | None = None,
    params: L2DecoderParams | None = None,
) -> RhythmGrammarDocument:
    """Decode Layer-2 structural tatum/motif, continuous swing, tuplets, and fast rolls on `skeleton_doc`."""
    working, _sc_l12, _clean, _sc_l1, _ranked = _decode_l2_with_scores(
        skeleton_doc, phi, objective, scope_us, (), config=config, params=params
    )
    return working


def decode_and_rerank_l2(
    skeletons: Sequence[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]],
    phi: PhiEvidence,
    objective: L3Objective,
    scope_us: tuple[int, int],
    *,
    soft_hits_us: Sequence[int] = (),
    config: SolverV2Config | None = None,
    params: L2DecoderParams | None = None,
) -> list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str]]:
    """Decode conditional Layer 2 across all Stage-1 skeletons and rerank strictly by `L3Objective`."""
    cfg = config or SolverV2Config()
    prm = params or L2DecoderParams()
    evaluated: list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str]] = []
    need_l2_variants = len(skeletons) < cfg.top_k_offers

    for idx_s, (skel_doc, clk, tag) in enumerate(skeletons[: cfg.top_k_l1_beam]):
        l12_doc, sc_l12, clean_l1, sc_l1, ranked_by_ep = _decode_l2_with_scores(
            skel_doc, phi, objective, scope_us, soft_hits_us, config=cfg, params=prm
        )
        if sc_l12.total_nats <= sc_l1.total_nats:
            evaluated.append((l12_doc, sc_l12, clk, f"{tag}+l2"))
        else:
            evaluated.append((clean_l1, sc_l1, clk, f"{tag}+l1"))

        if need_l2_variants and idx_s < 2:
            evaluated.extend(
                _expand_l2_runner_up_variants(
                    l12_doc,
                    clean_l1,
                    sc_l1,
                    ranked_by_ep,
                    phi,
                    objective,
                    scope_us,
                    soft_hits_us,
                    clk,
                    tag,
                    max(4, cfg.top_k_offers + 2),
                )
            )

    evaluated.sort(key=lambda item: item[1].total_nats)
    return evaluated
