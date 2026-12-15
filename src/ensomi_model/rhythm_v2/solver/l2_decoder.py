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
from dataclasses import dataclass
import hashlib
import math
from typing import Sequence

import numpy as np

from ..contracts import ClockHypothesis, L3ScoreBreakdown, PhiEvidence, SolverV2Config
from ..ir import (
    GroupingSpec,
    L1PulseEpoch,
    L2MicroSpan,
    Rational,
    RenderedBeat,
    RhythmGrammarDocument,
    SpanTupletSpec,
    SwingSpec,
    validate_ir,
)
from ..ir.render import _render_grammar_unchecked
from ..objective import L3Objective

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

_STRUCTURAL_MOTIFS_BY_METER: dict[int, tuple[tuple[int, list[int]], ...]] = {
    4: ((2, [3, 3, 2]), (4, [3, 3, 2, 3, 3, 2]), (4, [3, 3, 3, 3, 4])),
    5: ((2, [3, 3, 2, 2]), (2, [6, 4])),
    3: ((2, [3, 3]), (4, [3, 3, 3, 3])),
}


@dataclass(frozen=True)
class L2DecoderParams:
    """Calibrated acoustic proposal-screening hyperparameters for Stage-2 Layer-2 decoding."""

    # Continuous swing 1D golden-section proposal screen
    swing_ratio_min: float = 0.50
    swing_ratio_max: float = 0.70
    swing_sec_blend: float = 0.65
    swing_min_cell_s: float = 0.14
    swing_min_gain: float = 1.20
    swing_min_deviation: float = 0.035
    swing_grid2_extra_gain: float = 0.40
    swing_grid2_min_period_s: float = 0.36
    swing_search_iters: int = 11

    # Epoch-level tatum & motif proposal screen
    min_tatum_s: float = 0.075
    tatum_sec_blend: float = 0.50
    tatum_div_screen_prior: float = 0.35
    max_screened_substrates: int = 2

    # Bar-aligned SpanTupletSpec proposal screen
    tuplet_sec_blend: float = 0.55
    tuplet_attack_blend: float = 0.45
    tuplet_min_tick_s: float = 0.080
    tuplet_screen_floor: float = 4.50
    max_screened_tuplets: int = 2

    # 400 Hz localized fast-roll proposal screen
    roll_boxcar_frames_400: int = 40
    roll_peak_blend: float = 0.20
    roll_min_burst_score: float = 13.0
    roll_sustained_level: float = 9.0
    roll_sustained_min_frames: int = 12
    roll_impulse_level: float = 8.5
    roll_impulse_min_frames: int = 4
    roll_max_total_s: float = 1.60
    roll_max_windows: int = 6
    roll_min_tick_s: float = 0.010
    roll_max_tick_s: float = 0.055
    roll_screen_floor: float = 5.50
    roll_tick_rate_prior: float = 0.11
    max_individual_roll_probes: int = 2


def _ms_id(epoch_id: str, q_start: Rational, q_end: Rational, tag: str) -> str:
    sig = f"{epoch_id}|{q_start.num}/{q_start.den}|{q_end.num}/{q_end.den}|{tag}"
    return f"ms_{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:12]}"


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


def _golden_section_swing_search(
    phi: PhiEvidence,
    beat_times_s: np.ndarray,
    grid_div: int,
    prm: L2DecoderParams,
) -> tuple[float, float]:
    """Fast < 0.5 ms 1D golden-section search for optimal `SwingSpec.ratio`."""
    if beat_times_s.shape[0] < 3:
        return 0.50, 0.0
    lo_s, hi_s = float(beat_times_s[0]) - 0.05, float(beat_times_s[-1]) + 0.50
    m200 = (phi.times_200 >= lo_s) & (phi.times_200 <= hi_s)
    t200 = phi.times_200[m200]
    if t200.shape[0] < 16:
        return 0.50, 0.0
    env = phi.tatum_fine[m200].astype(np.float64) + prm.swing_sec_blend * phi.accent_sec[m200].astype(np.float64)

    t0 = beat_times_s[:-1]
    dts = np.diff(beat_times_s)
    if grid_div == 2:
        cell_starts = np.concatenate([t0, t0 + 0.5 * dts])
        cell_lens = np.concatenate([0.5 * dts, 0.5 * dts])
    else:
        cell_starts, cell_lens = t0, dts

    valid_c = cell_lens >= prm.swing_min_cell_s
    cell_starts, cell_lens = cell_starts[valid_c], cell_lens[valid_c]
    if cell_starts.size < 3:
        return 0.50, 0.0

    straight_val = float(np.mean(np.interp(cell_starts + 0.50 * cell_lens, t200, env)))
    phi_g = (math.sqrt(5.0) - 1.0) * 0.5
    a, b = prm.swing_ratio_min, prm.swing_ratio_max
    x1 = b - phi_g * (b - a)
    x2 = a + phi_g * (b - a)
    f1 = float(np.mean(np.interp(cell_starts + x1 * cell_lens, t200, env)))
    f2 = float(np.mean(np.interp(cell_starts + x2 * cell_lens, t200, env)))

    for _ in range(prm.swing_search_iters):
        if f1 < f2:
            a = x1
            x1, f1 = x2, f2
            x2 = a + phi_g * (b - a)
            f2 = float(np.mean(np.interp(cell_starts + x2 * cell_lens, t200, env)))
        else:
            b = x2
            x2, f2 = x1, f1
            x1 = b - phi_g * (b - a)
            f1 = float(np.mean(np.interp(cell_starts + x1 * cell_lens, t200, env)))

    best_r = 0.5 * (a + b)
    best_val = float(np.mean(np.interp(cell_starts + best_r * cell_lens, t200, env)))
    return round(best_r, 3), best_val - straight_val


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
) -> tuple[list[L2MicroSpan], L3ScoreBreakdown]:
    """Choose best epoch-wide Layer-2 structural tatum/motif + swing strictly by `objective.evaluate`."""
    if len(ep_beats) < 2:
        return [], cur_score
    q_min = min(b.q for b in ep_beats)
    q_max = max(b.q for b in ep_beats) + 1
    beat_ts = np.asarray([b.atUs * 1e-6 for b in sorted(ep_beats, key=lambda x: x.q)], dtype=np.float64)
    med_p = float(np.median(np.diff(beat_ts)))

    r1, gain1 = _golden_section_swing_search(phi, beat_ts, 1, prm)
    r2, gain2 = _golden_section_swing_search(phi, beat_ts, 2, prm)
    best_swing: SwingSpec | None = None
    if gain1 > prm.swing_min_gain and abs(r1 - 0.50) >= prm.swing_min_deviation:
        best_swing = SwingSpec(gridDiv=1, ratio=r1)
    if (
        gain2 > max(prm.swing_min_gain, gain1 + prm.swing_grid2_extra_gain)
        and abs(r2 - 0.50) >= prm.swing_min_deviation
        and med_p >= prm.swing_grid2_min_period_s
    ):
        best_swing = SwingSpec(gridDiv=2, ratio=r2)

    gauge = base_doc.gauge_for(ep.id)
    m_num = int(gauge.meter.numerator) if gauge.meter is not None else 4

    m200 = (phi.times_200 >= float(beat_ts[0]) - 0.05) & (phi.times_200 <= float(beat_ts[-1]) + med_p)
    t200 = phi.times_200[m200]
    fine_env = (
        phi.tatum_fine[m200].astype(np.float64) + prm.tatum_sec_blend * phi.accent_sec[m200].astype(np.float64)
        if t200.size > 0
        else np.zeros(1)
    )
    med_f = float(np.median(fine_env))

    div_candidates: list[tuple[float, list[L2MicroSpan]]] = []
    for div_d in (2, 3, 4):
        if med_p / float(div_d) < prm.min_tatum_s or t200.size < 8:
            continue
        offs = np.arange(1, div_d, dtype=np.float64) / float(div_d)
        sub_ts = (beat_ts[:-1, None] + np.diff(beat_ts)[:, None] * offs[None, :]).reshape(-1)
        loc_gain = float(np.mean(np.interp(sub_ts, t200, fine_env))) - med_f - prm.tatum_div_screen_prior * float(div_d)
        sw_use = (
            best_swing
            if (best_swing is not None and ((best_swing.gridDiv == 1 and div_d in (2, 4)) or (best_swing.gridDiv == 2 and div_d == 4)))
            else None
        )
        div_candidates.append(
            (
                loc_gain,
                [
                    L2MicroSpan(
                        id=_ms_id(ep.id, Rational(q_min, 1), Rational(q_max, 1), f"d{div_d}"),
                        epochId=ep.id,
                        qStart=Rational(q_min, 1),
                        qEnd=Rational(q_max, 1),
                        divisions=[div_d],
                        swing=sw_use,
                        clipRangeUs=scope_us,
                    )
                ],
            )
        )

    div_candidates.sort(key=lambda x: -x[0])
    candidate_spans_sets: list[list[L2MicroSpan]] = [sp for _g, sp in div_candidates[: prm.max_screened_substrates]]

    motifs = _STRUCTURAL_MOTIFS_BY_METER.get(m_num, ())
    if motifs:
        b_div, steps = motifs[0]
        if med_p / float(b_div) >= prm.min_tatum_s:
            sw_m = best_swing if (best_swing is not None and best_swing.gridDiv == 1 and b_div == 2) else None
            candidate_spans_sets.append(
                [
                    L2MicroSpan(
                        id=_ms_id(ep.id, Rational(q_min, 1), Rational(q_max, 1), f"mot_{b_div}_{len(steps)}"),
                        epochId=ep.id,
                        qStart=Rational(q_min, 1),
                        qEnd=Rational(q_max, 1),
                        divisions=[1],
                        swing=sw_m,
                        grouping=GroupingSpec(baseDivision=b_div, steps=list(steps), emitSubdivisions=False),
                        clipRangeUs=scope_us,
                    )
                ]
            )

    best_set: list[L2MicroSpan] = []
    best_score = cur_score
    kept_other_spans = [ms for ms in base_doc.l2MicroSpans if ms.epochId != ep.id]
    for sp_set in candidate_spans_sets[: prm.max_screened_substrates]:
        probe = copy.copy(base_doc)
        probe.l2MicroSpans = [*kept_other_spans, *sp_set]
        sc = _eval_obj(objective, probe, phi, scope_us, soft_hits_us)
        if sc.total_nats < best_score.total_nats:
            best_score = sc
            best_set = sp_set
    return copy.deepcopy(best_set), best_score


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
) -> tuple[RhythmGrammarDocument, L3ScoreBreakdown, L3ScoreBreakdown]:
    """Decode Layer 2 on `skeleton_doc` while tracking exact `L3ScoreBreakdown` without redundant evaluations."""
    cfg = config or SolverV2Config()
    prm = params or L2DecoderParams()
    lo_us, hi_us = scope_us
    working = copy.deepcopy(skeleton_doc)
    rend = _render_grammar_unchecked(working)
    l1_score = _eval_obj(objective, working, phi, scope_us, soft_hits_us)
    cur_score = l1_score

    beats_by_ep: dict[str, list[RenderedBeat]] = {}
    for b in rend.beats:
        if lo_us <= b.atUs <= hi_us:
            beats_by_ep.setdefault(b.epochId, []).append(b)

    for el in working.l1Timeline:
        if not isinstance(el, L1PulseEpoch) or el.lockedByKeepSpanId is not None:
            continue
        ep_beats = beats_by_ep.get(el.id, [])
        if len(ep_beats) < 2:
            continue

        sub_spans, cur_score = _select_epoch_substrate_and_swing(
            working, el, ep_beats, phi, objective, scope_us, soft_hits_us, cur_score, prm
        )
        if sub_spans:
            working.l2MicroSpans = [ms for ms in working.l2MicroSpans if ms.epochId != el.id] + sub_spans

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
        return copy.deepcopy(skeleton_doc), l1_score, l1_score
    return working, cur_score, l1_score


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
    working, _sc_l12, _sc_l1 = _decode_l2_with_scores(skeleton_doc, phi, objective, scope_us, (), config=config, params=params)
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

    for skel_doc, clk, tag in skeletons[: cfg.top_k_l1_beam]:
        l12_doc, sc_l12, sc_l1 = _decode_l2_with_scores(
            skel_doc, phi, objective, scope_us, soft_hits_us, config=cfg, params=prm
        )
        if sc_l12.total_nats <= sc_l1.total_nats:
            evaluated.append((l12_doc, sc_l12, clk, f"{tag}+l2"))
        else:
            evaluated.append((skel_doc, sc_l1, clk, f"{tag}+l1"))

    evaluated.sort(key=lambda item: item[1].total_nats)
    return evaluated
