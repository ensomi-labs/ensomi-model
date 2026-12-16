# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stage-2 Layer-2 editability, out-of-scope micro preservation, and acoustic proposal screens."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math
from typing import Sequence

import numpy as np

from ..contracts import PhiEvidence
from ..ir import (
    GroupingSpec,
    L1PulseEpoch,
    L2MicroSpan,
    Rational,
    RenderedBeat,
    RhythmGrammarDocument,
    SwingSpec,
)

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
    min_tatum_s: float = 0.055
    standard_tatum_min_s: float = 0.075
    fine_substrate_min_p99_ratio: float = 0.30
    fine_substrate_min_excess: float = 2.0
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
    roll_max_tick_s: float = 0.075
    roll_screen_floor: float = 5.50
    roll_tick_rate_prior: float = 0.11
    max_individual_roll_probes: int = 2


def _ms_id(epoch_id: str, q_start: Rational, q_end: Rational, tag: str) -> str:
    sig = f"{epoch_id}|{q_start.num}/{q_start.den}|{q_end.num}/{q_end.den}|{tag}"
    return f"ms_{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:12]}"


def is_epoch_l2_editable(doc: RhythmGrammarDocument, ep: L1PulseEpoch) -> bool:
    """Return True iff `ep` is NOT locked on the `"micro"` layer by any valid `L3KeepLock`.

    Unlocked epochs and `"beats"`-only Keep epochs remain L2-editable (preserving `0 us` L1
    beats); `"micro"`-bearing Keep epochs and orphaned lock ids stay L2-frozen.
    """
    valid_keeps = [kl for kl in doc.l3HardLocks.keepLocks if kl.validity == "valid"]
    ep_lo, ep_hi = int(ep.rangeUs[0]), int(ep.rangeUs[1])
    if ep.lockedByKeepSpanId is not None:
        matched = [kl for kl in valid_keeps if kl.id == ep.lockedByKeepSpanId]
        if matched:
            if any("micro" in kl.verifiedLayers for kl in matched):
                return False
        else:
            overlapping = [kl for kl in valid_keeps if int(kl.rangeUs[0]) < ep_hi and int(kl.rangeUs[1]) > ep_lo]
            if not overlapping or any("micro" in kl.verifiedLayers for kl in overlapping):
                return False
    return not any(
        "micro" in kl.verifiedLayers and int(kl.rangeUs[0]) < ep_hi and int(kl.rangeUs[1]) > ep_lo
        for kl in valid_keeps
    )


def _preserve_out_of_scope_micro_spans(
    spans: Sequence[L2MicroSpan],
    ep: L1PulseEpoch,
    scope_us: tuple[int, int],
) -> list[L2MicroSpan]:
    """Keep all spans outside `ep`, plus portions of `ep`'s spans strictly outside `scope_us`."""
    lo_us, hi_us = scope_us
    ep_lo, ep_hi = int(ep.rangeUs[0]), int(ep.rangeUs[1])
    kept: list[L2MicroSpan] = []
    for ms in spans:
        if ms.epochId != ep.id:
            kept.append(ms)
            continue
        c_lo, c_hi = ms.clipRangeUs if ms.clipRangeUs is not None else (ep_lo, ep_hi)
        if c_hi < lo_us or c_lo > hi_us:
            kept.append(ms)
            continue
        if c_lo < lo_us:
            left_ms = copy.deepcopy(ms)
            left_ms.id = _ms_id(ep.id, ms.qStart, ms.qEnd, f"oos_l_{c_lo}_{lo_us - 1}_{ms.id}")
            left_ms.clipRangeUs = (c_lo, lo_us - 1)
            kept.append(left_ms)
        if c_hi > hi_us:
            right_ms = copy.deepcopy(ms)
            right_ms.id = _ms_id(ep.id, ms.qStart, ms.qEnd, f"oos_r_{hi_us + 1}_{c_hi}_{ms.id}")
            right_ms.clipRangeUs = (hi_us + 1, c_hi)
            kept.append(right_ms)
    return kept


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


def _screen_fine_div6_div8(
    beat_ts: np.ndarray,
    med_p: float,
    t200: np.ndarray,
    fine_env: np.ndarray,
    med_f: float,
    fine_p50_floor: float,
    prm: L2DecoderParams,
) -> int | None:
    """Return best persistently voiced fine substrate in `(6, 8)` (`>= min_tatum_s`), else None."""
    if t200.size < 8:
        return None
    dts_b = np.diff(beat_ts)
    fine_candidates: list[tuple[float, int]] = []
    for div_f, new_offs_f in ((6, (1.0 / 6.0, 5.0 / 6.0)), (8, (0.125, 0.375, 0.625, 0.875))):
        if med_p / float(div_f) < prm.min_tatum_s:
            continue
        new_ts_f = (beat_ts[:-1, None] + dts_b[:, None] * np.asarray(new_offs_f, dtype=np.float64)[None, :]).reshape(-1)
        if float(np.median(np.interp(new_ts_f, t200, fine_env))) < fine_p50_floor:
            continue
        offs = np.arange(1, div_f, dtype=np.float64) / float(div_f)
        sub_ts = (beat_ts[:-1, None] + dts_b[:, None] * offs[None, :]).reshape(-1)
        loc_gain_f = float(np.mean(np.interp(sub_ts, t200, fine_env))) - med_f - prm.tatum_div_screen_prior * float(div_f)
        fine_candidates.append((loc_gain_f, div_f))
    if not fine_candidates:
        return None
    fine_candidates.sort(key=lambda x: -x[0])
    return fine_candidates[0][1]


def _screen_best_grouping_motif(
    beat_qs: np.ndarray,
    beat_ts: np.ndarray,
    med_p: float,
    m_num: int,
    db_mod: int,
    t200: np.ndarray,
    motif_env: np.ndarray,
    med_m: float,
    prm: L2DecoderParams,
) -> tuple[int, list[int]] | None:
    """Screen ALL meter-native `GroupingSpec` motifs aligned to `db_mod` via Poisson-aligned per-bar excess."""
    motifs = _STRUCTURAL_MOTIFS_BY_METER.get(m_num, ())
    if not motifs:
        return None
    feasible = [(b_div, steps) for b_div, steps in motifs if med_p / float(b_div) >= prm.min_tatum_s]
    if not feasible:
        return None
    if t200.size < 8 or beat_ts.shape[0] < 2:
        return feasible[0]

    dts_b = np.diff(beat_ts)
    bg_rate = max(1.45, med_m + 1.0)
    best_motif: tuple[int, list[int]] | None = None
    best_sc = -1e9
    for b_div, steps in feasible:
        bar_len = sum(steps)
        head_subs: set[int] = set()
        acc = 0
        for st in steps:
            head_subs.add(acc % bar_len)
            acc += st
        head_ts: list[float] = []
        for bi in range(beat_ts.shape[0] - 1):
            q_rel = int(beat_qs[bi]) - db_mod
            t0 = float(beat_ts[bi])
            dt_i = float(dts_b[bi])
            for k in range(b_div):
                if (q_rel * b_div + k) % bar_len in head_subs:
                    head_ts.append(t0 + (float(k) / float(b_div)) * dt_i)
        if not head_ts:
            continue
        h_vals = np.interp(np.asarray(head_ts, dtype=np.float64), t200, motif_env)
        # Poisson-aligned per-event reward minus compensator per bar (captures both hit count and precision)
        sc_m = float(np.sum(np.log1p(np.maximum(0.0, h_vals - med_m) / bg_rate) - 0.85))
        if sc_m > best_sc:
            best_sc = sc_m
            best_motif = (b_div, steps)
    return best_motif


def _screen_epoch_substrate_candidates(
    base_doc: RhythmGrammarDocument,
    ep: L1PulseEpoch,
    ep_beats: list[RenderedBeat],
    phi: PhiEvidence,
    scope_us: tuple[int, int],
    prm: L2DecoderParams,
) -> list[list[L2MicroSpan]]:
    """Screen substrate (`div in {2,3,4}` + fine `{6,8}`) and meter-native `GroupingSpec` candidates."""
    ordered_beats = sorted(ep_beats, key=lambda x: x.q)
    q_min = ordered_beats[0].q
    q_max = ordered_beats[-1].q + 1
    beat_qs = np.asarray([b.q for b in ordered_beats], dtype=np.int64)
    beat_ts = np.asarray([b.atUs * 1e-6 for b in ordered_beats], dtype=np.float64)
    med_p = float(np.median(np.diff(beat_ts)))
    eff_clip = (max(int(ep.rangeUs[0]), int(scope_us[0])), min(int(ep.rangeUs[1]), int(scope_us[1])))
    if eff_clip[1] < eff_clip[0]:
        return []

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
    db_mod = int(gauge.downbeatModQ) if gauge.downbeatModQ is not None else (q_min % max(1, m_num))

    m200 = (phi.times_200 >= float(beat_ts[0]) - 0.05) & (phi.times_200 <= float(beat_ts[-1]) + med_p)
    t200 = phi.times_200[m200]
    fine_env = (
        phi.tatum_fine[m200].astype(np.float64) + prm.tatum_sec_blend * phi.accent_sec[m200].astype(np.float64)
        if t200.size > 0
        else np.zeros(1)
    )
    med_f = float(np.median(fine_env))

    def _swing_for_div(div_v: int) -> SwingSpec | None:
        if best_swing is None:
            return None
        if (best_swing.gridDiv == 1 and div_v in (2, 4)) or (best_swing.gridDiv == 2 and div_v == 4):
            return best_swing
        return None

    def _make_div_span(div_v: int, sw: SwingSpec | None, tag_suffix: str = "") -> L2MicroSpan:
        return L2MicroSpan(
            id=_ms_id(ep.id, Rational(q_min, 1), Rational(q_max, 1), f"d{div_v}{tag_suffix}"),
            epochId=ep.id,
            qStart=Rational(q_min, 1),
            qEnd=Rational(q_max, 1),
            divisions=[div_v],
            swing=sw,
            clipRangeUs=eff_clip,
        )

    div_candidates: list[tuple[float, int, SwingSpec | None]] = []
    p99_env = float(np.percentile(fine_env, 99)) if t200.size >= 8 else 0.0
    fine_p50_floor = max(med_f + prm.fine_substrate_min_excess, prm.fine_substrate_min_p99_ratio * p99_env)
    if t200.size >= 8:
        dts_b = np.diff(beat_ts)
        for div_d in (2, 3, 4):
            dt_sub = med_p / float(div_d)
            if dt_sub < prm.min_tatum_s:
                continue
            offs = np.arange(1, div_d, dtype=np.float64) / float(div_d)
            if dt_sub < prm.standard_tatum_min_s:
                new_offs = np.asarray([0.25, 0.75], dtype=np.float64) if div_d == 4 else offs
                new_ts = (beat_ts[:-1, None] + dts_b[:, None] * new_offs[None, :]).reshape(-1)
                if float(np.median(np.interp(new_ts, t200, fine_env))) < fine_p50_floor:
                    continue
            sub_ts = (beat_ts[:-1, None] + dts_b[:, None] * offs[None, :]).reshape(-1)
            loc_gain = float(np.mean(np.interp(sub_ts, t200, fine_env))) - med_f - prm.tatum_div_screen_prior * float(div_d)
            div_candidates.append((loc_gain, div_d, _swing_for_div(div_d)))

    div_candidates.sort(key=lambda x: -x[0])
    candidate_spans_sets: list[list[L2MicroSpan]] = []
    for idx_d, (_g, div_d, sw_use) in enumerate(div_candidates[: prm.max_screened_substrates]):
        candidate_spans_sets.append([_make_div_span(div_d, sw_use)])
        if idx_d == 0 and sw_use is not None:
            candidate_spans_sets.append([_make_div_span(div_d, None, "_str")])

    best_div_f = _screen_fine_div6_div8(beat_ts, med_p, t200, fine_env, med_f, fine_p50_floor, prm)
    if best_div_f is not None:
        candidate_spans_sets.append([_make_div_span(best_div_f, None)])

    motif_env = fine_env + phi.accent_heavy[m200].astype(np.float64) if t200.size > 0 else fine_env
    best_motif = _screen_best_grouping_motif(
        beat_qs, beat_ts, med_p, m_num, db_mod, t200, motif_env, float(np.median(motif_env)), prm
    )
    if best_motif is not None:
        b_div, steps = best_motif
        step_tag = "_".join(str(s) for s in steps)
        q_mot_start = q_min - ((q_min - db_mod) % max(1, m_num))
        candidate_spans_sets.append(
            [
                L2MicroSpan(
                    id=_ms_id(ep.id, Rational(q_mot_start, 1), Rational(q_max, 1), f"mot_{b_div}_{step_tag}"),
                    epochId=ep.id,
                    qStart=Rational(q_mot_start, 1),
                    qEnd=Rational(q_max, 1),
                    divisions=[1],
                    swing=_swing_for_div(b_div),
                    grouping=GroupingSpec(baseDivision=b_div, steps=list(steps), emitSubdivisions=False),
                    clipRangeUs=eff_clip,
                )
            ]
        )

    return candidate_spans_sets
