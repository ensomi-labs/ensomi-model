# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stage 1: Union L1 Macro-Hypothesis Proposal Pool (Continuous Clock Lattice + Switching DBN).

Combines:
1. Bidirectional `(T_bar, T_tatum) <-> L1` continuous clock lattice closed under rational
   siblings (`1/2, 2/1, 1/3, 3/1, 2/3, 3/2, 3/4, 4/3`) + Semi-Markov `{BREAK} U {CLOCK}` DP.
2. Unified 3-regime (`{BREAK, STEADY, RUBATO}`) Switching Phase-Pointer DBN Top-3 proposals
   with multi-regime jump-splitting and residual-capped (`<= 3.0 ms`) `M1b_hermite_v1` compression.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..contracts import ClockHypothesis, PhiEvidence, SolverV2Config
from ..intent import (
    AcousticCombContext, CompiledIntent, build_acoustic_comb_context,
    discover_bidirectional_clocks, query_onset_ac_lag, query_onset_phase_comb, query_ssm_lag,
)
from ..ir import ActiveKernelDoors, L1PulseEpoch, L3HardLocks, RhythmGrammarDocument, validate_ir
from ..ir.render import _render_grammar_unchecked
from ..objective.l3_cache import boxcar_smooth_1d
from .rubato_fit import eval_keyframes_beat_times_s
from .skeleton_builder import (
    SegmentHypothesis,
    assemble_skeleton_document,
    build_clock_keyframes_for_segment,
    prepare_base_and_free_intervals,
    violates_unbeats,
)
from .switching_dbn import UnifiedSwitchingDBN

_VERIFIED_CLOCK_PRIOR_BOOST, _MIN_BAR_LAG_S, _MAX_BAR_LAG_S, _MIN_BAR_SSM_PEAK = 1.50, 0.75, 4.80, 0.015
_MIN_UNFOLDED_HALF_BAR_S, _HALF_BAR_UNFOLD_RATIO, _SIBLING_SCORE_DECAY, _SIBLING_JOINT_OFFSET = 0.85, 0.45, 0.90, 0.50
_POLYMETER_BAR_WEIGHT, _POLYMETER_AC_WEIGHT = 4.20, 1.35
_DUPLE_METER_PRIOR, _TRIPLE_METER_PRIOR, _ODD_METER_PRIOR = 0.12, 0.06, 0.03
_LATTICE_DEDUP_REL_TOL, _MAX_LATTICE_CLOCKS = 0.018, 16

_ACTIVITY_SMOOTH_FRAMES_200, _ACTIVITY_GATE_THRESHOLD = 140, 0.54
_ONSET_SNAP_PRE_S, _ONSET_SNAP_POST_S, _ONSET_SNAP_PEAK_RATIO, _ONSET_SNAP_PULLBACK_US = 0.35, 0.45, 0.32, 15_000
_NOVELTY_STRIDE_US, _NOVELTY_SNAP_RADIUS_S, _MIN_GRID_SPACING_US = 1_800_000, 0.45, 500_000

_CHANGEPOINT_MDL_NATS, _MIN_SEGMENT_DUR_US, _MIN_CLOCK_DUR_US = 1.85, 250_000, 1_200_000
_ACCENT_L1_BLEND, _L1_NORM_PERCENTILE, _L1_CLIP_CEILING = 0.75, 96.0, 1.25
_REGIME_MEAN_BLEND, _REGIME_P85_BLEND, _BREAK_LLR_WEIGHT, _BREAK_EQUILIBRIUM, _BREAK_HIT_NLL = 0.55, 0.45, 3.40, 0.53, 8.00
_BEAT_REF_PERIOD_S, _BEAT_QUALITY_WEIGHT, _BEAT_BASELINE_FLOOR, _BEAT_BASELINE_MARGIN = 0.55, 1.65, 0.18, 0.05
_PULSE_QUIET_FLOOR, _PULSE_QUIET_WEIGHT, _CLOCK_PRIOR_SCALE = 0.53, 3.40, 0.05
_HIT_SIGMA_S, _HIT_MAX_NLL, _SKELETON_DEDUP_TOL_US = 0.018, 3.00, 18_000.0

_RATIONAL_SIBLINGS: tuple[tuple[int, int], ...] = ((1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (3, 4), (4, 3))
_TAP_SOURCES = ("rational_tatum_comb", "rational_comb_cluster", "single_tap_bidirectional")
_SHARED_DBN = UnifiedSwitchingDBN()


def _reanchor_clock(clock: ClockHypothesis, anc_us: int) -> ClockHypothesis:
    p_us = int(clock.period_us)
    p_s = float(p_us) * 1e-6
    return ClockHypothesis(
        period_us=p_us, phase01=float((((anc_us * 1e-6) % p_s) / p_s) % 1.0), anchor_us=anc_us,
        meter_numerator=clock.meter_numerator, meter_denominator=clock.meter_denominator,
        tatum_division=clock.tatum_division, bar_ssm_score=clock.bar_ssm_score,
        comb_ll=clock.comb_ll, joint_score=clock.joint_score, source=clock.source,
    )


def _refine_clock_phase_on_window(
    clock: ClockHypothesis, ctx: AcousticCombContext, lo_us: int, hi_us: int, hard_locks: L3HardLocks, soft_hits_us: tuple[int, ...]
) -> ClockHypothesis:
    """Align `clock.anchor_us` to explicit pins, soft hits, or 24-phase onset comb in `[lo_us, hi_us]`."""
    pins_in = sorted(
        [int(fp.atUs) for fp in hard_locks.freePins if lo_us <= int(fp.atUs) <= hi_us]
        + [int(cs.atUs) for cs in hard_locks.cueSnaps if lo_us <= int(cs.atUs) <= hi_us]
    )
    if pins_in:
        return _reanchor_clock(clock, pins_in[0])
    if any(lo_us <= h <= hi_us for h in soft_hits_us) and (clock.source in _TAP_SOURCES or clock.source.startswith("sibling_t_")):
        return clock
    _, best_anc_s = query_onset_phase_comb(ctx, float(clock.period_us) * 1e-6, None)
    anc_us = max(0, int(round(best_anc_s * 1e6)))
    if violates_unbeats(anc_us, hard_locks):
        anc_us = max(0, anc_us + min(45_000, int(clock.period_us) // 4))
    return _reanchor_clock(clock, anc_us)


def build_candidate_clock_lattice(
    phi: PhiEvidence, compiled: CompiledIntent, config: SolverV2Config
) -> tuple[ClockHypothesis, ...]:
    """Build bidirectional `(T_bar, T_tatum) <-> L1` clock lattice closed under rational siblings."""
    scope_us = compiled.effective_scope_us
    ctx = build_acoustic_comb_context(phi, scope_us)
    extra_cold = () if (not compiled.soft_rhythmic_hits_us and compiled.clock_seeds) else discover_bidirectional_clocks(phi, scope_us, config, top_k=config.top_k_l1_beam)
    raw_pool: list[ClockHypothesis] = [*compiled.clock_seeds, *extra_cold]
    for vp_us in compiled.verified_clock_periods_us:
        if config.min_period_us <= vp_us <= config.max_period_us:
            p_s = float(vp_us) * 1e-6
            ph_sc, anc_s = query_onset_phase_comb(ctx, p_s, None)
            raw_pool.append(ClockHypothesis(
                period_us=int(vp_us), phase01=float(((anc_s % p_s) / p_s) % 1.0), anchor_us=max(0, int(round(anc_s * 1e6))),
                meter_numerator=4, meter_denominator=4, joint_score=float(ph_sc) + _VERIFIED_CLOCK_PRIOR_BOOST, source="verified_digital_clock",
            ))

    top_t_bar_s: float | None = None
    top_t_bar_c = 0.0
    if ctx.ssm_lags_s.size > 4:
        valid_b = (ctx.ssm_lags_s >= _MIN_BAR_LAG_S) & (ctx.ssm_lags_s <= _MAX_BAR_LAG_S)
        if bool(np.any(valid_b)):
            best_i = int(np.argmax(np.where(valid_b, ctx.ssm_contrast, -1e9)))
            t_pk, c_pk = float(ctx.ssm_lags_s[best_i]), float(ctx.ssm_contrast[best_i])
            if c_pk > _MIN_BAR_SSM_PEAK:
                use_half = 0.5 * t_pk >= _MIN_UNFOLDED_HALF_BAR_S and query_ssm_lag(ctx, 0.5 * t_pk) >= _HALF_BAR_UNFOLD_RATIO * c_pk
                top_t_bar_s = 0.5 * t_pk if use_half else t_pk
                top_t_bar_c = query_ssm_lag(ctx, top_t_bar_s) if use_half else c_pk

    expanded: list[ClockHypothesis] = list(raw_pool)
    for base in raw_pool[: config.top_k_l1_beam]:
        sib_prefix = "sibling_t" if base.source in _TAP_SOURCES else "sibling"
        for num, den in _RATIONAL_SIBLINGS:
            p_sib = int(round(float(base.period_us) * float(num) / float(den)))
            if not (config.min_period_us <= p_sib <= config.max_period_us):
                continue
            m_sib = base.meter_numerator or 4
            if (num, den) == (2, 1) and m_sib >= 4 and m_sib % 2 == 0:
                m_sib = m_sib // 2
            elif (num, den) == (1, 2) and m_sib == 2:
                m_sib = 4
            expanded.append(ClockHypothesis(
                period_us=p_sib, phase01=base.phase01, anchor_us=base.anchor_us, meter_numerator=m_sib, meter_denominator=base.meter_denominator,
                tatum_division=1, bar_ssm_score=base.bar_ssm_score * _SIBLING_SCORE_DECAY, comb_ll=base.comb_ll * _SIBLING_SCORE_DECAY,
                joint_score=base.joint_score - _SIBLING_JOINT_OFFSET, source=f"{sib_prefix}_{num}_{den}",
            ))

    if top_t_bar_s is not None:
        for m_val in config.supported_meters:
            p_m_s = top_t_bar_s / float(m_val)
            p_m = int(round(p_m_s * 1e6))
            if config.min_period_us <= p_m <= config.max_period_us:
                ac_pm = query_onset_ac_lag(ctx, p_m_s)
                m_pr = _DUPLE_METER_PRIOR if m_val == 4 else (_TRIPLE_METER_PRIOR if m_val == 3 else _ODD_METER_PRIOR)
                expanded.append(ClockHypothesis(
                    period_us=p_m, phase01=0.0, anchor_us=scope_us[0], meter_numerator=int(m_val), meter_denominator=4,
                    bar_ssm_score=float(top_t_bar_c), joint_score=float(_POLYMETER_BAR_WEIGHT * top_t_bar_c + _POLYMETER_AC_WEIGHT * ac_pm + m_pr), source="tbar_polymeter",
                ))

    dedup: list[ClockHypothesis] = []
    for cand in sorted(expanded, key=lambda x: -x.joint_score):
        if any(abs(cand.period_us - k.period_us) / float(max(1, k.period_us)) < _LATTICE_DEDUP_REL_TOL and cand.meter_numerator == k.meter_numerator for k in dedup):
            continue
        dedup.append(_refine_clock_phase_on_window(cand, ctx, scope_us[0], scope_us[1], compiled.hard_locks, compiled.soft_rhythmic_hits_us))
        if len(dedup) >= _MAX_LATTICE_CLOCKS:
            break
    return tuple(dedup)


def _detect_activity_transition_vertices_us(phi: PhiEvidence, lo_us: int, hi_us: int) -> list[int]:
    """Locate candidate change-point vertices where `pulse_active` transitions between quiet and active regimes."""
    m200 = (phi.times_200 >= lo_us * 1e-6) & (phi.times_200 <= hi_us * 1e-6)
    t200 = phi.times_200[m200]
    if t200.shape[0] < 40:
        return []
    fps = 1.0 / float(t200[1] - t200[0])
    act_sm = boxcar_smooth_1d(phi.pulse_active[m200], _ACTIVITY_SMOOTH_FRAMES_200)
    pa = phi.pulse_attack[m200]
    pa_thr = max(4.0, _ONSET_SNAP_PEAK_RATIO * float(np.max(pa)))
    active = act_sm >= _ACTIVITY_GATE_THRESHOLD
    vertices: list[int] = []
    for idx_tr in np.where(active[1:] != active[:-1])[0] + 1:
        k = int(idx_tr)
        if bool(active[k]):
            s_lo, s_hi = max(0, k - int(round(_ONSET_SNAP_PRE_S * fps))), min(t200.shape[0], k + int(round(_ONSET_SNAP_POST_S * fps)))
            strong = np.where(pa[s_lo:s_hi] >= pa_thr)[0]
            k_snap = (s_lo + int(strong[0])) if strong.size > 0 else k
            v_us = int(round(float(t200[k_snap]) * 1e6)) - _ONSET_SNAP_PULLBACK_US
        else:
            v_us = int(round(float(t200[k]) * 1e6))
        if lo_us + _MIN_SEGMENT_DUR_US < v_us < hi_us - _MIN_SEGMENT_DUR_US:
            vertices.append(v_us)
    return vertices


def _build_dp_boundary_grid(
    phi: PhiEvidence, lo_us: int, hi_us: int, hard_locks: L3HardLocks, explicit_breaks: list[tuple[int, int]]
) -> list[int]:
    """Construct candidate change-point grid from hard seams, `pulse_active` transitions, and `bar_novelty_50`."""
    pts: set[int] = {lo_us, hi_us}
    pts.update(int(cb) for cb in hard_locks.clampedBoundariesUs if lo_us < int(cb) < hi_us)
    for b0, b1 in explicit_breaks:
        if lo_us < b0 < hi_us:
            pts.add(b0)
        if lo_us < b1 < hi_us:
            pts.add(b1)
    for v_act in _detect_activity_transition_vertices_us(phi, lo_us, hi_us):
        if all(abs(v_act - p) >= _MIN_SEGMENT_DUR_US for p in pts):
            pts.add(v_act)

    m50 = (phi.times_50 >= lo_us * 1e-6) & (phi.times_50 <= hi_us * 1e-6)
    t50, nov50 = phi.times_50[m50], phi.bar_novelty_50[m50]
    for cur in range(lo_us + _NOVELTY_STRIDE_US, hi_us - (2 * _MIN_GRID_SPACING_US), _NOVELTY_STRIDE_US):
        if any(abs(cur - p) < _MIN_GRID_SPACING_US for p in pts):
            continue
        if t50.size > 4:
            win = np.abs(t50 - cur * 1e-6) <= _NOVELTY_SNAP_RADIUS_S
            if bool(np.any(win)):
                sub_t = t50[win]
                best_t = int(round(float(sub_t[int(np.argmax(nov50[win]))]) * 1e6))
                if lo_us + _MIN_SEGMENT_DUR_US < best_t < hi_us - _MIN_SEGMENT_DUR_US and all(abs(best_t - p) >= _MIN_GRID_SPACING_US for p in pts):
                    pts.add(best_t)
                    continue
        pts.add(cur)
    return sorted(pts)


@dataclass(frozen=True)
class _IntervalSurrogateCtx:
    t200: np.ndarray
    p_act: np.ndarray
    s_l1: np.ndarray
    slice_stats: dict[tuple[int, int], tuple[int, int, float, float, float]] = field(default_factory=dict)
    seg_cache: dict[tuple[int, ...], tuple[SegmentHypothesis | None, float]] = field(default_factory=dict)


def _get_slice_surrogate_stats(iv_ctx: _IntervalSurrogateCtx, seg_lo_us: int, seg_hi_us: int) -> tuple[int, int, float, float, float]:
    key = (seg_lo_us, seg_hi_us)
    cached = iv_ctx.slice_stats.get(key)
    if cached is not None:
        return cached
    i0, i1 = int(np.searchsorted(iv_ctx.t200, seg_lo_us * 1e-6, side="left")), int(np.searchsorted(iv_ctx.t200, seg_hi_us * 1e-6, side="right"))
    if i1 <= i0:
        res = (i0, i1, 0.0, 0.0, 0.0)
    else:
        p_act = iv_ctx.p_act[i0:i1]
        score_act = _REGIME_MEAN_BLEND * float(np.mean(p_act)) + _REGIME_P85_BLEND * float(np.percentile(p_act, 85))
        res = (i0, i1, score_act, float(np.median(iv_ctx.s_l1[i0:i1])), float(np.mean(np.maximum(0.0, _PULSE_QUIET_FLOOR - p_act))))
    iv_ctx.slice_stats[key] = res
    return res


def _build_interval_surrogate_ctx(phi: PhiEvidence, f_lo_us: int, f_hi_us: int) -> _IntervalSurrogateCtx:
    i0, i1 = int(np.searchsorted(phi.times_200, f_lo_us * 1e-6, side="left")), int(np.searchsorted(phi.times_200, f_hi_us * 1e-6, side="right"))
    t_sc = phi.times_200[i0:i1]
    if t_sc.shape[0] == 0:
        z = np.zeros(0, dtype=np.float64)
        return _IntervalSurrogateCtx(t200=z, p_act=z, s_l1=z)
    p_act = phi.pulse_active[i0:i1].astype(np.float64)
    raw_l1 = np.maximum(phi.pulse_attack[i0:i1].astype(np.float64), _ACCENT_L1_BLEND * np.maximum(phi.accent_heavy[i0:i1].astype(np.float64), phi.accent_sec[i0:i1].astype(np.float64)))
    s_l1 = np.clip(raw_l1 / max(float(np.percentile(raw_l1, _L1_NORM_PERCENTILE)), 1.0), 0.0, _L1_CLIP_CEILING)
    return _IntervalSurrogateCtx(t200=t_sc, p_act=p_act, s_l1=s_l1)


def _score_segment_surrogate(
    iv_ctx: _IntervalSurrogateCtx,
    seg_lo_us: int,
    seg_hi_us: int,
    seg: SegmentHypothesis,
    soft_hits_us: tuple[int, ...],
    config: SolverV2Config,
) -> float:
    """Fast Stage-1 segment negative log-posterior surrogate for constant-clock change-point DP."""
    dur_s = max(0.01, (seg_hi_us - seg_lo_us) * 1e-6)
    i0, i1, score_act, base_med, quiet_mean = _get_slice_surrogate_stats(iv_ctx, seg_lo_us, seg_hi_us)
    if i1 <= i0:
        return 0.0
    if seg.kind == "break":
        hits_in = sum(1 for h in soft_hits_us if seg_lo_us <= h <= seg_hi_us)
        return dur_s * _BREAK_LLR_WEIGHT * (score_act - _BREAK_EQUILIBRIUM) + _BREAK_HIT_NLL * float(hits_in)

    kfs = seg.keyframes
    if len(kfs) == 2 and kfs[0].interpToNext == "linear" and kfs[0].holdUs == 0:
        dq = max(1, int(kfs[1].qRef - kfs[0].qRef))
        bt_arr = np.linspace(float(kfs[0].atUs) * 1e-6, float(kfs[1].atUs) * 1e-6, dq + 1, dtype=np.float64)
        med_p = float(kfs[1].atUs - kfs[0].atUs) * 1e-6 / float(dq)
    else:
        bt_arr = eval_keyframes_beat_times_s(kfs)
        if bt_arr.size == 0:
            return _BREAK_HIT_NLL
        med_p = float(np.median(np.diff(bt_arr))) if bt_arr.shape[0] >= 2 else (float(seg.clock.period_us) * 1e-6 if seg.clock else 0.5)

    vals = np.interp(bt_arr, iv_ctx.t200[i0:i1], iv_ctx.s_l1[i0:i1])
    min_p_s = float(config.min_period_us) * 1e-6
    cov_scale = min(1.0, _BEAT_REF_PERIOD_S / max(med_p, min_p_s))
    e_beat = -_BEAT_QUALITY_WEIGHT * dur_s * cov_scale * float(np.mean(vals) - max(_BEAT_BASELINE_FLOOR, base_med + _BEAT_BASELINE_MARGIN))
    quiet_pen = dur_s * _PULSE_QUIET_WEIGHT * quiet_mean
    prior_bonus = -_CLOCK_PRIOR_SCALE * min(12.0, max(-4.0, float(seg.clock.joint_score) if seg.clock is not None else 0.0))

    hit_pen = 0.0
    hits_seg = np.asarray([h * 1e-6 for h in soft_hits_us if seg_lo_us <= h <= seg_hi_us], dtype=np.float64)
    if hits_seg.size > 0 and bt_arr.shape[0] >= 2:
        idxs = np.clip(np.searchsorted(bt_arr, hits_seg, side="right") - 1, 0, bt_arr.shape[0] - 2)
        p_loc = np.maximum(min_p_s, bt_arr[idxs + 1] - bt_arr[idxs])
        u_ph = ((hits_seg - bt_arr[idxs]) / p_loc) % 1.0
        res_s = np.abs((u_ph - np.round(u_ph * 4.0) / 4.0) * p_loc)
        hit_pen = float(np.sum(np.minimum(_HIT_MAX_NLL, 0.5 * ((res_s / _HIT_SIGMA_S) ** 2))))
    return e_beat + quiet_pen + prior_bonus + hit_pen


def _solve_free_interval_dp(
    phi: PhiEvidence, f_lo: int, f_hi: int, clocks: tuple[ClockHypothesis, ...], hard_locks: L3HardLocks,
    explicit_breaks: list[tuple[int, int]], soft_hits_us: tuple[int, ...], config: SolverV2Config, *,
    grid: list[int] | None = None, iv_ctx: _IntervalSurrogateCtx | None = None, ctx_loc: AcousticCombContext | None = None,
) -> list[SegmentHypothesis]:
    """Run Semi-Markov Change-Point DP over `{BREAK} U {CLOCK}` on `[f_lo, f_hi]`."""
    dp_grid = grid if grid is not None else _build_dp_boundary_grid(phi, f_lo, f_hi, hard_locks, explicit_breaks)
    n_g = len(dp_grid) - 1
    if n_g <= 0:
        return []
    pin_times = [int(p.atUs) for p in hard_locks.freePins] + [int(c.atUs) for c in hard_locks.cueSnaps]
    clamped_set = set(int(c) for c in hard_locks.clampedBoundariesUs) | {b for br in explicit_breaks for b in br}
    loc_iv_ctx = iv_ctx if iv_ctx is not None else _build_interval_surrogate_ctx(phi, f_lo, f_hi)
    loc_comb = ctx_loc if ctx_loc is not None else build_acoustic_comb_context(phi, (f_lo, f_hi))

    dp_cost = [1e12] * (n_g + 1)
    dp_prev: list[tuple[int, SegmentHypothesis] | None] = [None] * (n_g + 1)
    dp_cost[0] = 0.0

    for b_idx in range(1, n_g + 1):
        g_b = dp_grid[b_idx]
        for a_idx in range(0, b_idx):
            g_a = dp_grid[a_idx]
            dur_us = g_b - g_a
            if dur_us < _MIN_SEGMENT_DUR_US and not (a_idx == 0 and b_idx == n_g):
                continue
            overlaps_brk = any(not (g_b <= br0 or g_a >= br1) for br0, br1 in explicit_breaks)
            inside_brk = any(br0 <= g_a and g_b <= br1 for br0, br1 in explicit_breaks)
            if overlaps_brk and not inside_brk:
                continue

            cp_pen = 0.0 if (a_idx == 0 or g_a in clamped_set) else _CHANGEPOINT_MDL_NATS
            blocks_brk = any((g_a < pt < g_b) or (a_idx == 0 and pt == g_a) or (b_idx == n_g and pt == g_b) for pt in pin_times)
            has_pin = any(g_a <= pt <= g_b for pt in pin_times)
            if not blocks_brk:
                b_key = (g_a, g_b, 0)
                b_hit = loc_iv_ctx.seg_cache.get(b_key)
                if b_hit is None:
                    brk_seg = SegmentHypothesis(kind="break", start_us=g_a, end_us=g_b)
                    b_hit = (brk_seg, _score_segment_surrogate(loc_iv_ctx, g_a, g_b, brk_seg, soft_hits_us, config))
                    loc_iv_ctx.seg_cache[b_key] = b_hit
                tot_brk = dp_cost[a_idx] + cp_pen + b_hit[1]
                if tot_brk < dp_cost[b_idx] and b_hit[0] is not None:
                    dp_cost[b_idx], dp_prev[b_idx] = tot_brk, (a_idx, b_hit[0])

            if inside_brk or (dur_us < _MIN_CLOCK_DUR_US and not has_pin and not (a_idx == 0 and b_idx == n_g)):
                continue
            for clk in clocks:
                c_key = (g_a, g_b, int(clk.period_us), int(clk.anchor_us), int(clk.meter_numerator or 4), int(round(float(clk.joint_score) * 1000.0)))
                c_hit = loc_iv_ctx.seg_cache.get(c_key)
                if c_hit is None:
                    clk_loc = _refine_clock_phase_on_window(clk, loc_comb, g_a, g_b, hard_locks, soft_hits_us) if has_pin else clk
                    kfs = build_clock_keyframes_for_segment(clk_loc, g_a, g_b, hard_locks)
                    if kfs is None:
                        c_hit = (None, 1e12)
                    else:
                        c_seg = SegmentHypothesis("clock", g_a, g_b, clk_loc, tuple(kfs), int(clk_loc.meter_numerator or 4), int(clk_loc.meter_denominator or 4))
                        c_hit = (c_seg, _score_segment_surrogate(loc_iv_ctx, g_a, g_b, c_seg, soft_hits_us, config))
                    loc_iv_ctx.seg_cache[c_key] = c_hit
                if c_hit[0] is not None:
                    tot_clk = dp_cost[a_idx] + cp_pen + c_hit[1]
                    if tot_clk < dp_cost[b_idx]:
                        dp_cost[b_idx], dp_prev[b_idx] = tot_clk, (a_idx, c_hit[0])

    path: list[SegmentHypothesis] = []
    cur = n_g
    while cur > 0 and dp_prev[cur] is not None:
        prev_i, seg_h = dp_prev[cur]  # type: ignore[misc]
        path.append(seg_h)
        cur = prev_i
    path.reverse()
    if not path:
        return [SegmentHypothesis(kind="break", start_us=f_lo, end_us=f_hi)]
    merged: list[SegmentHypothesis] = []
    for s in path:
        if merged and merged[-1].kind == "break" and s.kind == "break":
            merged[-1] = SegmentHypothesis(kind="break", start_us=merged[-1].start_us, end_us=s.end_us)
        else:
            merged.append(s)
    return merged


def _infer_dbn_primary_clock(doc: RhythmGrammarDocument, scope_us: tuple[int, int]) -> ClockHypothesis | None:
    lo_us, hi_us = scope_us
    beats = [b for b in _render_grammar_unchecked(doc).beats if lo_us <= b.atUs <= hi_us]
    if len(beats) < 2:
        return None
    by_ep: dict[str, list[int]] = {}
    for b in beats:
        by_ep.setdefault(b.epochId, []).append(b.atUs)
    dom_eid = max(by_ep, key=lambda k: len(by_ep[k]))
    ts = sorted(by_ep[dom_eid])
    if len(ts) < 2:
        return None
    med_p = int(round(float(np.median(np.diff(np.asarray(ts, dtype=np.float64))))))
    gauge = doc.gauge_for(dom_eid)
    m_num = int(gauge.meter.numerator) if gauge.meter is not None else 4
    m_den = int(gauge.meter.denominator) if gauge.meter is not None else 4
    p_s = float(max(1, med_p)) * 1e-6
    return ClockHypothesis(med_p, float((((ts[0] * 1e-6) % p_s) / p_s) % 1.0), ts[0], m_num, m_den, source="switching_dbn")


def _append_unique_skeleton(
    dedup_skels: list[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]],
    seen_beat_sigs: list[tuple[np.ndarray, tuple[int, ...]]],
    scope_us: tuple[int, int],
    s_doc: RhythmGrammarDocument,
    s_clk: ClockHypothesis | None,
    s_tag: str,
) -> None:
    if validate_ir(s_doc):
        return
    bs = np.asarray([b.atUs for b in _render_grammar_unchecked(s_doc).beats if scope_us[0] <= b.atUs <= scope_us[1]], dtype=np.int64)
    in_eids = sorted(el.id for el in s_doc.l1Timeline if isinstance(el, L1PulseEpoch) and el.rangeUs[1] > scope_us[0] and el.rangeUs[0] < scope_us[1])
    meters = tuple(int(s_doc.gauge_for(eid).meter.numerator) for eid in in_eids if s_doc.gauge_for(eid).meter is not None)
    if not any(
        m_prev == meters and bs.shape[0] == prev.shape[0] and (bs.shape[0] == 0 or float(np.median(np.abs(bs - prev))) <= _SKELETON_DEDUP_TOL_US)
        for prev, m_prev in seen_beat_sigs
    ):
        seen_beat_sigs.append((bs, meters))
        dedup_skels.append((s_doc, s_clk, s_tag))


def propose_l1_skeletons(
    base_doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    compiled: CompiledIntent,
    doors: ActiveKernelDoors | None,
    config: SolverV2Config,
) -> list[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]]:
    """Produce Union L1 macro-hypothesis pool (`Continuous Clocks U Split-Compressed DBN Top-3`)."""
    scope_us = compiled.effective_scope_us
    prepared, free_ivs = prepare_base_and_free_intervals(base_doc, scope_us, compiled.hard_locks)
    if not free_ivs:
        return [(prepared, None, "kept_locked")] if not validate_ir(prepared) else []

    clocks = build_candidate_clock_lattice(phi, compiled, config)
    exp_breaks = [
        (max(scope_us[0], int(b0)), min(scope_us[1], int(b1)))
        for b0, b1 in (doors.breakRanges if doors is not None else [])
        if min(scope_us[1], int(b1)) > max(scope_us[0], int(b0))
    ]

    dedup_skels: list[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]] = []
    seen_beat_sigs: list[tuple[np.ndarray, tuple[int, ...]]] = []

    iv_precomp = []
    for f_lo, f_hi in free_ivs:
        iv_brks = [(max(f_lo, b0), min(f_hi, b1)) for b0, b1 in exp_breaks if min(f_hi, b1) > max(f_lo, b0)]
        iv_precomp.append((
            f_lo,
            f_hi,
            iv_brks,
            _build_dp_boundary_grid(phi, f_lo, f_hi, compiled.hard_locks, iv_brks),
            _build_interval_surrogate_ctx(phi, f_lo, f_hi),
            build_acoustic_comb_context(phi, (f_lo, f_hi)),
        ))

    dp_by_iv: list[tuple[tuple[int, int], list[SegmentHypothesis]]] = []
    primary_dp_clk: ClockHypothesis | None = None
    for f_lo, f_hi, iv_brks, g_iv, ctx_iv, comb_iv in iv_precomp:
        segs_dp = _solve_free_interval_dp(
            phi, f_lo, f_hi, clocks[: config.top_k_l1_beam], compiled.hard_locks, iv_brks,
            compiled.soft_rhythmic_hits_us, config, grid=g_iv, iv_ctx=ctx_iv, ctx_loc=comb_iv,
        )
        dp_by_iv.append(((f_lo, f_hi), segs_dp))
        for sg in segs_dp:
            if sg.clock is not None and primary_dp_clk is None:
                primary_dp_clk = sg.clock

    dp_doc = assemble_skeleton_document(prepared, scope_us, dp_by_iv, compiled.hard_locks, "dp0", validate=False)
    if dp_doc is not None:
        _append_unique_skeleton(dedup_skels, seen_beat_sigs, scope_us, dp_doc, primary_dp_clk, "changepoint_dp")

    for idx_c, clk in enumerate(clocks):
        if len(dedup_skels) >= config.top_k_l1_beam:
            break
        iv_segs = [
            (
                (f_lo, f_hi),
                _solve_free_interval_dp(
                    phi, f_lo, f_hi, (clk,), compiled.hard_locks, iv_brks,
                    compiled.soft_rhythmic_hits_us, config, grid=g_iv, iv_ctx=ctx_iv, ctx_loc=comb_iv,
                ),
            )
            for f_lo, f_hi, iv_brks, g_iv, ctx_iv, comb_iv in iv_precomp
        ]
        c_doc = assemble_skeleton_document(prepared, scope_us, iv_segs, compiled.hard_locks, f"clk{idx_c}", validate=False)
        if c_doc is not None:
            _append_unique_skeleton(dedup_skels, seen_beat_sigs, scope_us, c_doc, clk, f"lattice_{idx_c}")

    dbn_doors = ActiveKernelDoors(
        scopeUs=scope_us,
        coarseBeats=list(doors.coarseBeats) if doors is not None else [],
        freePins=list(doors.freePins) if doors is not None else [],
        cueSnaps=list(doors.cueSnaps) if doors is not None else [],
        unbeats=list(doors.unbeats) if doors is not None else [],
        keepLocks=list(doors.keepLocks) if doors is not None else [],
        breakRanges=list(doors.breakRanges) if doors is not None else [],
        clampedBoundaries=list(doors.clampedBoundaries) if doors is not None else [],
    )
    for idx_d, dbn_off in enumerate(_SHARED_DBN.solve(prepared, phi, dbn_doors, top_k=3)):
        _append_unique_skeleton(dedup_skels, seen_beat_sigs, scope_us, dbn_off.document, _infer_dbn_primary_clock(dbn_off.document, scope_us), f"dbn_{idx_d}")

    if not dedup_skels:
        brk_ivs = [((f_lo, f_hi), [SegmentHypothesis(kind="break", start_us=f_lo, end_us=f_hi)]) for f_lo, f_hi in free_ivs]
        b_doc = assemble_skeleton_document(prepared, scope_us, brk_ivs, compiled.hard_locks, "brk_only")
        if b_doc is not None:
            dedup_skels.append((b_doc, None, "break_fallback"))
    return dedup_skels
