# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stage 1: Bidirectional `(T_bar, T_tatum) <-> L1` Lattice & Semi-Markov Change-Point DP.

Replaces legacy procedural multi-epoch splitters and break carvers with ONE unified
exact dynamic program over `{BREAK} U {CLOCK(P_k, phi_k, m_k)} U {RAMP}` subject to
exact `Keep`, `FreePin`, `CueSnap`, `Unbeat`, `breakRanges`, and `clampedBoundaries`
feasibility masks. Emits Top-K structurally diverse, schema-valid
`rhythm-grammar-ir.v1` `(L1 + MeterSpec)` skeleton documents.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..contracts import ClockHypothesis, PhiEvidence, SolverV2Config
from ..intent import (
    AcousticCombContext,
    CompiledIntent,
    build_acoustic_comb_context,
    discover_bidirectional_clocks,
    query_onset_ac_lag,
    query_onset_phase_comb,
    query_ssm_lag,
)
from ..ir import ActiveKernelDoors, L3HardLocks, RhythmGrammarDocument, render_grammar, validate_ir
from .rubato_fit import build_bar_drift_pchip_keyframes, eval_keyframes_beat_times_s
from .skeleton_builder import (
    SegmentHypothesis,
    assemble_skeleton_document,
    build_clock_keyframes_for_segment,
    detect_sparse_pchip_ramp_segment,
    precompute_interval_period_trajectory,
    prepare_base_and_free_intervals,
    violates_unbeats,
)


@dataclass(frozen=True)
class Stage1DPParams:
    """Calibrated Stage-1 lattice, change-point grid, and generative DP surrogate parameters."""

    # Bidirectional lattice expansion & bar-SSM unfolding
    verified_clock_prior_boost: float = 1.50
    min_bar_lag_s: float = 0.75
    max_bar_lag_s: float = 4.80
    min_bar_ssm_peak: float = 0.015
    min_unfolded_half_bar_s: float = 0.85
    half_bar_unfold_ratio: float = 0.45
    sibling_score_decay: float = 0.90
    sibling_joint_offset: float = 0.50
    polymeter_bar_weight: float = 4.20
    polymeter_ac_weight: float = 1.35
    duple_meter_prior: float = 0.12
    triple_meter_prior: float = 0.06
    odd_meter_prior: float = 0.03
    lattice_dedup_rel_tol: float = 0.018
    max_lattice_clocks: int = 16

    # Candidate change-point boundary grid
    activity_smooth_frames_200: int = 140
    activity_gate_threshold: float = 0.54
    onset_snap_pre_s: float = 0.35
    onset_snap_post_s: float = 0.45
    onset_snap_peak_ratio: float = 0.32
    onset_snap_pullback_us: int = 15_000
    novelty_stride_us: int = 1_800_000
    novelty_snap_radius_s: float = 0.45
    min_grid_spacing_us: int = 500_000

    # Semi-Markov Change-Point DP & generative segment surrogate (aligned with L3PhysConfig)
    changepoint_mdl_nats: float = 1.85
    min_segment_dur_us: int = 250_000
    min_clock_dur_us: int = 1_200_000
    min_ramp_dur_us: int = 1_200_000
    ramp_knot_mdl_nats: float = 0.65
    accent_l1_blend: float = 0.75
    l1_norm_percentile: float = 96.0
    l1_clip_ceiling: float = 1.25
    regime_mean_blend: float = 0.55
    regime_p85_blend: float = 0.45
    break_llr_weight: float = 3.40
    break_equilibrium: float = 0.53
    break_hit_nll: float = 8.00
    beat_ref_period_s: float = 0.55
    beat_quality_weight: float = 1.65
    beat_baseline_floor: float = 0.18
    beat_baseline_margin: float = 0.05
    pulse_quiet_floor: float = 0.53
    pulse_quiet_weight: float = 3.40
    clock_prior_scale: float = 0.05
    hit_sigma_s: float = 0.018
    hit_max_nll: float = 3.00
    skeleton_dedup_tol_us: float = 18_000.0


def _smooth_boxcar(arr: np.ndarray, size: int) -> np.ndarray:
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


def _refine_clock_phase_on_window(
    clock: ClockHypothesis,
    ctx: AcousticCombContext,
    lo_us: int,
    hi_us: int,
    hard_locks: L3HardLocks,
    soft_hits_us: tuple[int, ...],
) -> ClockHypothesis:
    """Align `clock.anchor_us` to explicit pins, soft hits, or 24-phase onset comb in `[lo_us, hi_us]`."""
    p_us = int(clock.period_us)
    p_s = float(p_us) * 1e-6
    pins_in = sorted(
        [int(fp.atUs) for fp in hard_locks.freePins if lo_us <= int(fp.atUs) <= hi_us]
        + [int(cs.atUs) for cs in hard_locks.cueSnaps if lo_us <= int(cs.atUs) <= hi_us]
    )
    if pins_in:
        anc = pins_in[0]
        return ClockHypothesis(
            period_us=p_us,
            phase01=float((((anc * 1e-6) % p_s) / p_s) % 1.0),
            anchor_us=anc,
            meter_numerator=clock.meter_numerator,
            meter_denominator=clock.meter_denominator,
            tatum_division=clock.tatum_division,
            bar_ssm_score=clock.bar_ssm_score,
            comb_ll=clock.comb_ll,
            joint_score=clock.joint_score,
            source=clock.source,
        )

    hits_in = [h for h in soft_hits_us if lo_us <= h <= hi_us]
    if hits_in and (
        clock.source in ("rational_tatum_comb", "rational_comb_cluster", "single_tap_bidirectional")
        or clock.source.startswith("sibling_t_")
    ):
        return clock

    _, best_anc_s = query_onset_phase_comb(ctx, p_s, None)
    anc_us = max(0, int(round(best_anc_s * 1_000_000.0)))
    if violates_unbeats(anc_us, hard_locks):
        anc_us = max(0, anc_us + min(45_000, p_us // 4))
    return ClockHypothesis(
        period_us=p_us,
        phase01=float((((anc_us * 1e-6) % p_s) / p_s) % 1.0),
        anchor_us=anc_us,
        meter_numerator=clock.meter_numerator,
        meter_denominator=clock.meter_denominator,
        tatum_division=clock.tatum_division,
        bar_ssm_score=clock.bar_ssm_score,
        comb_ll=clock.comb_ll,
        joint_score=clock.joint_score,
        source=clock.source,
    )


def build_candidate_clock_lattice(
    phi: PhiEvidence,
    compiled: CompiledIntent,
    config: SolverV2Config,
    params: Stage1DPParams | None = None,
) -> tuple[ClockHypothesis, ...]:
    """Build bidirectional `(T_bar, T_tatum) <-> L1` clock lattice closed under rational siblings."""
    prm = params or Stage1DPParams()
    scope_us = compiled.effective_scope_us
    ctx = build_acoustic_comb_context(phi, scope_us)
    cold_seeds = discover_bidirectional_clocks(phi, scope_us, config, top_k=config.top_k_l1_beam)

    raw_pool: list[ClockHypothesis] = [*compiled.clock_seeds, *cold_seeds]
    for vp_us in compiled.verified_clock_periods_us:
        if config.min_period_us <= vp_us <= config.max_period_us:
            p_s = float(vp_us) * 1e-6
            ph_sc, anc_s = query_onset_phase_comb(ctx, p_s, None)
            raw_pool.append(
                ClockHypothesis(
                    period_us=int(vp_us),
                    phase01=float(((anc_s % p_s) / p_s) % 1.0),
                    anchor_us=max(0, int(round(anc_s * 1_000_000.0))),
                    meter_numerator=4,
                    meter_denominator=4,
                    joint_score=float(ph_sc) + prm.verified_clock_prior_boost,
                    source="verified_digital_clock",
                )
            )

    top_t_bar_s: float | None = None
    top_t_bar_c = 0.0
    if ctx.ssm_lags_s.size > 4:
        valid_b = (ctx.ssm_lags_s >= prm.min_bar_lag_s) & (ctx.ssm_lags_s <= prm.max_bar_lag_s)
        if bool(np.any(valid_b)):
            best_i = int(np.argmax(np.where(valid_b, ctx.ssm_contrast, -1e9)))
            t_pk = float(ctx.ssm_lags_s[best_i])
            c_pk = float(ctx.ssm_contrast[best_i])
            if c_pk > prm.min_bar_ssm_peak:
                use_half = 0.5 * t_pk >= prm.min_unfolded_half_bar_s and query_ssm_lag(ctx, 0.5 * t_pk) >= prm.half_bar_unfold_ratio * c_pk
                top_t_bar_s = 0.5 * t_pk if use_half else t_pk
                top_t_bar_c = query_ssm_lag(ctx, top_t_bar_s) if use_half else c_pk

    tap_sources = ("rational_tatum_comb", "rational_comb_cluster", "single_tap_bidirectional")
    expanded: list[ClockHypothesis] = list(raw_pool)
    for base in raw_pool[: config.top_k_l1_beam]:
        sib_prefix = "sibling_t" if base.source in tap_sources else "sibling"
        for num, den in ((1, 2), (2, 1), (2, 3), (3, 2), (3, 4), (4, 3)):
            p_sib = int(round(float(base.period_us) * float(num) / float(den)))
            if not (config.min_period_us <= p_sib <= config.max_period_us):
                continue
            m_sib = base.meter_numerator or 4
            if (num, den) == (2, 1) and m_sib >= 4 and m_sib % 2 == 0:
                m_sib = m_sib // 2
            elif (num, den) == (1, 2) and m_sib == 2:
                m_sib = 4
            expanded.append(
                ClockHypothesis(
                    period_us=p_sib,
                    phase01=base.phase01,
                    anchor_us=base.anchor_us,
                    meter_numerator=m_sib,
                    meter_denominator=base.meter_denominator,
                    tatum_division=1,
                    bar_ssm_score=base.bar_ssm_score * prm.sibling_score_decay,
                    comb_ll=base.comb_ll * prm.sibling_score_decay,
                    joint_score=base.joint_score - prm.sibling_joint_offset,
                    source=f"{sib_prefix}_{num}_{den}",
                )
            )

    if top_t_bar_s is not None:
        for m_val in config.supported_meters:
            p_m_s = top_t_bar_s / float(m_val)
            p_m = int(round(p_m_s * 1_000_000.0))
            if config.min_period_us <= p_m <= config.max_period_us:
                ac_pm = query_onset_ac_lag(ctx, p_m_s)
                m_pr = prm.duple_meter_prior if m_val == 4 else (prm.triple_meter_prior if m_val == 3 else prm.odd_meter_prior)
                expanded.append(
                    ClockHypothesis(
                        period_us=p_m,
                        phase01=0.0,
                        anchor_us=scope_us[0],
                        meter_numerator=int(m_val),
                        meter_denominator=4,
                        bar_ssm_score=float(top_t_bar_c),
                        joint_score=float(prm.polymeter_bar_weight * top_t_bar_c + prm.polymeter_ac_weight * ac_pm + m_pr),
                        source="tbar_polymeter",
                    )
                )

    dedup: list[ClockHypothesis] = []
    for cand in sorted(expanded, key=lambda x: -x.joint_score):
        if any(
            abs(cand.period_us - k.period_us) / float(max(1, k.period_us)) < prm.lattice_dedup_rel_tol
            and cand.meter_numerator == k.meter_numerator
            for k in dedup
        ):
            continue
        dedup.append(_refine_clock_phase_on_window(cand, ctx, scope_us[0], scope_us[1], compiled.hard_locks, compiled.soft_rhythmic_hits_us))
        if len(dedup) >= prm.max_lattice_clocks:
            break
    return tuple(dedup)


def _detect_activity_transition_vertices_us(
    phi: PhiEvidence,
    lo_us: int,
    hi_us: int,
    prm: Stage1DPParams,
) -> list[int]:
    """Locate candidate change-point vertices where `pulse_active` transitions between quiet and active regimes."""
    m200 = (phi.times_200 >= lo_us * 1e-6) & (phi.times_200 <= hi_us * 1e-6)
    t200 = phi.times_200[m200]
    if t200.shape[0] < 40:
        return []
    fps = 1.0 / float(t200[1] - t200[0])
    act_sm = _smooth_boxcar(phi.pulse_active[m200], prm.activity_smooth_frames_200)
    pa = phi.pulse_attack[m200]
    pa_thr = max(4.0, prm.onset_snap_peak_ratio * float(np.max(pa)))

    active = act_sm >= prm.activity_gate_threshold
    transitions = np.where(active[1:] != active[:-1])[0] + 1
    vertices: list[int] = []
    for idx_tr in transitions:
        k = int(idx_tr)
        if bool(active[k]):
            s_lo = max(0, k - int(round(prm.onset_snap_pre_s * fps)))
            s_hi = min(t200.shape[0], k + int(round(prm.onset_snap_post_s * fps)))
            strong = np.where(pa[s_lo:s_hi] >= pa_thr)[0]
            k_snap = (s_lo + int(strong[0])) if strong.size > 0 else k
            v_us = int(round(float(t200[k_snap]) * 1_000_000.0)) - prm.onset_snap_pullback_us
        else:
            v_us = int(round(float(t200[k]) * 1_000_000.0))
        if lo_us + prm.min_segment_dur_us < v_us < hi_us - prm.min_segment_dur_us:
            vertices.append(v_us)
    return vertices


def _build_dp_boundary_grid(
    phi: PhiEvidence,
    lo_us: int,
    hi_us: int,
    hard_locks: L3HardLocks,
    explicit_breaks: list[tuple[int, int]],
    prm: Stage1DPParams,
) -> list[int]:
    """Construct candidate change-point grid from hard seams, `pulse_active` transitions, and `bar_novelty_50`."""
    pts: set[int] = {lo_us, hi_us}
    for cb in hard_locks.clampedBoundariesUs:
        if lo_us < int(cb) < hi_us:
            pts.add(int(cb))
    for b0, b1 in explicit_breaks:
        if lo_us < b0 < hi_us:
            pts.add(b0)
        if lo_us < b1 < hi_us:
            pts.add(b1)

    for v_act in _detect_activity_transition_vertices_us(phi, lo_us, hi_us, prm):
        if all(abs(v_act - p) >= prm.min_segment_dur_us for p in pts):
            pts.add(v_act)

    m50 = (phi.times_50 >= lo_us * 1e-6) & (phi.times_50 <= hi_us * 1e-6)
    t50 = phi.times_50[m50]
    nov50 = phi.bar_novelty_50[m50]
    for cur in range(lo_us + prm.novelty_stride_us, hi_us - (2 * prm.min_grid_spacing_us), prm.novelty_stride_us):
        if any(abs(cur - p) < prm.min_grid_spacing_us for p in pts):
            continue
        if t50.size > 4:
            win = np.abs(t50 - cur * 1e-6) <= prm.novelty_snap_radius_s
            if bool(np.any(win)):
                sub_t = t50[win]
                best_t = int(round(float(sub_t[int(np.argmax(nov50[win]))]) * 1_000_000.0))
                if lo_us + prm.min_segment_dur_us < best_t < hi_us - prm.min_segment_dur_us and all(
                    abs(best_t - p) >= prm.min_grid_spacing_us for p in pts
                ):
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


def _get_slice_surrogate_stats(
    iv_ctx: _IntervalSurrogateCtx,
    seg_lo_us: int,
    seg_hi_us: int,
    prm: Stage1DPParams,
) -> tuple[int, int, float, float, float]:
    key = (seg_lo_us, seg_hi_us)
    cached = iv_ctx.slice_stats.get(key)
    if cached is not None:
        return cached
    i0 = int(np.searchsorted(iv_ctx.t200, seg_lo_us * 1e-6, side="left"))
    i1 = int(np.searchsorted(iv_ctx.t200, seg_hi_us * 1e-6, side="right"))
    if i1 <= i0:
        res = (i0, i1, 0.0, 0.0, 0.0)
    else:
        p_act = iv_ctx.p_act[i0:i1]
        score_act = prm.regime_mean_blend * float(np.mean(p_act)) + prm.regime_p85_blend * float(np.percentile(p_act, 85))
        base_med = float(np.median(iv_ctx.s_l1[i0:i1]))
        quiet_mean = float(np.mean(np.maximum(0.0, prm.pulse_quiet_floor - p_act)))
        res = (i0, i1, score_act, base_med, quiet_mean)
    iv_ctx.slice_stats[key] = res
    return res


def _build_interval_surrogate_ctx(phi: PhiEvidence, f_lo_us: int, f_hi_us: int, prm: Stage1DPParams) -> _IntervalSurrogateCtx:
    i0 = int(np.searchsorted(phi.times_200, f_lo_us * 1e-6, side="left"))
    i1 = int(np.searchsorted(phi.times_200, f_hi_us * 1e-6, side="right"))
    t_sc = phi.times_200[i0:i1]
    if t_sc.shape[0] == 0:
        z = np.zeros(0, dtype=np.float64)
        return _IntervalSurrogateCtx(t200=z, p_act=z, s_l1=z)
    p_act = phi.pulse_active[i0:i1].astype(np.float64)
    raw_l1 = np.maximum(
        phi.pulse_attack[i0:i1].astype(np.float64),
        prm.accent_l1_blend * np.maximum(phi.accent_heavy[i0:i1].astype(np.float64), phi.accent_sec[i0:i1].astype(np.float64)),
    )
    s_l1 = np.clip(raw_l1 / max(float(np.percentile(raw_l1, prm.l1_norm_percentile)), 1.0), 0.0, prm.l1_clip_ceiling)
    return _IntervalSurrogateCtx(t200=t_sc, p_act=p_act, s_l1=s_l1)


def _score_segment_surrogate(
    iv_ctx: _IntervalSurrogateCtx,
    seg_lo_us: int,
    seg_hi_us: int,
    seg: SegmentHypothesis,
    soft_hits_us: tuple[int, ...],
    config: SolverV2Config,
    prm: Stage1DPParams,
) -> float:
    """Fast Stage-1 segment negative log-posterior surrogate (aligned with `L3PhysObjective` currency)."""
    lo_s, hi_s = seg_lo_us * 1e-6, seg_hi_us * 1e-6
    dur_s = max(0.01, hi_s - lo_s)
    i0, i1, score_act, base_med, quiet_mean = _get_slice_surrogate_stats(iv_ctx, seg_lo_us, seg_hi_us, prm)
    if i1 <= i0:
        return 0.0

    if seg.kind == "break":
        hits_in = sum(1 for h in soft_hits_us if seg_lo_us <= h <= seg_hi_us)
        return dur_s * prm.break_llr_weight * (score_act - prm.break_equilibrium) + prm.break_hit_nll * float(hits_in)

    t_sc = iv_ctx.t200[i0:i1]
    s_l1 = iv_ctx.s_l1[i0:i1]
    kfs = seg.keyframes
    if len(kfs) == 2 and kfs[0].interpToNext == "linear" and kfs[0].holdUs == 0:
        dq = max(1, int(kfs[1].qRef - kfs[0].qRef))
        bt_arr = np.linspace(float(kfs[0].atUs) * 1e-6, float(kfs[1].atUs) * 1e-6, dq + 1, dtype=np.float64)
        med_p = float(kfs[1].atUs - kfs[0].atUs) * 1e-6 / float(dq)
    else:
        bt_arr = eval_keyframes_beat_times_s(kfs)
        if bt_arr.size == 0:
            return prm.break_hit_nll
        med_p = float(np.median(np.diff(bt_arr))) if bt_arr.shape[0] >= 2 else (float(seg.clock.period_us) * 1e-6 if seg.clock else 0.5)

    vals = np.interp(bt_arr, t_sc, s_l1)
    min_p_s = float(config.min_period_us) * 1e-6
    cov_scale = min(1.0, prm.beat_ref_period_s / max(med_p, min_p_s))

    e_beat = -prm.beat_quality_weight * dur_s * cov_scale * float(
        np.mean(vals) - max(prm.beat_baseline_floor, base_med + prm.beat_baseline_margin)
    )
    quiet_pen = dur_s * prm.pulse_quiet_weight * quiet_mean
    j_sc = float(seg.clock.joint_score) if seg.clock is not None else 0.0
    prior_bonus = -prm.clock_prior_scale * min(12.0, max(-4.0, j_sc))
    ramp_mdl = prm.ramp_knot_mdl_nats * float(max(0, len(seg.keyframes) - 1)) if seg.kind == "ramp" else 0.0

    hit_pen = 0.0
    hits_seg = np.asarray([h * 1e-6 for h in soft_hits_us if seg_lo_us <= h <= seg_hi_us], dtype=np.float64)
    if hits_seg.size > 0 and bt_arr.shape[0] >= 2:
        idxs = np.clip(np.searchsorted(bt_arr, hits_seg, side="right") - 1, 0, bt_arr.shape[0] - 2)
        p_loc = np.maximum(min_p_s, bt_arr[idxs + 1] - bt_arr[idxs])
        u_ph = ((hits_seg - bt_arr[idxs]) / p_loc) % 1.0
        res_s = np.abs((u_ph - np.round(u_ph * 4.0) / 4.0) * p_loc)
        hit_pen = float(np.sum(np.minimum(prm.hit_max_nll, 0.5 * ((res_s / prm.hit_sigma_s) ** 2))))
    return e_beat + quiet_pen + prior_bonus + ramp_mdl + hit_pen


def _solve_free_interval_dp(
    phi: PhiEvidence,
    f_lo: int,
    f_hi: int,
    clocks: tuple[ClockHypothesis, ...],
    hard_locks: L3HardLocks,
    explicit_breaks: list[tuple[int, int]],
    soft_hits_us: tuple[int, ...],
    config: SolverV2Config,
    prm: Stage1DPParams,
    *,
    grid: list[int] | None = None,
    iv_ctx: _IntervalSurrogateCtx | None = None,
    ctx_loc: AcousticCombContext | None = None,
    pre_traj: tuple[np.ndarray, np.ndarray] | None = None,
    allow_ramp: bool = True,
) -> list[SegmentHypothesis]:
    """Run unified Semi-Markov Change-Point DP over `{BREAK} U {CLOCK} U {RAMP}` on `[f_lo, f_hi]`."""
    dp_grid = grid if grid is not None else _build_dp_boundary_grid(phi, f_lo, f_hi, hard_locks, explicit_breaks, prm)
    n_g = len(dp_grid) - 1
    if n_g <= 0:
        return []

    pin_times = [int(p.atUs) for p in hard_locks.freePins] + [int(c.atUs) for c in hard_locks.cueSnaps]
    clamped_set = set(int(c) for c in hard_locks.clampedBoundariesUs) | {b for br in explicit_breaks for b in br}
    loc_iv_ctx = iv_ctx if iv_ctx is not None else _build_interval_surrogate_ctx(phi, f_lo, f_hi, prm)
    loc_comb = ctx_loc if ctx_loc is not None else build_acoustic_comb_context(phi, (f_lo, f_hi))

    dp_cost = [1e12] * (n_g + 1)
    dp_prev: list[tuple[int, SegmentHypothesis] | None] = [None] * (n_g + 1)
    dp_cost[0] = 0.0

    for b_idx in range(1, n_g + 1):
        g_b = dp_grid[b_idx]
        for a_idx in range(0, b_idx):
            g_a = dp_grid[a_idx]
            dur_us = g_b - g_a
            if dur_us < prm.min_segment_dur_us and not (a_idx == 0 and b_idx == n_g):
                continue

            # Exact feasibility mask strictly for explicit user `doors.breakRanges` constraints
            overlaps_exp_brk = any(not (g_b <= br0 or g_a >= br1) for br0, br1 in explicit_breaks)
            inside_exp_brk = any(br0 <= g_a and g_b <= br1 for br0, br1 in explicit_breaks)
            if overlaps_exp_brk and not inside_exp_brk:
                continue

            cp_pen = 0.0 if (a_idx == 0 or g_a in clamped_set) else prm.changepoint_mdl_nats
            blocks_break = any((g_a < pt < g_b) or (a_idx == 0 and pt == g_a) or (b_idx == n_g and pt == g_b) for pt in pin_times)
            has_pin = any(g_a <= pt <= g_b for pt in pin_times)

            if not blocks_break:
                brk_seg = SegmentHypothesis(kind="break", start_us=g_a, end_us=g_b)
                tot_brk = dp_cost[a_idx] + cp_pen + _score_segment_surrogate(loc_iv_ctx, g_a, g_b, brk_seg, soft_hits_us, config, prm)
                if tot_brk < dp_cost[b_idx]:
                    dp_cost[b_idx] = tot_brk
                    dp_prev[b_idx] = (a_idx, brk_seg)

            if inside_exp_brk or (dur_us < prm.min_clock_dur_us and not has_pin and not (a_idx == 0 and b_idx == n_g)):
                continue

            for clk in clocks:
                clk_loc = _refine_clock_phase_on_window(clk, loc_comb, g_a, g_b, hard_locks, soft_hits_us) if has_pin else clk
                kfs = build_clock_keyframes_for_segment(clk_loc, g_a, g_b, hard_locks)
                if kfs is None:
                    continue
                c_seg = SegmentHypothesis(
                    kind="clock",
                    start_us=g_a,
                    end_us=g_b,
                    clock=clk_loc,
                    keyframes=tuple(kfs),
                    meter_num=int(clk_loc.meter_numerator or 4),
                    meter_den=int(clk_loc.meter_denominator or 4),
                )
                tot_clk = dp_cost[a_idx] + cp_pen + _score_segment_surrogate(loc_iv_ctx, g_a, g_b, c_seg, soft_hits_us, config, prm)
                if tot_clk < dp_cost[b_idx]:
                    dp_cost[b_idx] = tot_clk
                    dp_prev[b_idx] = (a_idx, c_seg)

            if allow_ramp and dur_us >= prm.min_ramp_dur_us and pre_traj is not None:
                wt_all, p_all = pre_traj
                i_lo = int(np.searchsorted(wt_all, g_a * 1e-6 - 0.45, side="left"))
                i_hi = int(np.searchsorted(wt_all, g_b * 1e-6 + 0.45, side="right"))
                if i_hi - i_lo >= 3:
                    p_sub = p_all[i_lo:i_hi]
                    req_ratio = 1.07 if (a_idx == 0 and b_idx == n_g) else (1.15 if dur_us >= 3_500_000 else 1.18)
                    if float(np.max(p_sub)) >= req_ratio * max(float(np.min(p_sub)), 1e-4):
                        ramp_seg = detect_sparse_pchip_ramp_segment(phi, g_a, g_b, hard_locks, config, precomputed_traj=pre_traj)
                        if ramp_seg is not None:
                            tot_rmp = dp_cost[a_idx] + cp_pen + _score_segment_surrogate(loc_iv_ctx, g_a, g_b, ramp_seg, soft_hits_us, config, prm)
                            if tot_rmp < dp_cost[b_idx]:
                                dp_cost[b_idx] = tot_rmp
                                dp_prev[b_idx] = (a_idx, ramp_seg)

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


def _propose_bar_drift_and_rubato_candidates(
    prepared: RhythmGrammarDocument,
    scope_us: tuple[int, int],
    phi: PhiEvidence,
    compiled: CompiledIntent,
    config: SolverV2Config,
    clocks: tuple[ClockHypothesis, ...],
    dp_by_iv: list[tuple[tuple[int, int], list[SegmentHypothesis]]],
    iv_precomp: list[tuple[int, int, list[tuple[int, int]], list[int], _IntervalSurrogateCtx, AcousticCombContext, tuple[np.ndarray, np.ndarray] | None]],
) -> list[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]]:
    """Build targeted Regime C live-band bar-drift & Regime A/B/D `M1b_hermite_v1` skeletons for Stage-2 L3 scoring."""
    extras: list[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]] = []
    if not dp_by_iv:
        return extras

    # 1. Regime C bar-level drift refinement on top steady clock (returns None in <0.2 ms on steady tracks)
    if clocks:
        top_clk = clocks[0]
        drift_by_iv: list[tuple[tuple[int, int], list[SegmentHypothesis]]] = []
        any_drift = False
        for iv_bounds, segs in dp_by_iv:
            new_segs: list[SegmentHypothesis] = []
            for seg in segs:
                if seg.kind == "clock" and seg.clock is not None:
                    d_kfs = build_bar_drift_pchip_keyframes(seg.clock, seg.start_us, seg.end_us, phi, compiled.hard_locks)
                    if d_kfs is not None:
                        any_drift = True
                        new_segs.append(
                            SegmentHypothesis(
                                kind="ramp",
                                start_us=seg.start_us,
                                end_us=seg.end_us,
                                clock=seg.clock,
                                keyframes=tuple(d_kfs),
                                meter_num=seg.meter_num,
                                meter_den=seg.meter_den,
                            )
                        )
                        continue
                new_segs.append(seg)
            drift_by_iv.append((iv_bounds, new_segs))
        if any_drift:
            d_doc = assemble_skeleton_document(prepared, scope_us, drift_by_iv, compiled.hard_locks, "m1b_drift")
            if d_doc is not None:
                extras.append((d_doc, top_clk, "m1b_bar_drift"))

    # 2. Dedicated whole-interval Regime A/B/D M1b_hermite_v1 candidate (including multi-pin variable-tempo HITL!)
    whole_rub_by_iv: list[tuple[tuple[int, int], list[SegmentHypothesis]]] = []
    any_whole_rub = False
    whole_clk: ClockHypothesis | None = None
    for (iv_bounds, segs), (f_lo, f_hi, iv_brks, _g, _c, _cb, traj_iv) in zip(dp_by_iv, iv_precomp):
        if traj_iv is not None and not iv_brks:
            r_seg = detect_sparse_pchip_ramp_segment(
                phi, f_lo, f_hi, compiled.hard_locks, config, precomputed_traj=traj_iv
            )
            if r_seg is not None:
                any_whole_rub = True
                whole_clk = whole_clk or r_seg.clock
                whole_rub_by_iv.append((iv_bounds, [r_seg]))
                continue
        whole_rub_by_iv.append((iv_bounds, segs))
    if any_whole_rub:
        wr_doc = assemble_skeleton_document(prepared, scope_us, whole_rub_by_iv, compiled.hard_locks, "m1b_whole")
        if wr_doc is not None:
            extras.append((wr_doc, whole_clk, "m1b_rubato_whole"))

    # 3. Sub-segment Regime A/B/D M1b_hermite_v1 candidate when DP chose steady despite clear period variation
    has_dp_ramp = any(seg.kind == "ramp" for _iv, segs in dp_by_iv for seg in segs)
    if not has_dp_ramp:
        rubato_by_iv: list[tuple[tuple[int, int], list[SegmentHypothesis]]] = []
        any_rubato = False
        rub_clk: ClockHypothesis | None = None
        for (iv_bounds, segs), (_flo, _fhi, _brks, _g, _c, _cb, traj_iv) in zip(dp_by_iv, iv_precomp):
            new_segs = []
            for seg in segs:
                if seg.kind == "clock" and traj_iv is not None:
                    r_seg = detect_sparse_pchip_ramp_segment(
                        phi, seg.start_us, seg.end_us, compiled.hard_locks, config, precomputed_traj=traj_iv
                    )
                    if r_seg is not None:
                        any_rubato = True
                        rub_clk = rub_clk or r_seg.clock
                        new_segs.append(r_seg)
                        continue
                new_segs.append(seg)
            rubato_by_iv.append((iv_bounds, new_segs))
        if any_rubato:
            r_doc = assemble_skeleton_document(prepared, scope_us, rubato_by_iv, compiled.hard_locks, "m1b_rub")
            if r_doc is not None:
                extras.append((r_doc, rub_clk, "m1b_rubato"))
    return extras


def propose_l1_skeletons(
    base_doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    compiled: CompiledIntent,
    doors: ActiveKernelDoors | None,
    config: SolverV2Config,
    params: Stage1DPParams | None = None,
) -> list[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]]:
    """Run Stage 1 bidirectional lattice + unified Semi-Markov DP to produce Top-K valid `(L1 + MeterSpec)` skeletons."""
    prm = params or Stage1DPParams()
    scope_us = compiled.effective_scope_us
    prepared, free_ivs = prepare_base_and_free_intervals(base_doc, scope_us, compiled.hard_locks)
    if not free_ivs:
        return [(prepared, None, "kept_locked")] if not validate_ir(prepared) else []

    clocks = build_candidate_clock_lattice(phi, compiled, config, prm)
    exp_breaks = [
        (max(scope_us[0], int(b0)), min(scope_us[1], int(b1)))
        for b0, b1 in (doors.breakRanges if doors is not None else [])
        if min(scope_us[1], int(b1)) > max(scope_us[0], int(b0))
    ]

    dedup_skels: list[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]] = []
    seen_beat_sigs: list[tuple[np.ndarray, tuple[int, ...]]] = []

    def _try_append_unique(s_doc: RhythmGrammarDocument, s_clk: ClockHypothesis | None, s_tag: str) -> None:
        bs = np.asarray([b.atUs for b in render_grammar(s_doc).beats if scope_us[0] <= b.atUs <= scope_us[1]], dtype=np.int64)
        meters = tuple(int(g.meter.numerator) for g in s_doc.l0Gauges.values() if g.meter is not None)
        is_dup = any(
            m_prev == meters
            and bs.shape[0] == prev.shape[0]
            and (bs.shape[0] == 0 or float(np.median(np.abs(bs - prev))) <= prm.skeleton_dedup_tol_us)
            for prev, m_prev in seen_beat_sigs
        )
        if not is_dup:
            seen_beat_sigs.append((bs, meters))
            dedup_skels.append((s_doc, s_clk, s_tag))

    # Precompute per-interval DP grid, acoustic comb context, surrogate envelope, and short-time period trajectory once
    iv_precomp = []
    for f_lo, f_hi in free_ivs:
        iv_brks = [(max(f_lo, b0), min(f_hi, b1)) for b0, b1 in exp_breaks if min(f_hi, b1) > max(f_lo, b0)]
        g_iv = _build_dp_boundary_grid(phi, f_lo, f_hi, compiled.hard_locks, iv_brks, prm)
        ctx_iv = _build_interval_surrogate_ctx(phi, f_lo, f_hi, prm)
        comb_iv = build_acoustic_comb_context(phi, (f_lo, f_hi))
        traj_iv = precompute_interval_period_trajectory(phi, f_lo, f_hi, config)
        iv_precomp.append((f_lo, f_hi, iv_brks, g_iv, ctx_iv, comb_iv, traj_iv))

    # 1. Joint multi-clock + ramp Semi-Markov DP skeleton
    dp_by_iv: list[tuple[tuple[int, int], list[SegmentHypothesis]]] = []
    primary_dp_clk: ClockHypothesis | None = None
    for f_lo, f_hi, iv_brks, g_iv, ctx_iv, comb_iv, traj_iv in iv_precomp:
        segs_dp = _solve_free_interval_dp(
            phi, f_lo, f_hi, clocks[: config.top_k_l1_beam], compiled.hard_locks, iv_brks,
            compiled.soft_rhythmic_hits_us, config, prm,
            grid=g_iv, iv_ctx=ctx_iv, ctx_loc=comb_iv, pre_traj=traj_iv, allow_ramp=True,
        )
        dp_by_iv.append(((f_lo, f_hi), segs_dp))
        for sg in segs_dp:
            if sg.clock is not None and primary_dp_clk is None:
                primary_dp_clk = sg.clock

    dp_doc = assemble_skeleton_document(prepared, scope_us, dp_by_iv, compiled.hard_locks, "dp0")
    if dp_doc is not None:
        _try_append_unique(dp_doc, primary_dp_clk, "changepoint_dp")

    # 2. Single-clock DP readings (`{BREAK} U {CLOCK(clk)}`) across the candidate clock lattice for Stage-2 beam diversity
    for idx_c, clk in enumerate(clocks):
        if len(dedup_skels) >= config.top_k_l1_beam:
            break
        iv_segs: list[tuple[tuple[int, int], list[SegmentHypothesis]]] = []
        for f_lo, f_hi, iv_brks, g_iv, ctx_iv, comb_iv, _traj_iv in iv_precomp:
            s_list = _solve_free_interval_dp(
                phi, f_lo, f_hi, (clk,), compiled.hard_locks, iv_brks,
                compiled.soft_rhythmic_hits_us, config, prm,
                grid=g_iv, iv_ctx=ctx_iv, ctx_loc=comb_iv, pre_traj=None, allow_ramp=False,
            )
            iv_segs.append(((f_lo, f_hi), s_list))
        c_doc = assemble_skeleton_document(prepared, scope_us, iv_segs, compiled.hard_locks, f"clk{idx_c}")
        if c_doc is not None:
            _try_append_unique(c_doc, clk, f"lattice_{idx_c}")

    # 3. Targeted M1b_hermite_v1 bar-drift (Regime C) and rubato (Regime A/B/D) candidates for Stage-2 L3 reranking
    for r_doc, r_clk, r_tag in _propose_bar_drift_and_rubato_candidates(
        prepared, scope_us, phi, compiled, config, clocks, dp_by_iv, iv_precomp
    ):
        _try_append_unique(r_doc, r_clk, r_tag)

    if not dedup_skels:
        brk_ivs = [((f_lo, f_hi), [SegmentHypothesis(kind="break", start_us=f_lo, end_us=f_hi)]) for f_lo, f_hi in free_ivs]
        b_doc = assemble_skeleton_document(prepared, scope_us, brk_ivs, compiled.hard_locks, "brk_only")
        if b_doc is not None:
            dedup_skels.append((b_doc, None, "break_fallback"))

    return dedup_skels
