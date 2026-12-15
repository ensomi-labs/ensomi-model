# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Rational-Tatum Wrapped-Phase Comb + Multi-Bar SSM (`RationalTatumComb`).

Infers candidate `(P, phi, D, m)` metrical clocks over unfolded `P in [180, 2600] ms`,
tatum denominators `D in {1, 2, 3, 4}`, and meters `m in {2..7}` by combining:
1. Exact Bayesian Occam wrapped-phase likelihood on soft human `RhythmicHit` observations
   (with automatic local tap clustering when tap-IOI `CV > 0.15` so accelerando or
   multi-tempo tap sets never collapse onto a single stationary sub-harmonic).
2. Multi-bar self-similarity (`T_bar = m * P`) from `PhiEvidence.sim_embed_50` with
   `2 T_bar -> T_bar` hypermeter unfolding and `P == T_bar` self-alias rejection.
3. Uncensored 200 Hz onset autocorrelation and phase concentration from `PhiEvidence`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np

from ..contracts import ClockHypothesis, PhiEvidence, SolverV2Config

_SIMPLE_SYNCOPATION_RATIOS: tuple[float, ...] = (0.5, 2.0 / 3.0, 0.75, 1.0, 4.0 / 3.0, 1.5, 2.0, 3.0)


@dataclass(frozen=True)
class RationalCombConfig:
    """Calibrated Bayesian Occam, multi-bar SSM, and tap-clustering hyperparameters."""

    # Multi-bar 50 Hz SSM lag model
    min_bar_s: float = 0.70
    max_bar_s: float = 5.40
    bar_1x_weight: float = 0.65
    bar_2x_weight: float = 0.35
    hyper_min_half_s: float = 1.30
    hyper_ratio: float = 0.45
    hyper_weight: float = 0.50
    self_min_period_s: float = 0.68
    self_floor: float = 0.04
    self_weight: float = 0.45
    subbar_cutoff_s: float = 1.25
    subbar_ratio: float = 1.25
    subbar_weight: float = 0.45
    duple_meter_prior: float = 0.014
    triple_meter_prior: float = 0.006

    # Unified sub-harmonic onset ACF anti-aliasing & audio evidence weights
    subharm_min_period_s: float = 0.48
    subharm_ac_floor: float = 0.125
    subharm_ac_ratio: float = 0.52
    subharm_ac_offset: float = 0.09
    subharm_ref_period_s: float = 0.65
    subharm_max_mult: float = 1.80
    subharm_weight: float = 9.0
    bar_ssm_weight: float = 38.0
    onset_ac_weight: float = 6.0
    tatum_ac_weight: float = 2.5
    phase_comb_weight: float = 1.5
    cold_audio_scale: float = 0.14
    cold_max_period_s: float = 1.40

    # Tap clustering & rational-tatum Occam likelihood
    min_tatum_s: float = 0.080
    cv_cluster_threshold: float = 0.15
    stationary_p80_max_s: float = 0.026
    simple_ratio_tol: float = 0.11
    max_cluster_gap_s: float = 3.20
    max_ratio_drift: float = 0.18
    denom_log_prior: float = 0.50
    macro_beat_bonus: float = 0.28
    first_tap_macro_bonus: float = 0.32
    unbeat_radius_s: float = 0.035
    unbeat_sigma_s: float = 0.018
    unbeat_penalty_weight: float = 4.0
    dedup_rel_tol: float = 0.025


def _sliding_median_1d(arr: np.ndarray, size: int) -> np.ndarray:
    n = arr.shape[0]
    if n == 0 or size <= 1:
        return arr.copy()
    w = min(n if n % 2 == 1 else max(1, n - 1), max(1, int(size) | 1))
    if w <= 1:
        return arr.copy()
    pad = w // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, w), axis=-1)[:n]


def _sliding_max_1d(arr: np.ndarray, size: int) -> np.ndarray:
    n = arr.shape[0]
    if n == 0 or size <= 1:
        return arr.copy()
    w = min(n, max(1, int(size) | 1))
    pad = w // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.max(np.lib.stride_tricks.sliding_window_view(padded, w), axis=-1)[:n]


@dataclass(frozen=True)
class AcousticCombContext:
    """Precomputed 50 Hz SSM lag curve and 200 Hz onset comb over an active scope."""

    lo_s: float
    hi_s: float
    fps_200: float
    t_200: np.ndarray
    ons_peak_200: np.ndarray
    ons_mean: float
    ons_std: float
    ons_ac: np.ndarray
    ssm_lags_s: np.ndarray
    ssm_contrast: np.ndarray


def build_acoustic_comb_context(
    phi: PhiEvidence,
    scope_us: tuple[int, int],
) -> AcousticCombContext:
    """Build baseline-subtracted 50 Hz bar-SSM curve and 200 Hz onset comb in `scope_us`."""
    lo_s = scope_us[0] * 1e-6
    hi_s = scope_us[1] * 1e-6

    m200_raw = (phi.times_200 >= lo_s) & (phi.times_200 <= hi_s)
    t200_raw = phi.times_200[m200_raw]
    act_lo_s, act_hi_s = lo_s, hi_s
    if t200_raw.shape[0] >= 80:
        active_idx = np.where(phi.pulse_active[m200_raw] >= 0.48)[0]
        if active_idx.shape[0] >= 60:
            act_lo_s = float(t200_raw[int(active_idx[0])])
            act_hi_s = float(t200_raw[int(active_idx[-1])])

    m50 = (phi.times_50 >= act_lo_s - 0.1) & (phi.times_50 <= act_hi_s + 0.1)
    if int(np.sum(m50)) < 16:
        m50 = (phi.times_50 >= lo_s - 0.1) & (phi.times_50 <= hi_s + 0.1)
    z50 = phi.sim_embed_50[m50].astype(np.float64)
    t50 = phi.times_50[m50]
    fps_50 = (1.0 / float(t50[1] - t50[0])) if t50.shape[0] >= 2 else 50.0

    if z50.shape[0] >= 16:
        z_c = z50 - np.mean(z50, axis=0, keepdims=True)
        z_c = z_c / (np.linalg.norm(z_c, axis=1, keepdims=True) + 1e-8)
        n50 = z_c.shape[0]
        n_fft = 1 << (2 * n50 - 1).bit_length()
        fz = np.fft.rfft(z_c, n=n_fft, axis=0)
        ssm_raw = np.fft.irfft(np.sum(fz * np.conj(fz), axis=1), n=n_fft)[:n50] / np.arange(n50, 0, -1, dtype=np.float64)
        max_lag = min(n50 - 8, int(round(5.8 * fps_50)))
        ssm_lags = np.arange(1, max(2, max_lag + 1), dtype=np.float64) / fps_50
        vals = ssm_raw[1 : ssm_lags.shape[0] + 1]
        ssm_contrast = vals - _sliding_median_1d(vals, 25)
    else:
        ssm_lags = np.array([0.02, 0.04], dtype=np.float64)
        ssm_contrast = np.zeros(2, dtype=np.float64)

    m200 = (phi.times_200 >= act_lo_s - 0.05) & (phi.times_200 <= act_hi_s + 0.05)
    if int(np.sum(m200)) < 24:
        m200 = (phi.times_200 >= lo_s - 0.05) & (phi.times_200 <= hi_s + 0.05)
    t200 = phi.times_200[m200]
    fps_200 = (1.0 / float(t200[1] - t200[0])) if t200.shape[0] >= 2 else 200.0
    ons = (
        phi.pulse_attack[m200].astype(np.float64)
        + 0.60 * phi.accent_sec[m200].astype(np.float64)
        + 0.45 * phi.tatum_fine[m200].astype(np.float64)
    )
    ons_peak = _sliding_max_1d(ons, 5)
    ons_mean = float(np.mean(ons_peak)) if ons_peak.size > 0 else 0.0
    ons_std = float(np.std(ons_peak)) + 1e-6 if ons_peak.size > 0 else 1.0

    if ons.shape[0] >= 24:
        oc = ons - float(np.mean(ons))
        nc = oc.shape[0]
        n_fo = 1 << (2 * nc - 1).bit_length()
        fo = np.fft.rfft(oc, n=n_fo)
        ac = np.fft.irfft(fo * np.conj(fo), n=n_fo)[:nc]
        ov = np.arange(nc, 0, -1, dtype=np.float64) / float(nc)
        ons_ac = (ac / (ac[0] + 1e-8)) / np.maximum(ov, 0.25)
    else:
        ons_ac = np.zeros(8, dtype=np.float64)

    return AcousticCombContext(
        lo_s=act_lo_s,
        hi_s=act_hi_s,
        fps_200=fps_200,
        t_200=t200,
        ons_peak_200=ons_peak,
        ons_mean=ons_mean,
        ons_std=ons_std,
        ons_ac=ons_ac,
        ssm_lags_s=ssm_lags,
        ssm_contrast=ssm_contrast,
    )


def query_ssm_lag(ctx: AcousticCombContext, lag_s: float) -> float:
    if ctx.ssm_contrast.size == 0 or lag_s < float(ctx.ssm_lags_s[0]) or lag_s > float(ctx.ssm_lags_s[-1]):
        return 0.0
    idx = int(np.argmin(np.abs(ctx.ssm_lags_s - lag_s)))
    return float(np.max(ctx.ssm_contrast[max(0, idx - 1) : min(ctx.ssm_contrast.shape[0], idx + 2)]))


def query_onset_ac_lag(ctx: AcousticCombContext, lag_s: float) -> float:
    lf = int(round(lag_s * ctx.fps_200))
    if lf <= 3 or lf >= ctx.ons_ac.shape[0] - 4:
        return 0.0
    return float(np.max(ctx.ons_ac[max(1, lf - 2) : min(ctx.ons_ac.shape[0], lf + 3)]))


def query_onset_phase_comb(
    ctx: AcousticCombContext,
    period_s: float,
    phase_anchor_s: float | None = None,
) -> tuple[float, float]:
    """Evaluate onset-envelope grid concentration at period `period_s` (single phase or 24-phase scan)."""
    t = ctx.t_200
    if t.shape[0] < 16 or period_s < 0.10:
        return 0.0, float(t[0]) if t.size > 0 else 0.0
    t0, t1 = float(t[0]), float(t[-1])

    if phase_anchor_s is not None:
        ph = (phase_anchor_s - t0) % period_s
        n_k = int(math.floor((t1 - (t0 + ph)) / period_s)) + 1
        if n_k < 2:
            return 0.0, t0 + ph
        grid = t0 + ph + np.arange(n_k, dtype=np.float64) * period_s
        vals = np.interp(grid, t, ctx.ons_peak_200)
        return float((np.mean(vals) - ctx.ons_mean) / ctx.ons_std), t0 + ph

    best_sc = -1e9
    best_anchor = t0
    for pi in range(24):
        ph = (float(pi) / 24.0) * period_s
        n_k = int(math.floor((t1 - (t0 + ph)) / period_s)) + 1
        if n_k < 2:
            continue
        grid = t0 + ph + np.arange(n_k, dtype=np.float64) * period_s
        sc = float((np.mean(np.interp(grid, t, ctx.ons_peak_200)) - ctx.ons_mean) / ctx.ons_std)
        if sc > best_sc:
            best_sc = sc
            best_anchor = t0 + ph
    return best_sc, best_anchor


def _best_meter_bar_ssm(
    ctx: AcousticCombContext,
    period_s: float,
    supported_meters: tuple[int, ...],
    params: RationalCombConfig,
) -> tuple[int, float]:
    best_m = 4 if 4 in supported_meters else supported_meters[0]
    best_dom = -1e9
    max_lag_s = float(ctx.ssm_lags_s[-1]) if ctx.ssm_lags_s.size > 0 else 0.0

    for m in supported_meters:
        t_bar = float(m) * period_s
        if t_bar < params.min_bar_s or t_bar > params.max_bar_s:
            continue
        s1 = query_ssm_lag(ctx, t_bar)
        s2 = query_ssm_lag(ctx, 2.0 * t_bar) if (2.0 * t_bar <= max_lag_s) else s1
        s_half = query_ssm_lag(ctx, 0.5 * t_bar) if (0.5 * t_bar >= params.hyper_min_half_s) else 0.0
        hyper_pen = params.hyper_weight * s_half if (s_half >= params.hyper_ratio * max(s1, 0.02)) else 0.0
        s_self = query_ssm_lag(ctx, period_s) if period_s >= params.self_min_period_s else 0.0
        self_pen = params.self_weight * max(0.0, s_self - params.self_floor)
        sub_bar_pen = (
            params.subbar_weight * (s2 - s1)
            if (t_bar < params.subbar_cutoff_s and s2 > params.subbar_ratio * max(s1, 0.01))
            else 0.0
        )
        tie = params.duple_meter_prior if m == 4 else (params.triple_meter_prior if m == 3 else 0.0)
        dom = params.bar_1x_weight * s1 + params.bar_2x_weight * s2 - hyper_pen - self_pen - sub_bar_pen + tie
        if dom > best_dom:
            best_dom = dom
            best_m = int(m)

    return best_m, (0.0 if best_dom < -1e8 else best_dom)


def _compute_subharmonic_penalty(
    ctx: AcousticCombContext,
    period_s: float,
    ac_p: float,
    min_sub_period_s: float,
    params: RationalCombConfig,
) -> float:
    """Unified sub-harmonic onset ACF anti-aliasing penalty shared by Cold and HITL clock inference."""
    if period_s < params.subharm_min_period_s:
        return 0.0
    sub_acs = [
        query_onset_ac_lag(ctx, period_s / float(k))
        for k in (2, 3, 4, 5, 6)
        if period_s / float(k) >= min_sub_period_s
    ]
    if not sub_acs:
        return 0.0
    best_sub = max(sub_acs)
    if best_sub > params.subharm_ac_floor and best_sub >= params.subharm_ac_ratio * max(ac_p, 0.05):
        scale = min(params.subharm_max_mult, period_s / params.subharm_ref_period_s)
        return -params.subharm_weight * (best_sub - params.subharm_ac_offset) * scale
    return 0.0


def _cluster_taps_by_local_tempo(taps_s: np.ndarray, params: RationalCombConfig) -> list[np.ndarray]:
    """Partition taps into locally consistent clusters when tap-IOI CV > `params.cv_cluster_threshold`."""
    if taps_s.shape[0] < 4:
        return [taps_s]
    iois = np.diff(taps_s)
    cv = float(np.std(iois)) / max(float(np.median(iois)), 1e-4)
    if cv <= params.cv_cluster_threshold:
        return [taps_s]

    clusters: list[list[float]] = [[float(taps_s[0]), float(taps_s[1])]]
    for idx in range(2, taps_s.shape[0]):
        dt_prev = float(taps_s[idx - 1] - taps_s[idx - 2])
        dt_cur = float(taps_s[idx] - taps_s[idx - 1])
        ratio_drift = abs(dt_cur / max(dt_prev, 1e-4) - 1.0)
        near_simple = any(abs(dt_cur / max(dt_prev, 1e-4) - r) <= params.simple_ratio_tol for r in _SIMPLE_SYNCOPATION_RATIOS)
        if dt_cur > params.max_cluster_gap_s or (ratio_drift > params.max_ratio_drift and not near_simple):
            clusters.append([float(taps_s[idx])])
        else:
            clusters[-1].append(float(taps_s[idx]))

    valid_clusters = [np.asarray(c, dtype=np.float64) for c in clusters if len(c) >= 2]
    if not valid_clusters or (len(valid_clusters) == 1 and valid_clusters[0].shape[0] == taps_s.shape[0]):
        return [taps_s]
    return valid_clusters


def _best_stationary_residual_s(taps_s: np.ndarray, config: SolverV2Config, params: RationalCombConfig) -> float:
    """Return minimum p80 wrapped tatum residual (seconds) achievable by any stationary `(P, D)`."""
    p_grid = np.geomspace(float(config.min_period_us) * 1e-6, float(config.max_period_us) * 1e-6, 280)
    best_p80 = 1.0
    for d_int in config.tatum_denominators:
        deltas = p_grid / float(d_int)
        deltas = deltas[deltas >= params.min_tatum_s]
        if deltas.size == 0:
            continue
        ang = (2.0 * math.pi / deltas[:, None]) * taps_s[None, :]
        psi = (np.arctan2(np.mean(np.sin(ang), axis=1), np.mean(np.cos(ang), axis=1)) * deltas / (2.0 * math.pi)) % deltas
        res = np.abs(((taps_s[None, :] - psi[:, None] + 0.5 * deltas[:, None]) % deltas[:, None]) - 0.5 * deltas[:, None])
        best_p80 = min(best_p80, float(np.min(np.percentile(res, 80, axis=1))))
    return best_p80


def _deduplicate_clock_hypotheses(
    cands: list[ClockHypothesis],
    max_keep: int,
    rel_tol: float,
) -> tuple[ClockHypothesis, ...]:
    ordered = sorted(cands, key=lambda c: -c.joint_score)
    kept: list[ClockHypothesis] = []
    for cand in ordered:
        p_c = float(cand.period_us)
        if any(abs(p_c - float(x.period_us)) / max(float(x.period_us), 1.0) < rel_tol for x in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_keep:
            break
    return tuple(kept)


def _score_single_tap_cluster(
    taps_s: np.ndarray,
    unbeats_s: np.ndarray,
    ctx: AcousticCombContext,
    config: SolverV2Config,
    params: RationalCombConfig,
    *,
    sigma_tap_s: float,
    eps_out: float,
    source_tag: str,
) -> list[ClockHypothesis]:
    """Vectorized joint `(Tap Occam LLR + Multi-Bar SSM + Onset ACF)` over all `(P, D)` (< 8 ms)."""
    min_p_s = float(config.min_period_us) * 1e-6
    max_p_s = float(config.max_period_us) * 1e-6
    p_grid = np.geomspace(min_p_s, max_p_s, 420)
    n_p = p_grid.shape[0]

    best_m_arr = np.empty(n_p, dtype=np.int64)
    bar_ssm_arr = np.empty(n_p, dtype=np.float64)
    ac_p_arr = np.empty(n_p, dtype=np.float64)
    sub_pen_arr = np.zeros(n_p, dtype=np.float64)

    for idx_g in range(n_p):
        p_s = float(p_grid[idx_g])
        bm, bssm = _best_meter_bar_ssm(ctx, p_s, config.supported_meters, params)
        best_m_arr[idx_g] = bm
        bar_ssm_arr[idx_g] = bssm
        acp = query_onset_ac_lag(ctx, p_s)
        ac_p_arr[idx_g] = acp
        sub_pen_arr[idx_g] = _compute_subharmonic_penalty(ctx, p_s, acp, min_p_s, params)

    audio_base_vec = params.bar_ssm_weight * bar_ssm_arr + params.onset_ac_weight * ac_p_arr + sub_pen_arr
    sqrt2pi_sig = math.sqrt(2.0 * math.pi) * sigma_tap_s
    inv_2sig2 = 1.0 / (2.0 * sigma_tap_s * sigma_tap_s)
    out: list[ClockHypothesis] = []

    for d_int in config.tatum_denominators:
        d_f = float(d_int)
        valid_idxs = np.where((p_grid / d_f) >= params.min_tatum_s)[0]
        if valid_idxs.size == 0:
            continue
        p_sub = p_grid[valid_idxs]
        deltas = p_sub / d_f
        ang = (2.0 * math.pi / deltas[:, None]) * taps_s[None, :]
        psi_vec = (np.arctan2(np.mean(np.sin(ang), axis=1), np.mean(np.cos(ang), axis=1)) * deltas / (2.0 * math.pi)) % deltas
        res_mat = ((taps_s[None, :] - psi_vec[:, None] + 0.5 * deltas[:, None]) % deltas[:, None]) - 0.5 * deltas[:, None]
        lik_mat = (1.0 - eps_out) * (deltas[:, None] / sqrt2pi_sig) * np.exp(-(res_mat * res_mat) * inv_2sig2) + eps_out
        llr_vec = np.sum(np.log(lik_mat), axis=1) - params.denom_log_prior * math.log(d_f)

        top_local = np.argsort(-(llr_vec + audio_base_vec[valid_idxs]))[:32]
        for loc_i in top_local:
            g_i = int(valid_idxs[int(loc_i)])
            p_s = float(p_grid[g_i])
            delta = float(deltas[int(loc_i)])
            psi_hat = float(psi_vec[int(loc_i)])
            llr_base = float(llr_vec[int(loc_i)])

            best_k = 0
            best_bonus = -1e9
            for k in range(d_int):
                phi_k = (psi_hat + float(k) * delta) % p_s
                slots = [int(round(((float(ti) - phi_k) % p_s) / delta)) % d_int for ti in taps_s]
                n_on_beat = sum(1 for sl in slots if sl == 0)
                first_on = 1.0 if slots[0] == 0 else 0.0
                ub_pen = 0.0
                for u_s in unbeats_s:
                    du = abs(((float(u_s) - phi_k + 0.5 * p_s) % p_s) - 0.5 * p_s)
                    if du <= params.unbeat_radius_s:
                        ub_pen -= params.unbeat_penalty_weight * math.exp(-0.5 * ((du / params.unbeat_sigma_s) ** 2))
                bonus = params.macro_beat_bonus * float(n_on_beat) + params.first_tap_macro_bonus * first_on + ub_pen
                if bonus > best_bonus:
                    best_bonus = bonus
                    best_k = k

            phi_best_s = (psi_hat + float(best_k) * delta) % p_s
            comb_ll = llr_base + best_bonus
            ac_tat = query_onset_ac_lag(ctx, delta) if d_int > 1 else float(ac_p_arr[g_i])
            ph_comb, _ = query_onset_phase_comb(ctx, p_s, phi_best_s)
            joint = (
                comb_ll
                + float(audio_base_vec[g_i])
                + params.tatum_ac_weight * ac_tat
                + params.phase_comb_weight * max(0.0, ph_comb)
            )

            period_us = int(round(p_s * 1_000_000.0))
            k_near = round((float(taps_s[0]) - phi_best_s) / p_s)
            anchor_us = max(0, int(round((phi_best_s + k_near * p_s) * 1_000_000.0)))
            out.append(
                ClockHypothesis(
                    period_us=period_us,
                    phase01=float((phi_best_s / p_s) % 1.0),
                    anchor_us=anchor_us,
                    meter_numerator=int(best_m_arr[g_i]),
                    meter_denominator=4,
                    tatum_division=int(d_int),
                    bar_ssm_score=float(bar_ssm_arr[g_i]),
                    comb_ll=float(comb_ll),
                    joint_score=float(joint),
                    source=source_tag,
                )
            )
    return out


def discover_bidirectional_clocks(
    phi: PhiEvidence,
    scope_us: tuple[int, int],
    config: SolverV2Config | None = None,
    *,
    top_k: int = 8,
    comb_params: RationalCombConfig | None = None,
) -> tuple[ClockHypothesis, ...]:
    """Cold zero-hint bidirectional `(T_bar, T_tatum) <-> L1` clock & meter inference (< 15 ms)."""
    cfg = config or SolverV2Config()
    params = comb_params or RationalCombConfig()
    ctx = build_acoustic_comb_context(phi, scope_us)
    p_min_s = float(cfg.min_period_us) * 1e-6
    p_max_s = min(params.cold_max_period_s, float(cfg.max_period_us) * 1e-6)
    p_grid = np.geomspace(p_min_s, p_max_s, 260)

    pre_cands: list[tuple[float, float, int, float]] = []
    for p_s in p_grid:
        p_f = float(p_s)
        ac_p = query_onset_ac_lag(ctx, p_f)
        tat_vals = [query_onset_ac_lag(ctx, p_f / float(d)) for d in (2, 3, 4) if p_f / float(d) >= params.min_tatum_s]
        ac_tat = max(tat_vals) if tat_vals else 0.0
        sub_pen = _compute_subharmonic_penalty(ctx, p_f, ac_p, p_min_s, params)
        best_m, bar_dom = _best_meter_bar_ssm(ctx, p_f, cfg.supported_meters, params)
        audio_raw = params.bar_ssm_weight * bar_dom + params.onset_ac_weight * ac_p + params.tatum_ac_weight * ac_tat + sub_pen
        pre_cands.append((params.cold_audio_scale * audio_raw, p_f, best_m, bar_dom))

    pre_cands.sort(key=lambda x: -x[0])
    cands: list[ClockHypothesis] = []
    for pre_sc, p_s, best_m, bar_dom in pre_cands[:36]:
        ph_comb, anchor_s = query_onset_phase_comb(ctx, p_s, None)
        score = pre_sc + params.cold_audio_scale * params.phase_comb_weight * max(0.0, ph_comb)
        cands.append(
            ClockHypothesis(
                period_us=int(round(p_s * 1_000_000.0)),
                phase01=float(((anchor_s % p_s) / p_s) % 1.0),
                anchor_us=max(0, int(round(anchor_s * 1_000_000.0))),
                meter_numerator=best_m,
                meter_denominator=4,
                tatum_division=1,
                bar_ssm_score=float(bar_dom),
                comb_ll=float(ph_comb),
                joint_score=float(score),
                source="bidirectional_ssm",
            )
        )
    return _deduplicate_clock_hypotheses(cands, max_keep=top_k, rel_tol=params.dedup_rel_tol)


@dataclass(frozen=True)
class RationalTatumComb:
    """Bayesian rational-tatum wrapped-phase comb + multi-bar SSM seed generator."""

    config: SolverV2Config = field(default_factory=SolverV2Config)
    comb_params: RationalCombConfig = field(default_factory=RationalCombConfig)
    sigma_tap_s: float = 0.016
    outlier_eps: float = 0.02

    def infer_clocks(
        self,
        phi: PhiEvidence,
        hits_us: Sequence[int],
        *,
        unbeats_us: Sequence[int] = (),
        scope_us: tuple[int, int] | None = None,
        top_k: int = 6,
    ) -> tuple[ClockHypothesis, ...]:
        """Infer Top-K `(P, phi, D, m)` clock hypotheses from soft `RhythmicHit` timestamps."""
        eff_scope = scope_us or (
            int(round(phi.start_s * 1_000_000.0)),
            int(round((phi.start_s + phi.duration_s) * 1_000_000.0)),
        )
        params = self.comb_params
        valid_hits = sorted({int(t) for t in hits_us if eff_scope[0] - 500_000 <= int(t) <= eff_scope[1] + 500_000})
        if not valid_hits:
            return discover_bidirectional_clocks(phi, eff_scope, self.config, top_k=top_k, comb_params=params)

        unbeats_s = np.asarray(sorted({int(u) * 1e-6 for u in unbeats_us}), dtype=np.float64)
        if len(valid_hits) == 1:
            tap_s = float(valid_hits[0]) * 1e-6
            cold = discover_bidirectional_clocks(phi, eff_scope, self.config, top_k=top_k, comb_params=params)
            return tuple(
                ClockHypothesis(
                    period_us=c.period_us,
                    phase01=float(((tap_s % (float(c.period_us) * 1e-6)) / (float(c.period_us) * 1e-6)) % 1.0),
                    anchor_us=int(valid_hits[0]),
                    meter_numerator=c.meter_numerator,
                    meter_denominator=c.meter_denominator,
                    tatum_division=1,
                    bar_ssm_score=c.bar_ssm_score,
                    comb_ll=c.comb_ll,
                    joint_score=c.joint_score,
                    source="single_tap_bidirectional",
                )
                for c in cold
            )

        taps_s = np.asarray([float(t) * 1e-6 for t in valid_hits], dtype=np.float64)
        needs_cluster = taps_s.shape[0] >= 4 and _best_stationary_residual_s(taps_s, self.config, params) > params.stationary_p80_max_s
        clusters = _cluster_taps_by_local_tempo(taps_s, params) if needs_cluster else [taps_s]
        if len(clusters) == 1:
            ctx = build_acoustic_comb_context(phi, eff_scope)
            cands = _score_single_tap_cluster(
                clusters[0], unbeats_s, ctx, self.config, params, sigma_tap_s=self.sigma_tap_s, eps_out=self.outlier_eps, source_tag="rational_tatum_comb"
            )
            return _deduplicate_clock_hypotheses(cands, max_keep=top_k, rel_tol=params.dedup_rel_tol)

        pooled: list[ClockHypothesis] = []
        per_cluster_k = max(2, top_k // len(clusters) + 1)
        for cl in clusters:
            cl_lo = max(eff_scope[0], int(round((float(cl[0]) - 3.0) * 1_000_000.0)))
            cl_hi = min(eff_scope[1], int(round((float(cl[-1]) + 3.0) * 1_000_000.0)))
            ctx_cl = build_acoustic_comb_context(phi, (cl_lo, max(cl_lo + 1_000_000, cl_hi)))
            cl_cands = _score_single_tap_cluster(
                cl, unbeats_s, ctx_cl, self.config, params, sigma_tap_s=self.sigma_tap_s, eps_out=self.outlier_eps, source_tag="rational_comb_cluster"
            )
            pooled.extend(_deduplicate_clock_hypotheses(cl_cands, max_keep=per_cluster_k, rel_tol=params.dedup_rel_tol))
        return _deduplicate_clock_hypotheses(pooled, max_keep=max(top_k, len(clusters) * 2), rel_tol=0.020)
