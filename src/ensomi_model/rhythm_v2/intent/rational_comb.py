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
3. Uncensored 200 Hz time-domain onset autocorrelation and phase concentration from `PhiEvidence`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence
import weakref

import numpy as np

from ..contracts import ClockHypothesis, PhiEvidence, SolverV2Config

_SIMPLE_SYNCOPATION_RATIOS: tuple[float, ...] = (0.5, 2.0 / 3.0, 0.75, 1.0, 4.0 / 3.0, 1.5, 2.0, 3.0)

_MIN_BAR_S, _MAX_BAR_S, _BAR_1X_WEIGHT, _BAR_2X_WEIGHT = 0.70, 5.40, 0.65, 0.35
_HYPER_MIN_HALF_S, _HYPER_RATIO, _HYPER_WEIGHT = 1.30, 0.45, 0.50
_SELF_MIN_PERIOD_S, _SELF_FLOOR, _SELF_WEIGHT, _PAD_200_S = 0.68, 0.04, 0.45, 0.05
_SUBBAR_CUTOFF_S, _SUBBAR_RATIO, _SUBBAR_WEIGHT = 1.25, 1.25, 0.45
_DUPLE_METER_PRIOR, _TRIPLE_METER_PRIOR = 0.014, 0.006
_SUBHARM_MIN_PERIOD_S, _SUBHARM_AC_FLOOR, _SUBHARM_AC_RATIO, _SUBHARM_AC_OFFSET = 0.48, 0.125, 0.52, 0.09
_SUBHARM_REF_PERIOD_S, _SUBHARM_MAX_MULT, _SUBHARM_WEIGHT = 0.65, 1.80, 9.0
_BAR_SSM_WEIGHT, _ONSET_AC_WEIGHT, _TATUM_AC_WEIGHT, _PHASE_COMB_WEIGHT = 38.0, 6.0, 2.5, 1.5
_COLD_AUDIO_SCALE, _COLD_MAX_PERIOD_S, _MIN_TATUM_S, _CV_CLUSTER_THRESHOLD = 0.14, 1.40, 0.080, 0.15
_STATIONARY_P80_MAX_S, _SIMPLE_RATIO_TOL, _MAX_CLUSTER_GAP_S, _MAX_RATIO_DRIFT = 0.026, 0.11, 3.20, 0.18
_DENOM_LOG_PRIOR, _MACRO_BEAT_BONUS, _FIRST_TAP_MACRO_BONUS = 0.50, 0.28, 0.32
_UNBEAT_RADIUS_S, _UNBEAT_SIGMA_S, _UNBEAT_PENALTY_WEIGHT, _DEDUP_REL_TOL = 0.035, 0.018, 4.0, 0.025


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


_COMB_CTX_CACHE: dict[tuple[int, ...], tuple[weakref.ReferenceType[PhiEvidence], tuple[float, float, float], AcousticCombContext]] = {}


def build_acoustic_comb_context(
    phi: PhiEvidence,
    scope_us: tuple[int, int],
) -> AcousticCombContext:
    """Build baseline-subtracted 50 Hz bar-SSM curve and 200 Hz onset comb in `scope_us` (zero downstream FFTs)."""
    pa = phi.pulse_attack
    fp = (
        float(pa[0]) if pa.size else 0.0,
        float(pa[pa.size // 2]) if pa.size else 0.0,
        float(phi.pulse_active[phi.pulse_active.size // 2]) if phi.pulse_active.size else 0.0,
    )
    key = (id(phi), id(phi.times_200), id(pa), id(phi.sim_embed_50), int(phi.times_200.shape[0]), int(scope_us[0]), int(scope_us[1]))
    hit = _COMB_CTX_CACHE.get(key)
    if hit is not None and hit[0]() is phi and hit[1] == fp:
        return hit[2]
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
        max_lag = min(n50 - 8, int(round(5.8 * fps_50)))
        ssm_lags = np.arange(1, max(2, max_lag + 1), dtype=np.float64) / fps_50
        k_lags = int(ssm_lags.shape[0])
        zp = np.vstack([z_c, np.zeros((k_lags, z_c.shape[1]), dtype=np.float64)])
        sw_z = np.lib.stride_tricks.sliding_window_view(zp, k_lags, axis=0)[1 : n50 + 1]
        vals = np.einsum("td,tdl->l", z_c, sw_z) / np.arange(n50 - 1, n50 - 1 - k_lags, -1, dtype=np.float64)
        ssm_contrast = vals - _sliding_median_1d(vals, 25)
    else:
        ssm_lags = np.array([0.02, 0.04], dtype=np.float64)
        ssm_contrast = np.zeros(2, dtype=np.float64)

    m200 = (phi.times_200 >= act_lo_s - _PAD_200_S) & (phi.times_200 <= act_hi_s + _PAD_200_S)
    if int(np.sum(m200)) < 24:
        m200 = (phi.times_200 >= lo_s - _PAD_200_S) & (phi.times_200 <= hi_s + _PAD_200_S)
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
        max_ac = min(nc, int(round(6.0 * fps_200)) + 16)
        ac = np.correlate(np.pad(oc, (0, max_ac - 1)), oc, mode="valid")[:max_ac]
        ov = np.arange(nc, nc - max_ac, -1, dtype=np.float64) / float(nc)
        ons_ac = (ac / (ac[0] + 1e-8)) / np.maximum(ov, 0.25)
    else:
        ons_ac = np.zeros(8, dtype=np.float64)

    ctx = AcousticCombContext(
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
    if len(_COMB_CTX_CACHE) >= 12:
        _COMB_CTX_CACHE.pop(next(iter(_COMB_CTX_CACHE)))
    _COMB_CTX_CACHE[key] = (weakref.ref(phi), fp, ctx)
    return ctx


def query_ssm_lag(ctx: AcousticCombContext, lag_s: float) -> float:
    n_c = ctx.ssm_contrast.shape[0]
    if n_c == 0 or lag_s < float(ctx.ssm_lags_s[0]) or lag_s > float(ctx.ssm_lags_s[-1]):
        return 0.0
    step = float(ctx.ssm_lags_s[1] - ctx.ssm_lags_s[0]) if n_c >= 2 else float(ctx.ssm_lags_s[0])
    idx = max(0, min(n_c - 1, int(round((lag_s - float(ctx.ssm_lags_s[0])) / max(step, 1e-6)))))
    return float(np.max(ctx.ssm_contrast[max(0, idx - 1) : min(n_c, idx + 2)]))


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


def infer_meter_numerator(
    ctx: AcousticCombContext,
    period_s: float,
    supported_meters: tuple[int, ...] = (2, 3, 4, 5, 6, 7),
) -> int:
    """Select the highest-contrast multi-bar SSM meter numerator for `period_s`."""
    best_m, _ = _best_meter_bar_ssm(ctx, period_s, supported_meters)
    return best_m


def _best_meter_bar_ssm(
    ctx: AcousticCombContext,
    period_s: float,
    supported_meters: tuple[int, ...],
) -> tuple[int, float]:
    best_m = 4 if 4 in supported_meters else supported_meters[0]
    best_dom = -1e9
    max_lag_s = float(ctx.ssm_lags_s[-1]) if ctx.ssm_lags_s.size > 0 else 0.0

    for m in supported_meters:
        t_bar = float(m) * period_s
        if t_bar < _MIN_BAR_S or t_bar > _MAX_BAR_S:
            continue
        s1 = query_ssm_lag(ctx, t_bar)
        s2 = query_ssm_lag(ctx, 2.0 * t_bar) if (2.0 * t_bar <= max_lag_s) else s1
        s_half = query_ssm_lag(ctx, 0.5 * t_bar) if (0.5 * t_bar >= _HYPER_MIN_HALF_S) else 0.0
        hyper_pen = _HYPER_WEIGHT * s_half if (s_half >= _HYPER_RATIO * max(s1, 0.02)) else 0.0
        s_self = query_ssm_lag(ctx, period_s) if period_s >= _SELF_MIN_PERIOD_S else 0.0
        self_pen = _SELF_WEIGHT * max(0.0, s_self - _SELF_FLOOR)
        sub_bar_pen = (
            _SUBBAR_WEIGHT * (s2 - s1)
            if (t_bar < _SUBBAR_CUTOFF_S and s2 > _SUBBAR_RATIO * max(s1, 0.01))
            else 0.0
        )
        tie = _DUPLE_METER_PRIOR if m == 4 else (_TRIPLE_METER_PRIOR if m == 3 else 0.0)
        dom = _BAR_1X_WEIGHT * s1 + _BAR_2X_WEIGHT * s2 - hyper_pen - self_pen - sub_bar_pen + tie
        if dom > best_dom:
            best_dom = dom
            best_m = int(m)

    return best_m, (0.0 if best_dom < -1e8 else best_dom)


def _compute_subharmonic_penalty(
    ctx: AcousticCombContext,
    period_s: float,
    ac_p: float,
    min_sub_period_s: float,
) -> float:
    """Unified sub-harmonic onset ACF anti-aliasing penalty shared by Cold and HITL clock inference."""
    if period_s < _SUBHARM_MIN_PERIOD_S:
        return 0.0
    sub_acs = [
        query_onset_ac_lag(ctx, period_s / float(k))
        for k in (2, 3, 4, 5, 6)
        if period_s / float(k) >= min_sub_period_s
    ]
    if not sub_acs:
        return 0.0
    best_sub = max(sub_acs)
    if best_sub > _SUBHARM_AC_FLOOR and best_sub >= _SUBHARM_AC_RATIO * max(ac_p, _PAD_200_S):
        scale = min(_SUBHARM_MAX_MULT, period_s / _SUBHARM_REF_PERIOD_S)
        return -_SUBHARM_WEIGHT * (best_sub - _SUBHARM_AC_OFFSET) * scale
    return 0.0


def _cluster_taps_by_local_tempo(taps_s: np.ndarray) -> list[np.ndarray]:
    """Partition taps into locally consistent clusters when tap-IOI CV > `_CV_CLUSTER_THRESHOLD`."""
    if taps_s.shape[0] < 4:
        return [taps_s]
    iois = np.diff(taps_s)
    cv = float(np.std(iois)) / max(float(np.median(iois)), 1e-4)
    if cv <= _CV_CLUSTER_THRESHOLD:
        return [taps_s]

    clusters: list[list[float]] = [[float(taps_s[0]), float(taps_s[1])]]
    for idx in range(2, taps_s.shape[0]):
        dt_prev = float(taps_s[idx - 1] - taps_s[idx - 2])
        dt_cur = float(taps_s[idx] - taps_s[idx - 1])
        ratio_drift = abs(dt_cur / max(dt_prev, 1e-4) - 1.0)
        near_simple = any(abs(dt_cur / max(dt_prev, 1e-4) - r) <= _SIMPLE_RATIO_TOL for r in _SIMPLE_SYNCOPATION_RATIOS)
        if dt_cur > _MAX_CLUSTER_GAP_S or (ratio_drift > _MAX_RATIO_DRIFT and not near_simple):
            clusters.append([float(taps_s[idx])])
        else:
            clusters[-1].append(float(taps_s[idx]))

    valid_clusters = [np.asarray(c, dtype=np.float64) for c in clusters if len(c) >= 2]
    if not valid_clusters or (len(valid_clusters) == 1 and valid_clusters[0].shape[0] == taps_s.shape[0]):
        return [taps_s]
    return valid_clusters


def _best_stationary_residual_s(taps_s: np.ndarray, config: SolverV2Config) -> float:
    """Return minimum p80 wrapped tatum residual (seconds) achievable by any stationary `(P, D)`."""
    p_grid = np.geomspace(float(config.min_period_us) * 1e-6, float(config.max_period_us) * 1e-6, 280)
    best_p80 = 1.0
    for d_int in config.tatum_denominators:
        deltas = p_grid / float(d_int)
        deltas = deltas[deltas >= _MIN_TATUM_S]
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
        bm, bssm = _best_meter_bar_ssm(ctx, p_s, config.supported_meters)
        best_m_arr[idx_g] = bm
        bar_ssm_arr[idx_g] = bssm
        acp = query_onset_ac_lag(ctx, p_s)
        ac_p_arr[idx_g] = acp
        sub_pen_arr[idx_g] = _compute_subharmonic_penalty(ctx, p_s, acp, min_p_s)

    audio_base_vec = _BAR_SSM_WEIGHT * bar_ssm_arr + _ONSET_AC_WEIGHT * ac_p_arr + sub_pen_arr
    sqrt2pi_sig = math.sqrt(2.0 * math.pi) * sigma_tap_s
    inv_2sig2 = 1.0 / (2.0 * sigma_tap_s * sigma_tap_s)
    out: list[ClockHypothesis] = []

    for d_int in config.tatum_denominators:
        d_f = float(d_int)
        valid_idxs = np.where((p_grid / d_f) >= _MIN_TATUM_S)[0]
        if valid_idxs.size == 0:
            continue
        p_sub = p_grid[valid_idxs]
        deltas = p_sub / d_f
        ang = (2.0 * math.pi / deltas[:, None]) * taps_s[None, :]
        psi_vec = (np.arctan2(np.mean(np.sin(ang), axis=1), np.mean(np.cos(ang), axis=1)) * deltas / (2.0 * math.pi)) % deltas
        res_mat = ((taps_s[None, :] - psi_vec[:, None] + 0.5 * deltas[:, None]) % deltas[:, None]) - 0.5 * deltas[:, None]
        lik_mat = (1.0 - eps_out) * (deltas[:, None] / sqrt2pi_sig) * np.exp(-(res_mat * res_mat) * inv_2sig2) + eps_out
        llr_vec = np.sum(np.log(lik_mat), axis=1) - _DENOM_LOG_PRIOR * math.log(d_f)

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
                    if du <= _UNBEAT_RADIUS_S:
                        ub_pen -= _UNBEAT_PENALTY_WEIGHT * math.exp(-0.5 * ((du / _UNBEAT_SIGMA_S) ** 2))
                bonus = _MACRO_BEAT_BONUS * float(n_on_beat) + _FIRST_TAP_MACRO_BONUS * first_on + ub_pen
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
                + _TATUM_AC_WEIGHT * ac_tat
                + _PHASE_COMB_WEIGHT * max(0.0, ph_comb)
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
) -> tuple[ClockHypothesis, ...]:
    """Cold zero-hint bidirectional `(T_bar, T_tatum) <-> L1` clock & meter inference (< 15 ms)."""
    cfg = config or SolverV2Config()
    ctx = build_acoustic_comb_context(phi, scope_us)
    p_min_s = float(cfg.min_period_us) * 1e-6
    p_max_s = min(_COLD_MAX_PERIOD_S, float(cfg.max_period_us) * 1e-6)
    p_grid = np.geomspace(p_min_s, p_max_s, 160)

    pre_cands: list[tuple[float, float, int, float]] = []
    for p_s in p_grid:
        p_f = float(p_s)
        ac_p = query_onset_ac_lag(ctx, p_f)
        tat_vals = [query_onset_ac_lag(ctx, p_f / float(d)) for d in (2, 3, 4) if p_f / float(d) >= _MIN_TATUM_S]
        ac_tat = max(tat_vals) if tat_vals else 0.0
        sub_pen = _compute_subharmonic_penalty(ctx, p_f, ac_p, p_min_s)
        best_m, bar_dom = _best_meter_bar_ssm(ctx, p_f, cfg.supported_meters)
        audio_raw = _BAR_SSM_WEIGHT * bar_dom + _ONSET_AC_WEIGHT * ac_p + _TATUM_AC_WEIGHT * ac_tat + sub_pen
        pre_cands.append((_COLD_AUDIO_SCALE * audio_raw, p_f, best_m, bar_dom))

    pre_cands.sort(key=lambda x: -x[0])
    cands: list[ClockHypothesis] = []
    for pre_sc, p_s, best_m, bar_dom in pre_cands[:36]:
        ph_comb, anchor_s = query_onset_phase_comb(ctx, p_s, None)
        score = pre_sc + _COLD_AUDIO_SCALE * _PHASE_COMB_WEIGHT * max(0.0, ph_comb)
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
    return _deduplicate_clock_hypotheses(cands, max_keep=top_k, rel_tol=_DEDUP_REL_TOL)


@dataclass(frozen=True)
class RationalTatumComb:
    """Bayesian rational-tatum wrapped-phase comb + multi-bar SSM seed generator."""

    config: SolverV2Config = field(default_factory=SolverV2Config)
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
        valid_hits = sorted({int(t) for t in hits_us if eff_scope[0] - 500_000 <= int(t) <= eff_scope[1] + 500_000})
        if not valid_hits:
            return discover_bidirectional_clocks(phi, eff_scope, self.config, top_k=top_k)

        unbeats_s = np.asarray(sorted({int(u) * 1e-6 for u in unbeats_us}), dtype=np.float64)
        if len(valid_hits) == 1:
            tap_s = float(valid_hits[0]) * 1e-6
            cold = discover_bidirectional_clocks(phi, eff_scope, self.config, top_k=top_k)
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
        needs_cluster = taps_s.shape[0] >= 4 and _best_stationary_residual_s(taps_s, self.config) > _STATIONARY_P80_MAX_S
        clusters = _cluster_taps_by_local_tempo(taps_s) if needs_cluster else [taps_s]
        if len(clusters) == 1:
            ctx = build_acoustic_comb_context(phi, eff_scope)
            cands = _score_single_tap_cluster(
                clusters[0], unbeats_s, ctx, self.config, sigma_tap_s=self.sigma_tap_s, eps_out=self.outlier_eps, source_tag="rational_tatum_comb"
            )
            return _deduplicate_clock_hypotheses(cands, max_keep=top_k, rel_tol=_DEDUP_REL_TOL)

        pooled: list[ClockHypothesis] = []
        per_cluster_k = max(2, top_k // len(clusters) + 1)
        for cl in clusters:
            cl_lo = max(eff_scope[0], int(round((float(cl[0]) - 3.0) * 1_000_000.0)))
            cl_hi = min(eff_scope[1], int(round((float(cl[-1]) + 3.0) * 1_000_000.0)))
            ctx_cl = build_acoustic_comb_context(phi, (cl_lo, max(cl_lo + 1_000_000, cl_hi)))
            cl_cands = _score_single_tap_cluster(
                cl, unbeats_s, ctx_cl, self.config, sigma_tap_s=self.sigma_tap_s, eps_out=self.outlier_eps, source_tag="rational_comb_cluster"
            )
            pooled.extend(_deduplicate_clock_hypotheses(cl_cands, max_keep=per_cluster_k, rel_tol=_DEDUP_REL_TOL))
        return _deduplicate_clock_hypotheses(pooled, max_keep=max(top_k, len(clusters) * 2), rel_tol=0.020)
