# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Hyperparameter configuration and scope-sliced acoustic cache for `L3PhysObjective`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contracts import PhiEvidence


@dataclass(frozen=True)
class L3PhysConfig:
    """Physical and information-theoretic hyperparameters for `L3PhysObjective`."""

    # 200 Hz Functional Poisson LLR & event kernel widths
    poisson_200_weight: float = 0.55
    unvoiced_grouped_beat_scale: float = 0.15
    coincident_dedup_tol_s: float = 0.010
    beat_sigma_s: float = 0.014
    accent_or_tuplet_sigma_s: float = 0.013
    sub_sigma_min_s: float = 0.006
    sub_sigma_max_s: float = 0.011
    sub_sigma_dt_ratio: float = 0.25
    fast_roll_cutoff_s: float = 0.055

    # 400 Hz >2.5 kHz fast-roll Poisson LLR & cPrev retrigger coherence gate
    roll_400_weight: float = 0.58
    roll_bg_rate_400: float = 2.00
    roll_compensator: float = 0.46
    roll_sigma_min_s: float = 0.0025
    roll_sigma_max_s: float = 0.0070
    roll_retrig_floor: float = 0.18
    roll_retrig_gain: float = 1.32
    roll_cprev_lo: float = 0.16
    roll_cprev_span: float = 0.34
    retrig_min_dt_s: float = 0.006
    retrig_max_dt_s: float = 0.070
    retrig_max_win_s: float = 0.025
    retrig_max_shift_s: float = 0.0015
    retrig_env_corr_scale: float = 0.88

    # Intensive L1 beat quality & pulse-vs-break regime LLR
    beat_quality_weight: float = 1.45
    beat_ref_period_s: float = 0.55
    beat_baseline_floor: float = 0.20
    beat_baseline_margin: float = 0.08
    virtual_beat_cost: float = 0.03
    beat_softmin_temp: float = 0.25
    regime_mean_blend: float = 0.55
    regime_p85_blend: float = 0.45
    break_llr_weight: float = 3.40
    break_equilibrium: float = 0.52
    pulse_quiet_floor: float = 0.48
    pulse_quiet_weight: float = 3.00

    # Kinematics, physiological unfolded tempo bounds, and Layer 1 / Layer 2 MDL
    kin_curvature_weight: float = 12.0
    phys_bound_weight: float = 20.0
    phys_low_scale_s: float = 0.050
    phys_high_scale_s: float = 0.250
    mdl_segment_nats: float = 1.45
    mdl_knot_nats: float = 0.80
    mdl_div_log2_bits: float = 0.80
    mdl_group_div_log2_bits: float = 0.60
    mdl_swing_bits: float = 1.00
    mdl_tuplet_bits: float = 1.00
    mdl_substrate_weight: float = 0.50
    mdl_roll_span_nats: float = 0.90

    # Multi-bar 50 Hz SSM & sub-harmonic anti-aliasing
    ssm_bar_weight: float = 36.0
    ssm_min_bar_s: float = 0.68
    ssm_max_bar_s: float = 5.40
    ssm_1bar_weight: float = 0.65
    ssm_2bar_weight: float = 0.35
    ssm_hyper_min_half_s: float = 1.30
    ssm_hyper_ratio: float = 0.45
    ssm_hyper_weight: float = 0.50
    ssm_self_weight: float = 0.65
    ssm_self_floor: float = 0.03
    ssm_subbar_cutoff_s: float = 1.25
    ssm_subbar_ratio: float = 1.25
    ssm_subbar_weight: float = 0.45
    ssm_explicit_meter_bonus: float = 0.015
    ssm_max_period_cv: float = 0.15
    ssm_subharm_min_p_s: float = 0.52
    ssm_subharm_min_sub_s: float = 0.185
    ssm_subharm_ac_floor: float = 0.13
    ssm_subharm_ratio: float = 0.52
    ssm_subharm_offset: float = 0.09
    ssm_subharm_ref_p_s: float = 0.65
    ssm_subharm_weight: float = 16.0

    # Soft human RhythmicHit Occam log-likelihood
    hit_sigma_s: float = 0.016
    hit_outlier_eps: float = 0.02
    hit_min_tatum_s: float = 0.075
    hit_macro_bonus: float = 0.28
    hit_first_macro_bonus: float = 0.32
    hit_denom_log_prior: float = 0.50
    hit_precision_weight: float = 2.20
    hit_fallback_nats: float = 12.0


def _sliding_max_1d(arr: np.ndarray, size: int) -> np.ndarray:
    n = arr.shape[0]
    if n == 0 or size <= 1:
        return arr.copy()
    w = min(n, max(1, int(size) | 1))
    pad = w // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.max(np.lib.stride_tricks.sliding_window_view(padded, w), axis=-1)[:n]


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


def boxcar_smooth_1d(arr: np.ndarray, size: int) -> np.ndarray:
    n = arr.shape[0]
    w = max(1, int(size))
    if n < 2 or w <= 1:
        return arr.astype(np.float64, copy=False)
    pad_l = w // 2
    padded = np.pad(arr.astype(np.float64, copy=False), (pad_l, w - 1 - pad_l), mode="edge")
    csum = np.empty(padded.shape[0] + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(padded, out=csum[1:])
    return (csum[w : w + n] - csum[:n]) / float(w)


def _compute_ssm_and_onset_ac(
    phi: PhiEvidence,
    lo_s: float,
    hi_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute baseline-subtracted 50 Hz cosine SSM lag curve and 200 Hz onset ACF over active pulse portion of scope."""
    m200_raw = (phi.times_200 >= lo_s) & (phi.times_200 <= hi_s)
    t200_raw = phi.times_200[m200_raw]
    act_lo_s, act_hi_s = lo_s, hi_s
    if t200_raw.shape[0] >= 80:
        active_idx = np.where(boxcar_smooth_1d(phi.pulse_active[m200_raw], 100) >= 0.48)[0]
        if active_idx.shape[0] >= 60:
            act_lo_s = float(t200_raw[int(active_idx[0])])
            act_hi_s = float(t200_raw[int(active_idx[-1])])

    m50 = (phi.times_50 >= act_lo_s - 0.1) & (phi.times_50 <= act_hi_s + 0.1)
    if int(np.sum(m50)) < 16:
        m50 = (phi.times_50 >= lo_s - 0.2) & (phi.times_50 <= hi_s + 0.2)
    z50 = phi.sim_embed_50[m50].astype(np.float64)
    t50 = phi.times_50[m50]
    fps_50 = (1.0 / float(t50[1] - t50[0])) if t50.shape[0] >= 2 else 50.0

    if z50.shape[0] >= 16:
        zc = z50 - np.mean(z50, axis=0, keepdims=True)
        zc = zc / (np.linalg.norm(zc, axis=1, keepdims=True) + 1e-8)
        n_50 = zc.shape[0]
        n_fft = 1 << (2 * n_50 - 1).bit_length()
        fz = np.fft.rfft(zc, n=n_fft, axis=0)
        ssm_raw = np.fft.irfft(np.sum(fz * np.conj(fz), axis=1), n=n_fft)[:n_50] / np.arange(n_50, 0, -1, dtype=np.float64)
        max_lag = min(n_50 - 6, int(round(5.6 * fps_50)))
        ssm_lags = np.arange(1, max(2, max_lag + 1), dtype=np.float64) / fps_50
        vals = ssm_raw[1 : ssm_lags.shape[0] + 1]
        ssm_contrast = vals - _sliding_median_1d(vals, 25)
    else:
        ssm_lags = np.array([0.02, 0.04], dtype=np.float64)
        ssm_contrast = np.zeros(2, dtype=np.float64)

    m200 = (phi.times_200 >= act_lo_s - 0.05) & (phi.times_200 <= act_hi_s + 0.05)
    if int(np.sum(m200)) < 24:
        m200 = (phi.times_200 >= lo_s - 0.1) & (phi.times_200 <= hi_s + 0.1)
    t200 = phi.times_200[m200]
    fps_200 = (1.0 / float(t200[1] - t200[0])) if t200.shape[0] >= 2 else 200.0
    sig = phi.pulse_attack[m200].astype(np.float64) + 0.65 * phi.accent_sec[m200].astype(np.float64) + 0.45 * phi.tatum_fine[m200].astype(np.float64)
    if sig.shape[0] >= 24:
        sc = sig - float(np.mean(sig))
        n_c = sc.shape[0]
        n_fo = 1 << (2 * n_c - 1).bit_length()
        fo = np.fft.rfft(sc, n=n_fo)
        ac = np.fft.irfft(fo * np.conj(fo), n=n_fo)[:n_c]
        ov = np.arange(n_c, 0, -1, dtype=np.float64) / float(n_c)
        ons_ac = (ac / (ac[0] + 1e-8)) / np.maximum(ov, 0.25)
    else:
        ons_ac = np.zeros(8, dtype=np.float64)
    return ssm_lags, ssm_contrast, ons_ac, fps_200


@dataclass(frozen=True)
class ScopeAcousticCache:
    """Precomputed scope-sliced acoustic arrays (pure function of `PhiEvidence` and `(lo_us, hi_us)`)."""

    ts_200: np.ndarray
    dt_200: float
    y_200: np.ndarray
    s_peak_l1: np.ndarray
    base_med_l1: float
    ts_400: np.ndarray
    dt_400: float
    y_400: np.ndarray
    ssm_lags: np.ndarray
    ssm_contrast: np.ndarray
    ons_ac: np.ndarray
    fps_200: float


_SCOPE_CACHE: dict[tuple[int, int, float, int, int], ScopeAcousticCache] = {}


def get_scope_cache(phi: PhiEvidence, lo_us: int, hi_us: int) -> ScopeAcousticCache:
    key = (id(phi.times_200), int(phi.times_200.shape[0]), float(phi.times_200[0]), int(lo_us), int(hi_us))
    cached = _SCOPE_CACHE.get(key)
    if cached is not None:
        return cached

    lo_s, hi_s = lo_us * 1e-6, hi_us * 1e-6
    m200 = (phi.times_200 >= lo_s) & (phi.times_200 <= hi_s)
    ts_200 = phi.times_200[m200]
    dt_200 = float(ts_200[1] - ts_200[0]) if ts_200.shape[0] >= 2 else 0.005
    if ts_200.shape[0] >= 2:
        y_200 = np.vstack(
            [phi.pulse_attack[m200], phi.accent_heavy[m200], phi.accent_sec[m200], phi.tatum_fine[m200]]
        ).astype(np.float64)
        raw_l1 = np.maximum(y_200[0], 0.75 * np.maximum(y_200[1], y_200[2]))
        s_l1 = np.clip(raw_l1 / max(float(np.percentile(raw_l1, 96)), 1.0), 0.0, 1.25)
        s_peak = _sliding_max_1d(s_l1, 7)
        base_med = float(np.median(s_peak))
    else:
        y_200 = np.zeros((4, 0), dtype=np.float64)
        s_peak = np.zeros(0, dtype=np.float64)
        base_med = 0.0

    m400 = (phi.times_400 >= lo_s) & (phi.times_400 <= hi_s)
    ts_400 = phi.times_400[m400]
    dt_400 = float(ts_400[1] - ts_400[0]) if ts_400.shape[0] >= 2 else 0.0025
    y_400 = phi.hf_roll_density[m400].astype(np.float64)
    ssm_lags, ssm_c, ons_ac, fps_200 = _compute_ssm_and_onset_ac(phi, lo_s, hi_s)

    entry = ScopeAcousticCache(
        ts_200=ts_200,
        dt_200=dt_200,
        y_200=y_200,
        s_peak_l1=s_peak,
        base_med_l1=base_med,
        ts_400=ts_400,
        dt_400=dt_400,
        y_400=y_400,
        ssm_lags=ssm_lags,
        ssm_contrast=ssm_c,
        ons_ac=ons_ac,
        fps_200=fps_200,
    )
    if len(_SCOPE_CACHE) >= 12:
        _SCOPE_CACHE.pop(next(iter(_SCOPE_CACHE)))
    _SCOPE_CACHE[key] = entry
    return entry
