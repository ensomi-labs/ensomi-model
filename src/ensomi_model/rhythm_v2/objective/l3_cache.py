# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Scope-sliced acoustic cache for `L3PhysObjective` and `DecoupledL1EBM` (zero downstream FFTs)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import weakref

import numpy as np

from ..contracts import PhiEvidence

_SIG_DEFAULT_S, _SIG_MIN_S, _SIG_MAX_S = 0.014, 0.005, 0.045
_SIG_CLIP_LO_S, _MATCHED_GAUSS_ALPHA, _EPS = 0.006, 0.80, 1e-8


def _sliding_max_1d(arr: np.ndarray, size: int) -> np.ndarray:
    n = arr.shape[0]
    if n == 0 or size <= 1:
        return arr.copy()
    w = min(n, max(1, int(size) | 1))
    padded = np.pad(arr, (w // 2, w // 2), mode="edge")
    return np.max(np.lib.stride_tricks.sliding_window_view(padded, w), axis=-1)[:n]


def _sliding_median_1d(arr: np.ndarray, size: int) -> np.ndarray:
    n = arr.shape[0]
    if n == 0 or size <= 1:
        return arr.copy()
    w = min(n if n % 2 == 1 else max(1, n - 1), max(1, int(size) | 1))
    if w <= 1:
        return arr.copy()
    padded = np.pad(arr, (w // 2, w // 2), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, w), axis=-1)[:n]


def boxcar_smooth_1d(arr: np.ndarray, size: int) -> np.ndarray:
    n = arr.shape[0]
    w = max(1, min(n, int(size))) if n > 0 else 1
    if n < 2 or w <= 1:
        return arr.astype(np.float64, copy=False)
    pad_l = w // 2
    padded = np.pad(arr.astype(np.float64, copy=False), (pad_l, w - 1 - pad_l), mode="edge")
    csum = np.empty(padded.shape[0] + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(padded, out=csum[1:])
    return (csum[w : w + n] - csum[:n]) / float(w)


def _compute_ssm_and_onset_ac(
    phi: PhiEvidence, lo_s: float, hi_s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute baseline-subtracted 50 Hz cosine SSM lag curve and 200 Hz onset ACF via strided BLAS."""
    m200_raw = (phi.times_200 >= lo_s) & (phi.times_200 <= hi_s)
    t200_raw = phi.times_200[m200_raw]
    act_lo_s, act_hi_s = lo_s, hi_s
    if t200_raw.shape[0] >= 80:
        active_idx = np.where(boxcar_smooth_1d(phi.pulse_active[m200_raw], 100) >= 0.48)[0]
        if active_idx.shape[0] >= 60:
            act_lo_s, act_hi_s = float(t200_raw[int(active_idx[0])]), float(t200_raw[int(active_idx[-1])])

    pad_s = 0.1
    m50 = (phi.times_50 >= act_lo_s - pad_s) & (phi.times_50 <= act_hi_s + pad_s)
    if int(np.sum(m50)) < 16:
        m50 = (phi.times_50 >= lo_s - 2.0 * pad_s) & (phi.times_50 <= hi_s + 2.0 * pad_s)
    z50, t50 = phi.sim_embed_50[m50].astype(np.float64), phi.times_50[m50]
    fps_50 = (1.0 / float(t50[1] - t50[0])) if t50.shape[0] >= 2 else 50.0

    if z50.shape[0] >= 16:
        zc = z50 - np.mean(z50, axis=0, keepdims=True)
        zc = zc / (np.linalg.norm(zc, axis=1, keepdims=True) + _EPS)
        n_50 = zc.shape[0]
        max_lag = min(n_50 - 6, int(round(5.6 * fps_50)))
        ssm_lags = np.arange(1, max(2, max_lag + 1), dtype=np.float64) / fps_50
        k_lags = int(ssm_lags.shape[0])
        zp = np.vstack([zc, np.zeros((k_lags, zc.shape[1]), dtype=np.float64)])
        sw_z = np.lib.stride_tricks.sliding_window_view(zp, k_lags, axis=0)[1 : n_50 + 1]
        vals = np.einsum("td,tdl->l", zc, sw_z) / np.arange(n_50 - 1, n_50 - 1 - k_lags, -1, dtype=np.float64)
        ssm_contrast = vals - _sliding_median_1d(vals, 25)
    else:
        ssm_lags = np.arange(1, 3, dtype=np.float64) / 50.0
        ssm_contrast = np.zeros(2, dtype=np.float64)

    m200 = (phi.times_200 >= act_lo_s - 0.5 * pad_s) & (phi.times_200 <= act_hi_s + 0.5 * pad_s)
    if int(np.sum(m200)) < 24:
        m200 = (phi.times_200 >= lo_s - pad_s) & (phi.times_200 <= hi_s + pad_s)
    t200 = phi.times_200[m200]
    fps_200 = (1.0 / float(t200[1] - t200[0])) if t200.shape[0] >= 2 else 200.0
    sig = (
        phi.pulse_attack[m200].astype(np.float64)
        + 0.65 * phi.accent_sec[m200].astype(np.float64)
        + 0.45 * phi.tatum_fine[m200].astype(np.float64)
    )
    if sig.shape[0] >= 24:
        sc = sig - float(np.mean(sig))
        n_c = sc.shape[0]
        max_ac = min(n_c, int(round(6.0 * fps_200)) + 16)
        ac = np.correlate(np.pad(sc, (0, max_ac - 1)), sc, mode="valid")[:max_ac]
        ov = np.arange(n_c, n_c - max_ac, -1, dtype=np.float64) / float(n_c)
        ons_ac = (ac / (ac[0] + _EPS)) / np.maximum(ov, 0.25)
    else:
        ons_ac = np.zeros(8, dtype=np.float64)
    return ssm_lags, ssm_contrast, ons_ac, fps_200


@dataclass(frozen=True)
class ScopeAcousticCache:
    """Precomputed scope-sliced acoustic arrays (pure function of `PhiEvidence` and `(lo_us, hi_us)`)."""

    ts_200: np.ndarray
    dt_200: float
    y_200: np.ndarray
    sigma_200: np.ndarray
    s_peak_l1: np.ndarray
    base_med_l1: float
    ts_400: np.ndarray
    dt_400: float
    y_400: np.ndarray
    ssm_lags: np.ndarray
    ssm_contrast: np.ndarray
    ons_ac: np.ndarray
    fps_200: float


_SCOPE_CACHE: dict[tuple[int, ...], tuple[weakref.ReferenceType[PhiEvidence], tuple[float, ...], ScopeAcousticCache]] = {}


def _compute_sigma_matched_l1_peak(y_200: np.ndarray, sigma_200: np.ndarray, dt_200: float) -> tuple[np.ndarray, float]:
    """Compute tempo- and width-invariant L1 beat quality via localized Gaussian matched readout."""
    raw_l1 = np.maximum(y_200[0], 0.75 * np.maximum(y_200[1], y_200[2]))
    n = raw_l1.shape[0]
    if n < 2:
        return np.zeros(n, dtype=np.float64), 0.0
    sig_f = np.nan_to_num(np.asarray(sigma_200, dtype=np.float64), nan=_SIG_DEFAULT_S, posinf=_SIG_MAX_S, neginf=_SIG_CLIP_LO_S)
    sig_clamped = np.clip(sig_f if sig_f.shape == (n,) else np.full(n, _SIG_DEFAULT_S), _SIG_CLIP_LO_S, _SIG_MAX_S)
    dt_safe = max(float(dt_200), 1e-4)
    sig_k = np.maximum(_MATCHED_GAUSS_ALPHA * sig_clamped, max(0.9 * dt_safe, 0.0045))
    max_r = min(22, max(2, int(math.ceil(2.6 * float(np.max(sig_k)) / dt_safe))))
    mass = raw_l1.copy()
    w_k = np.exp((dt_safe * dt_safe) * (-0.5 / (sig_k * sig_k)))
    step_w = w_k * w_k
    mult_w = w_k * step_w
    for k in range(1, max_r + 1):
        mass[k:] += raw_l1[:-k] * w_k[k:]
        mass[:-k] += raw_l1[k:] * w_k[:-k]
        if k < max_r:
            w_k = w_k * mult_w
            mult_w = mult_w * step_w
    mass *= dt_safe * np.sqrt(1.0 + (sig_clamped / sig_k) ** 2)
    pks = mass[(mass >= _sliding_max_1d(mass, 31) - _EPS) & (mass > 0.12)]
    scale = max(float(np.percentile(pks, 85)) if pks.size >= 3 else float(np.max(mass)), 0.25)
    s_l1 = np.clip(mass / scale, 0.0, 1.25)
    return s_l1, float(np.median(s_l1))


def _safe_scalar(arr: Any, idx: int, default: float = 0.0) -> float:
    if arr is None:
        return default
    a = np.asarray(arr)
    if a.size == 0:
        return default
    v = float(a[idx])
    return v if math.isfinite(v) else default


def _phi_cache_fingerprint(phi: PhiEvidence) -> tuple[float, ...]:
    pa, sig, act = phi.pulse_attack, phi.sigma_pcenter, phi.pulse_active
    return (
        _safe_scalar(phi.times_200, 0),
        _safe_scalar(pa, 0),
        _safe_scalar(pa, pa.size // 2 if pa is not None and pa.size else 0),
        _safe_scalar(pa, -1),
        _safe_scalar(sig, 0, _SIG_DEFAULT_S),
        _safe_scalar(sig, -1, _SIG_DEFAULT_S),
        _safe_scalar(act, act.size // 2 if act is not None and act.size else 0),
    )


def get_scope_cache(phi: PhiEvidence, lo_us: int, hi_us: int) -> ScopeAcousticCache:
    key = (
        id(phi), id(phi.times_200), id(phi.pulse_attack), id(phi.accent_heavy), id(phi.accent_sec),
        id(phi.tatum_fine), id(phi.sigma_pcenter), id(phi.pulse_active), id(phi.hf_roll_density),
        id(phi.sim_embed_50), int(phi.times_200.shape[0]), int(lo_us), int(hi_us),
    )
    fp = _phi_cache_fingerprint(phi)
    cached = _SCOPE_CACHE.get(key)
    if cached is not None:
        phi_ref, cached_fp, cached_entry = cached
        if phi_ref() is phi and cached_fp == fp:
            return cached_entry
        _SCOPE_CACHE.pop(key, None)

    lo_s, hi_s = lo_us * 1e-6, hi_us * 1e-6
    m200 = (phi.times_200 >= lo_s) & (phi.times_200 <= hi_s)
    ts_200 = phi.times_200[m200]
    dt_200 = float(ts_200[1] - ts_200[0]) if ts_200.shape[0] >= 2 else (1.0 / 200.0)
    if ts_200.shape[0] >= 2:
        y_200 = np.vstack([phi.pulse_attack[m200], phi.accent_heavy[m200], phi.accent_sec[m200], phi.tatum_fine[m200]]).astype(np.float64)
        raw_sig = phi.sigma_pcenter
        if raw_sig is not None and np.asarray(raw_sig).shape == phi.times_200.shape:
            sig_clean = np.nan_to_num(np.asarray(raw_sig, dtype=np.float64)[m200], nan=_SIG_DEFAULT_S, posinf=_SIG_MAX_S, neginf=_SIG_MIN_S)
            sigma_200 = np.clip(sig_clean, _SIG_MIN_S, _SIG_MAX_S)
        else:
            sigma_200 = np.full(ts_200.shape[0], _SIG_DEFAULT_S, dtype=np.float64)
        s_peak, base_med = _compute_sigma_matched_l1_peak(y_200, sigma_200, dt_200)
    else:
        y_200 = np.zeros((4, 0), dtype=np.float64)
        sigma_200 = s_peak = np.zeros(0, dtype=np.float64)
        base_med = 0.0

    m400 = (phi.times_400 >= lo_s) & (phi.times_400 <= hi_s)
    ts_400 = phi.times_400[m400]
    dt_400 = float(ts_400[1] - ts_400[0]) if ts_400.shape[0] >= 2 else (1.0 / 400.0)
    y_400 = phi.hf_roll_density[m400].astype(np.float64)
    ssm_lags, ssm_c, ons_ac, fps_200 = _compute_ssm_and_onset_ac(phi, lo_s, hi_s)
    entry = ScopeAcousticCache(ts_200, dt_200, y_200, sigma_200, s_peak, base_med, ts_400, dt_400, y_400, ssm_lags, ssm_c, ons_ac, fps_200)
    if len(_SCOPE_CACHE) >= 12:
        _SCOPE_CACHE.pop(next(iter(_SCOPE_CACHE)))
    _SCOPE_CACHE[key] = (weakref.ref(phi), fp, entry)
    return entry
