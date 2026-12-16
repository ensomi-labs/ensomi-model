# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Phase A deterministic multi-rate acoustic grounding front-end (Phi_0-v2).

Produces an immutable, validated `PhiEvidence` bundle directly from in-memory
mono or stereo PCM audio with zero disk/cache side effects:
- 200 Hz uncensored 4-stream onset densities (`pulse_attack`, `accent_heavy`,
  `accent_sec`, `tatum_fine`), dispersion-lag tracker (`disp_lag_s`),
  continuous `pulse_active` posterior, and `sigma_pcenter` uncertainty.
- 400 Hz >2.5 kHz SNR-gated `hf_roll_density` + zero-phase >2.5 kHz mono
  `hf_retrig_wav` for sub-tatum retrigger coherence (`cPrev`).
- 50 Hz 32-dim L2-normalized log-Mel + Chroma `sim_embed_50` and multi-scale
  checkerboard `bar_novelty_50`.
- Full-rate 30-180 Hz `sub_wav_44k` and 2 kHz `env_2khz` alignment caches.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import fft as sp_fft, ndimage, signal

from ..contracts import PhiEvidence


def _to_mono_float32(audio_pcm: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio_pcm)
    if arr.ndim == 1:
        mono = arr.astype(np.float32, copy=False)
    elif arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ValueError("audio_pcm must have at least 1 channel")
        if arr.shape[1] == 1:
            mono = arr[:, 0].astype(np.float32, copy=False)
        else:
            mono = np.float32(0.5) * (arr[:, 0].astype(np.float32) + arr[:, 1].astype(np.float32))
    else:
        raise ValueError(f"audio_pcm must be 1D or 2D, got shape {arr.shape}")
    if mono.size == 0:
        raise ValueError("audio_pcm must be non-empty")
    if not bool(np.all(np.isfinite(mono))):
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _fast_running_median(arr: np.ndarray, win_frames: int, decimate: int = 8) -> np.ndarray:
    """Fast O(N / decimate) running median baseline with linear interpolation."""
    n = arr.shape[0]
    if n <= 4 or win_frames <= 1:
        return np.zeros_like(arr)
    step = max(1, min(decimate, n // 4))
    if step == 1:
        sz = max(3, int(win_frames) | 1)
        return ndimage.median_filter(arr, size=min(sz, n if n % 2 == 1 else max(1, n - 1)))
    sub = arr[::step]
    sub_win = max(3, int(round(win_frames / float(step))) | 1)
    sub_med = ndimage.median_filter(sub, size=sub_win)
    x_sub = np.arange(0, n, step, dtype=np.float64)[: sub_med.shape[0]]
    return np.interp(np.arange(n, dtype=np.float64), x_sub, sub_med)


def _build_band_matrix(freqs: np.ndarray, f_lo: float, f_hi: float, n_bands: int) -> np.ndarray:
    edges = np.geomspace(max(10.0, f_lo), max(f_lo + 10.0, f_hi), n_bands + 1)
    mat = np.zeros((n_bands, freqs.shape[0]), dtype=np.float32)
    for bi in range(n_bands):
        mask = (freqs >= edges[bi]) & (freqs < edges[bi + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            mat[bi, mask] = 1.0 / float(cnt)
        else:
            nearest = int(np.argmin(np.abs(freqs - 0.5 * (edges[bi] + edges[bi + 1]))))
            mat[bi, nearest] = 1.0
    return mat


def _build_chroma_matrix(freqs: np.ndarray, f_lo: float = 65.0, f_hi: float = 2400.0) -> np.ndarray:
    mat = np.zeros((12, freqs.shape[0]), dtype=np.float32)
    valid = (freqs >= f_lo) & (freqs <= min(f_hi, float(np.max(freqs))))
    if not bool(np.any(valid)):
        return mat
    idx_valid = np.where(valid)[0]
    midi = 69.0 + 12.0 * np.log2(np.maximum(freqs[valid], 1.0) / 440.0)
    for ci in range(12):
        diff = ((midi - float(ci) + 6.0) % 12.0) - 6.0
        w = np.exp(-0.5 * (diff / 0.42) ** 2)
        mat[ci, idx_valid] = w.astype(np.float32)
    row_sums = np.sum(mat, axis=1, keepdims=True)
    mat /= np.maximum(row_sums, np.float32(1e-8))
    return mat


def _extract_sub_wav_fast(mono32: np.ndarray, sr: int) -> np.ndarray:
    """Zero-phase 30-180 Hz bandpass via multirate decimation + exact linear reconstruction."""
    n = mono32.shape[0]
    if n < 32:
        return np.zeros(n, dtype=np.float32)
    decim = max(1, int(sr // 5500))
    if decim <= 1 or n < decim * 40:
        nyq = 0.5 * float(sr)
        lo = max(1e-4, min(0.80, 30.0 / nyq))
        hi = max(lo + 1e-3, min(0.92, 180.0 / nyq))
        sos = signal.butter(4, [lo, hi], btype="bandpass", output="sos")
        pad = min(n - 1, 3 * (2 * sos.shape[0] + 1))
        out = signal.sosfiltfilt(sos, mono32.astype(np.float64), padlen=pad) if pad >= 4 else signal.sosfilt(sos, mono32.astype(np.float64))
        return np.ascontiguousarray(out, dtype=np.float32)

    n_blk = n // decim
    sub_sr = float(sr) / float(decim)
    nyq_sub = 0.5 * sub_sr
    x_dec = np.mean(mono32[: n_blk * decim].reshape(n_blk, decim), axis=1, dtype=np.float64)
    sos = signal.butter(4, [30.0 / nyq_sub, min(0.85, 180.0 / nyq_sub)], btype="bandpass", output="sos")
    pad = min(n_blk - 1, 3 * (2 * sos.shape[0] + 1))
    y_dec = signal.sosfiltfilt(sos, x_dec, padlen=pad).astype(np.float32)

    # Vectorized linear upsampling across decimated intervals (< 0.05 dB error below 180 Hz)
    y_next = np.empty_like(y_dec)
    y_next[:-1] = y_dec[1:]
    y_next[-1] = y_dec[-1]
    alphas = (np.arange(decim, dtype=np.float32) / float(decim))[None, :]
    up = (y_dec[:, None] * (np.float32(1.0) - alphas) + y_next[:, None] * alphas).reshape(-1)
    if up.shape[0] == n:
        return np.ascontiguousarray(up, dtype=np.float32)
    out_full = np.empty(n, dtype=np.float32)
    out_full[: up.shape[0]] = up
    out_full[up.shape[0] :] = y_dec[-1]
    return out_full


def _extract_hf_wav_fast(mono32: np.ndarray, sr: int) -> np.ndarray:
    """Zero-phase >2.5 kHz high-pass mono waveform (single float32 biquad forward-backward)."""
    n = mono32.shape[0]
    nyq = 0.5 * float(sr)
    cutoff = 2500.0 / nyq
    if n < 32 or cutoff <= 0.01 or cutoff >= 0.95:
        return np.zeros(n, dtype=np.float32)
    sos = signal.butter(2, cutoff, btype="highpass", output="sos").astype(np.float32)
    pad = min(n - 1, 18)
    if pad < 4:
        return np.ascontiguousarray(signal.sosfilt(sos, mono32), dtype=np.float32)
    return np.ascontiguousarray(signal.sosfiltfilt(sos, mono32, padlen=pad), dtype=np.float32)


def _extract_env_2khz(mono32: np.ndarray, sr: int) -> np.ndarray:
    hop_e = max(1, int(round(float(sr) / 2000.0)))
    n_tot = mono32.shape[0]
    n_blk = max(1, (n_tot + hop_e - 1) // hop_e)
    padded_len = n_blk * hop_e
    if padded_len > n_tot:
        buf = np.zeros(padded_len, dtype=np.float32)
        buf[:n_tot] = mono32
    else:
        buf = mono32[:padded_len]
    blocks = buf.reshape(n_blk, hop_e)
    env = np.sqrt(np.mean(blocks * blocks, axis=1) + np.float32(1e-12))
    return np.ascontiguousarray(env, dtype=np.float32)


def _sliding_rms_stream(wav: np.ndarray, sr: int, fps: float, win_s: float, start_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Ultra-fast O(N) float32 block-overlapped RMS envelope (zero float64 sample copy)."""
    hop = max(1, int(round(float(sr) / fps)))
    n_wav = wav.shape[0]
    n_blk = n_wav // hop
    if n_blk < 2:
        w64 = wav.astype(np.float64)
        rms = np.array([float(np.sqrt(np.mean(w64 * w64) + 1e-12))], dtype=np.float64)
        times = np.array([start_s + 0.5 * n_wav / float(sr)], dtype=np.float64)
        return times, rms

    trimmed = wav[: n_blk * hop].reshape(n_blk, hop)
    blk_sq = np.mean(trimmed * trimmed, axis=1, dtype=np.float64)
    k_ov = max(1, int(round(win_s * fps)))
    if k_ov > 1 and n_blk >= k_ov:
        blk_sq = ndimage.uniform_filter1d(blk_sq, size=k_ov, mode="nearest")
    rms = np.sqrt(np.maximum(blk_sq, 0.0) + 1e-12)
    times = start_s + (np.arange(n_blk, dtype=np.float64) + 0.5) * (float(hop) / float(sr))
    return times, rms


def _extract_400hz_roll_stream(hf_wav: np.ndarray, sr: int, start_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute 400 Hz >2.5 kHz SNR-gated onset impulse density."""
    fps_400 = 400.0
    times, rms = _sliding_rms_stream(hf_wav, sr, fps_400, 0.005, start_s)
    hf_log = np.log(rms + 2.5e-3)
    hf_diff = np.maximum(0.0, np.diff(hf_log, prepend=hf_log[0]))
    hf_med = _fast_running_median(hf_diff, int(round(0.25 * fps_400)), decimate=8)
    p97 = max(float(np.percentile(hf_diff, 97)), 0.075)
    hf_flux = np.clip((hf_diff - 1.15 * hf_med) / (p97 + 1e-6), 0.0, 2.5)

    hf_db = 20.0 * np.log10(rms + 1e-9)
    peak_db = float(np.percentile(hf_db, 99)) if hf_db.size > 0 else -60.0
    snr_floor_db = max(-44.0, peak_db - 26.0)
    snr_gate = 1.0 / (1.0 + np.exp(-np.clip((hf_db - snr_floor_db) / 3.0, -30.0, 30.0)))
    gated_flux = hf_flux * snr_gate

    sigma_400 = 0.0040
    gain = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_400)
    exc = np.clip(np.maximum(0.0, gated_flux - 0.14) / 0.86, 0.0, 2.2)
    density = (gain * (exc**1.25)).astype(np.float32)
    return times, np.ascontiguousarray(density, dtype=np.float32)


def _chunked_stft_projection_f32(
    mono32: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
    proj_mat: np.ndarray,
    start_s: float,
    max_hz: float = 12500.0,
    chunk_frames: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-phase chunked float32 STFT projecting directly onto `proj_mat` (K, F_sub) with tiny RAM."""
    pad = n_fft // 2
    n_sig = mono32.shape[0]
    n_padded = n_sig + 2 * pad
    rem = (n_padded - n_fft) % hop
    pad_right = pad + ((hop - rem) % hop)
    n_frames = max(1, 1 + (n_sig + pad + pad_right - n_fft) // hop)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    max_bin = min(freqs.shape[0], int(np.searchsorted(freqs, max_hz)) + 2)
    proj_sub = np.ascontiguousarray(proj_mat[:, :max_bin].T, dtype=np.float32)  # (max_bin, K)

    win = signal.get_window("hann", n_fft, fftbins=True).astype(np.float32)
    x = np.pad(mono32, (pad, pad_right), mode="constant")

    n_proj = proj_mat.shape[0]
    projected = np.empty((n_frames, n_proj), dtype=np.float32)
    rms_frames = np.empty(n_frames, dtype=np.float32)
    scale_mag = np.float32(0.5)

    for f0 in range(0, n_frames, chunk_frames):
        f1 = min(n_frames, f0 + chunk_frames)
        s0 = f0 * hop
        s1 = (f1 - 1) * hop + n_fft
        frames = np.lib.stride_tricks.sliding_window_view(x[s0:s1], n_fft)[::hop]
        windowed = np.ascontiguousarray(frames * win[None, :], dtype=np.float32)
        spec = sp_fft.rfft(windowed, n=n_fft, axis=1, workers=4)[:, :max_bin]
        mag = np.abs(spec) * scale_mag
        projected[f0:f1] = mag @ proj_sub
        rms_frames[f0:f1] = np.sqrt(np.mean(mag * mag, axis=1) + np.float32(1e-12))

    times = start_s + (np.arange(n_frames, dtype=np.float64) * float(hop)) / float(sr)
    return times, projected, rms_frames


def _compute_checkerboard_novelty_50(embed_50: np.ndarray, fps_50: float = 50.0) -> np.ndarray:
    """O(T * D) multi-scale past-vs-future cosine novelty along 50 Hz L2-normalized embeddings."""
    t_len, dim = embed_50.shape
    if t_len < 6:
        return np.zeros(t_len, dtype=np.float32)

    csum = np.zeros((t_len + 1, dim), dtype=np.float64)
    np.cumsum(embed_50.astype(np.float64), axis=0, out=csum[1:])
    idx = np.arange(t_len, dtype=np.int64)

    nov_acc = np.zeros(t_len, dtype=np.float64)
    for win_s, weight in ((0.40, 0.35), (1.20, 0.65)):
        w = max(2, min(t_len // 2, int(round(win_s * fps_50))))
        p0 = np.maximum(0, idx - w)
        f1 = np.minimum(t_len, idx + w)
        cnt_p = np.maximum(1, idx - p0)[:, None].astype(np.float64)
        cnt_f = np.maximum(1, f1 - idx)[:, None].astype(np.float64)
        mu_p = (csum[idx] - csum[p0]) / cnt_p
        mu_f = (csum[f1] - csum[idx]) / cnt_f

        np_norm = np.linalg.norm(mu_p, axis=1, keepdims=True) + 1e-8
        nf_norm = np.linalg.norm(mu_f, axis=1, keepdims=True) + 1e-8
        dist = np.maximum(0.0, 1.0 - np.sum((mu_p / np_norm) * (mu_f / nf_norm), axis=1))
        dist[:w] *= np.linspace(0.0, 1.0, min(w, t_len))
        if w < t_len:
            dist[-w:] *= np.linspace(1.0, 0.0, w)
        nov_acc += weight * dist

    nov_sm = ndimage.gaussian_filter1d(nov_acc, sigma=1.5)
    med = _fast_running_median(nov_sm, int(round(4.0 * fps_50)), decimate=4)
    nov_exc = np.maximum(0.0, nov_sm - 0.75 * med)
    p98 = float(np.percentile(nov_exc, 98)) if nov_exc.size > 0 else 1.0
    return np.ascontiguousarray(np.clip(nov_exc / max(p98, 1e-4), 0.0, 1.0), dtype=np.float32)


def _pool_200_to_50_structural(
    times_200: np.ndarray,
    mel_chr_200: np.ndarray,
    rms_200: np.ndarray,
    fps_200: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool 200 Hz (20 Mel + 12 Chroma) projections 4:1 into 50 Hz structural embeddings."""
    n_200 = times_200.shape[0]
    step = 4
    n_50 = max(1, (n_200 + step - 1) // step)
    pad_len = n_50 * step
    if pad_len > n_200:
        mc_pad = np.empty((pad_len, mel_chr_200.shape[1]), dtype=np.float32)
        mc_pad[:n_200] = mel_chr_200
        mc_pad[n_200:] = mel_chr_200[-1:]
        r_pad = np.empty(pad_len, dtype=np.float32)
        r_pad[:n_200] = rms_200
        r_pad[n_200:] = rms_200[-1]
    else:
        mc_pad = mel_chr_200[:pad_len]
        r_pad = rms_200[:pad_len]

    raw_50 = np.mean(mc_pad.reshape(n_50, step, mel_chr_200.shape[1]), axis=1)
    rms_50 = np.mean(r_pad.reshape(n_50, step), axis=1)
    dt_200 = (1.0 / fps_200) if n_200 < 2 else float(times_200[1] - times_200[0])
    times_50 = float(times_200[0]) + (np.arange(n_50, dtype=np.float64) * float(step) + 1.5) * dt_200
    if n_50 >= 2 and times_50[-1] > float(times_200[-1]):
        times_50 = float(times_200[0]) + np.arange(n_50, dtype=np.float64) * (float(step) * dt_200)

    feat = np.log1p(raw_50).astype(np.float64)
    feat[:, 20:] *= 1.40
    rms_db = 20.0 * np.log10(rms_50.astype(np.float64) + 1e-9)
    peak_db = float(np.percentile(rms_db, 95)) if rms_db.size > 0 else -60.0
    act = rms_db > (peak_db - 24.0)
    center = np.mean(feat[act], axis=0, keepdims=True) if int(np.sum(act)) >= 8 else np.mean(feat, axis=0, keepdims=True)
    feat -= center
    norms = np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8
    sim_embed_50 = np.ascontiguousarray((feat / norms).astype(np.float32))
    bar_novelty_50 = _compute_checkerboard_novelty_50(sim_embed_50, fps_50=fps_200 / float(step))
    return times_50, sim_embed_50, bar_novelty_50


def _detect_dispersion_lag_200(
    raw_high: np.ndarray,
    raw_sub: np.ndarray,
    fps_200: float,
) -> np.ndarray:
    """Detect local high-to-low group delay in [25, 115] ms from high vs sub onset envelopes."""
    n_200 = raw_high.shape[0]
    disp_lag_s = np.zeros(n_200, dtype=np.float32)
    win_f = int(round(2.5 * fps_200))
    hop_f = int(round(0.5 * fps_200))
    max_lag_f = int(round(0.115 * fps_200))
    min_disp_f = int(round(0.025 * fps_200))
    if n_200 < max_lag_f + 24:
        return disp_lag_s

    lag_accum = np.zeros(n_200, dtype=np.float64)
    w_accum = np.zeros(n_200, dtype=np.float64)

    for st in range(0, max(1, n_200 - win_f // 2), hop_f):
        en = min(n_200, st + win_f)
        if en - st < max_lag_f + 20:
            continue
        xh = raw_high[st:en] - float(np.mean(raw_high[st:en]))
        xl = raw_sub[st:en] - float(np.mean(raw_sub[st:en]))
        nh = float(np.linalg.norm(xh))
        nl = float(np.linalg.norm(xl))
        if nh < 1e-6 or nl < 1e-6:
            continue
        n_fft = 1 << (2 * (en - st) - 1).bit_length()
        cc = np.fft.irfft(np.conj(np.fft.rfft(xh, n=n_fft)) * np.fft.rfft(xl, n=n_fft), n=n_fft)[: max_lag_f + 1]
        corrs = cc / (nh * nl)
        best_d = int(np.argmax(corrs))
        c_zero = float(np.max(corrs[:min_disp_f]))
        c_best = float(corrs[best_d])
        if best_d >= min_disp_f and c_best >= 0.32 and c_best >= c_zero + 0.10:
            lag_accum[st:en] += float(best_d) / fps_200
            w_accum[st:en] += 1.0

    active = w_accum > 0.0
    disp_lag_s[active] = (lag_accum[active] / w_accum[active]).astype(np.float32)
    return disp_lag_s


def _suppress_dispersed_sub_bloom(
    s_sub: np.ndarray,
    s_high: np.ndarray,
    disp_lag_s: np.ndarray,
    fps_200: float,
) -> np.ndarray:
    active = disp_lag_s >= 0.024
    if not bool(np.any(active)):
        return s_sub
    med_lag_f = int(round(float(np.median(disp_lag_s[active])) * fps_200))
    if med_lag_f < int(round(0.024 * fps_200)) or med_lag_f >= s_sub.shape[0]:
        return s_sub
    shifted_hi = np.zeros_like(s_high)
    shifted_hi[med_lag_f:] = s_high[:-med_lag_f]
    bloom_env = ndimage.maximum_filter1d(shifted_hi, size=max(3, int(round(0.035 * fps_200))))
    atten = np.clip(1.0 - 0.90 * np.clip(bloom_env / 0.26, 0.0, 1.0), 0.10, 1.0)
    return np.where(active, s_sub * atten, s_sub)


def _calibrate_200hz_activation(raw: np.ndarray, fps_200: float, smooth_sigma_s: float) -> np.ndarray:
    med = _fast_running_median(raw, int(round(0.28 * fps_200)), decimate=8)
    exc = np.maximum(0.0, raw - 0.85 * med)
    sig_f = max(0.5, smooth_sigma_s * fps_200)
    sm = ndimage.gaussian_filter1d(exc, sigma=sig_f)
    pos = sm[sm > 1e-7]
    scale = float(np.percentile(pos, 96)) if pos.size >= 16 else float(np.max(sm) + 1e-6)
    return np.clip(sm / max(scale, 1e-5), 0.0, 2.0)


def _to_poisson_density(act: np.ndarray, fps_200: float, floor_thr: float, sigma_s: float) -> np.ndarray:
    med = _fast_running_median(act, int(round(0.22 * fps_200)), decimate=8)
    exc = np.maximum(0.0, act - np.maximum(floor_thr, 0.88 * med)) / max(1e-6, 1.0 - floor_thr)
    gain = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_s)
    return (gain * (np.clip(exc, 0.0, 1.85) ** 1.30)).astype(np.float32)


def _compute_hann_acf_periodicity_50(c50: np.ndarray, fps_c: float) -> np.ndarray:
    """Biased Hann-windowed 2.8 s local periodicity contrast with harmonic 2L support (zero boxcar leak)."""
    n50 = c50.shape[0]
    w_acf = int(round(2.8 * fps_c))
    h_acf = max(1, int(round(0.35 * fps_c)))
    l_val0 = max(2, int(round(0.08 * fps_c)))
    min_l = max(l_val0 + 1, int(round(0.20 * fps_c)))
    max_l = max(min_l + 2, int(round(1.65 * fps_c)))
    per_50 = np.zeros(n50, dtype=np.float64)
    if n50 < min_l + 10:
        return per_50

    p_acc = np.zeros(n50, dtype=np.float64)
    w_acc = np.zeros(n50, dtype=np.float64)
    for st in range(0, max(1, n50 - w_acf // 2), h_acf):
        en = min(n50, st + w_acf)
        seg_len = en - st
        if seg_len <= min_l + 5:
            continue
        seg = c50[st:en]
        win = np.hanning(seg_len)
        w_sum = float(np.sum(win))
        if w_sum < 1e-6:
            continue
        mu = float(np.sum(seg * win) / w_sum)
        seg_w = (seg - mu) * win
        e0 = float(np.sum(seg_w * seg_w))
        w_ola = win * win
        if e0 > 1e-8:
            n_fft = 1 << (2 * seg_len - 1).bit_length()
            f_seg = np.fft.rfft(seg_w, n=n_fft)
            raw_ac = np.fft.irfft(f_seg * np.conj(f_seg), n=n_fft)[:seg_len]
            hi_l = min(max_l, seg_len - 3)
            # Biased Hann ACF prevents large-lag variance inflation on pink noise, shimmer, and speech
            acf = np.clip(raw_ac[: hi_l + 1] / max(float(raw_ac[0]), 1e-9), -1.0, 1.0)
            run_min = np.maximum(0.0, np.minimum.accumulate(acf[l_val0:]))
            contrast = np.maximum(0.0, acf[min_l : hi_l + 1] - run_min[min_l - l_val0 : hi_l + 1 - l_val0])
            med_c = float(np.median(contrast)) if contrast.size > 0 else 0.0
            pk = float(np.max(contrast) - 0.5 * med_c) if contrast.size > 0 else 0.0
            best_lag = min_l + (int(np.argmax(contrast)) if contrast.size > 0 else 0)
            if 2 * best_lag <= hi_l:
                c2_sl = contrast[max(0, 2 * best_lag - min_l - 2) : min(len(contrast), 2 * best_lag - min_l + 3)]
                pk = 0.65 * pk + 0.35 * (float(np.max(c2_sl)) if c2_sl.size > 0 else 0.0)
            c_seg = seg[seg_len // 4 : max(seg_len // 4 + 2, (3 * seg_len) // 4)]
            mod_str = float(np.percentile(c_seg, 95) - np.percentile(c_seg, 50))
            mod_gate = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (mod_str - 0.16) / 0.05))))
            p_acc[st:en] += w_ola * (max(0.0, min(1.0, pk)) * mod_gate)
        w_acc[st:en] += w_ola

    valid_p = w_acc > 1e-8
    per_50[valid_p] = p_acc[valid_p] / w_acc[valid_p]
    return per_50


def _estimate_pulse_active_and_sigma(
    s_sub_corr: np.ndarray,
    s_lowmid: np.ndarray,
    s_mid: np.ndarray,
    s_high: np.ndarray,
    s_chroma: np.ndarray,
    raw_proj: np.ndarray,
    disp_lag_s: np.ndarray,
    rms_db_200: np.ndarray,
    abs_floor_200: np.ndarray,
    fps_200: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate dual-channel pulse_active in [0, 1] and attack-calibrated sigma_pcenter in [0.008, 0.038]."""
    n_200 = s_mid.shape[0]
    win_db = max(5, int(round(0.60 * fps_200)))
    sm_db = ndimage.uniform_filter1d(rms_db_200, size=win_db, mode="nearest")
    # Power-domain 0.60 s RMS prevents exact digital-zero gaps between dry drum hits from tripping the -44 dB floor
    rms_lin = 10.0 ** (np.clip(rms_db_200, -120.0, 40.0) / 20.0)
    sm_pwr_db = 10.0 * np.log10(np.maximum(ndimage.uniform_filter1d(rms_lin * rms_lin, size=win_db, mode="nearest"), 1e-18))
    abs_floor_gate = 1.0 / (1.0 + np.exp(-np.clip((sm_pwr_db - (-44.0)) / 3.5, -30.0, 30.0)))

    # Volume-invariant Weber-Fechner dB-mel periodicity envelope (detects quiet -30 dBFS periodic strings cleanly)
    db_mel = 20.0 * np.log10(np.maximum(raw_proj[:, :20].astype(np.float64), 1.5e-3))
    lm_sm = ndimage.gaussian_filter1d(db_mel, sigma=2.0, axis=0)
    lm_rise = np.zeros_like(lm_sm)
    if n_200 > 4:
        lm_rise[4:] = np.maximum(0.0, lm_sm[4:] - lm_sm[:-4])
    db_chroma = _compute_chroma_flux_200(raw_proj[:, 20:], abs_floor_200)
    per_env_200 = (np.mean(lm_rise, axis=1) / 4.0) * abs_floor_200 + 1.2 * db_chroma + 0.55 * s_sub_corr

    env_exc = np.maximum(0.0, per_env_200 - _fast_running_median(per_env_200, int(round(0.35 * fps_200)), decimate=4))
    loc_env = ndimage.uniform_filter1d(env_exc, size=max(5, int(round(0.45 * fps_200))), mode="nearest")
    loc_act = np.clip(loc_env / 0.05, 0.0, 1.0)

    sub_step = 4
    per_50 = _compute_hann_acf_periodicity_50(env_exc[::sub_step], fps_200 / float(sub_step))
    per_200 = np.interp(
        np.arange(n_200, dtype=np.float64),
        np.arange(0, n_200, sub_step, dtype=np.float64)[: per_50.shape[0]],
        per_50,
    ) * loc_act

    # Channel A: loud active musical groove (bridges Disperser/syncopated drops & sharp drop seams)
    peak_db = float(np.percentile(rms_db_200, 92)) if rms_db_200.size > 0 else -60.0
    db_rel = sm_db - peak_db
    db_gate = 1.0 / (1.0 + np.exp(-np.clip((db_rel + 14.5) / 2.8, -30.0, 30.0)))
    local_amp = 1.0 / (1.0 + np.exp(-np.clip((db_rel + 16.0) / 3.5, -30.0, 30.0)))
    comb = local_amp * np.maximum(
        np.maximum(s_sub_corr, s_lowmid),
        np.maximum(0.80 * s_mid, np.maximum(0.70 * s_high, 0.88 * s_chroma)),
    )
    win = max(5, int(round(1.2 * fps_200)))
    mean_c = ndimage.uniform_filter1d(comb, size=win, mode="nearest")
    smooth_max = ndimage.uniform_filter1d(
        ndimage.maximum_filter1d(comb, size=max(3, int(round(0.45 * fps_200)))),
        size=win,
        mode="nearest",
    )
    loud_score = 0.30 * mean_c + 0.25 * smooth_max + 0.55 * per_200
    loud_active = (db_gate * abs_floor_gate) / (1.0 + np.exp(-np.clip((loud_score - 0.25) / 0.055, -30.0, 30.0)))

    # Channel B: volume-invariant quiet periodicity (rescues -30 dBFS periodic strings without firing on shimmer/speech)
    quiet_active = abs_floor_gate / (1.0 + np.exp(-np.clip((per_200 - 0.235) / 0.028, -30.0, 30.0)))
    pulse_active = np.clip(np.maximum(loud_active, quiet_active), 0.005, 0.995).astype(np.float32)

    # Physical attack-slope ratio (5 ms / 30 ms rise across >=200 Hz bands) calibrates sigma_pcenter:
    # sharp drums/EDM/piano -> 13-14 ms (matching DSP smoothing floor); soft bowed strings/pads -> 21-28 ms; breaks -> 32 ms
    db_trans = db_mel[:, 6:]
    r1 = np.mean(np.maximum(0.0, np.diff(db_trans, axis=0, prepend=db_trans[:1])), axis=1)
    r6 = np.zeros(n_200, dtype=np.float64)
    if n_200 > 6:
        r6[6:] = np.mean(np.maximum(0.0, db_trans[6:] - db_trans[:-6]), axis=1)
    win_sig = max(5, int(round(0.80 * fps_200)))
    pk_win = max(3, int(round(0.45 * fps_200)))
    p1 = ndimage.uniform_filter1d(ndimage.maximum_filter1d(r1, size=pk_win), size=win_sig, mode="nearest")
    p6 = ndimage.uniform_filter1d(ndimage.maximum_filter1d(r6, size=pk_win), size=win_sig, mode="nearest")
    slope_ratio = p1 / np.maximum(p6, 1e-4)
    disp_pad = np.where(disp_lag_s >= 0.024, 0.0010, 0.0)
    sigma_active = np.clip(0.042 - 0.060 * np.clip(slope_ratio, 0.22, 0.48) + disp_pad, 0.0132, 0.030)
    sigma_s = np.clip(pulse_active * sigma_active + (1.0 - pulse_active) * 0.032, 0.009, 0.038).astype(np.float32)
    return pulse_active, sigma_s


def _compute_chroma_flux_200(raw_chroma_proj: np.ndarray, abs_floor_200: np.ndarray) -> np.ndarray:
    """Compute Weber-Fechner dB-floored harmonic cosine novelty at 200 Hz."""
    n_200 = raw_chroma_proj.shape[0]
    chr_200 = 20.0 * np.log10(np.maximum(raw_chroma_proj.T.astype(np.float64), 1.5e-3))
    chr_200 = ndimage.gaussian_filter1d(chr_200, sigma=1.5, axis=1)
    chr_rel = chr_200 - np.mean(chr_200, axis=0, keepdims=True)
    chr_norm = chr_rel / (np.linalg.norm(chr_rel, axis=0, keepdims=True) + 1e-8)
    raw_chroma = np.zeros(n_200, dtype=np.float64)
    if n_200 >= 7:
        raw_chroma[3:-3] = np.maximum(0.0, 1.0 - np.sum(chr_norm[:, :-6] * chr_norm[:, 6:], axis=0))
    return raw_chroma * abs_floor_200


def _extract_200_and_50hz_streams(
    mono32: np.ndarray,
    sub_wav_44k: np.ndarray,
    hf_retrig_wav: np.ndarray,
    sr: int,
    start_s: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Single-pass chunked float32 STFT producing all 200 Hz and 50 Hz streams."""
    hop_200 = max(1, int(round(float(sr) / 200.0)))
    actual_fps = float(sr) / float(hop_200)
    n_fft = max(256, 1 << int(round(math.log2(max(256.0, 1024.0 * float(sr) / 44100.0)))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    nyq_cap = min(11500.0, 0.48 * float(sr))
    mel_20 = _build_band_matrix(freqs, 40.0, nyq_cap, 20)
    chr_12 = _build_chroma_matrix(freqs, 65.0, min(2400.0, 0.48 * float(sr)))
    proj_all = np.vstack([mel_20, chr_12])  # (32, F): [20 log-mel bands (40..11500Hz), 12 chroma]

    times_200, raw_proj, rms_200 = _chunked_stft_projection_f32(
        mono32, sr, n_fft, hop_200, proj_all, start_s, max_hz=12000.0, chunk_frames=4096
    )
    times_50, sim_embed_50, bar_novelty_50 = _pool_200_to_50_structural(times_200, raw_proj, rms_200, actual_fps)

    n_200 = times_200.shape[0]
    rms_db_200 = 20.0 * np.log10(rms_200.astype(np.float64) + 1e-9)

    # SNR-preserving log1p mel onset flux (prevents -36 dB reverb/noise floor from swamping 0 dB drums)
    abs_floor_200 = 1.0 / (1.0 + np.exp(-np.clip((rms_db_200 - (-44.0)) / 3.5, -30.0, 30.0)))
    log_mel = np.log1p(np.float32(28.0) * raw_proj[:, :20]).astype(np.float64)
    d1 = np.maximum(0.0, np.diff(log_mel, axis=0, prepend=log_mel[:1]))
    d2 = np.zeros_like(d1)
    if n_200 > 2:
        d2[2:] = 0.45 * np.maximum(0.0, log_mel[2:] - log_mel[:-2])
    mel_flux = np.maximum(d1, d2) * abs_floor_200[:, None]

    # 20 log-spaced bands from 40..11500 Hz: [4:9] ~ 125..530 Hz, [9:15] ~ 530..2900 Hz, [15:20] ~ 2900..11500 Hz
    raw_lowmid = np.mean(mel_flux[:, 4:9], axis=1)
    raw_mid = np.mean(mel_flux[:, 9:15], axis=1)
    raw_high_stft = np.mean(mel_flux[:, 15:20], axis=1)

    t_sub, rms_sub = _sliding_rms_stream(sub_wav_44k, sr, actual_fps, 0.018, start_s)
    t_hf, rms_hf = _sliding_rms_stream(hf_retrig_wav, sr, actual_fps, 0.006, start_s)
    env_sub = np.interp(times_200, t_sub, rms_sub)
    env_hf = np.interp(times_200, t_hf, rms_hf)

    # Power-weighted sub-bass attack slope tracks true sub energy arrival (immune to -60 dB chirp pre-ringing!)
    sub_scale = max(float(np.percentile(env_sub, 98)), 1e-4)
    hf_scale = max(float(np.percentile(env_hf, 98)), 1e-4)
    norm_sub = env_sub / sub_scale
    norm_hf = env_hf / hf_scale
    raw_sub = np.zeros(n_200, dtype=np.float64)
    raw_high_td = np.zeros(n_200, dtype=np.float64)
    if n_200 > 3:
        raw_sub[2:] = np.maximum(0.0, norm_sub[2:] - norm_sub[:-2])
        raw_high_td[1:] = np.maximum(0.0, norm_hf[1:] - norm_hf[:-1])
    raw_high = 0.55 * raw_high_td + 0.45 * raw_high_stft

    chr_200 = np.log1p(raw_proj[:, 20:].T).astype(np.float64)
    chr_200 = ndimage.gaussian_filter1d(chr_200, sigma=1.5, axis=1)
    chr_norm = chr_200 / (np.linalg.norm(chr_200, axis=0, keepdims=True) + 1e-8)
    raw_chroma = np.zeros(n_200, dtype=np.float64)
    if n_200 >= 7:
        raw_chroma[3:-3] = np.maximum(0.0, 1.0 - np.sum(chr_norm[:, :-6] * chr_norm[:, 6:], axis=0))
    raw_chroma *= abs_floor_200

    # Correlate sharp high-band click onset vs sub-bass energy arrival for true Disperser lag detection
    disp_sub_probe = np.maximum(0.0, norm_sub - ndimage.uniform_filter1d(norm_sub, size=max(5, int(round(0.20 * actual_fps)))))
    disp_lag_s = _detect_dispersion_lag_200(raw_high_td, disp_sub_probe, actual_fps)

    s_sub = _calibrate_200hz_activation(raw_sub, actual_fps, 0.0080)
    s_lowmid = _calibrate_200hz_activation(raw_lowmid, actual_fps, 0.0075)
    s_mid = _calibrate_200hz_activation(raw_mid, actual_fps, 0.0070)
    s_high = _calibrate_200hz_activation(raw_high, actual_fps, 0.0055)
    s_chroma = _calibrate_200hz_activation(raw_chroma, actual_fps, 0.0110)

    s_sub_corr = _suppress_dispersed_sub_bloom(s_sub, s_high, disp_lag_s, actual_fps)

    act_pulse = np.maximum(
        0.55 * s_sub_corr + 0.45 * s_lowmid,
        np.maximum(0.75 * s_mid + 0.25 * s_high, 0.85 * s_chroma),
    )
    act_heavy = np.clip(0.62 * s_sub_corr + 0.38 * s_lowmid + 0.22 * s_chroma, 0.0, 2.0)
    act_sec = np.clip(0.48 * s_mid + 0.24 * s_lowmid + 0.48 * s_chroma, 0.0, 2.0)
    act_fine = np.clip(0.48 * s_high + 0.38 * s_mid + 0.18 * s_lowmid + 0.16 * s_chroma, 0.0, 2.0)

    pulse_attack = _to_poisson_density(act_pulse, actual_fps, 0.15, 0.0085)
    accent_heavy = _to_poisson_density(act_heavy, actual_fps, 0.16, 0.0085)
    accent_sec = _to_poisson_density(act_sec, actual_fps, 0.16, 0.0090)
    tatum_fine = _to_poisson_density(act_fine, actual_fps, 0.14, 0.0065)

    pulse_active, sigma_pcenter = _estimate_pulse_active_and_sigma(
        s_sub_corr, s_lowmid, s_mid, s_high, s_chroma, raw_proj, disp_lag_s, rms_db_200, abs_floor_200, actual_fps
    )
    return (
        times_200,
        pulse_attack,
        accent_heavy,
        accent_sec,
        tatum_fine,
        pulse_active,
        sigma_pcenter,
        disp_lag_s,
        times_50,
        sim_embed_50,
        bar_novelty_50,
    )


@dataclass(frozen=True)
class Phi0V2Extractor:
    """Stateless Phase A DSP front-end implementing `PhiExtractor`."""

    backend_name: str = "phi0_v2"

    def extract(
        self,
        audio_pcm: np.ndarray,
        sr: int,
        *,
        start_s: float = 0.0,
    ) -> PhiEvidence:
        """Extract uncensored 200/400/50 Hz streams and alignment caches from in-memory PCM."""
        if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or int(sr) <= 0:
            raise ValueError(f"sr must be a positive integer, got {sr!r}")
        sr_int = int(sr)
        start_f = float(start_s)
        if not math.isfinite(start_f) or start_f < 0.0:
            raise ValueError(f"start_s must be finite and >= 0, got {start_s!r}")

        mono32 = _to_mono_float32(audio_pcm)
        duration_s = float(mono32.shape[0]) / float(sr_int)

        sub_wav_44k = _extract_sub_wav_fast(mono32, sr_int)
        hf_retrig_wav = _extract_hf_wav_fast(mono32, sr_int)
        env_2khz = _extract_env_2khz(mono32, sr_int)

        times_400, hf_roll_density = _extract_400hz_roll_stream(hf_retrig_wav, sr_int, start_f)
        (
            times_200,
            pulse_attack,
            accent_heavy,
            accent_sec,
            tatum_fine,
            pulse_active,
            sigma_pcenter,
            disp_lag_s,
            times_50,
            sim_embed_50,
            bar_novelty_50,
        ) = _extract_200_and_50hz_streams(mono32, sub_wav_44k, hf_retrig_wav, sr_int, start_f)

        phi = PhiEvidence(
            sr=sr_int,
            start_s=start_f,
            duration_s=duration_s,
            times_200=times_200,
            pulse_attack=pulse_attack,
            accent_heavy=accent_heavy,
            accent_sec=accent_sec,
            tatum_fine=tatum_fine,
            pulse_active=pulse_active,
            sigma_pcenter=sigma_pcenter,
            disp_lag_s=disp_lag_s,
            times_400=times_400,
            hf_roll_density=hf_roll_density,
            hf_retrig_wav=hf_retrig_wav,
            times_50=times_50,
            sim_embed_50=sim_embed_50,
            bar_novelty_50=bar_novelty_50,
            sub_wav_44k=sub_wav_44k,
            env_2khz=env_2khz,
            backend_name=self.backend_name,
        )
        phi.validate()
        return phi
