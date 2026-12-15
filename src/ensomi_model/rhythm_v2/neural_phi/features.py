# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Deterministic multi-rate acoustic front-end features for N1 Phi_theta.

Computes strictly aligned zero-drift 200 Hz (5 ms), 400 Hz (2.5 ms), and 50 Hz (20 ms)
feature grids plus compact full-rate alignment caches (30-180 Hz sub-bass waveform and
2 kHz RMS envelope) directly from mono or stereo 44.1 kHz PCM waveforms.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt
import soundfile as sf

TARGET_SR = 44100
FPS_200 = 200.0
FPS_400 = 400.0
FPS_50 = 50.0
FPS_ENV_2K = 2000.0

N_MELS_200 = 80
FEAT_DIM_200 = 92
FEAT_DIM_400 = 24
N_FFT_200 = 1024
N_FFT_400 = 256


@dataclass(frozen=True)
class MultiRateFeatures:
    """Zero-drift multi-rate acoustic features and compact alignment caches."""

    sr: int
    start_s: float
    duration_s: float
    times_200: np.ndarray  # (T200,) float64
    times_400: np.ndarray  # (T400,) float64, T400 == 2 * T200
    times_50: np.ndarray  # (T50,) float64, T50 == ceil(T200 / 4)
    feat_200: np.ndarray  # (92, T200) float32
    feat_400: np.ndarray  # (24, T400) float32
    sub_wav_44k: np.ndarray  # (N_samples,) float32
    env_2khz: np.ndarray  # (T2k,) float32


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def _build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, 0.5 * sr, n_bins, dtype=np.float64)
    mel_pts = np.linspace(_hz_to_mel(np.array([f_min]))[0], _hz_to_mel(np.array([f_max]))[0], n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        lo, center, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - lo) / max(1e-6, center - lo)
        down = (hi - freqs) / max(1e-6, hi - center)
        tri = np.maximum(0.0, np.minimum(up, down))
        area = float(np.sum(tri))
        if area > 1e-8:
            tri = tri / area
        fb[m] = tri.astype(np.float32)
    return fb


@lru_cache(maxsize=4)
def _build_band_masks_200(sr: int, n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    freqs = np.linspace(0.0, 0.5 * sr, n_fft // 2 + 1, dtype=np.float64)
    edges = (30.0, 120.0, 350.0, 1000.0, 2500.0, 6000.0, 16000.0)
    masks = np.zeros((len(edges) - 1, len(freqs)), dtype=np.float32)
    for idx in range(len(edges) - 1):
        in_band = (freqs >= edges[idx]) & (freqs < edges[idx + 1])
        count = max(1, int(np.sum(in_band)))
        masks[idx, in_band] = 1.0 / float(count)
    return masks, freqs.astype(np.float32)


@lru_cache(maxsize=4)
def _build_hf_filterbank_400(sr: int, n_fft: int, n_bands: int = 16) -> np.ndarray:
    return _build_mel_filterbank(sr, n_fft, n_bands, 2500.0, min(18000.0, 0.48 * sr))


@lru_cache(maxsize=4)
def _build_sub_bandpass_sos(sr: int) -> np.ndarray:
    nyq = 0.5 * float(sr)
    lo = max(1e-4, 30.0 / nyq)
    hi = min(0.99, 180.0 / nyq)
    return butter(4, [lo, hi], btype="bandpass", output="sos")


def _normalize_pcm_stereo(audio_pcm: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    arr = np.asarray(audio_pcm, dtype=np.float32)
    if arr.ndim == 1:
        stereo = np.stack([arr, arr], axis=1)
    elif arr.ndim == 2:
        if arr.shape[1] == 1:
            stereo = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] >= 2:
            stereo = arr[:, :2]
        elif arr.shape[0] in (1, 2) and arr.shape[1] > 2:
            stereo = arr.T if arr.shape[0] == 2 else np.repeat(arr.T, 2, axis=1)
        else:
            raise ValueError(f"Unsupported audio shape {arr.shape}")
    else:
        raise ValueError(f"audio_pcm must be 1D or 2D, got shape {arr.shape}")

    if stereo.shape[0] == 0:
        raise ValueError("audio_pcm must be non-empty")

    stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    if int(sr) != int(target_sr):
        gcd = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(sr) // gcd
        stereo = resample_poly(stereo, up, down, axis=0).astype(np.float32)
        sr = int(target_sr)
    return np.ascontiguousarray(stereo, dtype=np.float32), int(sr)


def load_audio_segment(
    audio_path: str | Path,
    *,
    target_sr: int = TARGET_SR,
    start_s: float = 0.0,
    duration_s: float | None = None,
) -> tuple[np.ndarray, int]:
    """Load mono/stereo audio segment at target_sr using soundfile with ffmpeg fallback."""
    path = Path(audio_path)
    try:
        info = sf.info(str(path))
        native_sr = int(info.samplerate)
        start_frame = max(0, int(round(start_s * native_sr)))
        frames = -1 if duration_s is None else max(1, int(round(duration_s * native_sr)))
        data, sr = sf.read(str(path), start=start_frame, frames=frames, dtype="float32", always_2d=True)
        if data.shape[0] > 0:
            return _normalize_pcm_stereo(data, int(sr), target_sr=target_sr)
    except Exception:
        pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(f"Failed to decode {path} via soundfile and ffmpeg is unavailable")
    cmd = [ffmpeg, "-v", "error", "-nostdin"]
    if start_s > 0.0:
        cmd.extend(["-ss", f"{start_s:.6f}"])
    cmd.extend(["-i", str(path)])
    if duration_s is not None:
        cmd.extend(["-t", f"{duration_s:.6f}"])
    cmd.extend(["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(target_sr), "-"])
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if raw.size < 2:
        raise RuntimeError(f"ffmpeg returned empty audio for {path}")
    return np.ascontiguousarray(raw.reshape(-1, 2), dtype=np.float32), int(target_sr)


def _chunked_rfft_at_centers(
    signal: np.ndarray,
    centers: np.ndarray,
    n_fft: int,
    chunk_frames: int = 8192,
) -> np.ndarray:
    """Compute exact centered STFT frames at integer sample centers without cumulative hop drift."""
    half = n_fft // 2
    padded = np.pad(signal, (half, half), mode="reflect")
    win = np.hanning(n_fft).astype(np.float32)
    offsets = np.arange(n_fft, dtype=np.int64)
    n_frames = len(centers)
    n_bins = n_fft // 2 + 1
    out = np.empty((n_frames, n_bins), dtype=np.complex64)
    for start in range(0, n_frames, chunk_frames):
        end = min(n_frames, start + chunk_frames)
        idx = centers[start:end, None] + offsets[None, :]
        frames = padded[idx] * win[None, :]
        out[start:end] = np.fft.rfft(frames, axis=-1).astype(np.complex64)
    return out


def _robust_channel_zscore(feat: np.ndarray) -> np.ndarray:
    mean = np.mean(feat, axis=1, keepdims=True)
    std = np.std(feat, axis=1, keepdims=True)
    return np.clip((feat - mean) / np.maximum(std, 1e-4), -6.0, 6.0).astype(np.float32)


def _compute_complex_phase_flux(spec: np.ndarray) -> np.ndarray:
    """Compute phase-deviation + positive magnitude spectral flux capturing dispersion & soft attacks."""
    mag = np.abs(spec).astype(np.float32)
    log_mag = np.log1p(25.0 * mag)
    pos_flux = np.zeros_like(log_mag)
    pos_flux[1:] = np.maximum(0.0, log_mag[1:] - log_mag[:-1])

    # Second-order wrapped phase deviation weighted by log-magnitude (reveals group-delay & soft pitch shifts)
    phase = np.angle(spec).astype(np.float32)
    phase_dev = np.zeros_like(log_mag)
    if spec.shape[0] >= 3:
        d2 = phase[2:] - 2.0 * phase[1:-1] + phase[:-2]
        wrapped = np.abs(np.arctan2(np.sin(d2), np.cos(d2))) / math.pi
        phase_dev[2:] = wrapped * log_mag[2:]
    return (0.65 * pos_flux + 0.35 * phase_dev).astype(np.float32)


def _extract_200hz_features(
    mono: np.ndarray,
    side: np.ndarray,
    sr: int,
    t200: int,
) -> np.ndarray:
    centers = np.rint(np.arange(t200, dtype=np.float64) * (float(sr) / FPS_200)).astype(np.int64)
    centers = np.clip(centers, 0, max(0, len(mono) - 1))

    spec_m = _chunked_rfft_at_centers(mono, centers, N_FFT_200)
    spec_s = _chunked_rfft_at_centers(side, centers, N_FFT_200)
    power_m = (spec_m.real * spec_m.real + spec_m.imag * spec_m.imag).astype(np.float32)
    power_s = (spec_s.real * spec_s.real + spec_s.imag * spec_s.imag).astype(np.float32)

    mel_fb = _build_mel_filterbank(sr, N_FFT_200, N_MELS_200, 30.0, min(16000.0, 0.48 * sr))
    mel = np.log1p(100.0 * (power_m @ mel_fb.T)).T  # (80, T200)

    band_masks, _ = _build_band_masks_200(sr, N_FFT_200)
    c_flux = _compute_complex_phase_flux(spec_m)
    band_flux = (c_flux @ band_masks.T).T  # (6, T200)

    # Stereo side flux, mid/side log-energy ratio, spectral flatness, broadband log-RMS
    e_m = np.log1p(100.0 * np.mean(power_m, axis=1))
    e_s = np.log1p(100.0 * np.mean(power_s, axis=1))
    side_flux = np.zeros(t200, dtype=np.float32)
    side_flux[1:] = np.maximum(0.0, e_s[1:] - e_s[:-1])
    ms_ratio = (e_s - e_m).astype(np.float32)

    geo_mean = np.exp(np.mean(np.log(power_m + 1e-10), axis=1))
    arith_mean = np.mean(power_m, axis=1) + 1e-10
    flatness = np.clip(geo_mean / arith_mean, 0.0, 1.0).astype(np.float32)

    # Band-onset dispersion lag cues: high-band vs low-band flux & 35 ms causal-minus-anticausal contrast
    low_flux = 0.5 * (band_flux[0] + band_flux[1])
    high_flux = 0.5 * (band_flux[4] + band_flux[5])
    hl_diff = (high_flux - low_flux).astype(np.float32)
    low_lead = np.zeros(t200, dtype=np.float32)
    shift = 7  # 35 ms at 200 Hz
    if t200 > shift:
        low_lead[shift:] = low_flux[shift:] - high_flux[:-shift]

    aux = np.stack([side_flux, ms_ratio, flatness, e_m, hl_diff, low_lead], axis=0)  # (6, T200)
    raw = np.concatenate([mel, band_flux, aux], axis=0)  # (92, T200)
    return _robust_channel_zscore(raw)


def _extract_400hz_features(mono: np.ndarray, sr: int, t400: int) -> np.ndarray:
    centers = np.rint(np.arange(t400, dtype=np.float64) * (float(sr) / FPS_400)).astype(np.int64)
    centers = np.clip(centers, 0, max(0, len(mono) - 1))

    spec = _chunked_rfft_at_centers(mono, centers, N_FFT_400)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

    hf_fb = _build_hf_filterbank_400(sr, N_FFT_400, n_bands=16)
    hf_log = np.log1p(250.0 * (power @ hf_fb.T)).T  # (16, T400)

    # 4 sub-band positive fluxes across 2.5-18 kHz
    sub_flux = np.zeros((4, t400), dtype=np.float32)
    for idx in range(4):
        band_curve = np.mean(hf_log[idx * 4 : (idx + 1) * 4], axis=0)
        sub_flux[idx, 1:] = np.maximum(0.0, band_curve[1:] - band_curve[:-1])

    # Local high-band SNR over rolling background (suppresses -34 dB static & low bass oscillators)
    hf_mean = np.mean(hf_log, axis=0)
    bg_fast = uniform_filter1d(hf_mean, size=17, mode="nearest")  # ~42 ms local background
    bg_slow = uniform_filter1d(hf_mean, size=161, mode="nearest")  # ~400 ms background
    snr_fast = np.maximum(0.0, hf_mean - bg_fast).astype(np.float32)
    snr_slow = np.maximum(0.0, hf_mean - bg_slow).astype(np.float32)

    # Adjacent spectral cosine coherence & modulation depth (exposes sample-retrigger vs granular shimmer)
    norm = np.linalg.norm(hf_log, axis=0, keepdims=True) + 1e-6
    unit = hf_log / norm
    coherence = np.zeros(t400, dtype=np.float32)
    if t400 > 4:
        # Compare spectral fingerprint across 10-25 ms micro-lags typical of sample-retrigger rolls
        c4 = np.sum(unit[:, 4:] * unit[:, :-4], axis=0)
        coherence[4:] = c4
    mod_depth = np.abs(hf_mean - uniform_filter1d(hf_mean, size=9, mode="nearest")).astype(np.float32)

    raw = np.concatenate(
        [hf_log, sub_flux, np.stack([snr_fast, snr_slow, coherence, mod_depth], axis=0)],
        axis=0,
    )  # (24, T400)
    return _robust_channel_zscore(raw)


def compute_alignment_caches(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute 30-180 Hz sub-bass alignment waveform and 2 kHz RMS envelope."""
    n_samples = len(mono)
    if n_samples >= 32:
        sos = _build_sub_bandpass_sos(sr)
        sub_wav = sosfiltfilt(sos, mono.astype(np.float64)).astype(np.float32)
    else:
        sub_wav = mono.astype(np.float32, copy=True)

    duration_s = float(n_samples) / float(sr)
    t2k = max(1, int(math.ceil(duration_s * FPS_ENV_2K)))
    step = float(sr) / FPS_ENV_2K
    win_half = max(1, int(round(0.5 * step)))
    sq = np.concatenate([[0.0], np.cumsum(mono.astype(np.float64) ** 2)])
    centers = np.rint(np.arange(t2k, dtype=np.float64) * step).astype(np.int64)
    lo = np.clip(centers - win_half, 0, n_samples)
    hi = np.clip(centers + win_half + 1, 1, n_samples)
    span = np.maximum(1, hi - lo)
    env_2k = np.sqrt(np.maximum(0.0, (sq[hi] - sq[lo]) / span)).astype(np.float32)
    return sub_wav, env_2k


def extract_multirate_features(
    audio_pcm: np.ndarray,
    sr: int,
    *,
    start_s: float = 0.0,
    include_alignment_caches: bool = True,
) -> MultiRateFeatures:
    """Extract strictly aligned 200/400/50 Hz feature grids and alignment caches."""
    stereo, actual_sr = _normalize_pcm_stereo(audio_pcm, sr, target_sr=TARGET_SR)
    n_samples = stereo.shape[0]
    duration_s = float(n_samples) / float(actual_sr)

    mono = (0.5 * (stereo[:, 0] + stereo[:, 1])).astype(np.float32)
    side = (0.5 * (stereo[:, 0] - stereo[:, 1])).astype(np.float32)

    # Exact grid invariants: T200 divisible by 4? Keep exact duration coverage, T400 = 2 * T200, T50 = ceil(T200 / 4).
    t200 = max(4, int(math.ceil(duration_s * FPS_200)))
    t400 = t200 * 2
    t50 = (t200 + 3) // 4

    times_200 = float(start_s) + np.arange(t200, dtype=np.float64) / FPS_200
    times_400 = float(start_s) + np.arange(t400, dtype=np.float64) / FPS_400
    times_50 = float(start_s) + np.arange(t50, dtype=np.float64) / FPS_50

    feat_200 = _extract_200hz_features(mono, side, actual_sr, t200)
    feat_400 = _extract_400hz_features(mono, actual_sr, t400)

    if include_alignment_caches:
        sub_wav, env_2k = compute_alignment_caches(mono, actual_sr)
    else:
        sub_wav = np.zeros(1, dtype=np.float32)
        env_2k = np.zeros(1, dtype=np.float32)

    return MultiRateFeatures(
        sr=actual_sr,
        start_s=float(start_s),
        duration_s=duration_s,
        times_200=times_200,
        times_400=times_400,
        times_50=times_50,
        feat_200=feat_200,
        feat_400=feat_400,
        sub_wav_44k=sub_wav,
        env_2khz=env_2k,
    )
