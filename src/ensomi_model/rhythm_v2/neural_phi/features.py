# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Deterministic multi-rate psychoacoustic front-end features (Features v2) for N1 Phi_theta.

Computes strictly aligned zero-drift 200 Hz (5 ms), 400 Hz (2.5 ms), and 50 Hz (20 ms)
feature grids plus compact full-rate alignment caches (30-180 Hz sub-bass waveform and
2 kHz RMS envelope) directly from mono or stereo 44.1 kHz PCM waveforms.

Features v2 (150-ch 200 Hz, 24-ch 400 Hz) repairs all perceptual front-end bottlenecks:
- Floored Weber-Fechner dB (`DB_FLOOR = -70 dBFS`) + stabilized 2.5 s Local-AGC (`sigma0 = 4.0 dB`)
  paired with retained macro loudness channels (`e_rel_global`, `e_above_floor`).
- Separate sharp 5 ms positive flux (`s5`, zero lookahead), multi-scale slopes (25/75 ms),
  onset-inflection knees (`Inflect_+` 35/90 ms), and explicit negative-edge offset flux (10/30 ms),
  dropping cutoff-hijacked `phase_dev`.
- Anti-aliased 8x-decimated 1024-pt STFT (`5512.5 Hz`, `df = 5.38 Hz`) extracting 12 log-spaced
  35-320 Hz bands plus ISO-226-tilted pitch-glide reset, glide velocity, and upper-low flux.
- Hann-windowed 4.0 s local rhythmic periodicity & modulation contrast (zero boxcar backward leak).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy.fft import rfft as _sp_rfft
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt
import soundfile as sf

TARGET_SR = 44100
FPS_200 = 200.0
FPS_400 = 400.0
FPS_50 = 50.0
FPS_ENV_2K = 2000.0

N_MELS_200 = 80
N_LOW_BANDS_200 = 12
FEAT_DIM_200_V1 = 92
FEAT_DIM_200 = 150
FEAT_DIM_400 = 24
N_FFT_200 = 1024
N_FFT_LOW = 1024
N_FFT_400 = 256
LOW_DECIM = 8

# Fixed first-principles psychoacoustic constants (zero holdout tuning)
DB_FLOOR = -70.0
PWR_FLOOR = 10.0 ** (DB_FLOOR / 10.0)
LOCAL_AGC_WIN_S = 2.5
LOCAL_AGC_SIGMA0_DB = 4.0
PERIODICITY_WIN_S = 4.0
AUD_BAND_EDGES_HZ: tuple[float, ...] = (35.0, 110.0, 300.0, 900.0, 2500.0, 6000.0, 16000.0)
LOW_BAND_FMIN_HZ = 35.0
LOW_BAND_FMAX_HZ = 320.0


@dataclass(frozen=True)
class MultiRateFeatures:
    """Zero-drift multi-rate acoustic features and compact alignment caches."""

    sr: int
    start_s: float
    duration_s: float
    times_200: np.ndarray  # (T200,) float64
    times_400: np.ndarray  # (T400,) float64, T400 == 2 * T200
    times_50: np.ndarray  # (T50,) float64, T50 == ceil(T200 / 4)
    feat_200: np.ndarray  # (FEAT_DIM_200, T200) float32
    feat_400: np.ndarray  # (FEAT_DIM_400, T400) float32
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
def _build_auditory_power_matrix(sr: int, n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    freqs = np.linspace(0.0, 0.5 * sr, n_fft // 2 + 1, dtype=np.float64)
    n_bands = len(AUD_BAND_EDGES_HZ) - 1
    mat = np.zeros((n_bands, len(freqs)), dtype=np.float32)
    for idx in range(n_bands):
        in_band = (freqs >= AUD_BAND_EDGES_HZ[idx]) & (freqs < AUD_BAND_EDGES_HZ[idx + 1])
        if bool(np.any(in_band)):
            mat[idx, in_band] = 1.0
        else:
            center = 0.5 * (AUD_BAND_EDGES_HZ[idx] + AUD_BAND_EDGES_HZ[idx + 1])
            mat[idx, int(np.argmin(np.abs(freqs - center)))] = 1.0
    return mat, freqs.astype(np.float32)


@lru_cache(maxsize=4)
def _build_chroma_matrix_200(sr: int, n_fft: int) -> np.ndarray:
    freqs = np.linspace(0.0, 0.5 * sr, n_fft // 2 + 1, dtype=np.float64)
    mat = np.zeros((12, len(freqs)), dtype=np.float32)
    valid = (freqs >= 65.0) & (freqs <= min(2400.0, 0.48 * sr))
    if not bool(np.any(valid)):
        return mat
    idx_v = np.nonzero(valid)[0]
    midi = 69.0 + 12.0 * np.log2(np.maximum(freqs[valid], 1.0) / 440.0)
    for ci in range(12):
        diff = ((midi - float(ci) + 6.0) % 12.0) - 6.0
        w = np.exp(-0.5 * (diff / 0.42) ** 2)
        mat[ci, idx_v] = (w / max(1e-8, float(np.sum(w)))).astype(np.float32)
    return mat


@lru_cache(maxsize=4)
def _build_lowband_filterbank(sub_sr: float, n_fft: int) -> tuple[np.ndarray, np.ndarray, int]:
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sub_sr)
    max_bin = min(len(freqs), int(np.searchsorted(freqs, LOW_BAND_FMAX_HZ * 1.15)) + 2)
    fl = freqs[:max_bin]
    edges = np.geomspace(LOW_BAND_FMIN_HZ, LOW_BAND_FMAX_HZ, N_LOW_BANDS_200 + 1)
    fb = np.zeros((N_LOW_BANDS_200, max_bin), dtype=np.float32)
    for bi in range(N_LOW_BANDS_200):
        lo_f, hi_f = float(edges[bi]), float(edges[bi + 1])
        c_f = math.sqrt(lo_f * hi_f)
        lo_t = float(edges[bi - 1]) if bi > 0 else lo_f * 0.85
        hi_t = float(edges[bi + 2]) if bi + 2 < len(edges) else hi_f * 1.15
        up = (fl - lo_t) / max(1e-6, c_f - lo_t)
        dn = (hi_t - fl) / max(1e-6, hi_t - c_f)
        tri = np.maximum(0.0, np.minimum(up, dn))
        area = float(np.sum(tri))
        if area < 1e-6:
            tri[int(np.argmin(np.abs(fl - c_f)))] = 1.0
            area = 1.0
        fb[bi] = (tri / area).astype(np.float32)
    centers_hz = np.sqrt(edges[:-1] * edges[1:])
    low_log2 = np.log2(centers_hz / LOW_BAND_FMIN_HZ).astype(np.float32)
    return fb, low_log2, max_bin


@lru_cache(maxsize=4)
def _build_hf_filterbank_400(sr: int, n_fft: int, n_bands: int = 16) -> np.ndarray:
    return _build_mel_filterbank(sr, n_fft, n_bands, 2500.0, min(18000.0, 0.48 * sr))


@lru_cache(maxsize=4)
def _build_sub_bandpass_sos(sr: int) -> np.ndarray:
    nyq = 0.5 * float(sr)
    lo = max(1e-4, 30.0 / nyq)
    hi = min(0.99, 180.0 / nyq)
    return butter(4, [lo, hi], btype="bandpass", output="sos")


@lru_cache(maxsize=4)
def _build_aa_lowpass_sos(sr: int) -> np.ndarray:
    nyq = 0.5 * float(sr)
    cutoff = min(0.90, 1200.0 / nyq)
    return butter(2, cutoff, btype="lowpass", output="sos").astype(np.float32)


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
        out[start:end] = _sp_rfft(frames, axis=-1)
    return out


def _robust_channel_zscore(feat: np.ndarray) -> np.ndarray:
    mean = np.mean(feat, axis=1, keepdims=True)
    std = np.std(feat, axis=1, keepdims=True)
    return np.clip((feat - mean) / np.maximum(std, 1e-4), -6.0, 6.0).astype(np.float32)


def _fast_running_median_2d(mat: np.ndarray, win_frames: int, decimate: int = 8) -> np.ndarray:
    """Vectorized O(C * T / decimate) running median baseline along axis 1 with linear upsampling."""
    n_t = mat.shape[1]
    if n_t <= 4 or win_frames <= 1:
        return np.median(mat, axis=1, keepdims=True).astype(np.float32)
    step = max(1, min(decimate, n_t // 4))
    if step == 1:
        sz = max(3, min(win_frames, n_t if n_t % 2 == 1 else max(1, n_t - 1)) | 1)
        return median_filter(mat, size=(1, sz)).astype(np.float32, copy=False)
    sub = mat[:, ::step]
    sub_win = max(3, int(round(win_frames / float(step))) | 1)
    sub_med = median_filter(sub, size=(1, min(sub_win, sub.shape[1] if sub.shape[1] % 2 == 1 else max(1, sub.shape[1] - 1))))
    idx_f = np.arange(n_t, dtype=np.float32) / np.float32(step)
    i0 = np.minimum(sub_med.shape[1] - 1, idx_f.astype(np.int64))
    i1 = np.minimum(sub_med.shape[1] - 1, i0 + 1)
    frac = (idx_f - i0).astype(np.float32)[None, :]
    return (sub_med[:, i0] * (np.float32(1.0) - frac) + sub_med[:, i1] * frac).astype(np.float32)


def _local_agc_db(mat_db: np.ndarray, win_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute stabilized 2.5 s Local-AGC contrast and scale `(local_std + 4.0 dB)` in float32."""
    base = _fast_running_median_2d(mat_db, win_frames, decimate=max(8, int(round(win_frames / 63.0))))
    diff = mat_db - base
    var = uniform_filter1d(diff * diff, size=max(3, win_frames), axis=1, mode="nearest")
    scale = (np.sqrt(np.maximum(np.float32(0.0), var)) + np.float32(LOCAL_AGC_SIGMA0_DB)).astype(np.float32)
    agc = np.clip(diff / scale, np.float32(-6.0), np.float32(6.0)).astype(np.float32)
    return agc, scale


def _pos_slope_ms(mat_db: np.ndarray, dt_ms: float, sm_ms: float) -> np.ndarray:
    k = max(1, int(round(dt_ms * 1e-3 * FPS_200)))
    sm = gaussian_filter1d(mat_db, sigma=max(0.5, sm_ms * 1e-3 * FPS_200), axis=1) if sm_ms > 0.0 else mat_db
    out = np.zeros_like(sm, dtype=np.float32)
    if sm.shape[1] > k:
        out[:, k:] = np.maximum(np.float32(0.0), sm[:, k:] - sm[:, :-k])
    return out


def _neg_slope_ms(mat_db: np.ndarray, dt_ms: float, sm_ms: float) -> np.ndarray:
    k = max(1, int(round(dt_ms * 1e-3 * FPS_200)))
    sm = gaussian_filter1d(mat_db, sigma=max(0.5, sm_ms * 1e-3 * FPS_200), axis=1) if sm_ms > 0.0 else mat_db
    out = np.zeros_like(sm, dtype=np.float32)
    if sm.shape[1] > k:
        out[:, k:] = np.maximum(np.float32(0.0), sm[:, :-k] - sm[:, k:])
    return out


def _onset_inflection_ms(mat_db: np.ndarray, w_ms: float) -> np.ndarray:
    """Compute onset-inflection knee min(max(0, slope_R), max(0, slope_R - slope_L)) in float32."""
    w = max(2, int(round(w_ms * 1e-3 * FPS_200)))
    n_t = mat_db.shape[1]
    cs = np.zeros((mat_db.shape[0], n_t + 1), dtype=np.float64)
    np.cumsum(mat_db, axis=1, dtype=np.float64, out=cs[:, 1:])
    idx = np.arange(n_t, dtype=np.int64)
    l0 = np.maximum(0, idx - w)
    r1 = np.minimum(n_t, idx + w + 1)
    cnt_l = np.maximum(1, idx - l0)[None, :].astype(np.float64)
    cnt_r = np.maximum(1, r1 - (idx + 1))[None, :].astype(np.float64)
    mean_l = np.where(idx[None, :] > 0, (cs[:, idx] - cs[:, l0]) / cnt_l, mat_db)
    mean_r = np.where(idx[None, :] + 1 < n_t, (cs[:, r1] - cs[:, np.minimum(n_t, idx + 1)]) / cnt_r, mat_db)
    slope_r = mean_r - mat_db
    slope_l = mat_db - mean_l
    return np.minimum(np.maximum(0.0, slope_r), np.maximum(0.0, slope_r - slope_l)).astype(np.float32)


def _extract_lowband_8x_stft(
    mono: np.ndarray,
    sr: int,
    t200: int,
    w_agc: int,
    abs_gate: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 12 log-spaced 35-320 Hz bands + 4 pitch-glide/flux cues via 8x-decimated 1024-pt STFT."""
    sub_sr = float(sr) / float(LOW_DECIM)
    n_blk = len(mono) // LOW_DECIM
    if n_blk < 32:
        return np.zeros((N_LOW_BANDS_200, t200), dtype=np.float32), np.zeros((4, t200), dtype=np.float32)

    mono_lp = sosfilt(_build_aa_lowpass_sos(sr), mono).astype(np.float32, copy=False)
    x_dec = np.mean(mono_lp[: n_blk * LOW_DECIM].reshape(n_blk, LOW_DECIM), axis=1, dtype=np.float32)
    centers_low = np.clip(np.rint(np.arange(t200, dtype=np.float64) * (sub_sr / FPS_200)).astype(np.int64), 0, n_blk - 1)
    spec_low = _chunked_rfft_at_centers(x_dec, centers_low, N_FFT_LOW)

    fb_low, low_log2, max_bin = _build_lowband_filterbank(sub_sr, N_FFT_LOW)
    win_pow = float(np.sum(np.hanning(N_FFT_LOW) ** 2))
    inv_norm = np.float32(2.0 / (0.5 * N_FFT_LOW * win_pow))
    sl = spec_low[:, :max_bin]
    pwr_low = (sl.real * sl.real + sl.imag * sl.imag) * inv_norm
    low_db = (10.0 * np.log10(np.maximum((pwr_low @ fb_low.T).T, np.float32(PWR_FLOOR)))).astype(np.float32)
    low_agc, low_scale = _local_agc_db(low_db, w_agc)
    low_agc *= abs_gate[None, :]

    # ISO-226-tilted (+6 dB/oct) low-band log-frequency centroid & pitch-glide reset/velocity
    iso_tilt = (6.0 * (low_log2 - float(np.mean(low_log2))))[:, None]
    low_aud = low_db + iso_tilt
    w_lin = np.power(np.float32(10.0), np.clip((low_aud - np.max(low_aud, axis=0, keepdims=True)) / np.float32(10.0), -4.0, 0.0))
    low_tot_db = np.max(low_db, axis=0)
    low_present = (1.0 / (1.0 + np.exp(-np.clip((low_tot_db - np.float32(-52.0)) / np.float32(3.0), -20.0, 20.0)))).astype(np.float32)
    c_low = (np.sum(w_lin * low_log2[:, None], axis=0) / (np.sum(w_lin, axis=0) + np.float32(1e-8))).astype(np.float32)
    c_low_sm = gaussian_filter1d(c_low, sigma=2.0).astype(np.float32)

    k_rst, k_gld = 6, 16
    pitch_reset_up = np.zeros(t200, dtype=np.float32)
    if t200 > k_rst:
        pitch_reset_up[k_rst // 2 : t200 - (k_rst - k_rst // 2)] = np.maximum(np.float32(0.0), c_low_sm[k_rst:] - c_low_sm[:-k_rst])
    pitch_reset_up *= low_present * abs_gate

    glide_down = np.zeros(t200, dtype=np.float32)
    if t200 > k_gld:
        glide_down[:-k_gld] = np.maximum(np.float32(0.0), c_low_sm[:-k_gld] - c_low_sm[k_gld:]) * low_present[:-k_gld] * abs_gate[:-k_gld]

    # Upper-low (110..280 Hz, bands 6..11) 15 ms Local-AGC positive flux
    upper_db = np.max(low_db[6:11], axis=0, keepdims=True)
    _, upper_scale = _local_agc_db(upper_db, w_agc)
    upper_flux = np.zeros(t200, dtype=np.float32)
    if t200 > 3:
        upper_flux[3:] = np.maximum(np.float32(0.0), upper_db[0, 3:] - upper_db[0, :-3]) / upper_scale[0, 3:]
    upper_flux *= abs_gate

    span_oct = float(math.log2(LOW_BAND_FMAX_HZ / LOW_BAND_FMIN_HZ))
    c_low_norm = ((c_low_sm / np.float32(span_oct)) * np.float32(2.0) - np.float32(1.0)) * low_present * abs_gate
    glide_cues = np.clip(
        np.stack([c_low_norm, pitch_reset_up * np.float32(2.0), glide_down * np.float32(2.0), upper_flux], axis=0),
        np.float32(-6.0),
        np.float32(6.0),
    ).astype(np.float32)
    return low_agc, glide_cues


def _compute_hann_periodicity_200(
    rhythm_env_200: np.ndarray,
    abs_gate: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hann-windowed 4.0 s local periodicity contrast & modulation depth (zero boxcar leak)."""
    t200 = len(rhythm_env_200)
    med = _fast_running_median_2d(rhythm_env_200[None, :], int(round(0.35 * FPS_200)), decimate=4)[0]
    r_exc = np.maximum(np.float32(0.0), rhythm_env_200 - med)
    # Local 0.4 s onset activity gate prevents periodicity from bleeding backwards into pre-drop silence
    loc_env = uniform_filter1d(r_exc.astype(np.float64), size=max(5, int(round(0.40 * FPS_200))), mode="nearest")
    loc_act = np.clip(loc_env / 0.08, 0.0, 1.0)

    r50 = r_exc[::4].astype(np.float64)
    n50 = len(r50)
    fps_50 = FPS_200 / 4.0
    w_per = int(round(PERIODICITY_WIN_S * fps_50))
    h_per = max(1, int(round(0.40 * fps_50)))
    l_val0 = int(round(0.08 * fps_50))
    l_min = int(round(0.20 * fps_50))
    l_max = int(round(1.80 * fps_50))

    per_50 = np.zeros(n50, dtype=np.float64)
    mod_50 = np.zeros(n50, dtype=np.float64)
    if n50 >= l_min + 12:
        p_acc = np.zeros(n50, dtype=np.float64)
        m_acc = np.zeros(n50, dtype=np.float64)
        w_acc = np.zeros(n50, dtype=np.float64)
        for st in range(0, max(1, n50 - w_per // 2), h_per):
            en = min(n50, st + w_per)
            seg_len = en - st
            if seg_len <= l_min + 6:
                continue
            seg = r50[st:en]
            win = np.hanning(seg_len)
            w_sum = float(np.sum(win))
            if w_sum < 1e-6:
                continue
            mu = float(np.sum(seg * win) / w_sum)
            seg_w = (seg - mu) * win
            e0 = float(np.sum(seg_w * seg_w))
            # Modulation depth over the centered half of the Hann window
            c_lo, c_hi = seg_len // 4, max(seg_len // 4 + 2, (3 * seg_len) // 4)
            c_seg = seg[c_lo:c_hi]
            mod_str = float(np.percentile(c_seg, 95) - np.percentile(c_seg, 50))
            w_ola = win * win
            if e0 > 1e-8:
                n_fft = 1 << (2 * seg_len - 1).bit_length()
                f_s = np.fft.rfft(seg_w, n=n_fft)
                ac = np.fft.irfft(f_s * np.conj(f_s), n=n_fft)[:seg_len]
                hi_l = min(l_max, seg_len - 4)
                # Biased Hann-windowed ACF avoids large-lag 1/ac_w variance blowup on noise/speech
                acf = np.clip(ac[: hi_l + 1] / max(float(ac[0]), 1e-9), -1.0, 1.0)
                run_min = np.maximum(0.0, np.minimum.accumulate(acf[l_val0:]))
                contrast = np.maximum(0.0, acf[l_min : hi_l + 1] - run_min[l_min - l_val0 : hi_l + 1 - l_val0])
                med_c = float(np.median(contrast)) if contrast.size > 0 else 0.0
                pk_c = float(np.max(contrast) - 0.5 * med_c) if contrast.size > 0 else 0.0
                best_lag = l_min + (int(np.argmax(contrast)) if contrast.size > 0 else 0)
                if 2 * best_lag <= hi_l:
                    c2_slice = contrast[max(0, 2 * best_lag - l_min - 2) : min(len(contrast), 2 * best_lag - l_min + 3)]
                    harm = 0.65 * pk_c + 0.35 * (float(np.max(c2_slice)) if c2_slice.size > 0 else 0.0)
                else:
                    harm = pk_c
                mod_gate = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (mod_str - 0.12) / 0.04))))
                p_acc[st:en] += w_ola * (max(0.0, min(1.0, harm)) * mod_gate)
            m_acc[st:en] += w_ola * mod_str
            w_acc[st:en] += w_ola
        ok = w_acc > 1e-8
        per_50[ok] = p_acc[ok] / w_acc[ok]
        mod_50[ok] = m_acc[ok] / w_acc[ok]

    x_50 = np.arange(0, t200, 4, dtype=np.float64)[:n50]
    x_200 = np.arange(t200, dtype=np.float64)
    coh_200 = (np.interp(x_200, x_50, per_50) * loc_act * abs_gate).astype(np.float32)
    mod_200 = (np.interp(x_200, x_50, mod_50) * loc_act * abs_gate).astype(np.float32)
    return coh_200, mod_200


def _compute_complex_phase_flux_v1(spec: np.ndarray) -> np.ndarray:
    """Legacy v1 complex phase-deviation + positive flux (kept strictly for v0.3 ONNX compatibility)."""
    mag = np.abs(spec).astype(np.float32)
    log_mag = np.log1p(25.0 * mag)
    pos_flux = np.zeros_like(log_mag)
    pos_flux[1:] = np.maximum(0.0, log_mag[1:] - log_mag[:-1])
    phase = np.angle(spec).astype(np.float32)
    phase_dev = np.zeros_like(log_mag)
    if spec.shape[0] >= 3:
        d2 = phase[2:] - 2.0 * phase[1:-1] + phase[:-2]
        wrapped = np.abs(np.arctan2(np.sin(d2), np.cos(d2))) / math.pi
        phase_dev[2:] = wrapped * log_mag[2:]
    return (0.65 * pos_flux + 0.35 * phase_dev).astype(np.float32)


def _extract_200hz_features_v1(mono: np.ndarray, side: np.ndarray, sr: int, t200: int) -> np.ndarray:
    """Legacy 92-ch Features v1 extractor solely for loading backward-compatible v0.3 ONNX models."""
    centers = np.clip(np.rint(np.arange(t200, dtype=np.float64) * (float(sr) / FPS_200)).astype(np.int64), 0, max(0, len(mono) - 1))
    spec_m = _chunked_rfft_at_centers(mono, centers, N_FFT_200)
    spec_s = _chunked_rfft_at_centers(side, centers, N_FFT_200)
    power_m = (spec_m.real * spec_m.real + spec_m.imag * spec_m.imag).astype(np.float32)
    power_s = (spec_s.real * spec_s.real + spec_s.imag * spec_s.imag).astype(np.float32)
    mel_fb = _build_mel_filterbank(sr, N_FFT_200, N_MELS_200, 30.0, min(16000.0, 0.48 * sr))
    mel = np.log1p(100.0 * (power_m @ mel_fb.T)).T
    band_masks, _ = _build_band_masks_200(sr, N_FFT_200)
    band_flux = (_compute_complex_phase_flux_v1(spec_m) @ band_masks.T).T
    e_m = np.log1p(100.0 * np.mean(power_m, axis=1))
    e_s = np.log1p(100.0 * np.mean(power_s, axis=1))
    side_flux = np.zeros(t200, dtype=np.float32)
    side_flux[1:] = np.maximum(0.0, e_s[1:] - e_s[:-1])
    ms_ratio = (e_s - e_m).astype(np.float32)
    flatness = np.clip(np.exp(np.mean(np.log(power_m + 1e-10), axis=1)) / (np.mean(power_m, axis=1) + 1e-10), 0.0, 1.0).astype(np.float32)
    low_flux = 0.5 * (band_flux[0] + band_flux[1])
    high_flux = 0.5 * (band_flux[4] + band_flux[5])
    hl_diff = (high_flux - low_flux).astype(np.float32)
    low_lead = np.zeros(t200, dtype=np.float32)
    if t200 > 7:
        low_lead[7:] = low_flux[7:] - high_flux[:-7]
    aux = np.stack([side_flux, ms_ratio, flatness, e_m, hl_diff, low_lead], axis=0)
    return _robust_channel_zscore(np.concatenate([mel, band_flux, aux], axis=0))


def _extract_200hz_features(mono: np.ndarray, side: np.ndarray, sr: int, t200: int) -> np.ndarray:
    """Extract 150-ch Features v2 tensor at 200 Hz (Weber-Fechner dB + Local-AGC + 8x STFT + Hann ACF)."""
    centers = np.clip(np.rint(np.arange(t200, dtype=np.float64) * (float(sr) / FPS_200)).astype(np.int64), 0, max(0, len(mono) - 1))
    spec_m = _chunked_rfft_at_centers(mono, centers, N_FFT_200)
    spec_s = _chunked_rfft_at_centers(side, centers, N_FFT_200)

    win_pow = float(np.sum(np.hanning(N_FFT_200) ** 2))
    inv_norm = np.float32(2.0 / (0.5 * N_FFT_200 * win_pow))
    power_phys = (spec_m.real * spec_m.real + spec_m.imag * spec_m.imag) * inv_norm
    power_s_phys = (spec_s.real * spec_s.real + spec_s.imag * spec_s.imag) * inv_norm

    full_pwr = np.sum(power_phys, axis=1)
    side_pwr = np.sum(power_s_phys, axis=1)
    full_db = (10.0 * np.log10(np.maximum(full_pwr, np.float32(PWR_FLOOR)))).astype(np.float32)
    side_db = (10.0 * np.log10(np.maximum(side_pwr, np.float32(PWR_FLOOR)))).astype(np.float32)
    # Exact 0.0 on <= -70 dBFS digital silence, smoothly 1.0 above -62 dBFS
    abs_gate = np.clip((full_db - np.float32(DB_FLOOR)) / np.float32(8.0), np.float32(0.0), np.float32(1.0)).astype(np.float32)

    w_agc = int(round(LOCAL_AGC_WIN_S * FPS_200))

    # 1. [0:80] Floored Weber-Fechner Local-AGC Mel Spectrogram
    mel_fb = _build_mel_filterbank(sr, N_FFT_200, N_MELS_200, 30.0, min(16000.0, 0.48 * sr))
    mel_db = (10.0 * np.log10(np.maximum((power_phys @ mel_fb.T).T, np.float32(PWR_FLOOR)))).astype(np.float32)
    mel_agc, _ = _local_agc_db(mel_db, w_agc)
    mel_agc *= abs_gate[None, :]

    # 2. [80:96] Anti-aliased 8x-decimated 1024-pt STFT 35-320 Hz bank (12 ch) + glide cues (4 ch)
    low_agc, glide_cues = _extract_lowband_8x_stft(mono, sr, t200, w_agc, abs_gate)

    # 3. [96:138] 6-band Multi-Scale Rising Slopes (s5 separate!), Inflect_+, & Explicit Neg-Edge Flux
    aud_mat, _ = _build_auditory_power_matrix(sr, N_FFT_200)
    band_db = (10.0 * np.log10(np.maximum((power_phys @ aud_mat.T).T, np.float32(PWR_FLOOR)))).astype(np.float32)
    _, band_scale = _local_agc_db(band_db, w_agc)

    s5 = (_pos_slope_ms(band_db, 5.0, 0.0) / band_scale) * abs_gate[None, :]
    s25 = (_pos_slope_ms(band_db, 25.0, 6.0) / band_scale) * abs_gate[None, :]
    s75 = (_pos_slope_ms(band_db, 75.0, 15.0) / band_scale) * abs_gate[None, :]
    inf35 = (_onset_inflection_ms(band_db, 35.0) / band_scale) * abs_gate[None, :]
    inf90 = (_onset_inflection_ms(band_db, 90.0) / band_scale) * abs_gate[None, :]
    neg10 = (_neg_slope_ms(band_db, 10.0, 2.0) / band_scale) * abs_gate[None, :]
    neg30 = (_neg_slope_ms(band_db, 30.0, 6.0) / band_scale) * abs_gate[None, :]
    multiscale = np.clip(np.concatenate([s5, s25, s75, inf35, inf90, neg10, neg30], axis=0), np.float32(0.0), np.float32(6.0))

    # 4. [138:150] Retained Macro Loudness, Stereo, Chroma, Dispersion Lag, & Hann-Windowed 4.0 s Periodicity
    track_p95_db = float(np.percentile(full_db, 95)) if t200 > 0 else DB_FLOOR
    e_rel_global = np.clip((full_db - np.float32(track_p95_db)) / np.float32(15.0), np.float32(-4.0), np.float32(1.0)) * abs_gate
    e_above_floor = np.clip((full_db - np.float32(DB_FLOOR)) / np.float32(20.0), np.float32(0.0), np.float32(3.5)) * abs_gate
    hi_minus_low = np.clip(
        (np.mean(band_db[3:6], axis=0) - np.mean(band_db[0:2], axis=0)) / np.float32(15.0),
        np.float32(-4.0),
        np.float32(4.0),
    ) * abs_gate

    _, side_scale = _local_agc_db(side_db[None, :], w_agc)
    side_flux = np.zeros(t200, dtype=np.float32)
    if t200 > 1:
        side_flux[1:] = np.maximum(np.float32(0.0), side_db[1:] - side_db[:-1]) / side_scale[0, 1:]
    side_flux = np.clip(side_flux, np.float32(0.0), np.float32(6.0)) * abs_gate
    ms_ratio = np.clip((side_db - full_db) / np.float32(15.0), np.float32(-4.0), np.float32(2.0)) * abs_gate

    geo_mean = np.exp(np.mean(np.log(power_phys + np.float32(1e-10)), axis=1))
    arith_mean = np.mean(power_phys, axis=1) + np.float32(1e-10)
    flatness = (np.clip(geo_mean / arith_mean, np.float32(0.0), np.float32(1.0)) * np.float32(2.0) * abs_gate).astype(np.float32)

    chr_mat = _build_chroma_matrix_200(sr, N_FFT_200)
    chr_db = (10.0 * np.log10(np.maximum(power_phys @ chr_mat.T, np.float32(PWR_FLOOR)))).astype(np.float32)
    chr_db = gaussian_filter1d(chr_db, sigma=2.5, axis=0)
    chr_rel = chr_db - np.mean(chr_db, axis=1, keepdims=True)
    chr_norm = chr_rel / (np.linalg.norm(chr_rel, axis=1, keepdims=True) + np.float32(1e-6))
    chr_flux = np.zeros(t200, dtype=np.float32)
    if t200 >= 11:
        chr_flux[5:-5] = np.maximum(np.float32(0.0), np.float32(1.0) - np.sum(chr_norm[:-10] * chr_norm[10:], axis=1))
    chr_flux *= abs_gate

    low_s5 = np.float32(0.5) * (s5[0] + s5[1])
    high_s5 = np.float32(0.5) * (s5[4] + s5[5])
    hl_diff = np.clip(high_s5 - low_s5, np.float32(-6.0), np.float32(6.0))
    low_lead_35 = np.zeros(t200, dtype=np.float32)
    if t200 > 7:
        low_lead_35[7:] = np.clip(low_s5[7:] - high_s5[:-7], np.float32(-6.0), np.float32(6.0))
    low_lead_70 = np.zeros(t200, dtype=np.float32)
    if t200 > 14:
        low_lead_70[14:] = np.clip(low_s5[14:] - high_s5[:-14], np.float32(-6.0), np.float32(6.0))

    rhythm_env = (
        np.float32(0.30) * np.mean(s5, axis=0)
        + np.float32(0.30) * np.mean(s25, axis=0)
        + np.float32(0.25) * np.mean(inf35, axis=0)
        + np.float32(0.15) * np.mean(inf90, axis=0)
        + np.float32(0.55) * chr_flux
        + np.float32(0.30) * np.maximum(np.float32(0.0), glide_cues[1] * np.float32(0.5) + glide_cues[3])
    )
    rhythm_coh, mod_str = _compute_hann_periodicity_200(rhythm_env, abs_gate)

    context = np.stack(
        [
            e_rel_global,
            e_above_floor,
            hi_minus_low,
            side_flux,
            ms_ratio,
            flatness,
            np.clip(chr_flux * np.float32(3.0), np.float32(0.0), np.float32(6.0)),
            hl_diff,
            low_lead_35,
            low_lead_70,
            np.clip(rhythm_coh * np.float32(3.0), np.float32(0.0), np.float32(6.0)),
            np.clip(mod_str * np.float32(2.0), np.float32(0.0), np.float32(6.0)),
        ],
        axis=0,
    )
    out = np.concatenate([mel_agc, low_agc, glide_cues, multiscale, context], axis=0)
    return np.clip(out, np.float32(-6.0), np.float32(6.0)).astype(np.float32)


def _extract_400hz_features_v1(mono: np.ndarray, sr: int, t400: int) -> np.ndarray:
    """Legacy 24-ch 400 Hz extractor solely for backward-compatible v0.3 ONNX evaluation."""
    centers = np.clip(np.rint(np.arange(t400, dtype=np.float64) * (float(sr) / FPS_400)).astype(np.int64), 0, max(0, len(mono) - 1))
    spec = _chunked_rfft_at_centers(mono, centers, N_FFT_400)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    hf_fb = _build_hf_filterbank_400(sr, N_FFT_400, n_bands=16)
    hf_log = np.log1p(250.0 * (power @ hf_fb.T)).T
    sub_flux = np.zeros((4, t400), dtype=np.float32)
    for idx in range(4):
        band_curve = np.mean(hf_log[idx * 4 : (idx + 1) * 4], axis=0)
        sub_flux[idx, 1:] = np.maximum(0.0, band_curve[1:] - band_curve[:-1])
    hf_mean = np.mean(hf_log, axis=0)
    snr_fast = np.maximum(0.0, hf_mean - uniform_filter1d(hf_mean, size=17, mode="nearest")).astype(np.float32)
    snr_slow = np.maximum(0.0, hf_mean - uniform_filter1d(hf_mean, size=161, mode="nearest")).astype(np.float32)
    unit = hf_log / (np.linalg.norm(hf_log, axis=0, keepdims=True) + 1e-6)
    coherence = np.zeros(t400, dtype=np.float32)
    if t400 > 4:
        coherence[4:] = np.sum(unit[:, 4:] * unit[:, :-4], axis=0)
    mod_depth = np.abs(hf_mean - uniform_filter1d(hf_mean, size=9, mode="nearest")).astype(np.float32)
    raw = np.concatenate([hf_log, sub_flux, np.stack([snr_fast, snr_slow, coherence, mod_depth], axis=0)], axis=0)
    return _robust_channel_zscore(raw)


def _extract_400hz_features(mono: np.ndarray, sr: int, t400: int) -> np.ndarray:
    """Extract 24-ch Weber-Fechner Local-AGC 400 Hz >2.5 kHz roll features (chunk-length invariant)."""
    centers = np.clip(np.rint(np.arange(t400, dtype=np.float64) * (float(sr) / FPS_400)).astype(np.int64), 0, max(0, len(mono) - 1))
    spec = _chunked_rfft_at_centers(mono, centers, N_FFT_400)
    win_pow = float(np.sum(np.hanning(N_FFT_400) ** 2))
    inv_norm = np.float32(2.0 / (0.5 * N_FFT_400 * win_pow))
    power_phys = (spec.real * spec.real + spec.imag * spec.imag) * inv_norm

    hf_fb = _build_hf_filterbank_400(sr, N_FFT_400, n_bands=16)
    hf_db = (10.0 * np.log10(np.maximum((power_phys @ hf_fb.T).T, np.float32(PWR_FLOOR)))).astype(np.float32)
    hf_tot_db = (10.0 * np.log10(np.maximum(np.sum(power_phys, axis=1), np.float32(PWR_FLOOR)))).astype(np.float32)
    abs_gate = np.clip((hf_tot_db - np.float32(DB_FLOOR)) / np.float32(8.0), np.float32(0.0), np.float32(1.0)).astype(np.float32)

    w_agc_400 = int(round(LOCAL_AGC_WIN_S * FPS_400))
    hf_agc, hf_scale = _local_agc_db(hf_db, w_agc_400)
    hf_agc *= abs_gate[None, :]

    sub_flux = np.zeros((4, t400), dtype=np.float32)
    for idx in range(4):
        band_db = np.mean(hf_db[idx * 4 : (idx + 1) * 4], axis=0)
        b_scale = np.mean(hf_scale[idx * 4 : (idx + 1) * 4], axis=0)
        if t400 > 1:
            sub_flux[idx, 1:] = np.maximum(np.float32(0.0), band_db[1:] - band_db[:-1]) / b_scale[1:]
    sub_flux = np.clip(sub_flux, np.float32(0.0), np.float32(6.0)) * abs_gate[None, :]

    hf_mean = np.mean(hf_db, axis=0)
    mean_scale = np.mean(hf_scale, axis=0)
    snr_fast = np.clip(np.maximum(np.float32(0.0), hf_mean - uniform_filter1d(hf_mean, size=17, mode="nearest")) / mean_scale, 0.0, 6.0) * abs_gate
    snr_slow = np.clip(np.maximum(np.float32(0.0), hf_mean - uniform_filter1d(hf_mean, size=161, mode="nearest")) / mean_scale, 0.0, 6.0) * abs_gate

    hf_rel = hf_db - np.mean(hf_db, axis=0, keepdims=True)
    unit = hf_rel / (np.linalg.norm(hf_rel, axis=0, keepdims=True) + np.float32(1e-6))
    coherence = np.zeros(t400, dtype=np.float32)
    if t400 > 4:
        coherence[4:] = np.sum(unit[:, 4:] * unit[:, :-4], axis=0)
    coherence *= abs_gate

    hf_p95 = float(np.percentile(hf_tot_db, 95)) if t400 > 0 else DB_FLOOR
    hf_e_rel = np.clip((hf_tot_db - np.float32(hf_p95)) / np.float32(15.0), np.float32(-4.0), np.float32(1.0)) * abs_gate

    out = np.concatenate([hf_agc, sub_flux, np.stack([snr_fast, snr_slow, coherence, hf_e_rel], axis=0)], axis=0)
    return np.clip(out, np.float32(-6.0), np.float32(6.0)).astype(np.float32)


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
    feature_version: str = "v2",
) -> MultiRateFeatures:
    """Extract strictly aligned 200/400/50 Hz feature grids and alignment caches."""
    stereo, actual_sr = _normalize_pcm_stereo(audio_pcm, sr, target_sr=TARGET_SR)
    n_samples = stereo.shape[0]
    duration_s = float(n_samples) / float(actual_sr)

    mono = (0.5 * (stereo[:, 0] + stereo[:, 1])).astype(np.float32)
    side = (0.5 * (stereo[:, 0] - stereo[:, 1])).astype(np.float32)

    t200 = max(4, int(math.ceil(duration_s * FPS_200)))
    t400 = t200 * 2
    t50 = (t200 + 3) // 4

    times_200 = float(start_s) + np.arange(t200, dtype=np.float64) / FPS_200
    times_400 = float(start_s) + np.arange(t400, dtype=np.float64) / FPS_400
    times_50 = float(start_s) + np.arange(t50, dtype=np.float64) / FPS_50

    if feature_version == "v1":
        feat_200 = _extract_200hz_features_v1(mono, side, actual_sr, t200)
        feat_400 = _extract_400hz_features_v1(mono, actual_sr, t400)
    elif feature_version == "v2":
        feat_200 = _extract_200hz_features(mono, side, actual_sr, t200)
        feat_400 = _extract_400hz_features(mono, actual_sr, t400)
    else:
        raise ValueError(f"Unsupported feature_version {feature_version!r}; expected 'v1' or 'v2'")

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
