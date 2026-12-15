# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Pure-NumPy/SciPy instrument synthesis, all-pass Disperser physics, and distractor generators."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, istft, sosfilt, stft


def splat_gaussian_events(
    event_times_s: np.ndarray,
    fps: float,
    length: int,
    *,
    sigma_frames: float = 0.85,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Render sub-frame event times onto a [0, 1] soft-peak target stream."""
    out = np.zeros(length, dtype=np.float32)
    if len(event_times_s) == 0:
        return out
    radius = max(1, int(math.ceil(2.5 * sigma_frames)))
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)
    w_arr = np.ones(len(event_times_s), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    inv_2s2 = 0.5 / max(1e-4, sigma_frames * sigma_frames)

    for idx_e, t_s in enumerate(event_times_s):
        pos = float(t_s) * fps
        center = int(round(pos))
        if center < -radius or center >= length + radius:
            continue
        frames = center + offsets
        valid = (frames >= 0) & (frames < length)
        if not bool(np.any(valid)):
            continue
        vals = float(w_arr[idx_e]) * np.exp(-((frames[valid].astype(np.float64) - pos) ** 2) * inv_2s2)
        out[frames[valid]] = np.maximum(out[frames[valid]], vals.astype(np.float32))
    return np.clip(out, 0.0, 1.0)


def add_stereo_at(buf: np.ndarray, sample_idx: int, wave: np.ndarray, pan: float = 0.5) -> None:
    """Mix mono waveform into stereo buffer at sample_idx with constant-power panning."""
    n_buf = buf.shape[0]
    if sample_idx >= n_buf or sample_idx + len(wave) <= 0:
        return
    src_lo = max(0, -sample_idx)
    dst_lo = max(0, sample_idx)
    length = min(len(wave) - src_lo, n_buf - dst_lo)
    if length <= 0:
        return
    seg = wave[src_lo : src_lo + length]
    gain_l = math.cos(pan * 0.5 * math.pi) * 1.414
    gain_r = math.sin(pan * 0.5 * math.pi) * 1.414
    buf[dst_lo : dst_lo + length, 0] += seg * gain_l
    buf[dst_lo : dst_lo + length, 1] += seg * gain_r


def disperser_allpass_sos(sr: int, f0_hz: float, q_factor: float, stages: int) -> tuple[np.ndarray, float]:
    """Build cascaded 2nd-order all-pass Disperser SOS and analytical low-band group delay (s)."""
    w0 = 2.0 * math.pi * f0_hz / float(sr)
    alpha = math.sin(w0) / (2.0 * q_factor)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    sec = np.array(
        [[(1.0 - alpha) / a0, (-2.0 * cos_w0) / a0, (1.0 + alpha) / a0, 1.0, (-2.0 * cos_w0) / a0, (1.0 - alpha) / a0]],
        dtype=np.float64,
    )
    sos = np.repeat(sec, stages, axis=0)
    lag_s = float(np.clip(stages * (2.0 * q_factor) / (math.pi * f0_hz), 0.015, 0.135))
    return sos, lag_s


def synth_kick(rng: np.random.Generator, sr: int, disperser_sos: np.ndarray | None = None) -> np.ndarray:
    t = np.arange(int(0.28 * sr), dtype=np.float64) / float(sr)
    f_start = float(rng.uniform(130.0, 210.0))
    f_end = float(rng.uniform(42.0, 62.0))
    tau_f = float(rng.uniform(0.018, 0.040))
    phase = 2.0 * math.pi * (f_end * t + (f_start - f_end) * tau_f * (1.0 - np.exp(-t / tau_f)))
    body = np.sin(phase) * np.exp(-t / float(rng.uniform(0.065, 0.13)))
    click = rng.normal(0.0, 1.0, len(t)) * np.exp(-t / 0.004) * float(rng.uniform(0.25, 0.6))
    wav = (0.85 * body + click).astype(np.float64)
    if disperser_sos is not None:
        wav = sosfilt(disperser_sos, np.pad(wav, (0, int(0.16 * sr))))
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def synth_snare(rng: np.random.Generator, sr: int, bright: bool = True) -> np.ndarray:
    t = np.arange(int(0.18 * sr), dtype=np.float64) / float(sr)
    tone = np.sin(2.0 * math.pi * float(rng.uniform(165.0, 240.0)) * t) * np.exp(-t / 0.035)
    noise = rng.normal(0.0, 1.0, len(t)) * np.exp(-t / float(rng.uniform(0.035, 0.085)))
    sos = butter(3, (1200.0 if bright else 700.0) / (0.5 * sr), btype="highpass", output="sos")
    wav = 0.45 * tone + 0.75 * sosfilt(sos, noise)
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def synth_hihat(rng: np.random.Generator, sr: int, dur: float = 0.055) -> np.ndarray:
    t = np.arange(int(dur * sr), dtype=np.float64) / float(sr)
    noise = rng.normal(0.0, 1.0, len(t)) * np.exp(-t / max(0.008, dur * 0.35))
    wav = sosfilt(butter(4, 5500.0 / (0.5 * sr), btype="highpass", output="sos"), noise)
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def synth_soft_pad_chord(
    freqs_hz: list[float],
    dur_s: float,
    sr: int,
    *,
    attack_s: float,
    vibrato_hz: float = 4.5,
    rich: bool = True,
) -> np.ndarray:
    n = max(16, int(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    wav = np.zeros(n, dtype=np.float64)
    vib = np.cumsum(0.0035 * np.sin(2.0 * math.pi * vibrato_hz * t)) / float(sr)
    for idx_f, f in enumerate(freqs_hz):
        ph = 2.0 * math.pi * f * (t + vib)
        wav += np.sin(ph) + 0.40 * np.sin(2.0 * ph) + 0.18 * np.sin(3.0 * ph)
        if rich:
            det = 1.0 + (0.0022 if idx_f % 2 == 0 else -0.0020)
            ph_d = 2.0 * math.pi * (f * det) * (t + vib)
            wav += 0.35 * np.sin(ph_d) + 0.10 * np.sin(4.0 * ph) + 0.05 * np.sin(5.0 * ph)
    atk = np.minimum(1.0, t / max(0.008, attack_s))
    rel = np.minimum(1.0, (dur_s - t) / max(0.008, min(0.22, 0.28 * dur_s)))
    wav *= (atk * rel) ** 1.3
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def synth_flute_note(rng: np.random.Generator, freq_hz: float, dur_s: float, sr: int) -> np.ndarray:
    n = max(16, int(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    ph = 2.0 * math.pi * freq_hz * t + 0.08 * np.sin(2.0 * math.pi * float(rng.uniform(4.8, 6.2)) * t)
    tone = 0.78 * np.sin(ph) + 0.18 * np.sin(2.0 * ph) + 0.05 * np.sin(3.0 * ph)
    lo = max(0.02, (freq_hz * 0.7) / (0.5 * sr))
    hi = min(0.95, (freq_hz * 2.5) / (0.5 * sr))
    breath = sosfilt(butter(2, [lo, hi], btype="bandpass", output="sos"), rng.normal(0.0, 1.0, n))
    atk = np.minimum(1.0, t / float(rng.uniform(0.025, 0.065)))
    rel = np.minimum(1.0, (dur_s - t) / min(0.06, 0.3 * dur_s))
    wav = (tone + 0.22 * breath) * atk * rel
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def synth_piano_or_guitar(freq_hz: float, dur_s: float, sr: int, *, is_piano: bool) -> np.ndarray:
    n = max(16, int(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    atk_s = 0.007 if is_piano else 0.016
    decay_base = 0.55 if is_piano else 0.38
    wav = np.zeros(n, dtype=np.float64)
    for k in range(1, (7 if is_piano else 6)):
        inh = 1.0 + (0.00025 * k * k if is_piano else 0.0)
        amp = (1.0 / (k**1.25)) * np.exp(-t / (decay_base / (0.7 + 0.35 * k)))
        wav += amp * np.sin(2.0 * math.pi * freq_hz * k * inh * t)
    wav *= np.minimum(1.0, t / atk_s) * np.minimum(1.0, (dur_s - t) / min(0.05, 0.2 * dur_s))
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def synth_retrigger_grain(rng: np.random.Generator, sr: int) -> np.ndarray:
    dur = float(rng.uniform(0.012, 0.028))
    t = np.arange(int(dur * sr), dtype=np.float64) / float(sr)
    wav = (0.7 * rng.normal(0.0, 1.0, len(t)) + 0.3 * np.sin(2.0 * math.pi * float(rng.uniform(2800.0, 6200.0)) * t))
    wav = sosfilt(butter(4, 2600.0 / (0.5 * sr), btype="highpass", output="sos"), wav * np.exp(-t / (dur * 0.28)))
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def inject_adversarial_distractors(
    buf: np.ndarray,
    rng: np.random.Generator,
    sr: int,
    *,
    lo_s: float,
    hi_s: float,
    kinds: tuple[str, ...],
) -> None:
    """Inject realistic acoustic distractors that MUST NOT trigger rolls or fake beats."""
    i0 = max(0, int(lo_s * sr))
    i1 = min(buf.shape[0], int(hi_s * sr))
    n = i1 - i0
    if n < 64:
        return
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (float(n) / sr - t) / 0.08)

    for kind in kinds:
        if kind == "bass_osc_45hz":
            f_bass = float(rng.uniform(41.0, 52.0))
            sig = ((np.sin(2.0 * math.pi * f_bass * t) + 0.35 * np.sin(4.0 * math.pi * f_bass * t)) * env * 0.22).astype(np.float32)
            buf[i0:i1] += sig[:, None]
        elif kind == "static_loop_m34db":
            tile = rng.normal(0.0, 1.0, max(64, int(rng.uniform(0.025, 0.065) * sr)))
            sos = butter(3, 3000.0 / (0.5 * sr), btype="highpass", output="sos")
            sig = (sosfilt(sos, np.resize(tile, n)) * 0.022 * env).astype(np.float32)
            buf[i0:i1] += sig[:, None]
        elif kind == "lfo_warble_2_65hz":
            lfo = 0.5 + 0.5 * np.sin(2.0 * math.pi * float(rng.uniform(2.3, 3.1)) * t)
            carrier = np.sin(2.0 * math.pi * 220.0 * t) + 0.5 * np.sin(2.0 * math.pi * 330.0 * t)
            buf[i0:i1] += (carrier * lfo * env * 0.16).astype(np.float32)[:, None]
        elif kind == "granular_shimmer":
            for _ in range(int((hi_s - lo_s) * rng.uniform(55.0, 110.0))):
                pos = i0 + int(rng.integers(0, max(1, n - 400)))
                g_len = int(rng.uniform(0.008, 0.032) * sr)
                gt = np.arange(g_len, dtype=np.float64) / float(sr)
                grain = np.sin(2.0 * math.pi * float(rng.uniform(2800.0, 11000.0)) * gt) * np.hanning(g_len) * float(rng.uniform(0.04, 0.11))
                add_stereo_at(buf, pos, grain.astype(np.float32), pan=float(rng.uniform(0.1, 0.9)))
        elif kind == "speech_formants":
            cursor = lo_s + 0.15
            while cursor < hi_s - 0.25:
                syl_dur = float(rng.uniform(0.09, 0.26))
                sn = int(syl_dur * sr)
                st = np.arange(sn, dtype=np.float64) / float(sr)
                f0 = float(rng.uniform(110.0, 240.0))
                glottal = np.sin(2.0 * math.pi * f0 * st) + 0.5 * np.sin(4.0 * math.pi * f0 * st)
                mod = 0.6 * np.sin(2.0 * math.pi * float(rng.uniform(350.0, 750.0)) * st) + 0.35 * np.sin(
                    2.0 * math.pi * float(rng.uniform(1100.0, 2200.0)) * st
                )
                add_stereo_at(buf, int(cursor * sr), ((0.4 * glottal + 0.6 * mod) * np.hanning(sn) * 0.18).astype(np.float32), pan=0.5)
                cursor += syl_dur + float(rng.uniform(0.07, 0.42))


def apply_room_reverb_and_master(
    buf: np.ndarray,
    rng: np.random.Generator,
    sr: int,
    *,
    hall_prob: float = 0.25,
) -> np.ndarray:
    """Apply subtle stereo early reflections or hall tail, soft saturation, and RMS-safe normalization."""
    is_hall = bool(rng.random() < hall_prob)
    wet = float(rng.uniform(0.18, 0.42)) if is_hall else float(rng.uniform(0.0, 0.22))
    if wet > 0.02:
        out = buf.copy()
        taps = (
            ((23.0, 0.36), (47.0, 0.28), (79.0, 0.21), (127.0, 0.15), (191.0, 0.10), (263.0, 0.06))
            if is_hall
            else ((19.0, 0.35), (37.0, 0.24), (61.0, 0.16), (97.0, 0.10))
        )
        for d_ms, gain in taps:
            d_samp = int(d_ms * 1e-3 * sr)
            if d_samp < buf.shape[0]:
                out[d_samp:, 0] += buf[:-d_samp, 1] * (wet * gain)
                out[d_samp:, 1] += buf[:-d_samp, 0] * (wet * gain)
        buf = out
    buf = buf + rng.normal(0.0, float(rng.uniform(0.0005, 0.004)), buf.shape).astype(np.float32)
    peak = float(np.max(np.abs(buf)))
    if peak > 1e-5:
        buf = np.tanh(buf / peak * float(rng.uniform(0.85, 1.35))) * float(rng.uniform(0.55, 0.92))
    return buf.astype(np.float32)


def hpss_harmonic_residual(
    stereo: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    *,
    soft_reverb: bool | None = None,
) -> np.ndarray:
    """Strip percussion via STFT Wiener soft-mask HPSS while preserving exact temporal alignment."""
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    n_samples = arr.shape[0]
    if n_samples < 2048:
        return arr.copy()

    nperseg = 2048
    noverlap = 1536
    # Use stereo mid magnitude to compute a coherent stereo harmonic soft-mask
    mid = 0.5 * (arr[:, 0] + arr[:, 1])
    _, _, z_mid = stft(mid, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
    mag = np.abs(z_mid).astype(np.float32)

    t_win = int(rng.choice([15, 19, 25]))
    f_win = int(rng.choice([15, 19, 23]))
    harm = median_filter(mag, size=(1, t_win), mode="nearest")
    perc = median_filter(mag, size=(f_win, 1), mode="nearest")

    power = float(rng.uniform(2.0, 3.5))
    margin = float(rng.uniform(1.4, 2.8))
    h_p = np.power(harm, power)
    p_p = np.power(perc * margin, power)
    mask_h = (h_p / (h_p + p_p + 1e-12)).astype(np.float32)

    out = np.empty((n_samples, 2), dtype=np.float32)
    for ch in range(2):
        _, _, z_ch = stft(arr[:, ch], fs=sr, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
        _, rec = istft(z_ch * mask_h, fs=sr, nperseg=nperseg, noverlap=noverlap, input_onesided=True)
        if len(rec) >= n_samples:
            out[:, ch] = rec[:n_samples].astype(np.float32)
        else:
            out[: len(rec), ch] = rec.astype(np.float32)
            out[len(rec) :, ch] = 0.0

    do_soft = bool(rng.random() < 0.45) if soft_reverb is None else bool(soft_reverb)
    if do_soft:
        cutoff_hz = float(rng.uniform(3200.0, 6800.0))
        sos_lp = butter(2, min(0.45 * sr, cutoff_hz) / (0.5 * sr), btype="lowpass", output="sos")
        out = sosfilt(sos_lp, out, axis=0).astype(np.float32)
        wet = float(rng.uniform(0.14, 0.30))
        rev = out.copy()
        for d_ms, gain in ((27.0, 0.35), (53.0, 0.24), (89.0, 0.15)):
            d_s = int(d_ms * 1e-3 * sr)
            if d_s < n_samples:
                rev[d_s:, 0] += out[:-d_s, 1] * (wet * gain)
                rev[d_s:, 1] += out[:-d_s, 0] * (wet * gain)
        out = rev

    rms_in = float(np.sqrt(np.mean(arr * arr) + 1e-10))
    rms_out = float(np.sqrt(np.mean(out * out) + 1e-10))
    if rms_out > 1e-5:
        gain = min(4.0, rms_in / rms_out)
        out = np.clip(out * gain, -1.0, 1.0).astype(np.float32)
    return out


def apply_disperser_stereo(
    stereo: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    *,
    min_lag_ms: float = 20.0,
    max_lag_ms: float = 110.0,
) -> tuple[np.ndarray, float]:
    """Apply randomized cascaded all-pass Disperser sweep to real stereo audio and return analytical lag (s)."""
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)

    sos = None
    lag_s = 0.0
    for _ in range(16):
        f0_hz = float(rng.uniform(52.0, 118.0))
        q_factor = float(rng.uniform(1.4, 3.2))
        stages = int(rng.integers(2, 7))
        cand_sos, cand_lag = disperser_allpass_sos(sr, f0_hz, q_factor, stages)
        if min_lag_ms * 1e-3 <= cand_lag <= max_lag_ms * 1e-3:
            sos, lag_s = cand_sos, cand_lag
            break
    if sos is None:
        sos, lag_s = disperser_allpass_sos(sr, 78.0, 2.2, 4)

    out = sosfilt(sos, arr.astype(np.float64), axis=0).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out = (out * (0.98 / peak)).astype(np.float32)
    return out, float(lag_s)
