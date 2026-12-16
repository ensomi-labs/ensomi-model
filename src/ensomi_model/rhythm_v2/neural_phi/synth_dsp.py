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


def synth_bowed_string_chord(
    freqs_hz: list[float],
    dur_s: float,
    sr: int,
    *,
    attack_s: float = 0.075,
    vibrato_hz: float = 5.2,
    brightness_hz: float = 1900.0,
) -> np.ndarray:
    """Synthesize a rich bowed orchestral string/woodwind chord with slow attack swell and body resonance."""
    n = max(32, int(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    vib_depth = np.minimum(1.0, t / max(0.08, attack_s * 1.4)) * 0.0042
    vib = np.cumsum(vib_depth * np.sin(2.0 * math.pi * vibrato_hz * t)) / float(sr)
    wav = np.zeros(n, dtype=np.float64)

    for idx_f, f in enumerate(freqs_hz):
        det = 1.0 + (0.0028 if idx_f % 2 == 0 else -0.0025)
        for voice_f, voice_gain in ((f, 1.0), (f * det, 0.55)):
            ph = 2.0 * math.pi * voice_f * (t + vib)
            for k in range(1, 8):
                if voice_f * k >= 0.42 * sr:
                    break
                wav += (voice_gain / (k**1.12)) * np.sin(k * ph)

    cutoff = float(np.clip(brightness_hz, 650.0, 0.40 * sr))
    sos_lp = butter(2, cutoff / (0.5 * sr), btype="lowpass", output="sos")
    wav = sosfilt(sos_lp, wav)
    atk = np.minimum(1.0, t / max(0.015, attack_s))
    rel = np.minimum(1.0, (dur_s - t) / max(0.015, min(0.28, 0.30 * dur_s)))
    wav *= (atk**1.6) * (rel**1.2)
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def synth_legato_piano_note(
    freq_hz: float,
    dur_s: float,
    sr: int,
    *,
    attack_s: float = 0.022,
    sustain_s: float = 1.15,
) -> np.ndarray:
    """Synthesize a soft-hammer legato acoustic piano note with long sustain-pedal resonance."""
    n = max(32, int(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    wav = np.zeros(n, dtype=np.float64)
    for k in range(1, 8):
        if freq_hz * k >= 0.42 * sr:
            break
        inh = 1.0 + 0.00028 * k * k
        tau = max(0.06, sustain_s / (0.65 + 0.45 * k))
        amp = (1.0 / (k**1.35)) * np.exp(-t / tau)
        wav += amp * np.sin(2.0 * math.pi * freq_hz * k * inh * t)
    atk = np.minimum(1.0, t / max(0.006, attack_s)) ** 1.4
    rel = np.minimum(1.0, (dur_s - t) / max(0.015, min(0.18, 0.25 * dur_s)))
    wav *= atk * rel
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def _synth_one_speech_syllable(rng: np.random.Generator, sr: int, syl_dur: float) -> np.ndarray:
    sn = max(64, int(syl_dur * sr))
    st = np.arange(sn, dtype=np.float64) / float(sr)
    f0_start = float(rng.uniform(95.0, 255.0))
    f0_end = f0_start * float(rng.uniform(0.84, 1.18))
    f0_t = f0_start + (f0_end - f0_start) * (st / max(1e-4, syl_dur))
    ph = 2.0 * math.pi * np.cumsum(f0_t) / float(sr)
    glottal = sum((1.0 / (k**1.15)) * np.sin(k * ph) for k in range(1, 7))

    f1 = float(rng.uniform(320.0, 820.0))
    f2 = float(rng.uniform(980.0, 2350.0))
    nyq = 0.5 * float(sr)
    sos1 = butter(2, [max(0.01, (f1 * 0.78) / nyq), min(0.92, (f1 * 1.25) / nyq)], btype="bandpass", output="sos")
    sos2 = butter(2, [max(0.01, (f2 * 0.80) / nyq), min(0.92, (f2 * 1.22) / nyq)], btype="bandpass", output="sos")
    voiced = (0.65 * sosfilt(sos1, glottal) + 0.45 * sosfilt(sos2, glottal)) * np.hanning(sn)

    # Optional sharp plosive consonant pop ("p/t/k/b/d") or sibilant fricative ("s/sh/ch")
    if rng.random() < 0.42:
        p_len = min(sn, max(32, int(float(rng.uniform(0.010, 0.026)) * sr)))
        pt = np.arange(p_len, dtype=np.float64) / float(sr)
        pop = rng.normal(0.0, 1.0, p_len) * np.exp(-pt / 0.005)
        sos_p = butter(2, [600.0 / nyq, 4200.0 / nyq], btype="bandpass", output="sos")
        voiced[:p_len] += 0.55 * sosfilt(sos_p, pop)
    if rng.random() < 0.45:
        f_len = min(sn, max(64, int(float(rng.uniform(0.032, 0.095)) * sr)))
        sib = rng.normal(0.0, 1.0, f_len) * np.hanning(f_len)
        sos_s = butter(3, [3200.0 / nyq, min(8800.0, 0.45 * sr) / nyq], btype="bandpass", output="sos")
        off = 0 if rng.random() < 0.5 else max(0, sn - f_len)
        voiced[off : off + f_len] += 0.35 * sosfilt(sos_s, sib)

    return (voiced / max(1e-6, float(np.max(np.abs(voiced))))).astype(np.float32)


def inject_realistic_speech_stream(
    buf: np.ndarray,
    rng: np.random.Generator,
    sr: int,
    *,
    lo_s: float,
    hi_s: float,
    gain: float = 0.42,
) -> None:
    """Inject aperiodic spoken dialogue / monologue phrases (zero musical pulse) into [lo_s, hi_s]."""
    cursor = float(lo_s) + float(rng.uniform(0.05, 0.45))
    pan = float(rng.uniform(0.42, 0.58))
    while cursor < hi_s - 0.18:
        n_syls = int(rng.integers(2, 7))
        for _ in range(n_syls):
            syl_dur = float(rng.uniform(0.08, 0.24))
            if cursor + syl_dur >= hi_s - 0.04:
                break
            syl = _synth_one_speech_syllable(rng, sr, syl_dur)
            amp = gain * float(rng.uniform(0.45, 1.05))
            add_stereo_at(buf, int(cursor * sr), syl * amp, pan=pan)
            cursor += syl_dur + float(rng.uniform(0.02, 0.14))
        cursor += float(rng.uniform(0.22, 1.15))


def inject_granular_foley_bed(
    buf: np.ndarray,
    rng: np.random.Generator,
    sr: int,
    *,
    lo_s: float,
    hi_s: float,
    density_per_s: float = 42.0,
    level: float = 0.14,
) -> None:
    """Inject aperiodic granular dust, vinyl crackle, and foley micro-pops that MUST NOT trigger beats/rolls."""
    span_s = max(0.0, float(hi_s) - float(lo_s))
    if span_s < 0.05:
        return
    n_events = max(4, int(round(span_s * density_per_s)))
    nyq = 0.5 * float(sr)
    sos_bp = butter(2, [1400.0 / nyq, min(11500.0, 0.45 * sr) / nyq], btype="bandpass", output="sos")
    for _ in range(n_events):
        t_pos = float(rng.uniform(lo_s, hi_s - 0.02))
        if rng.random() < 0.45:
            g_len = max(32, int(float(rng.uniform(0.003, 0.014)) * sr))
            gt = np.arange(g_len, dtype=np.float64) / float(sr)
            raw = rng.normal(0.0, 1.0, g_len) * np.exp(-gt / max(0.001, g_len / (3.0 * sr)))
            grain = sosfilt(sos_bp, raw)
        else:
            g_len = max(48, int(float(rng.uniform(0.008, 0.036)) * sr))
            gt = np.arange(g_len, dtype=np.float64) / float(sr)
            freq = float(rng.uniform(900.0, 9500.0))
            grain = np.sin(2.0 * math.pi * freq * gt) * np.hanning(g_len)
        peak = max(1e-6, float(np.max(np.abs(grain))))
        amp = level * float(rng.uniform(0.25, 1.15))
        add_stereo_at(buf, int(t_pos * sr), (grain / peak * amp).astype(np.float32), pan=float(rng.uniform(0.08, 0.92)))


def synth_soft_rising_sweep_with_cutoff(
    rng: np.random.Generator,
    rise_s: float,
    cutoff_s: float,
    sr: int,
    *,
    base_freq_hz: float | None = None,
) -> np.ndarray:
    """Synthesize a soft-attack rising breathy/filtered sweep ending in an abrupt sharp cutoff."""
    dur_s = max(0.06, float(rise_s) + float(cutoff_s))
    n = max(64, int(round(dur_s * sr)))
    n_rise = max(32, min(n - 16, int(round(rise_s * sr))))
    n_cut = max(16, n - n_rise)
    t = np.arange(n, dtype=np.float64) / float(sr)

    f0 = float(rng.uniform(220.0, 620.0)) if base_freq_hz is None else float(base_freq_hz)
    # Upward frequency / brightness swell with breathy upper-mid noise (re:Turning B30/B31 physics)
    f_t = f0 * (1.0 + float(rng.uniform(0.15, 0.55)) * (t / max(dur_s, 1e-4)))
    ph = 2.0 * math.pi * np.cumsum(f_t) / float(sr)
    tone = 0.65 * np.sin(ph) + 0.35 * np.sin(2.0 * ph) + 0.22 * np.sin(3.0 * ph) + 0.14 * np.sin(5.0 * ph)

    nyq = 0.5 * float(sr)
    bp_lo = float(rng.uniform(1200.0, 2600.0)) / nyq
    bp_hi = min(0.92, float(rng.uniform(5200.0, 9800.0)) / nyq)
    breath = sosfilt(butter(2, [bp_lo, max(bp_lo + 0.05, bp_hi)], btype="bandpass", output="sos"), rng.normal(0.0, 1.0, n))
    raw = 0.45 * tone + 0.65 * breath

    # Smooth convex rise over [0, rise_s], then abrupt sharp drop over [rise_s, rise_s + cutoff_s]
    env = np.empty(n, dtype=np.float64)
    env[:n_rise] = np.linspace(0.0, 1.0, n_rise) ** float(rng.uniform(1.2, 2.2))
    env[n_rise:] = np.linspace(1.0, 0.0, n_cut) ** 0.7
    wav = raw * env
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def synth_pure_lowband_pitch_glide(
    rng: np.random.Generator,
    dur_s: float,
    sr: int,
    *,
    f_start_hz: float | None = None,
    f_end_hz: float | None = None,
    disperser_sos: np.ndarray | None = None,
    hf_leak_gain: float = 0.0,
) -> np.ndarray:
    """Synthesize a pure low-band 176->52 Hz downward pitch-glide bass re-attack (near-zero >1.5 kHz)."""
    n = max(64, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = float(rng.uniform(135.0, 225.0)) if f_start_hz is None else float(f_start_hz)
    f1 = float(rng.uniform(42.0, 66.0)) if f_end_hz is None else float(f_end_hz)
    tau = float(rng.uniform(0.025, 0.065))
    phase = 2.0 * math.pi * (f1 * t + (f0 - f1) * tau * (1.0 - np.exp(-t / tau)))
    # Fundamental + mild lowpass-warm 2nd/3rd harmonic (kept strictly low-band!)
    wav = np.sin(phase) + 0.28 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase)
    atk = np.minimum(1.0, t / float(rng.uniform(0.004, 0.012)))
    rel = np.minimum(1.0, (dur_s - t) / min(0.035, 0.25 * dur_s))
    wav *= atk * rel * np.exp(-t / max(0.08, dur_s * 0.95))
    sos_lp = butter(3, min(0.40 * sr, float(rng.uniform(320.0, 520.0))) / (0.5 * sr), btype="lowpass", output="sos")
    wav = sosfilt(sos_lp, wav)
    if hf_leak_gain > 0.0:
        click = rng.normal(0.0, 1.0, n) * np.exp(-t / 0.005)
        wav = wav + float(hf_leak_gain) * click
    if disperser_sos is not None:
        wav = sosfilt(disperser_sos, np.pad(wav, (0, int(0.14 * sr))))[:n]
    return (wav / max(1e-6, float(np.max(np.abs(wav))))).astype(np.float32)


def inject_speech_formant_glides(
    buf: np.ndarray,
    rng: np.random.Generator,
    sr: int,
    *,
    lo_s: float,
    hi_s: float,
    target_rms: float = 0.032,
) -> None:
    """Inject dense continuous speech with 85-240 Hz F0 pitch glides (adversarial low-band/AGC negative)."""
    i0 = max(0, int(round(lo_s * sr)))
    i1 = min(buf.shape[0], int(round(hi_s * sr)))
    if i1 - i0 < 512:
        return
    tmp = np.zeros((i1 - i0, 2), dtype=np.float32)
    # 2-3 slightly overlapping voice layers eliminate long digital silence gaps (continuous -24..-32 dBFS speech)
    for _ in range(int(rng.integers(2, 4))):
        inject_realistic_speech_stream(tmp, rng, sr, lo_s=0.0, hi_s=(i1 - i0) / float(sr), gain=0.28)
    rms = float(np.sqrt(np.mean(tmp * tmp) + 1e-12))
    if rms > 1e-6:
        buf[i0:i1] += (tmp * (float(target_rms) / rms)).astype(np.float32)
