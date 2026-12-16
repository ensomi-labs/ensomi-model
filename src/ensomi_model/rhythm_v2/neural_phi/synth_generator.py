# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Procedural synthetic DAW/audio physics generator for N1 Phi_theta training.

Generates zero-copyright-risk 44.1 kHz stereo audio clips with exact sub-millisecond
multi-rate targets across seven acoustic stress regimes (Disperser sweeps, drumless
strings/pads/flute/guitar, jazz piano swing & tuplets, continuous tempo ramps & odd
meters, and <55 ms fast rolls vs five adversarial confetti distractors).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from .base import (
    TARGET_PULSE_SIGMA_FRAMES_200,
    TARGET_ROLL_SIGMA_FRAMES_400,
    TARGET_TATUM_SIGMA_FRAMES_200,
)
from .features import FPS_50, FPS_200, FPS_400, TARGET_SR
from .synth_dsp import (
    add_stereo_at,
    apply_disperser_stereo,
    apply_room_reverb_and_master,
    disperser_allpass_sos,
    inject_adversarial_distractors,
    splat_gaussian_events,
    synth_flute_note,
    synth_hihat,
    synth_kick,
    synth_piano_or_guitar,
    synth_retrigger_grain,
    synth_snare,
    synth_soft_pad_chord,
)
from .synth_regimes_ext import (
    gen_granular_shimmer_ambient_breaks,
    gen_pure_lowband_pitch_glides,
    gen_quiet_foreground_soft_sweeps,
    gen_spoken_and_ambient_breaks,
    gen_weak_transient_orchestral_and_foley,
)

SYNTH_REGIMES: tuple[str, ...] = (
    "disperser_electronic",
    "drumless_strings_pads",
    "drumless_flute_guitar",
    "jazz_piano_tuplets",
    "tempo_ramp_odd_meter",
    "fast_rolls_vs_distractors",
    "break_and_formant_negatives",
    "spoken_and_ambient_breaks",
    "weak_transient_orchestral_and_foley",
    "quiet_foreground_soft_sweeps",
    "pure_lowband_pitch_glides",
    "granular_shimmer_ambient_breaks",
)

# Active regimes that do not natively synthesize Disperser; randomly augmented so disp_lag_s generalizes across all timbres
_CROSS_REGIME_DISPERSER_NAMES: frozenset[str] = frozenset(
    {
        "drumless_strings_pads",
        "drumless_flute_guitar",
        "jazz_piano_tuplets",
        "tempo_ramp_odd_meter",
        "fast_rolls_vs_distractors",
        "weak_transient_orchestral_and_foley",
        "quiet_foreground_soft_sweeps",
    }
)


@dataclass(frozen=True)
class SynthTargetBundle:
    """Exact multi-rate training targets synthesized alongside a 44.1 kHz stereo clip."""

    regime: str
    audio_stereo: np.ndarray  # (N, 2) float32
    sr: int
    duration_s: float
    pulse_attack: np.ndarray  # (T200,) float32
    pulse_attack_mask: np.ndarray  # (T200,) float32
    accent_heavy: np.ndarray  # (T200,) float32
    accent_sec: np.ndarray  # (T200,) float32
    accent_mask: np.ndarray  # (T200,) float32
    tatum_fine: np.ndarray  # (T200,) float32
    tatum_mask: np.ndarray  # (T200,) float32
    pulse_active: np.ndarray  # (T200,) float32
    pulse_active_mask: np.ndarray  # (T200,) float32
    sigma_pcenter: np.ndarray  # (T200,) float32
    sigma_mask: np.ndarray  # (T200,) float32
    disp_lag_s: np.ndarray  # (T200,) float32
    disp_mask: np.ndarray  # (T200,) float32
    hf_roll_density: np.ndarray  # (T400,) float32
    roll_prob_400: np.ndarray  # (T400,) float32
    roll_mask: np.ndarray  # (T400,) float32
    bar_novelty_50: np.ndarray  # (T50,) float32
    bar_phase_50: np.ndarray  # (T50,) float32
    bar_index_50: np.ndarray  # (T50,) int64
    bar_mask_50: np.ndarray  # (T50,) float32
    non_musical_break_mask: np.ndarray | None = None  # (T200,) float32


def _empty_events() -> dict[str, list[Any]]:
    return {
        "beats": [],
        "all_beats": [],
        "virtual_beats": [],
        "heavy": [],
        "sec": [],
        "tatum": [],
        "rolls": [],
        "roll_spans": [],
    }


def _fill_bar_metadata(
    beat_times: list[float],
    bar_beats: list[int],
    active_ranges: list[tuple[float, float]],
    t50: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times_50 = np.arange(t50, dtype=np.float64) / FPS_50
    bar_phase = np.zeros(t50, dtype=np.float32)
    bar_index = np.full(t50, -1, dtype=np.int64)
    bar_mask = np.zeros(t50, dtype=np.float32)
    downbeats: list[float] = []

    b_idx = 0
    cursor = 0
    while cursor < len(beat_times):
        m = bar_beats[cursor] if cursor < len(bar_beats) else 4
        t_start = beat_times[cursor]
        downbeats.append(t_start)
        next_idx = cursor + m
        if next_idx < len(beat_times):
            t_end = beat_times[next_idx]
        elif cursor + 1 < len(beat_times):
            t_end = t_start + (beat_times[cursor + 1] - t_start) * float(m)
        else:
            t_end = t_start + 2.0
        if t_end > t_start + 0.05:
            in_bar = (times_50 >= t_start) & (times_50 < t_end)
            bar_phase[in_bar] = ((times_50[in_bar] - t_start) / (t_end - t_start)).astype(np.float32)
            bar_index[in_bar] = b_idx
            bar_mask[in_bar] = 1.0
        b_idx += 1
        cursor = next_idx

    novelty_times = list(downbeats)
    for lo, hi in active_ranges:
        if lo > 0.05:
            novelty_times.append(lo)
        novelty_times.append(hi)
    bar_nov = splat_gaussian_events(np.asarray(novelty_times, dtype=np.float64), FPS_50, t50, sigma_frames=0.9)
    return bar_nov, bar_phase, bar_index, bar_mask


def _build_bundle(
    regime: str,
    buf: np.ndarray,
    sr: int,
    duration_s: float,
    events: dict[str, list[Any]],
    bar_beats: list[int],
    active_ranges: list[tuple[float, float]],
    sigma_val: float,
    disp_val: float,
    *,
    pulse_sigma_frames: float = TARGET_PULSE_SIGMA_FRAMES_200,
    tatum_sigma_frames: float = TARGET_TATUM_SIGMA_FRAMES_200,
    suppress_break_onsets: bool = True,
) -> SynthTargetBundle:
    t200 = max(4, int(math.ceil(duration_s * FPS_200)))
    t400 = t200 * 2
    t50 = (t200 + 3) // 4
    times_200 = np.arange(t200, dtype=np.float64) / FPS_200

    pulse_active = np.zeros(t200, dtype=np.float32)
    for lo, hi in active_ranges:
        pulse_active[(times_200 >= lo) & (times_200 <= hi)] = 1.0

    pulse_attack = splat_gaussian_events(
        np.asarray(events["beats"], dtype=np.float64), FPS_200, t200, sigma_frames=pulse_sigma_frames
    )
    pulse_mask = np.ones(t200, dtype=np.float32)
    for vt in events["virtual_beats"]:
        k = int(round(vt * FPS_200))
        pulse_mask[max(0, k - 3) : min(t200, k + 4)] = 0.0

    hf_roll = splat_gaussian_events(
        np.asarray(events["rolls"], dtype=np.float64),
        FPS_400,
        t400,
        sigma_frames=TARGET_ROLL_SIGMA_FRAMES_400,
    )
    roll_prob = np.zeros(t400, dtype=np.float32)
    for r_lo, r_hi in events["roll_spans"]:
        roll_prob[max(0, int(math.floor(r_lo * FPS_400))) : min(t400, int(math.ceil(r_hi * FPS_400)))] = 1.0
    roll_prob = np.maximum(roll_prob, hf_roll)

    bar_nov, bar_phase, bar_idx, bar_mask = _fill_bar_metadata(events["all_beats"], bar_beats, active_ranges, t50)
    ones_200 = np.ones(t200, dtype=np.float32)
    sig_act = float(np.clip(sigma_val, 0.006, 0.042))
    sig_brk = max(0.036, sig_act)
    sigma_arr = np.where(pulse_active > 0.5, sig_act, sig_brk).astype(np.float32)
    non_mus_brk = ((pulse_active < 0.1).astype(np.float32) if suppress_break_onsets else np.zeros(t200, dtype=np.float32))
    return SynthTargetBundle(
        regime=regime,
        audio_stereo=buf,
        sr=sr,
        duration_s=duration_s,
        pulse_attack=pulse_attack,
        pulse_attack_mask=pulse_mask,
        accent_heavy=splat_gaussian_events(
            np.asarray(events["heavy"], dtype=np.float64), FPS_200, t200, sigma_frames=pulse_sigma_frames
        ),
        accent_sec=splat_gaussian_events(
            np.asarray(events["sec"], dtype=np.float64), FPS_200, t200, sigma_frames=pulse_sigma_frames
        ),
        accent_mask=ones_200,
        tatum_fine=splat_gaussian_events(
            np.asarray(events["tatum"], dtype=np.float64), FPS_200, t200, sigma_frames=tatum_sigma_frames
        ),
        tatum_mask=ones_200.copy(),
        pulse_active=pulse_active,
        pulse_active_mask=ones_200.copy(),
        sigma_pcenter=sigma_arr,
        sigma_mask=ones_200.copy(),
        disp_lag_s=(np.full(t200, float(np.clip(disp_val, 0.0, 0.145)), dtype=np.float32) * pulse_active),
        disp_mask=ones_200.copy(),
        hf_roll_density=hf_roll,
        roll_prob_400=roll_prob,
        roll_mask=np.ones(t400, dtype=np.float32),
        bar_novelty_50=bar_nov,
        bar_phase_50=bar_phase,
        bar_index_50=bar_idx,
        bar_mask_50=bar_mask,
        non_musical_break_mask=non_mus_brk,
    )


def _gen_disperser_electronic(rng: np.random.Generator, duration_s: float, sr: int) -> SynthTargetBundle:
    n = int(round(duration_s * sr))
    buf = np.zeros((n, 2), dtype=np.float32)
    use_disp = bool(rng.random() < 0.78)
    kick_only_disp = bool(use_disp and rng.random() < 0.55)
    disp_sos, disp_lag_s = (
        disperser_allpass_sos(sr, float(rng.uniform(55.0, 115.0)), float(rng.uniform(1.5, 3.2)), int(rng.integers(2, 7)))
        if kick_only_disp
        else (None, 0.0)
    )
    kick, snare, hat = synth_kick(rng, sr, disp_sos), synth_snare(rng, sr), synth_hihat(rng, sr)

    base_bpm = float(rng.choice([85.0, 115.0, 128.0, 140.0, 150.0, 170.0])) * float(rng.uniform(0.95, 1.05))
    switch_t = duration_s * float(rng.uniform(0.45, 0.65))
    octave_mul = float(rng.choice([0.5, 1.0, 2.0]))
    if not (65.0 <= base_bpm * octave_mul <= 315.0):
        octave_mul = 1.0
    meter = int(rng.choice([4, 4, 4, 3, 5]))
    intro_break = float(rng.uniform(0.0, 1.4)) if rng.random() < 0.45 else 0.0

    pad = synth_soft_pad_chord([55.0, 110.0, 165.0, 220.0], max(0.5, duration_s - intro_break), sr, attack_s=0.04)
    add_stereo_at(buf, int(intro_break * sr), pad * 0.25, pan=0.5)

    events = _empty_events()
    bar_beats: list[int] = []
    t_cur, b_idx = intro_break + 0.08, 0
    while t_cur < duration_s - 0.15:
        period = 60.0 / (base_bpm if t_cur < switch_t else base_bpm * octave_mul)
        in_bar = b_idx % meter
        events["beats"].append(t_cur)
        events["all_beats"].append(t_cur)
        events["tatum"].append(t_cur)
        bar_beats.append(meter)

        if in_bar == 0 or (meter == 4 and in_bar == 2 and rng.random() < 0.65):
            add_stereo_at(buf, int(t_cur * sr), kick * 0.85, pan=0.5)
            events["heavy"].append(t_cur)
            d0, d1 = int(t_cur * sr), min(n, int((t_cur + 0.12) * sr))
            if d1 > d0:
                buf[d0:d1] *= np.linspace(0.25, 1.0, d1 - d0, dtype=np.float32)[:, None]
        elif in_bar in (1, 3) or (meter == 5 and in_bar == 3):
            add_stereo_at(buf, int(t_cur * sr), snare * 0.65, pan=float(rng.uniform(0.42, 0.58)))
            events["sec"].append(t_cur)

        for sub in range(1, 4):
            ts = t_cur + (sub / 4.0) * period
            if ts < duration_s - 0.05:
                add_stereo_at(buf, int(ts * sr), hat * (0.28 if sub == 2 else 0.16), pan=float(rng.uniform(0.3, 0.7)))
                events["tatum"].append(ts)
        t_cur += period
        b_idx += 1

    if intro_break > 0.35:
        inject_adversarial_distractors(buf, rng, sr, lo_s=0.0, hi_s=intro_break, kinds=("granular_shimmer", "lfo_warble_2_65hz"))
    if use_disp and disp_sos is None:
        buf, disp_lag_s = apply_disperser_stereo(buf, sr, rng)
    buf = apply_room_reverb_and_master(buf, rng, sr, hall_prob=0.15)
    return _build_bundle(
        "disperser_electronic",
        buf,
        sr,
        duration_s,
        events,
        bar_beats,
        [(intro_break, duration_s)],
        0.011 if use_disp else 0.008,
        disp_lag_s,
        pulse_sigma_frames=0.68,
        tatum_sigma_frames=0.62,
    )


def _gen_drumless_strings_pads(rng: np.random.Generator, duration_s: float, sr: int) -> SynthTargetBundle:
    n = int(round(duration_s * sr))
    buf = np.zeros((n, 2), dtype=np.float32)
    base_period = 60.0 / float(rng.uniform(56.0, 142.0))
    rubato_amp = float(rng.uniform(0.0, 0.07)) if rng.random() < 0.55 else 0.0
    meter = int(rng.choice([4, 4, 3, 5, 6]))
    use_outro_break = bool(rng.random() < 0.50)
    active_hi = duration_s * float(rng.uniform(0.58, 0.78)) if use_outro_break else duration_s
    transpose = float(2.0 ** (float(rng.integers(-5, 7)) / 12.0))
    chords = [
        [f * transpose for f in (130.81, 196.0, 246.94, 329.63)],
        [f * transpose for f in (146.83, 220.0, 261.63, 349.23)],
        [f * transpose for f in (110.0, 164.81, 220.0, 293.66)],
        [f * transpose for f in (174.61, 220.0, 261.63, 392.0)],
    ]

    events = _empty_events()
    bar_beats: list[int] = []
    t_cur, bar_i = 0.12, 0
    while t_cur < active_hi - 0.25:
        period = base_period * (1.0 + rubato_amp * math.sin(2.0 * math.pi * t_cur / max(2.0, duration_s)))
        chord = chords[bar_i % len(chords)]
        rest_b0 = bool(rng.random() < 0.28)
        use_3_4 = bool(meter == 4 and rng.random() < 0.30)
        for m_i in range(meter):
            tb = t_cur + m_i * period
            if tb >= active_hi:
                break
            events["all_beats"].append(tb)
            bar_beats.append(meter)
            if m_i == 0 and rest_b0:
                events["virtual_beats"].append(tb)
            else:
                events["beats"].append(tb)
                events["tatum"].append(tb)
                if m_i == 0:
                    events["heavy"].append(tb)
                elif m_i == 2:
                    events["sec"].append(tb)

        if use_3_4:
            for k in range(3):
                tc = t_cur + (k * 4.0 / 3.0) * period
                if tc < active_hi - 0.1:
                    pad = synth_soft_pad_chord(chord, (4.0 / 3.0) * period * 1.05, sr, attack_s=float(rng.uniform(0.04, 0.11)))
                    add_stereo_at(buf, int(tc * sr), pad * 0.55, pan=float(rng.uniform(0.35, 0.65)))
                    events["tatum"].append(tc)
                    events["sec"].append(tc)
        else:
            shift = 0.5 * period if rest_b0 else 0.0
            pad = synth_soft_pad_chord(chord, max(0.2, meter * period - shift) * 1.08, sr, attack_s=float(rng.uniform(0.05, 0.14)))
            add_stereo_at(buf, int((t_cur + shift) * sr), pad * 0.52, pan=0.5)
            for m_i in range(1, meter):
                tb = t_cur + m_i * period
                if tb < active_hi - 0.1:
                    note = synth_soft_pad_chord([chord[m_i % len(chord)] * 2.0], period * 0.95, sr, attack_s=float(rng.uniform(0.03, 0.07)))
                    add_stereo_at(buf, int(tb * sr), note * 0.30, pan=float(rng.uniform(0.25, 0.75)))
        t_cur += meter * period
        bar_i += 1

    if use_outro_break and active_hi < duration_s - 0.5:
        drone = synth_soft_pad_chord([110.0, 165.0, 220.0], duration_s - active_hi, sr, attack_s=0.6)
        add_stereo_at(buf, int(active_hi * sr), drone * 0.30, pan=0.5)
        inject_adversarial_distractors(buf, rng, sr, lo_s=active_hi, hi_s=duration_s, kinds=("granular_shimmer", "lfo_warble_2_65hz"))
    buf = apply_room_reverb_and_master(buf, rng, sr, hall_prob=0.55)
    return _build_bundle(
        "drumless_strings_pads",
        buf,
        sr,
        duration_s,
        events,
        bar_beats,
        [(0.12, active_hi)],
        float(rng.uniform(0.022, 0.036)),
        0.0,
        pulse_sigma_frames=0.90,
        tatum_sigma_frames=0.80,
    )


def _gen_acoustic_rubato_solo(rng: np.random.Generator, duration_s: float, sr: int) -> SynthTargetBundle:
    """Synthesize slow expressive rubato solo piano or strummed acoustic guitar (SMC-like acoustics)."""
    n = int(round(duration_s * sr))
    buf = np.zeros((n, 2), dtype=np.float32)
    is_piano = bool(rng.random() < 0.55)
    meter = int(rng.choice([3, 4, 4, 6]))
    base_period = 60.0 / float(rng.uniform(58.0, 132.0))
    rubato = float(rng.uniform(0.02, 0.08))
    transpose = float(2.0 ** (float(rng.integers(-5, 7)) / 12.0))
    scale = [f * transpose for f in (220.0, 246.94, 261.63, 293.66, 329.63, 349.23, 392.0, 440.0)]

    events = _empty_events()
    bar_beats: list[int] = []
    t_cur, bar_i = 0.12, 0
    while t_cur < duration_s - 0.25:
        period = base_period * (1.0 + rubato * math.sin(2.0 * math.pi * t_cur / max(2.5, duration_s)))
        root = scale[bar_i % 4] * 0.5
        for m_i in range(meter):
            tb = t_cur + m_i * period
            if tb >= duration_s - 0.10:
                break
            events["beats"].append(tb)
            events["all_beats"].append(tb)
            events["tatum"].append(tb)
            bar_beats.append(meter)
            if m_i == 0:
                events["heavy"].append(tb)
                strum_step = 0.0 if is_piano else float(rng.uniform(0.005, 0.011))
                for k_s, mult in enumerate((1.0, 1.5, 2.0, 2.5)):
                    w = synth_piano_or_guitar(root * mult, period * 1.9, sr, is_piano=is_piano)
                    add_stereo_at(buf, int((tb + k_s * strum_step) * sr), w * (0.34 if k_s == 0 else 0.24), pan=0.45 + 0.04 * k_s)
            else:
                if m_i == meter // 2:
                    events["sec"].append(tb)
                f_m = scale[(bar_i * 2 + m_i) % len(scale)]
                w = synth_piano_or_guitar(f_m, period * 1.15, sr, is_piano=is_piano)
                add_stereo_at(buf, int(tb * sr), w * 0.34, pan=float(rng.uniform(0.38, 0.62)))
            if rng.random() < 0.45:
                ts = tb + float(rng.uniform(0.47, 0.55)) * period
                if ts < duration_s - 0.08:
                    f_sub = scale[(bar_i + m_i + 3) % len(scale)] * 1.5
                    add_stereo_at(buf, int(ts * sr), synth_piano_or_guitar(f_sub, period * 0.6, sr, is_piano=is_piano) * 0.24, pan=0.55)
                    events["tatum"].append(ts)
        t_cur += meter * period
        bar_i += 1

    buf = apply_room_reverb_and_master(buf, rng, sr, hall_prob=0.60)
    return _build_bundle(
        "drumless_flute_guitar",
        buf,
        sr,
        duration_s,
        events,
        bar_beats,
        [(0.12, duration_s)],
        float(rng.uniform(0.016, 0.028)),
        0.0,
        pulse_sigma_frames=0.88,
        tatum_sigma_frames=0.78,
    )


def _gen_drumless_flute_guitar(rng: np.random.Generator, duration_s: float, sr: int) -> SynthTargetBundle:
    if rng.random() < 0.45:
        return _gen_acoustic_rubato_solo(rng, duration_s, sr)
    n = int(round(duration_s * sr))
    buf = np.zeros((n, 2), dtype=np.float32)
    meter = int(rng.choice([5, 5, 4, 3, 6]))
    bpm = float(rng.uniform(220.0, 305.0)) if (meter == 5 and rng.random() < 0.60) else float(rng.uniform(72.0, 165.0))
    period = 60.0 / bpm
    transpose = float(2.0 ** (float(rng.integers(-4, 6)) / 12.0))
    scale = [f * transpose for f in (293.66, 329.63, 369.99, 440.0, 493.88, 587.33, 659.25)]
    motif = [int(rng.integers(0, len(scale))) for _ in range(meter)]

    events = _empty_events()
    bar_beats: list[int] = []
    t_cur, bar_i = 0.10, 0
    while t_cur < duration_s - 0.2:
        for m_i in range(meter):
            tb = t_cur + m_i * period
            if tb >= duration_s - 0.08:
                break
            events["beats"].append(tb)
            events["all_beats"].append(tb)
            events["tatum"].append(tb)
            bar_beats.append(meter)

            freq = scale[(motif[m_i] + (bar_i % 2)) % len(scale)]
            add_stereo_at(buf, int(tb * sr), synth_flute_note(rng, freq, period * 0.98, sr) * (0.55 if m_i == 0 else 0.38), pan=0.45)
            if m_i == 0 or (meter == 5 and m_i == 3) or (meter in (4, 6) and m_i == meter // 2):
                add_stereo_at(buf, int(tb * sr), synth_piano_or_guitar(freq * 0.5, period * 1.8, sr, is_piano=False) * 0.42, pan=0.58)
                (events["heavy"] if m_i == 0 else events["sec"]).append(tb)
        t_cur += meter * period
        bar_i += 1

    buf = apply_room_reverb_and_master(buf, rng, sr, hall_prob=0.50)
    return _build_bundle(
        "drumless_flute_guitar",
        buf,
        sr,
        duration_s,
        events,
        bar_beats,
        [(0.10, duration_s)],
        float(rng.uniform(0.016, 0.028)),
        0.0,
        pulse_sigma_frames=0.88,
        tatum_sigma_frames=0.78,
    )


def _gen_jazz_piano_tuplets(rng: np.random.Generator, duration_s: float, sr: int) -> SynthTargetBundle:
    n = int(round(duration_s * sr))
    buf = np.zeros((n, 2), dtype=np.float32)
    period = 60.0 / float(rng.uniform(105.0, 235.0))
    meter = int(rng.choice([5, 4, 3]))
    swing_r = float(rng.uniform(0.56, 0.68))
    scale = [220.0, 261.63, 293.66, 311.13, 329.63, 392.0, 440.0, 523.25]
    brush = synth_hihat(rng, sr, dur=0.09)

    events = _empty_events()
    bar_beats: list[int] = []
    t_cur, bar_i = 0.08, 0
    while t_cur < duration_s - 0.2:
        tup = [(3, 2), (4, 3), (5, 2), (7, 3)][int(rng.integers(0, 4))] if (bar_i % 2 == 1 and meter >= 4) else None
        for m_i in range(meter):
            tb = t_cur + m_i * period
            if tb >= duration_s - 0.08:
                break
            events["beats"].append(tb)
            events["all_beats"].append(tb)
            events["tatum"].append(tb)
            bar_beats.append(meter)

            add_stereo_at(buf, int(tb * sr), synth_piano_or_guitar(scale[(bar_i + m_i) % 4] * 0.5, period * 0.95, sr, is_piano=True) * 0.45, pan=0.48)
            add_stereo_at(buf, int(tb * sr), brush * 0.14, pan=0.65)
            if m_i == 0:
                events["heavy"].append(tb)
                for f in (scale[0], scale[2], scale[4]):
                    add_stereo_at(buf, int(tb * sr), synth_piano_or_guitar(f, period * 1.4, sr, is_piano=True) * 0.30, pan=0.45)
            elif m_i in (2, 3):
                events["sec"].append(tb)

            if tup is None or m_i >= tup[1]:
                ts = tb + swing_r * period
                if ts < duration_s - 0.06:
                    add_stereo_at(buf, int(ts * sr), synth_piano_or_guitar(scale[(bar_i * 3 + m_i) % len(scale)], period * 0.5, sr, is_piano=True) * 0.34, pan=0.55)
                    events["tatum"].append(ts)

        if tup is not None:
            span_s = tup[1] * period
            for k in range(tup[0]):
                tt = t_cur + (k / float(tup[0])) * span_s
                if tt < duration_s - 0.05:
                    add_stereo_at(buf, int(tt * sr), synth_piano_or_guitar(scale[(k + bar_i) % len(scale)] * 1.5, span_s / tup[0] * 1.2, sr, is_piano=True) * 0.38, pan=0.56)
                    events["tatum"].append(tt)
                    if k > 0:
                        events["sec"].append(tt)
        t_cur += meter * period
        bar_i += 1

    buf = apply_room_reverb_and_master(buf, rng, sr)
    return _build_bundle("jazz_piano_tuplets", buf, sr, duration_s, events, bar_beats, [(0.08, duration_s)], 0.014, 0.0)


def _gen_tempo_ramp_odd_meter(rng: np.random.Generator, duration_s: float, sr: int) -> SynthTargetBundle:
    n = int(round(duration_s * sr))
    buf = np.zeros((n, 2), dtype=np.float32)
    kick, snare = synth_kick(rng, sr), synth_snare(rng, sr)
    events = _empty_events()
    bar_beats: list[int] = []
    t_cur = 0.08

    if bool(rng.random() < 0.45):
        t_bar = float(rng.uniform(1.15, 1.55))
        bar_i = 0
        while t_cur < duration_s - 0.2:
            m = (3, 4, 5, 6, 7)[bar_i % 5]
            period = t_bar / float(m)
            for k in range(m):
                tb = t_cur + k * period
                if tb >= duration_s - 0.05:
                    break
                events["beats"].append(tb)
                events["all_beats"].append(tb)
                events["tatum"].append(tb)
                bar_beats.append(m)
                add_stereo_at(buf, int(tb * sr), (kick * 0.80 if k == 0 else snare * 0.45), pan=0.5)
                if k == 0:
                    events["heavy"].append(tb)
                elif k == m // 2:
                    events["sec"].append(tb)
                add_stereo_at(buf, int(tb * sr), synth_piano_or_guitar(261.63 * (1.0 + 0.12 * k), period * 0.8, sr, is_piano=True) * 0.30, pan=0.45)
            t_cur += t_bar
            bar_i += 1
    else:
        bpm0, bpm1 = float(rng.uniform(62.0, 115.0)), float(rng.uniform(210.0, 320.0))
        if rng.random() < 0.35:
            bpm0, bpm1 = bpm1, bpm0
        meter, b_idx = int(rng.choice([4, 3, 5])), 0
        while t_cur < duration_s - 0.15:
            frac = min(1.0, max(0.0, t_cur / duration_s))
            period = 60.0 / (bpm0 * ((bpm1 / bpm0) ** (frac**1.15)))
            events["beats"].append(t_cur)
            events["all_beats"].append(t_cur)
            events["tatum"].append(t_cur)
            bar_beats.append(meter)
            in_bar = b_idx % meter
            if in_bar == 0:
                add_stereo_at(buf, int(t_cur * sr), kick * 0.72, pan=0.5)
                events["heavy"].append(t_cur)
            elif in_bar == 2:
                add_stereo_at(buf, int(t_cur * sr), snare * 0.48, pan=0.5)
                events["sec"].append(t_cur)
            f_p = 220.0 * (2.0 ** ((b_idx % 8) / 12.0))
            add_stereo_at(buf, int(t_cur * sr), synth_piano_or_guitar(f_p, period * 0.9, sr, is_piano=True) * 0.40, pan=0.48)
            ts = t_cur + 0.5 * period
            if ts < duration_s - 0.05:
                add_stereo_at(buf, int(ts * sr), synth_piano_or_guitar(f_p * 1.5, period * 0.45, sr, is_piano=True) * 0.25, pan=0.54)
                events["tatum"].append(ts)
            t_cur += period
            b_idx += 1

    buf = apply_room_reverb_and_master(buf, rng, sr)
    return _build_bundle(
        "tempo_ramp_odd_meter",
        buf,
        sr,
        duration_s,
        events,
        bar_beats,
        [(0.08, duration_s)],
        0.009,
        0.0,
        pulse_sigma_frames=0.68,
        tatum_sigma_frames=0.62,
    )


def _gen_fast_rolls_vs_distractors(rng: np.random.Generator, duration_s: float, sr: int) -> SynthTargetBundle:
    n = int(round(duration_s * sr))
    buf = np.zeros((n, 2), dtype=np.float32)
    period = 60.0 / float(rng.uniform(115.0, 210.0))
    kick, snare, grain = synth_kick(rng, sr), synth_snare(rng, sr), synth_retrigger_grain(rng, sr)

    events = _empty_events()
    bar_beats: list[int] = []
    t_cur, b_idx = 0.08, 0
    while t_cur < duration_s - 0.15:
        events["beats"].append(t_cur)
        events["all_beats"].append(t_cur)
        events["tatum"].append(t_cur)
        bar_beats.append(4)
        in_bar = b_idx % 4
        if in_bar in (0, 2):
            add_stereo_at(buf, int(t_cur * sr), kick * 0.78, pan=0.5)
            events["heavy"].append(t_cur)
        else:
            add_stereo_at(buf, int(t_cur * sr), snare * 0.60, pan=0.5)
            events["sec"].append(t_cur)

        if in_bar == 3 and (b_idx // 4) % 2 == 0:
            step_s = period / float(rng.choice([8, 12, 16, 24, 32, 48]))
            if 0.009 <= step_s <= 0.052:
                n_hits = max(4, int(min(period * 0.5, step_s * float(rng.integers(5, 13))) / step_s))
                r_lo = t_cur + 0.5 * period
                events["roll_spans"].append((r_lo, min(duration_s - 0.03, r_lo + n_hits * step_s)))
                for k in range(n_hits):
                    tr = r_lo + k * step_s
                    if tr < duration_s - 0.02:
                        add_stereo_at(buf, int(tr * sr), grain * (0.45 + 0.03 * min(k, 8)), pan=0.5)
                        events["rolls"].append(tr)
                        events["tatum"].append(tr)
        t_cur += period
        b_idx += 1

    inject_adversarial_distractors(buf, rng, sr, lo_s=0.0, hi_s=duration_s, kinds=("bass_osc_45hz", "static_loop_m34db", "granular_shimmer"))
    buf = apply_room_reverb_and_master(buf, rng, sr)
    return _build_bundle(
        "fast_rolls_vs_distractors",
        buf,
        sr,
        duration_s,
        events,
        bar_beats,
        [(0.08, duration_s)],
        0.008,
        0.0,
        pulse_sigma_frames=0.68,
        tatum_sigma_frames=0.62,
    )


def _gen_break_and_formant_negatives(rng: np.random.Generator, duration_s: float, sr: int) -> SynthTargetBundle:
    n = int(round(duration_s * sr))
    buf = np.zeros((n, 2), dtype=np.float32)
    add_stereo_at(buf, 0, synth_soft_pad_chord([98.0, 146.83, 196.0, 293.66], duration_s, sr, attack_s=0.5) * 0.32, pan=0.5)
    inject_adversarial_distractors(
        buf,
        rng,
        sr,
        lo_s=0.0,
        hi_s=duration_s,
        kinds=("bass_osc_45hz", "static_loop_m34db", "lfo_warble_2_65hz", "granular_shimmer", "speech_formants"),
    )
    buf = apply_room_reverb_and_master(buf, rng, sr)
    return _build_bundle("break_and_formant_negatives", buf, sr, duration_s, _empty_events(), [], [], 0.038, 0.0)


def generate_synthetic_clip(
    seed: int,
    *,
    regime: str | None = None,
    duration_s: float = 8.0,
    sr: int = TARGET_SR,
) -> SynthTargetBundle:
    """Deterministically synthesize one labeled 44.1 kHz stereo clip for a chosen or sampled regime."""
    rng = np.random.default_rng(seed)
    chosen = regime if regime is not None else str(SYNTH_REGIMES[int(rng.integers(0, len(SYNTH_REGIMES)))])
    dispatch = {
        "disperser_electronic": _gen_disperser_electronic,
        "drumless_strings_pads": _gen_drumless_strings_pads,
        "drumless_flute_guitar": _gen_drumless_flute_guitar,
        "jazz_piano_tuplets": _gen_jazz_piano_tuplets,
        "tempo_ramp_odd_meter": _gen_tempo_ramp_odd_meter,
        "fast_rolls_vs_distractors": _gen_fast_rolls_vs_distractors,
        "break_and_formant_negatives": _gen_break_and_formant_negatives,
        "spoken_and_ambient_breaks": lambda r, d, s: gen_spoken_and_ambient_breaks(
            r, d, s, _build_bundle, _empty_events
        ),
        "weak_transient_orchestral_and_foley": lambda r, d, s: gen_weak_transient_orchestral_and_foley(
            r, d, s, _build_bundle, _empty_events
        ),
        "quiet_foreground_soft_sweeps": lambda r, d, s: gen_quiet_foreground_soft_sweeps(
            r, d, s, _build_bundle, _empty_events
        ),
        "pure_lowband_pitch_glides": lambda r, d, s: gen_pure_lowband_pitch_glides(
            r, d, s, _build_bundle, _empty_events
        ),
        "granular_shimmer_ambient_breaks": lambda r, d, s: gen_granular_shimmer_ambient_breaks(
            r, d, s, _build_bundle, _empty_events
        ),
    }
    if chosen not in dispatch:
        raise ValueError(f"Unknown synthetic regime {chosen!r}; expected one of {SYNTH_REGIMES}")
    bundle = dispatch[chosen](rng, float(duration_s), int(sr))
    if chosen in _CROSS_REGIME_DISPERSER_NAMES and float(np.max(bundle.disp_lag_s)) <= 1e-6 and rng.random() < 0.24:
        wet, lag_s = apply_disperser_stereo(bundle.audio_stereo, bundle.sr, rng, min_lag_ms=22.0, max_lag_ms=105.0)
        bundle = replace(
            bundle,
            audio_stereo=wet,
            disp_lag_s=(bundle.pulse_active * np.float32(np.clip(lag_s, 0.0, 0.145))).astype(np.float32),
            disp_mask=np.ones_like(bundle.disp_mask),
        )
    return bundle
