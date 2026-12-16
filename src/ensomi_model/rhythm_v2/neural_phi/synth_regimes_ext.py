# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Extended procedural acoustic regimes for N1 Phi_theta calibration.

Provides two upstream acoustic regimes complementing the seven base regimes in
`synth_generator.py`:
1. `spoken_and_ambient_breaks`: aperiodic spoken dialogue/monologues, speech/ambient
   intro-to-drop transitions, floating unpulsed rubato chords, and grand-pause breaks.
2. `weak_transient_orchestral_and_foley`: slow-attack bowed orchestral strings,
   legato chamber piano with sustain overlap, and subtle harmonic pulse embedded in
   dense non-metrical granular dust/crackle/foley.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .synth_dsp import (
    add_stereo_at,
    apply_room_reverb_and_master,
    inject_granular_foley_bed,
    inject_realistic_speech_stream,
    synth_bowed_string_chord,
    synth_hihat,
    synth_kick,
    synth_legato_piano_note,
    synth_piano_or_guitar,
    synth_snare,
    synth_soft_pad_chord,
)

_BuildBundleFn = Callable[..., Any]
_EmptyEventsFn = Callable[[], dict[str, list[Any]]]


def _fill_active_groove(
    buf: np.ndarray,
    rng: np.random.Generator,
    sr: int,
    lo_s: float,
    hi_s: float,
    events: dict[str, list[Any]],
    bar_beats: list[int],
) -> None:
    """Render a clean active drum+bass/piano groove into [lo_s, hi_s] and append exact targets."""
    bpm = float(rng.uniform(86.0, 182.0))
    period = 60.0 / bpm
    meter = int(rng.choice([4, 4, 4, 3, 5]))
    kick = synth_kick(rng, sr)
    snare = synth_snare(rng, sr)
    hat = synth_hihat(rng, sr)
    use_drums = bool(rng.random() < 0.72)
    root = float(rng.choice([110.0, 130.81, 146.83, 164.81, 196.0]))

    t_cur = lo_s + 0.02
    b_idx = 0
    while t_cur < hi_s - 0.08:
        in_bar = b_idx % meter
        events["beats"].append(t_cur)
        events["all_beats"].append(t_cur)
        events["tatum"].append(t_cur)
        bar_beats.append(meter)

        if use_drums:
            if in_bar == 0 or (meter == 4 and in_bar == 2 and rng.random() < 0.65):
                add_stereo_at(buf, int(t_cur * sr), kick * 0.82, pan=0.5)
                events["heavy"].append(t_cur)
            elif in_bar in (1, 3) or (meter == 5 and in_bar == 3):
                add_stereo_at(buf, int(t_cur * sr), snare * 0.60, pan=0.5)
                events["sec"].append(t_cur)
            for sub in (1, 2, 3):
                ts = t_cur + (sub / 4.0) * period
                if ts < hi_s - 0.04:
                    add_stereo_at(buf, int(ts * sr), hat * (0.24 if sub == 2 else 0.14), pan=0.56)
                    events["tatum"].append(ts)
        else:
            freq = root * (1.0 if in_bar == 0 else (1.5 if in_bar == 2 else 1.25))
            note = synth_piano_or_guitar(freq, period * 1.4, sr, is_piano=True)
            add_stereo_at(buf, int(t_cur * sr), note * (0.55 if in_bar == 0 else 0.38), pan=0.48)
            if in_bar == 0:
                events["heavy"].append(t_cur)
            elif in_bar == meter // 2:
                events["sec"].append(t_cur)
        t_cur += period
        b_idx += 1


def _fill_floating_unpulsed_piano(buf: np.ndarray, rng: np.random.Generator, sr: int, lo_s: float, hi_s: float) -> None:
    """Render sparse aperiodic rubato piano chords with long irregular holds (zero steady pulse)."""
    scale = [130.81, 146.83, 164.81, 196.0, 220.0, 246.94, 261.63, 293.66, 329.63]
    t_cur = lo_s + float(rng.uniform(0.15, 0.70))
    while t_cur < hi_s - 0.45:
        hold = float(rng.uniform(1.15, 3.60))
        base = scale[int(rng.integers(0, 5))]
        chord = [base, base * 1.25, base * 1.5, base * 2.0]
        for k_n, freq in enumerate(chord):
            spread = k_n * float(rng.uniform(0.03, 0.14))
            if t_cur + spread < hi_s - 0.10:
                wav = synth_legato_piano_note(freq, min(hold * 1.15, hi_s - t_cur), sr, attack_s=float(rng.uniform(0.025, 0.065)))
                add_stereo_at(buf, int((t_cur + spread) * sr), wav * 0.24, pan=0.38 + 0.07 * k_n)
        t_cur += hold


def gen_spoken_and_ambient_breaks(
    rng: np.random.Generator,
    duration_s: float,
    sr: int,
    build_bundle_fn: _BuildBundleFn,
    empty_events_fn: _EmptyEventsFn,
) -> Any:
    """Generate realistic unpulsed speech, ambient-foley, rubato breaks, and break-to-drop transitions."""
    n = int(round(duration_s * sr))
    buf = np.zeros((n, 2), dtype=np.float32)
    events = empty_events_fn()
    bar_beats: list[int] = []
    active_ranges: list[tuple[float, float]] = []
    mode_u = float(rng.random())

    if mode_u < 0.34:
        # Pure unpulsed spoken dialogue / vocal monologue with optional subtle room/pad ambience
        inject_realistic_speech_stream(buf, rng, sr, lo_s=0.0, hi_s=duration_s, gain=float(rng.uniform(0.35, 0.65)))
        if rng.random() < 0.50:
            pad = synth_soft_pad_chord([98.0, 146.83, 196.0], duration_s, sr, attack_s=0.8)
            add_stereo_at(buf, 0, pad * float(rng.uniform(0.08, 0.22)), pan=0.5)
        if rng.random() < 0.45:
            inject_granular_foley_bed(buf, rng, sr, lo_s=0.0, hi_s=duration_s, density_per_s=22.0, level=0.07)
        sigma_val = 0.036
    elif mode_u < 0.70:
        # Unpulsed spoken or ambient/foley intro -> sudden active musical drop (critical seam training)
        split_s = duration_s * float(rng.uniform(0.34, 0.64))
        if rng.random() < 0.62:
            inject_realistic_speech_stream(buf, rng, sr, lo_s=0.0, hi_s=split_s, gain=float(rng.uniform(0.28, 0.55)))
        else:
            pad = synth_soft_pad_chord([110.0, 164.81, 220.0, 293.66], split_s + 0.2, sr, attack_s=0.7)
            add_stereo_at(buf, 0, pad * 0.28, pan=0.5)
            inject_granular_foley_bed(buf, rng, sr, lo_s=0.0, hi_s=split_s, density_per_s=36.0, level=0.11)
        _fill_active_groove(buf, rng, sr, split_s, duration_s, events, bar_beats)
        active_ranges.append((split_s, duration_s))
        sigma_val = 0.013
    elif mode_u < 0.85:
        # Floating rubato solo piano / ambient shimmer break (zero steady pulse)
        _fill_floating_unpulsed_piano(buf, rng, sr, 0.0, duration_s)
        if rng.random() < 0.55:
            inject_granular_foley_bed(buf, rng, sr, lo_s=0.0, hi_s=duration_s, density_per_s=28.0, level=0.08)
        sigma_val = 0.035
    else:
        # Active groove -> grand pause / sustained fermata break -> active reprise
        p0 = duration_s * float(rng.uniform(0.28, 0.44))
        pause_lo = min(1.4, duration_s * 0.20)
        pause_hi = max(pause_lo + 0.15, min(4.2, duration_s * 0.34))
        p1 = min(duration_s - max(0.6, duration_s * 0.18), p0 + float(rng.uniform(pause_lo, pause_hi)))
        _fill_active_groove(buf, rng, sr, 0.08, p0, events, bar_beats)
        active_ranges.append((0.08, p0))
        if p1 > p0 + 0.2 and rng.random() < 0.65:
            ferm = synth_soft_pad_chord([130.81, 196.0, 261.63], p1 - p0, sr, attack_s=min(0.35, 0.4 * (p1 - p0)))
            add_stereo_at(buf, int(p0 * sr), ferm * 0.24, pan=0.5)
        if p1 < duration_s - 0.5:
            _fill_active_groove(buf, rng, sr, p1, duration_s, events, bar_beats)
            active_ranges.append((p1, duration_s))
        sigma_val = 0.014

    buf = apply_room_reverb_and_master(buf, rng, sr, hall_prob=0.45)
    return build_bundle_fn(
        "spoken_and_ambient_breaks",
        buf,
        sr,
        duration_s,
        events,
        bar_beats,
        active_ranges,
        sigma_val,
        0.0,
        pulse_sigma_frames=0.72,
        tatum_sigma_frames=0.65,
    )


def _render_bowed_orchestral_strings(
    buf: np.ndarray,
    rng: np.random.Generator,
    sr: int,
    duration_s: float,
    events: dict[str, list[Any]],
    bar_beats: list[int],
) -> tuple[float, float, float]:
    bpm0 = float(rng.uniform(48.0, 138.0))
    do_ramp = bool(rng.random() < 0.35)
    bpm1 = bpm0 * float(rng.uniform(1.18, 1.55)) if do_ramp else bpm0
    rubato = 0.0 if do_ramp else float(rng.uniform(0.01, 0.07))
    meter = int(rng.choice([3, 4, 4, 6, 5]))
    transpose = float(2.0 ** (float(rng.integers(-5, 7)) / 12.0))
    chords = [
        [f * transpose for f in (65.41, 130.81, 196.0, 261.63, 329.63)],
        [f * transpose for f in (73.42, 146.83, 220.0, 293.66, 349.23)],
        [f * transpose for f in (82.41, 164.81, 246.94, 329.63, 392.0)],
        [f * transpose for f in (87.31, 174.61, 261.63, 349.23, 440.0)],
    ]
    quiet_split = duration_s * 0.5 if rng.random() < 0.45 else -1.0
    quiet_gain = float(rng.uniform(0.28, 0.55))

    t_cur, b_idx = 0.12, 0
    while t_cur < duration_s - 0.20:
        frac = min(1.0, max(0.0, t_cur / max(1.0, duration_s)))
        bpm_now = bpm0 * ((bpm1 / bpm0) ** frac)
        period = (60.0 / bpm_now) * (1.0 + rubato * math.sin(2.0 * math.pi * frac))
        in_bar = b_idx % meter
        chord = chords[(b_idx // meter) % len(chords)]
        dyn = quiet_gain if (quiet_split > 0.0 and t_cur < quiet_split) else 1.0

        events["beats"].append(t_cur)
        events["all_beats"].append(t_cur)
        events["tatum"].append(t_cur)
        bar_beats.append(meter)

        atk_s = float(rng.uniform(0.035, 0.115))
        if in_bar == 0:
            events["heavy"].append(t_cur)
            sw = synth_bowed_string_chord(chord, period * 1.6, sr, attack_s=atk_s, brightness_hz=float(rng.uniform(1200.0, 2400.0)))
            add_stereo_at(buf, int(t_cur * sr), sw * (0.58 * dyn), pan=0.5)
        else:
            if in_bar == meter // 2:
                events["sec"].append(t_cur)
            sub_chord = [chord[0] * (1.0 if in_bar % 2 == 0 else 1.5), chord[(in_bar % 3) + 2]]
            sw = synth_bowed_string_chord(sub_chord, period * 1.15, sr, attack_s=atk_s * 0.85, brightness_hz=float(rng.uniform(1100.0, 2100.0)))
            add_stereo_at(buf, int(t_cur * sr), sw * (0.40 * dyn), pan=float(rng.uniform(0.32, 0.68)))
        t_cur += period
        b_idx += 1

    return 0.12, duration_s, float(rng.uniform(0.024, 0.036))


def _render_legato_chamber_piano(
    buf: np.ndarray,
    rng: np.random.Generator,
    sr: int,
    duration_s: float,
    events: dict[str, list[Any]],
    bar_beats: list[int],
) -> tuple[float, float, float]:
    base_period = 60.0 / float(rng.uniform(48.0, 134.0))
    rubato = float(rng.uniform(0.02, 0.07))
    meter = int(rng.choice([3, 4, 4, 6]))
    transpose = float(2.0 ** (float(rng.integers(-5, 7)) / 12.0))
    scale = [f * transpose for f in (196.0, 220.0, 246.94, 261.63, 293.66, 329.63, 392.0, 440.0)]

    t_cur, b_idx = 0.12, 0
    while t_cur < duration_s - 0.20:
        period = base_period * (1.0 + rubato * math.sin(2.0 * math.pi * t_cur / max(3.0, duration_s)))
        in_bar = b_idx % meter
        bar_i = b_idx // meter
        events["beats"].append(t_cur)
        events["all_beats"].append(t_cur)
        events["tatum"].append(t_cur)
        bar_beats.append(meter)

        atk_s = float(rng.uniform(0.016, 0.044))
        root = scale[bar_i % 4] * 0.5
        if in_bar == 0:
            events["heavy"].append(t_cur)
            for k_c, mult in enumerate((1.0, 1.5, 2.0, 2.5)):
                w = synth_legato_piano_note(root * mult, period * 2.4, sr, attack_s=atk_s, sustain_s=1.4)
                add_stereo_at(buf, int((t_cur + k_c * 0.008) * sr), w * (0.36 if k_c == 0 else 0.24), pan=0.42 + 0.05 * k_c)
        else:
            if in_bar == meter // 2:
                events["sec"].append(t_cur)
            f_mel = scale[(bar_i * 2 + in_bar) % len(scale)]
            w = synth_legato_piano_note(f_mel, period * 1.5, sr, attack_s=atk_s, sustain_s=1.1)
            add_stereo_at(buf, int(t_cur * sr), w * 0.34, pan=float(rng.uniform(0.38, 0.64)))
        if rng.random() < 0.45:
            ts = t_cur + 0.5 * period
            if ts < duration_s - 0.10:
                w_sub = synth_legato_piano_note(scale[(bar_i + in_bar + 3) % len(scale)] * 1.5, period * 0.9, sr, attack_s=atk_s)
                add_stereo_at(buf, int(ts * sr), w_sub * 0.22, pan=0.56)
                events["tatum"].append(ts)
        t_cur += period
        b_idx += 1

    return 0.12, duration_s, float(rng.uniform(0.018, 0.028))


def _render_subtle_pulse_over_granular_foley(
    buf: np.ndarray,
    rng: np.random.Generator,
    sr: int,
    duration_s: float,
    events: dict[str, list[Any]],
    bar_beats: list[int],
) -> tuple[float, float, float]:
    period = 60.0 / float(rng.uniform(76.0, 152.0))
    meter = int(rng.choice([4, 4, 3, 5]))
    intro_brk = duration_s * float(rng.uniform(0.20, 0.38)) if rng.random() < 0.35 else 0.08
    transpose = float(2.0 ** (float(rng.integers(-4, 6)) / 12.0))
    chords = [
        [f * transpose for f in (110.0, 164.81, 220.0, 277.18)],
        [f * transpose for f in (98.0, 146.83, 196.0, 246.94)],
        [f * transpose for f in (130.81, 196.0, 246.94, 329.63)],
        [f * transpose for f in (146.83, 220.0, 261.63, 329.63)],
    ]

    # Dense non-metrical granular dust / vinyl crackle / foley clicks spanning the ENTIRE clip (strictly off-target!)
    inject_granular_foley_bed(
        buf,
        rng,
        sr,
        lo_s=0.0,
        hi_s=duration_s,
        density_per_s=float(rng.uniform(28.0, 72.0)),
        level=float(rng.uniform(0.11, 0.22)),
    )

    t_cur, b_idx = intro_brk, 0
    while t_cur < duration_s - 0.15:
        in_bar = b_idx % meter
        chord = chords[(b_idx // meter) % len(chords)]
        events["beats"].append(t_cur)
        events["all_beats"].append(t_cur)
        events["tatum"].append(t_cur)
        bar_beats.append(meter)

        atk_s = float(rng.uniform(0.025, 0.080))
        if in_bar == 0:
            events["heavy"].append(t_cur)
            pad = synth_soft_pad_chord(chord, period * 1.9, sr, attack_s=atk_s)
            add_stereo_at(buf, int(t_cur * sr), pad * 0.48, pan=0.5)
        else:
            if in_bar == meter // 2:
                events["sec"].append(t_cur)
            sub_n = synth_legato_piano_note(chord[in_bar % len(chord)] * 1.5, period * 1.1, sr, attack_s=atk_s * 0.75)
            add_stereo_at(buf, int(t_cur * sr), sub_n * 0.34, pan=float(rng.uniform(0.35, 0.65)))
        t_cur += period
        b_idx += 1

    return intro_brk, duration_s, float(rng.uniform(0.022, 0.032))


def gen_weak_transient_orchestral_and_foley(
    rng: np.random.Generator,
    duration_s: float,
    sr: int,
    build_bundle_fn: _BuildBundleFn,
    empty_events_fn: _EmptyEventsFn,
) -> Any:
    """Generate soft-attack orchestral strings, legato chamber piano, and subtle-pulse-over-granular-foley clips."""
    n = int(round(duration_s * sr))
    buf = np.zeros((n, 2), dtype=np.float32)
    events = empty_events_fn()
    bar_beats: list[int] = []
    mode_u = float(rng.random())

    if mode_u < 0.38:
        lo_s, hi_s, sigma_val = _render_bowed_orchestral_strings(buf, rng, sr, duration_s, events, bar_beats)
        pulse_sig = 1.00
    elif mode_u < 0.70:
        lo_s, hi_s, sigma_val = _render_legato_chamber_piano(buf, rng, sr, duration_s, events, bar_beats)
        pulse_sig = 0.88
    else:
        lo_s, hi_s, sigma_val = _render_subtle_pulse_over_granular_foley(buf, rng, sr, duration_s, events, bar_beats)
        pulse_sig = 0.96

    buf = apply_room_reverb_and_master(buf, rng, sr, hall_prob=0.65)
    return build_bundle_fn(
        "weak_transient_orchestral_and_foley",
        buf,
        sr,
        duration_s,
        events,
        bar_beats,
        [(lo_s, hi_s)],
        sigma_val,
        0.0,
        pulse_sigma_frames=pulse_sig,
        tatum_sigma_frames=0.82,
    )
