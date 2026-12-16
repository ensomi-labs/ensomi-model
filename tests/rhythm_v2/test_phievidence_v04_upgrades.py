# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Dedicated unit & regression test suite for PhiEvidence v1.0 Freeze Upgrades (v0.4).

Covers every verifier-corrected requirement:
1. Features v2: 150-ch Weber-Fechner dB Local-AGC + macro loudness, exact 0.0 on -90 dBFS silence,
   separate s5 (0 ms bias) vs Inflect_+ & neg_flux, 8x-decimated 1024-pt STFT low-band glide cues,
   Hann-windowed 4.0 s ACF (zero backward boxcar leak), and dual v1/v2 extractor auto-detection.
2. l3_cache.py: _SCOPE_CACHE shared-times_200 & GC reuse collision immunity; tempo/width-invariant
   sigma-matched mass s_peak_l1 (no p96 crush on mixed 180 BPM sharp + 80 BPM soft strings).
3. l3_phys.py: properly normalized sigma_pcenter(t) consumption (+-30 frames, exact discrete unit
   area, no sqrt(2/3) cap, monotonic 4..38 ms shift/break/confetti margins).
4. phi0_v2.py: digital silence floor & Hann periodicity (no global -14.5 dB kill gate).
5. Neural v0.4: conformer_window=256 (5.12 s), BOTH gt_dataset & chart_dataset disp_lag_s=0
   clean-track poisoning fixes, no unverified osu! gap breaks, decoupled non_musical_break_mask,
   Poisson window conservation loss, and new soft-sweep / low-glide / speech-glide regimes.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ensomi_model.rhythm_v2.contracts import PhiEvidence
from ensomi_model.rhythm_v2.grounding.phi0_v2 import Phi0V2Extractor
from ensomi_model.rhythm_v2.ir import (
    L0EpochGauge,
    L1BeatKeyframe,
    L1BreakSpan,
    L1PulseEpoch,
    L2MicroSpan,
    MeterSpec,
    Rational,
    RhythmGrammarDocument,
)
from ensomi_model.rhythm_v2.neural_phi import (
    SYNTH_REGIMES,
    NeuralPhiConfig,
    NeuralPhiExtractorV1,
    PhiThetaModelConfig,
    PhiThetaNet,
    export_phi_theta_onnx,
    extract_multirate_features,
    generate_synthetic_clip,
)
from ensomi_model.rhythm_v2.neural_phi.chart_dataset import _build_chart_sample_dict
from ensomi_model.rhythm_v2.neural_phi.features import FEAT_DIM_200, FEAT_DIM_200_V1, FEAT_DIM_400, TARGET_SR
from ensomi_model.rhythm_v2.neural_phi.gt_dataset import load_packed_train_gt_bundle, sample_gt_batch_items
from ensomi_model.rhythm_v2.neural_phi.losses import (
    compute_multitask_loss,
    pairwise_disperser_delta_loss,
    poisson_window_conservation_loss,
)
from ensomi_model.rhythm_v2.neural_phi.synth_dsp import (
    add_stereo_at,
    apply_disperser_stereo,
    inject_granular_foley_bed,
    synth_bowed_string_chord,
    synth_hihat,
    synth_kick,
    synth_snare,
    synth_soft_pad_chord,
)
from ensomi_model.rhythm_v2.objective.l3_cache import _SCOPE_CACHE, _compute_sigma_matched_l1_peak, _sliding_max_1d, get_scope_cache
from ensomi_model.rhythm_v2.objective.l3_phys import L3PhysObjective


def _make_phi(
    duration_s: float,
    pa: np.ndarray,
    *,
    sigma: np.ndarray | None = None,
    active: np.ndarray | None = None,
    times_200: np.ndarray | None = None,
    backend_name: str = "test",
) -> PhiEvidence:
    t200 = len(pa)
    t400 = t200 * 2
    t50 = (t200 + 3) // 4
    ts2 = np.arange(t200, dtype=np.float64) / 200.0 if times_200 is None else times_200
    ts4 = np.arange(t400, dtype=np.float64) / 400.0
    ts5 = np.arange(t50, dtype=np.float64) / 50.0
    pa32 = pa.astype(np.float32)
    sig32 = np.full(t200, 0.012, dtype=np.float32) if sigma is None else sigma.astype(np.float32)
    act32 = np.full(t200, 0.96, dtype=np.float32) if active is None else active.astype(np.float32)
    emb = np.zeros((t50, 32), dtype=np.float32)
    ph = 2.0 * math.pi * ts5 / 2.0
    for k in range(1, 5):
        emb[:, 2 * (k - 1)] = np.cos(k * ph)
        emb[:, 2 * (k - 1) + 1] = np.sin(k * ph)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6
    return PhiEvidence(
        sr=TARGET_SR,
        start_s=0.0,
        duration_s=duration_s,
        times_200=ts2,
        pulse_attack=pa32,
        accent_heavy=pa32.copy(),
        accent_sec=(0.75 * pa32).astype(np.float32),
        tatum_fine=pa32.copy(),
        pulse_active=act32,
        sigma_pcenter=sig32,
        disp_lag_s=np.zeros(t200, dtype=np.float32),
        times_400=ts4,
        hf_roll_density=np.zeros(t400, dtype=np.float32),
        hf_retrig_wav=np.zeros(t400, dtype=np.float32),
        times_50=ts5,
        sim_embed_50=emb,
        bar_novelty_50=np.zeros(t50, dtype=np.float32),
        sub_wav_44k=np.zeros(100, dtype=np.float32),
        env_2khz=np.ones(100, dtype=np.float32),
        backend_name=backend_name,
    )


def _make_clock_doc(dur_s: float, period_s: float, anchor_s: float = 0.5, divs: list[int] | None = None) -> RhythmGrammarDocument:
    dur_us = int(round(dur_s * 1e6))
    p_us = int(round(period_s * 1e6))
    a_us = int(round(anchor_s * 1e6))
    n_q = max(2, int(math.ceil((dur_us - a_us) / p_us)))
    ep = L1PulseEpoch(
        id="ep0",
        rangeUs=(a_us, dur_us),
        keyframes=[
            L1BeatKeyframe(qRef=0, atUs=a_us),
            L1BeatKeyframe(qRef=n_q, atUs=a_us + n_q * p_us),
        ],
    )
    timeline = [L1BreakSpan(id="b0", rangeUs=(0, a_us)), ep] if a_us > 0 else [ep]
    l2 = (
        [L2MicroSpan(id="ms0", epochId="ep0", qStart=Rational(0, 1), qEnd=Rational(n_q, 1), divisions=divs, clipRangeUs=(a_us, dur_us))]
        if divs
        else []
    )
    return RhythmGrammarDocument(
        durationUs=dur_us,
        sampleRateHz=TARGET_SR,
        l0Gauges={"ep0": L0EpochGauge(epochId="ep0", meter=MeterSpec(numerator=4, denominator=4))},
        l1Timeline=timeline,
        l2MicroSpans=l2,
    )


def test_features_v2_silence_floor_hann_acf_and_channel_separation() -> None:
    """Verify Features v2 silence immunity, zero Hann-ACF backward leak, and separate s5/Inflect/neg_flux."""
    sr = TARGET_SR
    rng = np.random.default_rng(101)

    # 1. -90 dBFS digital silence stays exact 0.0 across all 150 + 24 channels
    sil = rng.normal(0.0, 10.0 ** (-90.0 / 20.0), (sr * 6, 2)).astype(np.float32)
    f_sil = extract_multirate_features(sil, sr, include_alignment_caches=False)
    assert f_sil.feat_200.shape[0] == FEAT_DIM_200 == 150
    assert f_sil.feat_400.shape[0] == FEAT_DIM_400 == 24
    assert float(np.max(np.abs(f_sil.feat_200))) == 0.0
    assert float(np.max(np.abs(f_sil.feat_400))) == 0.0

    # 2. Silence (-55 dBFS noise) -> sudden -8 dBFS drop at t=8.0 s: Hann ACF must NOT leak >=0.10 at t=7.5 s!
    buf = rng.normal(0.0, 0.0018, (sr * 16, 2)).astype(np.float32)
    kick = synth_kick(rng, sr)
    for k in range(16):
        add_stereo_at(buf, int((8.0 + k * 0.5) * sr), kick * 0.85, pan=0.5)
    f_step = extract_multirate_features(buf, sr, include_alignment_caches=False)
    t = f_step.times_200
    rcoh = f_step.feat_200[148] / 3.0
    assert float(np.interp(7.5, t, rcoh)) < 0.10, "Hann-windowed ACF leaked periodicity backwards into pre-drop silence!"
    assert float(np.interp(11.5, t, rcoh)) > 0.70, "Hann-windowed ACF failed to detect active 120 BPM drop!"

    # 3. Sharp s5 channel [96:102] localizes sharp kicks within <= 1 frame (5 ms), retained macro loudness tracks drop
    s5_mean = np.mean(f_step.feat_200[96:102], axis=0)
    for tk in (10.5, 11.0, 11.5, 12.0):
        mw = (t >= tk - 0.03) & (t <= tk + 0.03)
        err_ms = abs((float(t[mw][int(np.argmax(s5_mean[mw]))]) - tk) * 1000.0)
        assert err_ms <= 6.0, f"Sharp s5 timing shifted by {err_ms} ms"
    e_rel = f_step.feat_200[138]
    assert float(np.mean(e_rel[(t >= 2.0) & (t <= 6.0)])) < float(np.mean(e_rel[(t >= 9.0) & (t <= 14.0)])) - 0.8


def test_l3_cache_collision_immunity_and_no_p96_soft_crush() -> None:
    """Verify _SCOPE_CACHE cannot collide on shared times_200 or GC reuse, and soft beats survive loud drops."""
    _SCOPE_CACHE.clear()
    dur = 16.0
    t200 = np.arange(int(dur * 200), dtype=np.float64) / 200.0
    pa_a = np.zeros_like(t200)
    pa_b = np.zeros_like(t200)
    pa_a[1000] = 90.0
    pa_b[2000] = 90.0

    phi_a = _make_phi(dur, pa_a, times_200=t200, backend_name="a")
    phi_b = _make_phi(dur, pa_b, times_200=t200, backend_name="b")  # Shares EXACT same times_200 object!
    c_a = get_scope_cache(phi_a, 0, 16_000_000)
    c_b = get_scope_cache(phi_b, 0, 16_000_000)
    assert c_a is not c_b
    assert float(c_a.y_200[0, 1000]) == pytest.approx(90.0) and float(c_a.y_200[0, 2000]) == 0.0
    assert float(c_b.y_200[0, 2000]) == pytest.approx(90.0) and float(c_b.y_200[0, 1000]) == 0.0

    # GC address reuse safety
    phi_tmp = dataclasses.replace(phi_a, pulse_attack=(pa_a * 0.5).astype(np.float32))
    c_tmp = get_scope_cache(phi_tmp, 0, 16_000_000)
    assert float(c_tmp.y_200[0, 1000]) == pytest.approx(45.0)
    del phi_tmp
    gc.collect()

    # Stress Test A4: dense 180 BPM 5 ms drop (0..12 s) + soft 80 BPM 32 ms strings (12..16 s)
    pa_mix = np.zeros_like(t200)
    sig_mix = np.full_like(t200, 0.006)
    for k in range(36):
        tk = 0.25 + k * (60.0 / 180.0)
        if tk < 11.9:
            g = np.exp(-0.5 * ((t200 - tk) / 0.005) ** 2)
            pa_mix += g / (np.sum(g) * 0.005)
    sig_mix[t200 >= 12.0] = 0.032
    soft_ts = [12.3 + k * 0.75 for k in range(5) if 12.3 + k * 0.75 < 15.8]
    for tk in soft_ts:
        g = np.exp(-0.5 * ((t200 - tk) / 0.032) ** 2)
        pa_mix += g / (np.sum(g) * 0.005)
    phi_mix = _make_phi(dur, pa_mix, sigma=sig_mix)
    c_mix = get_scope_cache(phi_mix, 0, 16_000_000)
    soft_peak_med = float(np.median(np.interp(soft_ts, c_mix.ts_200, c_mix.s_peak_l1)))
    assert soft_peak_med >= 0.85, f"Soft 32 ms beats were crushed by loud 180 BPM drop: s_peak={soft_peak_med}"

    # Defensive guard: None / wrong-length / NaN sigma_pcenter never crashes or warns
    for bad_sig in (None, np.zeros(5, dtype=np.float32), np.full_like(t200, np.nan, dtype=np.float32)):
        phi_bad = dataclasses.replace(phi_a, sigma_pcenter=bad_sig)  # type: ignore[arg-type]
        c_bad = get_scope_cache(phi_bad, 0, 16_000_000)
        assert c_bad.sigma_200.shape == c_bad.ts_200.shape
        assert np.all(np.isfinite(c_bad.sigma_200)) and np.all(np.isfinite(c_bad.s_peak_l1))


def test_l3_phys_normalized_sigma_pcenter_monotonic_and_anticonfetti() -> None:
    """Verify wired sigma_pcenter has exact unit normalization across 4..38 ms (no sqrt(2/3) cap!)."""
    obj = L3PhysObjective()
    dur = 10.0
    t200 = np.arange(int(dur * 200), dtype=np.float64) / 200.0
    doc_true = _make_clock_doc(dur, 0.5, anchor_s=0.5)
    doc_shift = _make_clock_doc(dur, 0.5, anchor_s=0.58)
    doc_brk = RhythmGrammarDocument(durationUs=10_000_000, sampleRateHz=TARGET_SR, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, 10_000_000))])
    doc_conf16 = _make_clock_doc(dur, 0.5, anchor_s=0.5, divs=[16])

    shift_margins: list[float] = []
    for s_ms in (4.0, 14.0, 30.0, 38.0):
        s_s = s_ms * 1e-3
        pa = np.zeros_like(t200)
        for k in range(18):
            tk = 0.5 + k * 0.5
            g = np.exp(-0.5 * ((t200 - tk) / s_s) ** 2)
            pa += g / (np.sum(g) * 0.005)
        phi = _make_phi(dur, pa, sigma=np.full_like(t200, max(0.006, s_s)))
        cache = get_scope_cache(phi, 0, 10_000_000)
        beat_sp = float(np.median(np.interp([0.5 + k * 0.5 for k in range(2, 16)], cache.ts_200, cache.s_peak_l1)))
        assert beat_sp >= 0.95, f"Integral cap bug detected at sigma={s_ms}ms: s_peak={beat_sp}"

        e_tr = obj.evaluate(doc_true, phi).total_nats
        e_sh = obj.evaluate(doc_shift, phi).total_nats
        e_br = obj.evaluate(doc_brk, phi).total_nats
        e_cf = obj.evaluate(doc_conf16, phi).total_nats
        assert e_tr < e_sh - 12.0, f"Failed shift margin at {s_ms}ms"
        assert e_tr < e_br - 35.0, f"Failed break margin at {s_ms}ms (e_tr={e_tr:.2f}, e_br={e_br:.2f})"
        assert e_tr < e_cf - 40.0, f"Failed anti-confetti margin at {s_ms}ms"
        shift_margins.append(e_sh - e_tr)

    # Sharp 4 ms beats must have strictly larger shift precision margin than soft 30/38 ms beats
    assert shift_margins[0] > shift_margins[1] > shift_margins[2] > shift_margins[3]


def test_phi0_v2_quiet_pulse_vs_silence_and_shimmer_without_global_gate() -> None:
    """Verify Phi0V2 survives -30 dBFS quiet pulse after loud kicks while suppressing silence & shimmer."""
    sr = TARGET_SR
    rng = np.random.default_rng(77)
    kick = synth_kick(rng, sr)
    phi0 = Phi0V2Extractor()

    def run_strip(kind: str) -> float:
        buf = np.zeros((sr * 14, 2), dtype=np.float32)
        for k in range(8):
            add_stereo_at(buf, int((0.25 + k * 0.5) * sr), kick * 0.85, pan=0.5)
        i0, i1 = int(4.5 * sr), int(13.8 * sr)
        if kind == "sil":
            buf[i0:i1] = rng.normal(0.0, 10.0 ** (-90.0 / 20.0), (i1 - i0, 2)).astype(np.float32)
        elif kind == "shimmer":
            inject_granular_foley_bed(buf, rng, sr, lo_s=4.5, hi_s=13.8, density_per_s=60.0, level=0.1)
            buf[i0:i1] *= 0.0316 / max(1e-9, float(np.sqrt(np.mean(buf[i0:i1] ** 2))))
        elif kind == "quiet_pulse":
            for k in range(12):
                add_stereo_at(
                    buf,
                    int((5.0 + k * 0.75) * sr),
                    synth_soft_pad_chord([220.0, 277.18, 329.63], 0.65, sr, attack_s=0.05) * 0.05,
                    pan=0.5,
                )
        ev = phi0.extract(buf, sr)
        m = (ev.times_200 >= 5.5) & (ev.times_200 <= 13.0)
        return float(np.mean(ev.pulse_active[m]))

    assert run_strip("sil") <= 0.02
    assert run_strip("shimmer") <= 0.30
    assert run_strip("quiet_pulse") >= 0.55


def test_both_disp_lag_poisoning_fixes_and_no_unverified_chart_breaks(tmp_path: Path) -> None:
    """Verify BOTH gt_dataset.py:524 AND chart_dataset.py:352 set disp_mask=0 on clean real audio."""
    # 1. gt_dataset packed bundle: clean variant MUST have disp_mask == 0; disperser variant MUST have disp_mask > 0
    t200, t400, t50 = 400, 800, 100
    pack_path = tmp_path / "mini_gt_pack.npz"
    manifest = {
        "schema": "ensomi.rhythm_v2.gt_train_feature_pack.v3",
        "tracks": [
            {
                "prefix": "t0",
                "track_id": "botanica_biolab",
                "duration_s": 2.0,
                "variants": [
                    {"name": "clean", "disp_lag_s": 0.0},
                    {"name": "disperser", "disp_lag_s": 0.074},
                ],
            }
        ],
    }
    np.savez(
        pack_path,
        manifest_json=np.array(json.dumps(manifest)),
        t0_pulse_attack=np.zeros(t200, dtype=np.float32),
        t0_pulse_attack_mask=np.ones(t200, dtype=np.float32),
        t0_accent_heavy=np.zeros(t200, dtype=np.float32),
        t0_accent_sec=np.zeros(t200, dtype=np.float32),
        t0_tatum_fine=np.zeros(t200, dtype=np.float32),
        t0_pulse_active=np.ones(t200, dtype=np.float32),
        t0_sigma_pcenter=np.full(t200, 0.012, dtype=np.float32),
        t0_hf_roll_density=np.zeros(t400, dtype=np.float32),
        t0_roll_prob_400=np.zeros(t400, dtype=np.float32),
        t0_bar_novelty_50=np.zeros(t50, dtype=np.float32),
        t0_bar_phase_50=np.zeros(t50, dtype=np.float32),
        t0_bar_index_50=np.zeros(t50, dtype=np.int64),
        t0_bar_mask_50=np.ones(t50, dtype=np.float32),
        t0_v_clean_f200=np.zeros((FEAT_DIM_200, t200), dtype=np.int8),
        t0_v_clean_f400=np.zeros((FEAT_DIM_400, t400), dtype=np.int8),
        t0_v_disperser_f200=np.zeros((FEAT_DIM_200, t200), dtype=np.int8),
        t0_v_disperser_f400=np.zeros((FEAT_DIM_400, t400), dtype=np.int8),
    )
    loaded = load_packed_train_gt_bundle(pack_path)
    by_var = {t.variant: t for t in loaded}
    assert float(np.max(by_var["clean"].disp_mask)) == 0.0, "Clean GT track poisoned with disp_mask > 0!"
    assert float(np.mean(by_var["disperser"].disp_mask)) == pytest.approx(1.0)
    assert float(np.mean(by_var["disperser"].disp_lag_s)) == pytest.approx(0.074, abs=1e-4)

    # 2. chart_dataset: clean chart MUST have disp_mask == 0 AND >=3.5 s gap MUST leave pulse_active_mask == 0!
    rng = np.random.default_rng(12)
    stereo = rng.normal(0.0, 0.08, (TARGET_SR * 10, 2)).astype(np.float32)
    notes = np.array([0.5, 1.0, 1.5, 6.5, 7.0, 7.5], dtype=np.float64)  # 5.0 s unverified gap in [1.5, 6.5]
    mode_c, sample_c = _build_chart_sample_dict(
        stereo, TARGET_SR, notes, notes[:2], 10.0, rng, hpss_prob=0.0, disperser_prob=0.0, feat_dtype=np.float32
    )
    assert mode_c == "clean"
    assert float(np.max(sample_c["disp_mask"])) == 0.0, "Clean osu! chart poisoned with disp_mask > 0!"
    gap_slice = sample_c["pulse_active_mask"][int(2.2 * 200) : int(5.8 * 200)]
    assert float(np.max(gap_slice)) == 0.0, "Unverified >=3.5 s osu! chart gap labeled as break!"

    mode_d, sample_d = _build_chart_sample_dict(
        stereo, TARGET_SR, notes, notes[:2], 10.0, rng, hpss_prob=0.0, disperser_prob=1.0, feat_dtype=np.float32
    )
    assert mode_d == "disperser"
    assert float(np.max(sample_d["disp_mask"])) == 1.0
    assert float(np.max(sample_d["disp_lag_s"])) >= 0.015


def test_v04_model_conformer_window_regimes_conservation_and_dual_extractor(tmp_path: Path) -> None:
    """Verify v0.4 model config, new synth regimes, Poisson conservation, decoupled breaks, and v1/v2 extractor."""
    cfg = PhiThetaModelConfig()
    assert cfg.in_dim_200 == FEAT_DIM_200 == 150
    assert cfg.conformer_window == 256  # 5.12 s @ 50 Hz
    net_v04 = PhiThetaNet(cfg).eval()
    assert 1_800_000 <= net_v04.parameter_count() <= 2_500_000

    # Dual ONNX version auto-detection in NeuralPhiExtractorV1 (92-ch v1 vs 150-ch v2)
    net_v03 = PhiThetaNet(PhiThetaModelConfig(in_dim_200=FEAT_DIM_200_V1, conformer_window=100)).eval()
    onnx_v03 = tmp_path / "stub_v03.onnx"
    onnx_v04 = tmp_path / "stub_v04.onnx"
    rep_v03 = export_phi_theta_onnx(net_v03, onnx_v03, verify_lengths_s=(3.0,), benchmark_song_s=2.0)
    rep_v04 = export_phi_theta_onnx(net_v04, onnx_v04, verify_lengths_s=(3.0, 5.315), benchmark_song_s=2.0)
    assert rep_v03.parity_ok and rep_v03.max_abs_diff < 1e-4
    assert rep_v04.parity_ok and rep_v04.max_abs_diff < 1e-4

    pcm = np.random.default_rng(5).normal(0.0, 0.08, (TARGET_SR * 3, 2)).astype(np.float32)
    ext_v03 = NeuralPhiExtractorV1(NeuralPhiConfig(model_path=str(onnx_v03)))
    ext_v04 = NeuralPhiExtractorV1(NeuralPhiConfig(model_path=str(onnx_v04)))
    assert ext_v03._feature_version == "v1"
    assert ext_v04._feature_version == "v2"
    ext_v03.extract(pcm, TARGET_SR).validate()
    ext_v04.extract(pcm, TARGET_SR).validate()

    # New synthetic regimes + decoupled non_musical_break_mask
    assert "quiet_foreground_soft_sweeps" in SYNTH_REGIMES
    assert "pure_lowband_pitch_glides" in SYNTH_REGIMES
    for reg in ("quiet_foreground_soft_sweeps", "pure_lowband_pitch_glides"):
        clip = generate_synthetic_clip(404, regime=reg, duration_s=8.0)
        assert np.all(np.isfinite(clip.audio_stereo))
        assert float(np.max(clip.pulse_attack)) > 0.8
        assert float(np.max(clip.tatum_fine)) > 0.8

    # Poisson conservation loss: exact unit-mass prediction beats 4x inflated prediction
    t_len = 800
    tgt = torch.zeros(1, t_len)
    for k in (100, 200, 300, 500, 600, 700):
        tgt[0, k] = 1.0
    mask = torch.ones(1, t_len)
    z_good = torch.full((1, t_len), -8.0)
    for k in (100, 200, 300, 500, 600, 700):
        z_good[0, k - 1 : k + 2] = 0.5
    z_inflated = torch.full((1, t_len), 0.5)
    assert float(poisson_window_conservation_loss(z_good, tgt, mask).item()) < float(
        poisson_window_conservation_loss(z_inflated, tgt, mask).item()
    )

    # Decoupled break_quiet_onset_loss: non_musical_break_mask=0 zeroes out l_break_quiet!
    preds = net_v04(torch.randn(1, FEAT_DIM_200, 400), torch.randn(1, FEAT_DIM_400, 800))
    batch = {
        "pulse_attack": torch.zeros(1, 400),
        "pulse_attack_mask": torch.ones(1, 400),
        "accent_heavy": torch.zeros(1, 400),
        "accent_sec": torch.zeros(1, 400),
        "accent_mask": torch.ones(1, 400),
        "tatum_fine": torch.zeros(1, 400),
        "tatum_mask": torch.ones(1, 400),
        "pulse_active": torch.zeros(1, 400),
        "pulse_active_mask": torch.ones(1, 400),
        "non_musical_break_mask": torch.zeros(1, 400),
        "sigma_pcenter": torch.full((1, 400), 0.035),
        "sigma_mask": torch.ones(1, 400),
        "disp_lag_s": torch.zeros(1, 400),
        "disp_mask": torch.zeros(1, 400),
        "hf_roll_density": torch.zeros(1, 800),
        "roll_prob_400": torch.zeros(1, 800),
        "roll_mask": torch.ones(1, 800),
        "bar_novelty_50": torch.zeros(1, 100),
        "bar_phase_50": torch.zeros(1, 100),
        "bar_index_50": torch.full((1, 100), -1, dtype=torch.int64),
        "bar_mask_50": torch.zeros(1, 100),
        "is_chart": torch.zeros(1),
    }
    _, m0 = compute_multitask_loss(preds, batch)
    assert m0["l_break_quiet"] == 0.0
    batch["non_musical_break_mask"] = torch.ones(1, 400)
    _, m1 = compute_multitask_loss(preds, batch)
    assert m1["l_break_quiet"] > 0.0


def test_generic_gt_mask_diagnostics_and_val_probe_callback(tmp_path: Path) -> None:
    """Verify train.py uses generic mask-driven diagnostics and supports optional caller probe callbacks."""
    from ensomi_model.rhythm_v2.neural_phi.gt_dataset import CachedGTTrack
    from ensomi_model.rhythm_v2.neural_phi.train import TrainConfig, _evaluate_gt_mask_diagnostics, run_training

    t200, t400, t50 = 400, 800, 100
    f200 = np.zeros((FEAT_DIM_200, t200), dtype=np.float32)
    f200[138, 200:300] = -1.2  # quiet macro active section
    f400 = np.zeros((FEAT_DIM_400, t400), dtype=np.float32)
    pulse_active = np.ones(t200, dtype=np.float32)
    pulse_active[:100] = 0.0  # verified break region
    pulse_attack = np.zeros(t200, dtype=np.float32)
    pulse_attack[150] = 1.0
    pulse_attack[250] = 1.0
    sigma = np.full(t200, 0.011, dtype=np.float32)
    sigma[200:300] = 0.025  # soft/quiet region

    clean_tr = CachedGTTrack(
        track_id="synthetic_clean_fixture",
        duration_s=2.0,
        feat_200=f200,
        feat_400=f400,
        pulse_attack=pulse_attack,
        pulse_attack_mask=np.ones(t200, dtype=np.float32),
        accent_heavy=np.zeros(t200, dtype=np.float32),
        accent_sec=np.zeros(t200, dtype=np.float32),
        tatum_fine=np.zeros(t200, dtype=np.float32),
        pulse_active=pulse_active,
        sigma_pcenter=sigma,
        hf_roll_density=np.zeros(t400, dtype=np.float32),
        roll_prob_400=np.zeros(t400, dtype=np.float32),
        bar_novelty_50=np.zeros(t50, dtype=np.float32),
        bar_phase_50=np.zeros(t50, dtype=np.float32),
        bar_index_50=np.zeros(t50, dtype=np.int64),
        bar_mask_50=np.ones(t50, dtype=np.float32),
        variant="clean",
        disp_lag_s=np.zeros(t200, dtype=np.float32),
        disp_mask=np.zeros(t200, dtype=np.float32),
    )
    disp_tr = dataclasses.replace(
        clean_tr,
        variant="disperser",
        disp_lag_s=np.full(t200, 0.070, dtype=np.float32),
        disp_mask=pulse_active.copy(),
    )

    net = PhiThetaNet(PhiThetaModelConfig()).eval()
    diag = _evaluate_gt_mask_diagnostics(net, [clean_tr, disp_tr], torch.device("cpu"))
    for key in (
        "gt_brk_act_mean",
        "gt_brk_fpr_052",
        "gt_active_act_mean",
        "gt_soft_act_mean",
        "gt_soft_pk_mean",
        "gt_quiet_act_mean",
        "gt_quiet_pk_mean",
        "gt_sharp_pk_mean",
        "gt_clean_disp_ms",
        "gt_disp_mae_ms",
    ):
        assert key in diag and math.isfinite(diag[key]), f"Missing or non-finite generic GT diag {key}"

    cb_steps: list[int] = []

    def _probe_cb(
        _model: PhiThetaNet,
        _gts: list[CachedGTTrack],
        _dev: torch.device,
        step: int,
        val_m: dict[str, float],
    ) -> dict[str, float]:
        cb_steps.append(step)
        assert "loss" in val_m
        return {"custom_probe_metric": 0.1234}

    cfg = TrainConfig(
        out_dir=str(tmp_path / "cb_smoke"),
        device="cpu",
        max_steps=1,
        batch_size=2,
        chunk_s=4.0,
        synth_clips=4,
        val_synth_clips=2,
        chart_chunks=0,
        use_gt_tracks=False,
        use_chart_corpus=False,
        eval_every=1,
        log_every=1,
        seed=42,
    )
    summary = run_training(cfg, val_probe_callback=_probe_cb)
    assert cb_steps == [1]
    val_entries = [h["val"] for h in summary["history"] if "val" in h]
    assert val_entries and val_entries[-1]["custom_probe_metric"] == pytest.approx(0.1234, abs=1e-4)
    assert (tmp_path / "cb_smoke" / "train_history.json").is_file()


def test_four_stream_conservation_penalizes_accent_inflation() -> None:
    """Guardrail #10: 4-stream conservation loss strictly penalizes accent_heavy & accent_sec inflation."""
    t200, t400, t50 = 800, 1600, 200
    peaks = (100, 200, 300, 500, 600, 700)
    tgt_pa = torch.zeros(1, t200)
    tgt_ah = torch.zeros(1, t200)
    tgt_as = torch.zeros(1, t200)
    for idx_p, k in enumerate(peaks):
        tgt_pa[0, k] = 1.0
        if idx_p % 2 == 0:
            tgt_ah[0, k] = 1.0
        else:
            tgt_as[0, k] = 1.0

    def _calibrated_logits(tgt: torch.Tensor) -> torch.Tensor:
        z = torch.full_like(tgt, -8.0)
        for k in torch.nonzero(tgt[0] > 0.5, as_tuple=False).flatten().tolist():
            z[0, max(0, k - 1) : min(t200, k + 2)] = 0.3
        return z

    base_preds = {
        "pulse_attack_logit": _calibrated_logits(tgt_pa),
        "accent_heavy_logit": _calibrated_logits(tgt_ah),
        "accent_sec_logit": _calibrated_logits(tgt_as),
        "tatum_fine_logit": _calibrated_logits(tgt_pa),
        "pulse_active_logit": torch.full((1, t200), 4.0),
        "sigma_pcenter": torch.full((1, t200), 0.012),
        "disp_lag_s": torch.zeros(1, t200),
        "hf_roll_density_logit": torch.full((1, t400), -6.0),
        "roll_prob_400_logit": torch.full((1, t400), -6.0),
        "bar_novelty_50_logit": torch.full((1, t50), -6.0),
        "sim_embed_50": torch.nn.functional.normalize(torch.ones(1, t50, 32), dim=-1),
    }
    batch = {
        "pulse_attack": tgt_pa,
        "pulse_attack_mask": torch.ones(1, t200),
        "accent_heavy": tgt_ah,
        "accent_sec": tgt_as,
        "accent_mask": torch.ones(1, t200),
        "tatum_fine": tgt_pa,
        "tatum_mask": torch.ones(1, t200),
        "pulse_active": torch.ones(1, t200),
        "pulse_active_mask": torch.ones(1, t200),
        "non_musical_break_mask": torch.zeros(1, t200),
        "sigma_pcenter": torch.full((1, t200), 0.012),
        "sigma_mask": torch.ones(1, t200),
        "disp_lag_s": torch.zeros(1, t200),
        "disp_mask": torch.ones(1, t200),
        "hf_roll_density": torch.zeros(1, t400),
        "roll_prob_400": torch.zeros(1, t400),
        "roll_mask": torch.ones(1, t400),
        "bar_novelty_50": torch.zeros(1, t50),
        "bar_phase_50": torch.zeros(1, t50),
        "bar_index_50": torch.full((1, t50), -1, dtype=torch.int64),
        "bar_mask_50": torch.zeros(1, t50),
        "is_chart": torch.zeros(1),
    }

    _, m_cal = compute_multitask_loss(base_preds, batch)
    preds_as_inf = dict(base_preds)
    preds_as_inf["accent_sec_logit"] = torch.full((1, t200), 0.6, requires_grad=True)
    loss_as, m_as = compute_multitask_loss(preds_as_inf, batch)
    loss_as.backward()
    assert m_as["l_cons_sec"] > m_cal["l_cons_sec"] + 1.0
    assert m_as["l_cons"] > m_cal["l_cons"] + 0.9
    assert float(preds_as_inf["accent_sec_logit"].grad.mean().item()) > 0.0

    preds_ah_inf = dict(base_preds)
    preds_ah_inf["accent_heavy_logit"] = torch.full((1, t200), 0.6, requires_grad=True)
    loss_ah, m_ah = compute_multitask_loss(preds_ah_inf, batch)
    loss_ah.backward()
    assert m_ah["l_cons_heavy"] > m_cal["l_cons_heavy"] + 1.0
    assert float(preds_ah_inf["accent_heavy_logit"].grad.mean().item()) > 0.0


def test_l3_cache_gaussian_matched_filter_preserves_sharp_contrast() -> None:
    """Guardrail #10: localized Gaussian readout delivers >=3x sharper on/off contrast than +-2.2sigma flat boxcar."""
    dur = 12.0
    dt = 0.005
    t200 = np.arange(int(dur / dt), dtype=np.float64) * dt
    period = 60.0 / 300.0  # Fast 300 BPM (200 ms period, 50 ms quarter-beat — S4 regime that breaks +-2.2sigma boxcar)
    beat_ts = [0.10 + k * period for k in range(59)]
    qtr_ts = [t + 0.25 * period for t in beat_ts[:-1]]
    pa = np.zeros_like(t200)
    for tk in beat_ts:
        g = np.exp(-0.5 * ((t200 - tk) / 0.005) ** 2)
        pa += g / (np.sum(g) * dt)
    y_200 = np.vstack([pa, pa, 0.75 * pa, pa])
    sig_200 = np.full_like(t200, 0.020)

    s_gauss, med_gauss = _compute_sigma_matched_l1_peak(y_200, sig_200, dt)
    on_gauss = float(np.median(np.interp(beat_ts[2:-2], t200, s_gauss)))
    contrast_gauss_qtr = on_gauss - float(np.median(np.interp(qtr_ts[2:-2], t200, s_gauss)))
    contrast_gauss_med = on_gauss - med_gauss

    # Reference wide +-2.2 sigma flat boxcar + sliding_max(5) that caused 7x contrast collapse
    csum = np.concatenate([[0.0], np.cumsum(pa)])
    rad = int(round(2.2 * 0.020 / dt))
    idx = np.arange(len(t200), dtype=np.int64)
    mass_box = (csum[np.minimum(len(t200), idx + rad + 1)] - csum[np.maximum(0, idx - rad)]) * (dt / 0.9721931)
    s_box = _sliding_max_1d(np.clip(mass_box / max(float(np.percentile(mass_box, 95)), 0.25), 0.0, 1.25), 5)
    on_box = float(np.median(np.interp(beat_ts[2:-2], t200, s_box)))
    contrast_box_qtr = on_box - float(np.median(np.interp(qtr_ts[2:-2], t200, s_box)))
    contrast_box_med = on_box - float(np.median(s_box))

    assert contrast_gauss_qtr >= 0.85, f"Gaussian s_peak quarter-beat contrast too low: {contrast_gauss_qtr:.4f}"
    assert med_gauss < 0.10, f"Gaussian base_med_l1 too high: {med_gauss:.4f}"
    assert contrast_gauss_qtr >= 3.0 * max(contrast_box_qtr, 1e-4), (
        f"Expected >=3x sharper quarter-beat contrast vs flat boxcar: gauss={contrast_gauss_qtr:.4f}, box={contrast_box_qtr:.4f}"
    )
    assert contrast_gauss_med >= 3.0 * max(contrast_box_med, 1e-4), (
        f"Expected >=3x sharper median contrast vs flat boxcar: gauss={contrast_gauss_med:.4f}, box={contrast_box_med:.4f}"
    )


def test_phi0_v2_active_drop_stability_and_sigma_pcenter_calibration() -> None:
    """Guardrail #10: Phi0V2 sustains pulse_active on Disperser/sharp drops and calibrates 10-14 ms sigma_pcenter."""
    sr = TARGET_SR
    rng = np.random.default_rng(314)
    kick = synth_kick(rng, sr)
    snare = synth_snare(rng, sr)
    hat = synth_hihat(rng, sr)
    phi0 = Phi0V2Extractor()

    # 1. Loud 170 BPM Disperser-smeared drop (Bio Lab-like physics): zero false break, sharp 10-14.5 ms sigma
    buf_disp = np.zeros((sr * 12, 2), dtype=np.float32)
    p170 = 60.0 / 170.0
    t_cur, k = 0.20, 0
    while t_cur < 11.6:
        if k % 4 != 3 or k % 8 == 3:
            add_stereo_at(buf_disp, int(t_cur * sr), (kick if k % 2 == 0 else snare) * 0.85, pan=0.5)
        if t_cur + 0.5 * p170 < 11.6:
            add_stereo_at(buf_disp, int((t_cur + 0.5 * p170) * sr), hat * 0.35, pan=0.55)
        t_cur += p170
        k += 1
    buf_disp, _ = apply_disperser_stereo(buf_disp, sr, rng, min_lag_ms=60.0, max_lag_ms=85.0)
    ev_disp = phi0.extract(buf_disp, sr)
    m_disp = (ev_disp.times_200 >= 1.5) & (ev_disp.times_200 <= 10.5)
    assert float(np.mean(ev_disp.pulse_active[m_disp])) >= 0.90
    assert float(np.mean(ev_disp.pulse_active[m_disp] < 0.48)) == 0.0
    sig_disp_ms = float(np.median(ev_disp.sigma_pcenter[m_disp])) * 1000.0
    assert 10.0 <= sig_disp_ms <= 14.5, f"Disperser sharp drop sigma_pcenter miscalibrated: {sig_disp_ms:.2f} ms"

    # 2. Dry 120 BPM drum drop (with exact-zero gaps between hits): never trips -44 dB floor, 10-14.5 ms sigma
    buf_dry = np.zeros((sr * 10, 2), dtype=np.float32)
    for idx_b in range(18):
        tb = 0.25 + idx_b * 0.50
        add_stereo_at(buf_dry, int(tb * sr), (kick if idx_b % 2 == 0 else snare) * 0.85, pan=0.5)
    ev_dry = phi0.extract(buf_dry, sr)
    m_dry = (ev_dry.times_200 >= 1.5) & (ev_dry.times_200 <= 8.5)
    assert float(np.mean(ev_dry.pulse_active[m_dry])) >= 0.90
    sig_dry_ms = float(np.median(ev_dry.sigma_pcenter[m_dry])) * 1000.0
    assert 10.0 <= sig_dry_ms <= 14.5, f"Sharp dry drum sigma_pcenter miscalibrated: {sig_dry_ms:.2f} ms"

    # 3. Soft 90 ms bowed strings emit strictly wider sigma_pcenter (>= 18 ms) than sharp drums
    buf_str = np.zeros((sr * 10, 2), dtype=np.float32)
    for idx_b in range(12):
        add_stereo_at(
            buf_str,
            int((0.4 + idx_b * 0.75) * sr),
            synth_bowed_string_chord([130.81, 196.0, 261.63], 0.72, sr, attack_s=0.09) * 0.5,
            pan=0.5,
        )
    ev_str = phi0.extract(buf_str, sr)
    m_str = (ev_str.times_200 >= 1.5) & (ev_str.times_200 <= 8.5)
    sig_str_ms = float(np.median(ev_str.sigma_pcenter[m_str])) * 1000.0
    assert sig_str_ms >= 18.0 and sig_str_ms > sig_dry_ms + 4.0


def test_pairwise_disp_delta_loss_shimmer_regime_and_cross_regime_disperser() -> None:
    """Guardrail #10: pairwise delta loss breaks real-vs-synth shortcut; shimmer regime & cross-regime Disperser work."""
    # 1. Real-vs-synth shortcut fixture: pred_clean=85 ms, pred_wet=90 ms, true added delta=75 ms
    pred_disp = torch.tensor(
        [[0.085] * 200, [0.090] * 200],
        dtype=torch.float32,
        requires_grad=True,
    )
    clean_idx = torch.tensor([-1, 0], dtype=torch.int64)
    delta_tgt = torch.tensor([[0.0] * 200, [0.075] * 200], dtype=torch.float32)
    pair_mask = torch.tensor([[0.0] * 200, [1.0] * 200], dtype=torch.float32)
    loss_d, mae_ms = pairwise_disperser_delta_loss(pred_disp, clean_idx, delta_tgt, pair_mask)
    loss_d.backward()
    assert float(loss_d.item()) > 0.05
    assert mae_ms == pytest.approx(70.0, abs=0.5)
    # Gradient MUST push clean prediction DOWN (>0) and wet prediction UP (<0)!
    assert float(pred_disp.grad[0].mean().item()) > 0.0
    assert float(pred_disp.grad[1].mean().item()) < 0.0

    # 2. Paired GT batch sampling pairs (clean, disperser) and clears wet unpaired disp_mask
    from ensomi_model.rhythm_v2.neural_phi.gt_dataset import CachedGTTrack

    t200, t400, t50 = 1600, 3200, 400
    base_tr = CachedGTTrack(
        track_id="pair_test_gt",
        duration_s=8.0,
        feat_200=np.zeros((FEAT_DIM_200, t200), dtype=np.float32),
        feat_400=np.zeros((FEAT_DIM_400, t400), dtype=np.float32),
        pulse_attack=np.zeros(t200, dtype=np.float32),
        pulse_attack_mask=np.ones(t200, dtype=np.float32),
        accent_heavy=np.zeros(t200, dtype=np.float32),
        accent_sec=np.zeros(t200, dtype=np.float32),
        tatum_fine=np.zeros(t200, dtype=np.float32),
        pulse_active=np.ones(t200, dtype=np.float32),
        sigma_pcenter=np.full(t200, 0.012, dtype=np.float32),
        hf_roll_density=np.zeros(t400, dtype=np.float32),
        roll_prob_400=np.zeros(t400, dtype=np.float32),
        bar_novelty_50=np.zeros(t50, dtype=np.float32),
        bar_phase_50=np.zeros(t50, dtype=np.float32),
        bar_index_50=np.zeros(t50, dtype=np.int64),
        bar_mask_50=np.ones(t50, dtype=np.float32),
        variant="clean",
        disp_lag_s=np.zeros(t200, dtype=np.float32),
        disp_mask=np.zeros(t200, dtype=np.float32),
    )
    disp_tr = dataclasses.replace(
        base_tr,
        variant="disperser",
        disp_lag_s=np.full(t200, 0.072, dtype=np.float32),
        disp_mask=np.ones(t200, dtype=np.float32),
    )
    items, pairs = sample_gt_batch_items([base_tr, disp_tr], 4, 4.0, np.random.default_rng(7), lambda s, _r: s)
    assert len(items) == 4 and len(pairs) >= 1
    w_i, c_i, d_arr, m_arr = pairs[0]
    assert float(np.max(items[w_i]["disp_mask"])) == 0.0  # Unpaired bias cleared!
    assert float(np.mean(d_arr)) == pytest.approx(0.072, abs=1e-4)
    assert float(np.mean(m_arr)) == pytest.approx(1.0)
    assert c_i != w_i

    # 3. Procedural granular-shimmer ambient break negative regime + cross-regime Disperser on drumless clips
    assert "granular_shimmer_ambient_breaks" in SYNTH_REGIMES
    sh_clip = generate_synthetic_clip(1001, regime="granular_shimmer_ambient_breaks", duration_s=8.0)
    assert np.all(np.isfinite(sh_clip.audio_stereo))
    assert float(np.mean(sh_clip.pulse_active < 0.1)) >= 0.25
    assert sh_clip.non_musical_break_mask is not None and float(np.max(sh_clip.non_musical_break_mask)) == 1.0

    lags = [
        float(np.max(generate_synthetic_clip(500 + s, regime="drumless_strings_pads", duration_s=4.0).disp_lag_s))
        for s in range(20)
    ]
    assert any(v == 0.0 for v in lags) and any(v >= 0.020 for v in lags), f"Cross-regime Disperser missing: {lags}"
