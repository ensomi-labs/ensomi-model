# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Phase B (N1 Phi_theta) unit, invariance, ONNX parity, and holdout-isolation test suite."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from ensomi_model.rhythm_v2.contracts import GT_HOLDOUT_TRACK_IDS, GT_TRAIN_TRACK_IDS
from ensomi_model.rhythm_v2.neural_phi import (
    DIGITAL_SILENCE_RMS_FLOOR,
    OUTPUT_HEAD_NAMES,
    SYNTH_REGIMES,
    TARGET_ACCENT_SIGMA_FRAMES_200,
    TARGET_PULSE_SIGMA_FRAMES_200,
    TARGET_ROLL_SIGMA_FRAMES_400,
    TARGET_TATUM_SIGMA_FRAMES_200,
    NeuralPhiConfig,
    NeuralPhiExtractor,
    NeuralPhiExtractorV1,
    PhiThetaModelConfig,
    PhiThetaNet,
    TrainConfig,
    build_colab_notebook_dict,
    export_phi_theta_onnx,
    extract_multirate_features,
    gaussian_peak_to_hz_gain,
    generate_synthetic_clip,
    run_training,
    write_colab_notebook,
)
from ensomi_model.rhythm_v2.neural_phi.chart_dataset import (
    DEFAULT_HARD_HOLDOUT_PATH,
    HoldoutExclusionIndex,
    build_holdout_exclusion_index,
    load_holdout_exclusion_index,
    parse_osu_note_heads,
    save_holdout_exclusion_index,
)
from ensomi_model.rhythm_v2.neural_phi.eval_holdout import (
    average_precision_np,
    match_events_f1,
    pick_peaks_1d,
    roc_auc_np,
)
from ensomi_model.rhythm_v2.neural_phi.features import FEAT_DIM_200, FEAT_DIM_400
from ensomi_model.rhythm_v2.neural_phi.gt_dataset import (
    NEURAL_TRAIN_GT_TRACK_IDS,
    CachedGTTrack,
    _extract_gt_targets_from_rendered,
    load_packed_train_gt_bundle,
    load_train_gt_tracks,
    sample_gt_chunk_start_50,
    slice_gt_chunk,
)
from ensomi_model.rhythm_v2.neural_phi.losses import (
    accumulate_val_diagnostics,
    compute_multitask_loss,
    finalize_val_diagnostics,
    multibar_contrastive_loss,
    offset_marginalized_chart_bce,
)
from ensomi_model.rhythm_v2.neural_phi.synth_dsp import (
    apply_disperser_stereo,
    hpss_harmonic_residual,
    splat_gaussian_events,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE_B_ARTIFACT_DIR = Path("/Users/l/ensomi/ensomi-model/artifacts/rhythm-v2-phase-b-20261215")


def test_phi_theta_model_budget_and_shapes() -> None:
    cfg = PhiThetaModelConfig()
    net = PhiThetaNet(cfg).eval()
    n_params = net.parameter_count()
    assert 1_800_000 <= n_params <= 2_500_000, f"Unexpected param count: {n_params}"

    for t200 in (400, 613, 1024):  # Covers mod-4 == 0, mod-4 != 0, and exact Conformer window multiples
        x200 = torch.randn(2, cfg.in_dim_200, t200)
        x400 = torch.randn(2, cfg.in_dim_400, t200 * 2)
        out = net(x200, x400)
        assert tuple(out.keys()) == OUTPUT_HEAD_NAMES
        t50 = (t200 + 3) // 4
        assert out["pulse_attack_logit"].shape == (2, t200)
        assert out["sigma_pcenter"].shape == (2, t200)
        assert out["disp_lag_s"].shape == (2, t200)
        assert out["hf_roll_density_logit"].shape == (2, t200 * 2)
        assert out["roll_prob_400_logit"].shape == (2, t200 * 2)
        assert out["sim_embed_50"].shape == (2, t50, 32)
        assert out["bar_novelty_50_logit"].shape == (2, t50)

        assert float(out["sigma_pcenter"].min()) >= 0.005 - 1e-6
        assert float(out["sigma_pcenter"].max()) <= 0.045 + 1e-6
        assert float(out["disp_lag_s"].min()) >= 0.0
        norms = torch.linalg.norm(out["sim_embed_50"], dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_multirate_features_zero_drift_and_alignment() -> None:
    rng = np.random.default_rng(7)
    sr = 44100
    dur_s = 12.345
    pcm = rng.standard_normal((int(round(dur_s * sr)), 2), dtype=np.float32) * 0.1
    feats = extract_multirate_features(pcm, sr, start_s=2.5, include_alignment_caches=True)

    assert feats.sr == 44100
    assert feats.feat_200.shape[0] == FEAT_DIM_200
    assert feats.feat_400.shape[0] == FEAT_DIM_400
    assert feats.feat_400.shape[1] == feats.feat_200.shape[1] * 2
    assert len(feats.times_200) == feats.feat_200.shape[1]
    assert len(feats.times_400) == feats.feat_400.shape[1]
    assert np.allclose(np.diff(feats.times_200), 0.005, atol=1e-9)
    assert np.allclose(np.diff(feats.times_400), 0.0025, atol=1e-9)
    assert np.allclose(np.diff(feats.times_50), 0.020, atol=1e-9)
    assert feats.sub_wav_44k.shape == (pcm.shape[0],)
    assert np.all(np.isfinite(feats.feat_200))
    assert np.all(np.isfinite(feats.feat_400))


def test_synthetic_generator_all_seven_regimes() -> None:
    disp_seen = False
    for idx, regime in enumerate(SYNTH_REGIMES):
        clip = generate_synthetic_clip(500 + idx, regime=regime, duration_s=6.0)
        assert clip.audio_stereo.shape == (6 * 44100, 2)
        assert np.all(np.isfinite(clip.audio_stereo))
        assert clip.pulse_attack.shape == (1200,)
        assert clip.hf_roll_density.shape == (2400,)
        assert clip.bar_novelty_50.shape == (300,)
        if regime == "disperser_electronic":
            for s in range(10):
                c2 = generate_synthetic_clip(700 + s, regime=regime, duration_s=4.0)
                if float(np.max(c2.disp_lag_s)) >= 0.015:
                    disp_seen = True
                    break
        if regime == "fast_rolls_vs_distractors":
            assert float(np.max(clip.hf_roll_density)) > 0.5
        if regime == "break_and_formant_negatives":
            assert float(np.max(clip.pulse_active)) == 0.0
            assert float(np.max(clip.hf_roll_density)) == 0.0
    assert disp_seen, "Expected Disperser regime to produce >=15 ms all-pass group delay"


def test_holdout_isolation_strictly_enforced_in_loaders(tmp_path: Path) -> None:
    for hid in GT_HOLDOUT_TRACK_IDS:
        with pytest.raises(ValueError, match="Holdout track isolation violation"):
            load_train_gt_tracks(track_ids=(hid,))

    excl = build_holdout_exclusion_index()
    assert isinstance(excl, HoldoutExclusionIndex)
    if DEFAULT_HARD_HOLDOUT_PATH.is_file():
        assert len(excl.excluded_set_ids) >= 100
        assert len(excl.excluded_audio_sha256) >= 100

    # Verify osu HitObjects parser extracts note-heads without ever reading TimingPoints
    osu_file = tmp_path / "sample.osu"
    osu_file.write_text(
        "[TimingPoints]\n0,500,4,1,0,100,1,0\n[HitObjects]\n"
        "64,192,1000,1,0,0:0:0:0:\n192,192,1000,1,0,0:0:0:0:\n"
        "320,192,1250,1,8,0:0:0:0:\n64,192,1500,1,0,0:0:0:0:\n",
        encoding="utf-8",
    )
    notes, heavy = parse_osu_note_heads((osu_file,))
    assert np.allclose(notes, [1.0, 1.25, 1.5])
    assert np.allclose(heavy, [1.0, 1.25])  # 1.0 is a 2-note chord, 1.25 has clap hitsound bit (8)


def test_offset_marginalized_loss_and_multibar_contrastive_loss() -> None:
    # Build sharp logit peaks at frame 100, 200, 300; shift targets by +3 frames (+15 ms)
    t_len = 400
    logits = torch.full((2, t_len), -4.0, requires_grad=True)
    with torch.no_grad():
        for p in (100, 200, 300):
            logits[:, p] = 4.0

    tgt_aligned = torch.zeros(2, t_len)
    tgt_shifted = torch.zeros(2, t_len)
    tgt_wrong = torch.zeros(2, t_len)
    for p in (100, 200, 300):
        tgt_aligned[:, p] = 1.0
        tgt_shifted[:, p + 3] = 1.0  # +15 ms global mapper offset (within [-25, +25] ms grid!)
        tgt_wrong[:, p + 25] = 1.0  # completely unaligned (+125 ms)
    mask = torch.ones(2, t_len)

    loss_aligned = offset_marginalized_chart_bce((logits,), (tgt_aligned,), (mask,), (5.0,))
    loss_shifted = offset_marginalized_chart_bce((logits,), (tgt_shifted,), (mask,), (5.0,))
    loss_wrong = offset_marginalized_chart_bce((logits,), (tgt_wrong,), (mask,), (5.0,))

    assert float(loss_shifted.item()) < float(loss_wrong.item()) * 0.5
    assert abs(float(loss_shifted.item()) - float(loss_aligned.item())) < 0.05
    loss_shifted.backward()
    assert logits.grad is not None and bool(torch.isfinite(logits.grad).all())

    # Multi-bar InfoNCE contrastive loss: aligned repeating bar embeddings should score lower than random
    t50 = 120
    phase = (torch.arange(t50, dtype=torch.float32) % 30) / 30.0
    bidx = torch.arange(t50, dtype=torch.int64) // 30
    vmask = torch.ones(1, t50)
    angles = phase * 2.0 * np.pi
    good_emb = torch.zeros(1, t50, 32)
    good_emb[0, :, 0] = torch.cos(angles)
    good_emb[0, :, 1] = torch.sin(angles)
    rand_emb = torch.nn.functional.normalize(torch.randn(1, t50, 32), p=2.0, dim=-1)

    l_good = multibar_contrastive_loss(good_emb, phase[None], bidx[None], vmask)
    l_rand = multibar_contrastive_loss(rand_emb, phase[None], bidx[None], vmask)
    assert float(l_good.item()) < float(l_rand.item())


def test_smoke_training_onnx_parity_and_extractor_contract(tmp_path: Path) -> None:
    run_dir = tmp_path / "smoke_run"
    cfg = TrainConfig(
        out_dir=str(run_dir),
        device="cpu",
        max_steps=3,
        batch_size=4,
        chunk_s=4.0,
        synth_clips=8,
        val_synth_clips=7,
        chart_chunks=0,
        use_gt_tracks=False,
        use_chart_corpus=False,
        eval_every=3,
        log_every=3,
        seed=123,
    )
    summary = run_training(cfg)
    ckpt_path = Path(summary["best_ckpt"])
    assert ckpt_path.is_file()
    assert np.isfinite(summary["best_val_loss"])

    # Export ONNX & verify < 1e-3 parity across multiple modulo lengths
    from ensomi_model.rhythm_v2.neural_phi import load_phi_theta_checkpoint

    model = load_phi_theta_checkpoint(ckpt_path, device="cpu")
    onnx_path = tmp_path / "phi_theta_smoke.onnx"
    rep = export_phi_theta_onnx(model, onnx_path, verify_lengths_s=(3.0, 4.135), benchmark_song_s=6.0)
    assert rep.parity_ok, f"ONNX parity failed: max_abs_diff={rep.max_abs_diff}"
    assert rep.max_abs_diff < 1e-3

    # Verify NeuralPhiExtractorV1 satisfies protocol and emits validated PhiEvidence (both short & chunked)
    ext = NeuralPhiExtractorV1(NeuralPhiConfig(model_path=str(onnx_path), batch_chunk_s=4.0))
    assert isinstance(ext, NeuralPhiExtractor)
    rng = np.random.default_rng(42)
    pcm = rng.standard_normal((int(6.5 * 44100), 2), dtype=np.float32) * 0.1
    phi = ext.extract(pcm, 44100, start_s=1.25)
    phi.validate()
    assert phi.backend_name == "n1_phi_theta"
    assert phi.hf_retrig_wav.shape == phi.times_400.shape
    assert phi.sim_embed_50.shape == (len(phi.times_50), 32)


def test_colab_notebook_and_eval_metrics_helpers(tmp_path: Path) -> None:
    nb = build_colab_notebook_dict()
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
    out_nb = write_colab_notebook(tmp_path / "launch.ipynb")
    loaded = json.loads(out_nb.read_text(encoding="utf-8"))
    assert loaded["nbformat"] == 4

    # Metric sanity: perfect predictions score 1.0 PR-AUC / ROC-AUC / F1
    y = np.array([0, 0, 1, 0, 1, 0, 0, 1], dtype=np.float32)
    s_good = np.array([0.05, 0.1, 0.95, 0.2, 0.9, 0.1, 0.05, 0.85], dtype=np.float32)
    assert average_precision_np(y, s_good) == pytest.approx(1.0)
    assert roc_auc_np(y, s_good) == pytest.approx(1.0)

    curve = np.zeros(400, dtype=np.float32)
    gt_t = np.array([0.5, 1.0, 1.5], dtype=np.float64)
    for t in gt_t:
        curve[int(round(t * 200))] = 0.9
    pks = pick_peaks_1d(curve, 200.0, threshold=0.4, min_dist_s=0.1)
    m = match_events_f1(pks, gt_t, tol_s=0.025)
    assert m["f1"] == pytest.approx(1.0)


def test_tier1_arch_checker_passes_with_phase_b_modules() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "check_rhythm_v2_arch.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Tier-1 check failed:\n{res.stdout}\n{res.stderr}"


def test_v02_hpss_disperser_exclusions_and_tempo_slice(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    tone = 0.35 * np.sin(2.0 * np.pi * 220.0 * t)
    clicks = np.zeros_like(t)
    clicks[sr // 2 : sr // 2 + 24] = 0.9
    stereo = np.stack([tone + clicks, tone + clicks], axis=1).astype(np.float32)

    harm = hpss_harmonic_residual(stereo, sr, rng, soft_reverb=False)
    assert harm.shape == stereo.shape
    assert np.all(np.isfinite(harm))
    # Percussive impulse peak relative to sustained RMS must drop sharply after HPSS
    crest_in = float(np.max(np.abs(stereo)) / (np.sqrt(np.mean(stereo**2)) + 1e-6))
    crest_out = float(np.max(np.abs(harm)) / (np.sqrt(np.mean(harm**2)) + 1e-6))
    assert crest_out < crest_in * 0.85

    disp_audio, lag_s = apply_disperser_stereo(stereo, sr, rng, min_lag_ms=20.0, max_lag_ms=110.0)
    assert disp_audio.shape == stereo.shape
    assert np.all(np.isfinite(disp_audio))
    assert 0.020 <= lag_s <= 0.110

    # Portable exclusion JSON round-trip preserves sealed set 40233
    excl = HoldoutExclusionIndex(excluded_set_ids=frozenset({"12345"}), excluded_audio_sha256=frozenset({"abc"}))
    excl_path = tmp_path / "exclusions.json"
    save_holdout_exclusion_index(excl, excl_path)
    reloaded = load_holdout_exclusion_index(excl_path)
    assert "12345" in reloaded.excluded_set_ids
    assert "40233" in reloaded.excluded_set_ids
    assert "abc" in reloaded.excluded_audio_sha256

    # Forged holdout track ID inside a packed feature bundle is strictly rejected
    forged_pack = tmp_path / "forged_pack.npz"
    bad_manifest = {"schema": "ensomi.rhythm_v2.gt_train_feature_pack.v2", "tracks": [{"prefix": "t0", "track_id": sorted(GT_HOLDOUT_TRACK_IDS)[0], "duration_s": 4.0, "variants": []}]}
    np.savez(forged_pack, manifest_json=np.array(json.dumps(bad_manifest)))
    with pytest.raises(ValueError, match="Holdout track isolation violation"):
        load_packed_train_gt_bundle(forged_pack)

    # Tempo-stretched slice preserves exact target grid lengths & disables distorted disp/roll masks
    t50 = 400
    t200 = t50 * 4
    t400 = t200 * 2
    dummy_track = CachedGTTrack(
        track_id="song8",
        duration_s=8.0,
        feat_200=np.zeros((92, t200), dtype=np.float32),
        feat_400=np.zeros((24, t400), dtype=np.float32),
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
        disp_mask=np.ones(t200, dtype=np.float32),
    )
    chunk = slice_gt_chunk(dummy_track, 0, chunk_s=4.0, tempo_scale=0.80)
    assert chunk["feat_200"].shape == (92, 800)
    assert chunk["feat_400"].shape == (24, 1600)
    assert float(np.max(chunk["disp_mask"])) == 0.0
    assert float(np.max(chunk["roll_mask"])) == 0.0

    # Legacy v0.1 model config dict loads with v0.1 defaults (down_kernel=7, nearest)
    legacy = PhiThetaModelConfig.from_dict({"ch_200": 96, "ch_50": 192, "conformer_window": 64})
    assert legacy.down_kernel_200_to_50 == 7
    assert legacy.upsample_mode == "nearest"


def test_phase_b_trained_artifacts_and_gate4_receipt_when_present() -> None:
    report_path = PHASE_B_ARTIFACT_DIR / "phase_b_gate4_report.json"
    if not report_path.is_file():
        pytest.skip("Trained Phase B Gate 4 report not yet generated on disk")
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["schema"] == "ensomi.rhythm_v2.phase_b_gate4_report.v1"
    assert set(rep["holdout_track_ids"]) == set(GT_HOLDOUT_TRACK_IDS)
    assert len(rep["holdout_tracks"]) == len(GT_HOLDOUT_TRACK_IDS)
    assert (PHASE_B_ARTIFACT_DIR / "phi_theta.onnx").is_file()
    assert (PHASE_B_ARTIFACT_DIR / "colab_train_phi_theta.ipynb").is_file()
    assert GT_TRAIN_TRACK_IDS.isdisjoint(GT_HOLDOUT_TRACK_IDS)


class _DeterministicLogitStub(torch.nn.Module):
    """Stub network returning caller-specified constant or per-frame logits for exact unit tests."""

    def __init__(self, pulse_logit: float, tatum_logit: float, roll_d_logit: float, roll_p_logit: float) -> None:
        super().__init__()
        self.pulse_logit = float(pulse_logit)
        self.tatum_logit = float(tatum_logit)
        self.roll_d_logit = float(roll_d_logit)
        self.roll_p_logit = float(roll_p_logit)

    def forward_tuple(self, feat_200: torch.Tensor, feat_400: torch.Tensor) -> tuple[torch.Tensor, ...]:
        bsz, _, t200 = feat_200.shape
        t400 = feat_400.shape[2]
        t50 = (t200 + 3) // 4
        dev = feat_200.device
        p_l = torch.full((bsz, t200), self.pulse_logit, device=dev)
        t_l = torch.full((bsz, t200), self.tatum_logit, device=dev)
        act_l = torch.full((bsz, t200), 3.0, device=dev)
        sig = torch.full((bsz, t200), 0.012, device=dev)
        disp = torch.zeros((bsz, t200), device=dev)
        rd_l = torch.full((bsz, t400), self.roll_d_logit, device=dev)
        rp_l = torch.full((bsz, t400), self.roll_p_logit, device=dev)
        sim = torch.zeros((bsz, t50, 32), device=dev)
        sim[:, :, 0] = 1.0
        bar_l = torch.full((bsz, t50), -2.0, device=dev)
        return (p_l, p_l, p_l, t_l, act_l, sig, disp, rd_l, rp_l, sim, bar_l)


def test_analytical_hz_formula_and_target_sigma_integral_consistency() -> None:
    """Guardrail #10: verify 1 / (sqrt(2*pi) * sigma_s) formula and unit-event integral across target sigmas."""
    import math

    g_pulse = gaussian_peak_to_hz_gain(TARGET_PULSE_SIGMA_FRAMES_200, 200.0)
    g_accent = gaussian_peak_to_hz_gain(TARGET_ACCENT_SIGMA_FRAMES_200, 200.0)
    g_tatum = gaussian_peak_to_hz_gain(TARGET_TATUM_SIGMA_FRAMES_200, 200.0)
    g_roll = gaussian_peak_to_hz_gain(TARGET_ROLL_SIGMA_FRAMES_400, 400.0)

    assert g_pulse == pytest.approx(1.0 / (math.sqrt(2.0 * math.pi) * (0.72 / 200.0)), rel=1e-12)
    assert g_accent == pytest.approx(g_pulse, rel=1e-12)
    assert g_tatum == pytest.approx(1.0 / (math.sqrt(2.0 * math.pi) * (0.65 / 200.0)), rel=1e-12)
    assert g_roll == pytest.approx(1.0 / (math.sqrt(2.0 * math.pi) * (0.80 / 400.0)), rel=1e-12)

    with pytest.raises(ValueError, match="must be positive"):
        gaussian_peak_to_hz_gain(0.0, 200.0)

    # Fractional sub-frame event splats converted to Hz must integrate to exact event count K
    fractional_events = np.array([0.2137, 0.7811, 1.4492, 2.1038, 2.8874], dtype=np.float64)
    k_expected = float(len(fractional_events))
    for fps, sig_f, gain in (
        (200.0, TARGET_PULSE_SIGMA_FRAMES_200, g_pulse),
        (200.0, TARGET_TATUM_SIGMA_FRAMES_200, g_tatum),
        (400.0, TARGET_ROLL_SIGMA_FRAMES_400, g_roll),
    ):
        n_frames = int(3.5 * fps)
        target_curve = splat_gaussian_events(fractional_events, fps, n_frames, sigma_frames=sig_f)
        integrated_events = float(np.sum(target_curve * gain) / fps)
        assert integrated_events == pytest.approx(k_expected, rel=0.015)

    # Verify _extract_gt_targets_from_rendered uses the exact same shared target sigmas
    rendered_fixture = {
        "beats": [
            {"atUs": 500_000, "downbeat": True, "realization": "anchored"},
            {"atUs": 1_000_000, "downbeat": False, "realization": "anchored"},
        ],
        "microEvents": [
            {"atUs": 1_500_000, "kind": "sub_1_16", "role": "secondary"},
            {"atUs": 1_530_000, "kind": "sub_1_16", "role": "secondary"},
        ],
        "breakRangesUs": [],
        "epochSummaries": [],
    }
    tgts = _extract_gt_targets_from_rendered(rendered_fixture, t200=500, t400=1000, t50=125)
    assert float(np.sum(tgts["pulse_attack"]) * g_pulse / 200.0) == pytest.approx(2.0, rel=0.015)
    assert float(np.sum(tgts["accent_heavy"]) * g_accent / 200.0) == pytest.approx(1.0, rel=0.015)
    assert float(np.sum(tgts["tatum_fine"]) * g_tatum / 200.0) == pytest.approx(4.0, rel=0.025)
    assert float(np.sum(tgts["hf_roll_density"]) * g_roll / 400.0) == pytest.approx(2.0, rel=0.015)


def test_extractor_hz_saturation_non_roll_floor_and_silence_invariants() -> None:
    """Guardrail #10: verify peak Hz asymptotes, non-roll log-odds floor, silence suppression, and 40 Hz zero-crossing safety."""
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / float(sr)
    # Continuous 40 Hz low-bass sine (80 zero-crossings/s, RMS ~0.035 >> DIGITAL_SILENCE_RMS_FLOOR)
    bass_40hz = np.stack([0.05 * np.sin(2.0 * np.pi * 40.0 * t)] * 2, axis=1).astype(np.float32)
    assert float(np.sqrt(np.mean(bass_40hz**2))) > DIGITAL_SILENCE_RMS_FLOOR * 100.0

    g_pulse = gaussian_peak_to_hz_gain(TARGET_PULSE_SIGMA_FRAMES_200, 200.0)
    g_tatum = gaussian_peak_to_hz_gain(TARGET_TATUM_SIGMA_FRAMES_200, 200.0)
    g_roll = gaussian_peak_to_hz_gain(TARGET_ROLL_SIGMA_FRAMES_400, 400.0)

    # 1. Saturated positive logits emit exact analytical Hz gains everywhere (zero 40 Hz zero-crossing dropouts)
    ext_peak = NeuralPhiExtractorV1(model=_DeterministicLogitStub(25.0, 25.0, 25.0, 25.0))  # type: ignore[arg-type]
    phi_peak = ext_peak.extract(bass_40hz, sr)
    phi_peak.validate()
    assert np.allclose(phi_peak.pulse_attack, g_pulse, rtol=1e-4)
    assert np.allclose(phi_peak.accent_heavy, g_pulse, rtol=1e-4)
    assert np.allclose(phi_peak.accent_sec, g_pulse, rtol=1e-4)
    assert np.allclose(phi_peak.tatum_fine, g_tatum, rtol=1e-4)
    assert np.allclose(phi_peak.hf_roll_density, g_roll, rtol=1e-4)

    # 2. Pure digital silence suppresses all 5 rate densities, activity, retrigger prob, and novelty to exact 0.0
    silence = np.zeros((sr * 2, 2), dtype=np.float32)
    phi_silent = ext_peak.extract(silence, sr)
    phi_silent.validate()
    for stream in (
        "pulse_attack",
        "accent_heavy",
        "accent_sec",
        "tatum_fine",
        "hf_roll_density",
        "hf_retrig_wav",
        "pulse_active",
        "bar_novelty_50",
    ):
        arr = getattr(phi_silent, stream)
        assert float(np.min(arr)) == 0.0 and float(np.max(arr)) == 0.0, f"Expected exact 0.0 on silence for {stream}"

    # 3. Non-positive roll density logits (<= 0.0) or absent roll-span coherence emit exact 0.0 Hz roll density
    for rd_logit, rp_logit in ((0.0, 20.0), (-0.5, 20.0), (-12.0, 20.0), (20.0, -30.0)):
        ext_floor = NeuralPhiExtractorV1(model=_DeterministicLogitStub(0.0, 0.0, rd_logit, rp_logit))  # type: ignore[arg-type]
        phi_floor = ext_floor.extract(bass_40hz, sr)
        phi_floor.validate()
        assert float(np.min(phi_floor.hf_roll_density)) >= 0.0
        assert float(np.max(phi_floor.hf_roll_density)) < 1e-4


def test_extractor_edge_durations_chunking_and_non_negativity() -> None:
    """Guardrail #10: verify edge durations (25 ms, fractional non-mod-4, crossfade seam) and strict non-negativity."""
    rng = np.random.default_rng(2026)
    sr = 44100
    ext = NeuralPhiExtractorV1(NeuralPhiConfig(batch_chunk_s=2.0))

    for dur_s, start_s in ((0.025, 0.0), (0.313, 0.777), (5.371, 3.14159)):
        n_samples = max(16, int(round(dur_s * sr)))
        pcm = (rng.standard_normal((n_samples, 2), dtype=np.float32) * 0.08).astype(np.float32)
        phi = ext.extract(pcm, sr, start_s=start_s)
        phi.validate()
        assert len(phi.times_400) == 2 * len(phi.times_200)
        assert len(phi.times_50) == (len(phi.times_200) + 3) // 4
        assert float(phi.times_200[0]) == pytest.approx(start_s, abs=1e-9)
        for stream in (
            "pulse_attack",
            "accent_heavy",
            "accent_sec",
            "tatum_fine",
            "hf_roll_density",
            "hf_retrig_wav",
            "pulse_active",
            "disp_lag_s",
            "bar_novelty_50",
        ):
            vals = getattr(phi, stream)
            assert bool(np.all(np.isfinite(vals)))
            assert float(np.min(vals)) >= 0.0, f"Negative value in {stream}"


def test_v03_regimes_ten_gt_split_sampling_and_warm_start_16s(tmp_path: Path) -> None:
    """Guardrail #6/#10: verify v0.3 regimes, 10-GT split isolation, balanced sampling, losses, and 16s warm-start."""
    assert len(SYNTH_REGIMES) >= 9
    assert len(NEURAL_TRAIN_GT_TRACK_IDS) == 10
    assert NEURAL_TRAIN_GT_TRACK_IDS.isdisjoint(GT_HOLDOUT_TRACK_IDS)
    assert "botanica_hangpicture" not in NEURAL_TRAIN_GT_TRACK_IDS

    # 1. Verify spoken_and_ambient_breaks produces zero targets on every break frame & sigma >= 0.035
    seen_pure_break = False
    seen_transition = False
    for s in range(12):
        clip = generate_synthetic_clip(9100 + s, regime="spoken_and_ambient_breaks", duration_s=10.0)
        assert clip.audio_stereo.shape == (10 * 44100, 2)
        assert np.all(np.isfinite(clip.audio_stereo))
        brk = clip.pulse_active < 0.1
        assert bool(np.any(brk))
        assert float(np.max(clip.pulse_attack[brk])) == 0.0
        assert float(np.max(clip.tatum_fine[brk])) == 0.0
        assert float(np.max(clip.hf_roll_density[brk.repeat(2)])) == 0.0
        assert float(np.min(clip.sigma_pcenter[brk])) >= 0.035
        if bool(np.all(brk)):
            seen_pure_break = True
        else:
            seen_transition = True
    assert seen_pure_break and seen_transition

    # 2. Verify weak_transient_orchestral_and_foley has active beats & soft sigma_pcenter >= 0.018
    for s in range(6):
        clip = generate_synthetic_clip(9200 + s, regime="weak_transient_orchestral_and_foley", duration_s=10.0)
        assert np.all(np.isfinite(clip.audio_stereo))
        act = clip.pulse_active > 0.5
        assert bool(np.any(act))
        assert float(np.max(clip.pulse_attack[act])) > 0.5
        assert float(np.min(clip.sigma_pcenter[act])) >= 0.018 - 1e-6

    # 3. Verify break-boundary & soft-attack GT sampler stays in bounds and hits break boundaries
    t50 = 1500
    t200 = t50 * 4
    t400 = t200 * 2
    act = np.ones(t200, dtype=np.float32)
    act[:600] = 0.0
    sig = np.full(t200, 0.012, dtype=np.float32)
    sig[:600] = 0.032
    sig[3000:4000] = 0.022
    dummy = CachedGTTrack(
        track_id="song8",
        duration_s=30.0,
        feat_200=np.zeros((92, t200), dtype=np.float32),
        feat_400=np.zeros((24, t400), dtype=np.float32),
        pulse_attack=np.zeros(t200, dtype=np.float32),
        pulse_attack_mask=np.ones(t200, dtype=np.float32),
        accent_heavy=np.zeros(t200, dtype=np.float32),
        accent_sec=np.zeros(t200, dtype=np.float32),
        tatum_fine=np.zeros(t200, dtype=np.float32),
        pulse_active=act,
        sigma_pcenter=sig,
        hf_roll_density=np.zeros(t400, dtype=np.float32),
        roll_prob_400=np.zeros(t400, dtype=np.float32),
        bar_novelty_50=np.zeros(t50, dtype=np.float32),
        bar_phase_50=np.zeros(t50, dtype=np.float32),
        bar_index_50=np.zeros(t50, dtype=np.int64),
        bar_mask_50=np.ones(t50, dtype=np.float32),
    )
    rng = np.random.default_rng(7)
    starts = [sample_gt_chunk_start_50(dummy, 400, rng) for _ in range(80)]
    assert all(0 <= s <= t50 - 400 for s in starts)
    assert sum(1 for s in starts if s <= 150) >= 15  # Break boundary & interior sampled frequently

    # 4. Verify calibrated break-quiet loss & validation diagnostics + warm-start on longer 16s context
    run1 = tmp_path / "base_4s"
    s1 = run_training(
        TrainConfig(
            out_dir=str(run1),
            device="cpu",
            max_steps=1,
            batch_size=2,
            chunk_s=4.0,
            synth_clips=4,
            val_synth_clips=9,
            chart_chunks=0,
            use_gt_tracks=False,
            use_chart_corpus=False,
            eval_every=1,
            log_every=1,
            seed=321,
        )
    )
    run2 = tmp_path / "warm_16s"
    s2 = run_training(
        TrainConfig(
            out_dir=str(run2),
            device="cpu",
            max_steps=1,
            batch_size=2,
            chunk_s=16.0,
            synth_clips=4,
            val_synth_clips=9,
            chart_chunks=0,
            use_gt_tracks=False,
            use_chart_corpus=False,
            eval_every=1,
            log_every=1,
            seed=322,
            init_ckpt=s1["best_ckpt"],
        )
    )
    val_entries = [h for h in s2["history"] if "val" in h]
    assert len(val_entries) >= 2 and val_entries[0]["step"] == 0
    assert "brk_act_p85" in val_entries[-1]["val"]
    assert "brk_fpr_052" in val_entries[-1]["val"]
    assert "soft_pk_mean" in val_entries[-1]["val"]

    # Sanity check: compute_multitask_loss + accumulate_val_diagnostics
    t200_b = 400
    t400_b = 800
    t50_b = 100
    net = PhiThetaNet(PhiThetaModelConfig())
    preds = net(torch.randn(2, FEAT_DIM_200, t200_b), torch.randn(2, FEAT_DIM_400, t400_b))
    fake_act = torch.ones(2, t200_b)
    fake_act[0, :200] = 0.0
    fake_batch = {
        "pulse_attack": torch.zeros(2, t200_b),
        "pulse_attack_mask": torch.ones(2, t200_b),
        "accent_heavy": torch.zeros(2, t200_b),
        "accent_sec": torch.zeros(2, t200_b),
        "accent_mask": torch.ones(2, t200_b),
        "tatum_fine": torch.zeros(2, t200_b),
        "tatum_mask": torch.ones(2, t200_b),
        "pulse_active": fake_act,
        "pulse_active_mask": torch.ones(2, t200_b),
        "sigma_pcenter": torch.where(fake_act > 0.5, torch.full_like(fake_act, 0.022), torch.full_like(fake_act, 0.036)),
        "sigma_mask": torch.ones(2, t200_b),
        "disp_lag_s": torch.zeros(2, t200_b),
        "disp_mask": torch.ones(2, t200_b),
        "hf_roll_density": torch.zeros(2, t400_b),
        "roll_prob_400": torch.zeros(2, t400_b),
        "roll_mask": torch.ones(2, t400_b),
        "bar_novelty_50": torch.zeros(2, t50_b),
        "bar_phase_50": torch.zeros(2, t50_b),
        "bar_index_50": torch.full((2, t50_b), -1, dtype=torch.int64),
        "bar_mask_50": torch.zeros(2, t50_b),
        "is_chart": torch.zeros(2),
    }
    loss_v, metrics_v = compute_multitask_loss(preds, fake_batch)
    assert bool(torch.isfinite(loss_v).item())
    assert "l_break_quiet" in metrics_v
    buckets: dict[str, list[torch.Tensor]] = {}
    accumulate_val_diagnostics(preds, fake_batch, buckets)
    diag = finalize_val_diagnostics(buckets)
    assert "brk_act_p85" in diag and "soft_act_mean" in diag
