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
    OUTPUT_HEAD_NAMES,
    SYNTH_REGIMES,
    NeuralPhiConfig,
    NeuralPhiExtractor,
    NeuralPhiExtractorV1,
    PhiThetaModelConfig,
    PhiThetaNet,
    TrainConfig,
    build_colab_notebook_dict,
    export_phi_theta_onnx,
    extract_multirate_features,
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
from ensomi_model.rhythm_v2.neural_phi.gt_dataset import (
    CachedGTTrack,
    load_packed_train_gt_bundle,
    load_train_gt_tracks,
    slice_gt_chunk,
)
from ensomi_model.rhythm_v2.neural_phi.losses import (
    multibar_contrastive_loss,
    offset_marginalized_chart_bce,
)
from ensomi_model.rhythm_v2.neural_phi.synth_dsp import (
    apply_disperser_stereo,
    hpss_harmonic_residual,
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
    assert feats.feat_200.shape[0] == 92
    assert feats.feat_400.shape[0] == 24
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
