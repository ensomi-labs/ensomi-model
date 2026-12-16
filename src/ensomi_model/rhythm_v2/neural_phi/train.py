# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Multi-task training loop for N1 Phi_theta (CUDA / Apple Silicon MPS / CPU).

Mixes three verified data sources without any blind-holdout leakage:
1. 7 train-split full-track Neon GTs (`contracts.GT_TRAIN_TRACK_IDS`, guarded via
   `assert_not_holdout` and `verify_neural_train_split`).
2. Procedural synthetic DAW/audio physics clips covering Disperser sweeps, weak-transient
   drumless instruments, jazz piano tuplets, tempo ramps, odd meters, and <55 ms fast
   rolls vs five adversarial confetti distractors.
3. Offset-marginalized ranked osu! chart corpus (`dataset/0` & `dataset/std-taiko`,
   excluding `hard-holdout-v1` and all blind GT holdout hashes/IDs, zero inferred downbeats).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np
import torch

from ..contracts import GT_TRAIN_TRACK_IDS, assert_not_holdout
from .base import verify_neural_train_split
from .chart_dataset import (
    DEFAULT_CHART_ROOTS,
    DEFAULT_HARD_HOLDOUT_PATH,
    load_holdout_exclusion_index,
    prepare_chart_chunk_cache,
    prepare_chart_train_val_pools,
    sample_chart_batch_items,
)
from .features import FPS_50, extract_multirate_features
from .gt_dataset import (
    CachedGTTrack,
    DEFAULT_GT_BATCH_DIR,
    NEURAL_TRAIN_GT_TRACK_IDS,
    load_packed_train_gt_bundle,
    load_train_gt_tracks,
    sample_gt_batch_items,
)
from .losses import accumulate_val_diagnostics, compute_multitask_loss, finalize_val_diagnostics
from .model import PhiThetaModelConfig, PhiThetaNet
from .synth_generator import SYNTH_REGIMES, generate_synthetic_clip

# 12 regimes: disperser, strings, flute/gtr, jazz, ramps, rolls, negs, speech, orch/foley, soft-sweeps, low-glides, shimmer-breaks
SYNTH_REGIME_WEIGHTS: tuple[float, ...] = (0.09, 0.08, 0.08, 0.07, 0.06, 0.08, 0.04, 0.12, 0.12, 0.08, 0.08, 0.10)


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for N1 Phi_theta multi-task training."""

    out_dir: str
    cache_dir: str | None = None
    device: str = "auto"
    seed: int = 2026
    chunk_s: float = 8.0
    batch_size: int = 16
    max_steps: int = 2000
    lr: float = 1.5e-3
    weight_decay: float = 1.5e-2
    warmup_steps: int = 150
    grad_clip: float = 1.0
    synth_clips: int = 600
    chart_chunks: int = 500
    val_synth_clips: int = 42
    val_chart_chunks: int = 0
    eval_every: int = 200
    log_every: int = 50
    use_amp_cuda: bool = True
    use_gt_tracks: bool = True
    use_chart_corpus: bool = True
    n_gt_per_batch: int = 4
    n_chart_per_batch: int = 5
    gt_pack_path: str | None = None
    chart_roots: tuple[str, ...] = ()
    exclusions_json: str | None = None
    hpss_prob: float = 0.35
    disperser_prob: float = 0.20
    prep_workers: int = 1
    drive_ckpt_dir: str | None = None
    rclone_ckpt_dest: str | None = None
    sync_every: int = 2000
    ckpt_prefix: str = "phi_theta"
    init_ckpt: str | None = None


def select_torch_device(device_spec: str) -> torch.device:
    """Select CUDA > MPS > CPU cleanly when device_spec == 'auto'."""
    spec = device_spec.strip().lower()
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(spec)


def _synth_bundle_to_sample(
    seed: int,
    regime: str,
    chunk_s: float,
    *,
    use_fp16: bool = False,
) -> dict[str, np.ndarray]:
    clip = generate_synthetic_clip(seed, regime=regime, duration_s=chunk_s)
    feats = extract_multirate_features(clip.audio_stereo, clip.sr, include_alignment_caches=False)
    t50_len = int(round(chunk_s * FPS_50))
    t200_len = t50_len * 4
    t400_len = t200_len * 2
    feat_dtype = np.float16 if use_fp16 else np.float32

    def _fit_1d(arr: np.ndarray, length: int) -> np.ndarray:
        return arr[:length].copy() if len(arr) >= length else np.pad(arr, (0, length - len(arr)))

    def _fit_2d(arr: np.ndarray, length: int) -> np.ndarray:
        if arr.shape[1] >= length:
            return arr[:, :length].astype(feat_dtype, copy=True)
        out = np.zeros((arr.shape[0], length), dtype=feat_dtype)
        out[:, : arr.shape[1]] = arr.astype(feat_dtype, copy=False)
        return out

    return {
        "feat_200": _fit_2d(feats.feat_200, t200_len),
        "feat_400": _fit_2d(feats.feat_400, t400_len),
        "pulse_attack": _fit_1d(clip.pulse_attack, t200_len),
        "pulse_attack_mask": _fit_1d(clip.pulse_attack_mask, t200_len),
        "accent_heavy": _fit_1d(clip.accent_heavy, t200_len),
        "accent_sec": _fit_1d(clip.accent_sec, t200_len),
        "accent_mask": _fit_1d(clip.accent_mask, t200_len),
        "tatum_fine": _fit_1d(clip.tatum_fine, t200_len),
        "tatum_mask": _fit_1d(clip.tatum_mask, t200_len),
        "pulse_active": _fit_1d(clip.pulse_active, t200_len),
        "pulse_active_mask": _fit_1d(clip.pulse_active_mask, t200_len),
        "non_musical_break_mask": _fit_1d(
            clip.non_musical_break_mask if clip.non_musical_break_mask is not None else (clip.pulse_active < 0.1).astype(np.float32),
            t200_len,
        ),
        "sigma_pcenter": _fit_1d(clip.sigma_pcenter, t200_len),
        "sigma_mask": _fit_1d(clip.sigma_mask, t200_len),
        "disp_lag_s": _fit_1d(clip.disp_lag_s, t200_len),
        "disp_mask": _fit_1d(clip.disp_mask, t200_len),
        "hf_roll_density": _fit_1d(clip.hf_roll_density, t400_len),
        "roll_prob_400": _fit_1d(clip.roll_prob_400, t400_len),
        "roll_mask": _fit_1d(clip.roll_mask, t400_len),
        "bar_novelty_50": _fit_1d(clip.bar_novelty_50, t50_len),
        "bar_phase_50": _fit_1d(clip.bar_phase_50, t50_len),
        "bar_index_50": _fit_1d(clip.bar_index_50, t50_len),
        "bar_mask_50": _fit_1d(clip.bar_mask_50, t50_len),
        "is_chart": np.float32(0.0),
    }


def _synth_worker(task: tuple[int, str, float, bool]) -> dict[str, np.ndarray]:
    seed_i, regime, chunk_s, use_fp16 = task
    return _synth_bundle_to_sample(seed_i, regime, chunk_s, use_fp16=use_fp16)


def prepare_synthetic_pool(
    num_clips: int,
    *,
    chunk_s: float,
    seed: int,
    cache_path: Path | None = None,
    workers: int = 1,
    use_fp16: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Build or load a cached pool of multi-regime synthetic physics clips."""
    if cache_path is not None and cache_path.is_file():
        z = np.load(cache_path)
        count = int(z["count"])
        if count >= num_clips:
            return [{k: z[k][i] for k in z.files if k != "count"} for i in range(num_clips)]

    rng = np.random.default_rng(seed)
    probs = np.asarray(SYNTH_REGIME_WEIGHTS, dtype=np.float64)
    probs = probs / probs.sum()
    tasks: list[tuple[int, str, float, bool]] = []
    for i in range(num_clips):
        if i < len(SYNTH_REGIMES) * 2:
            regime = SYNTH_REGIMES[i % len(SYNTH_REGIMES)]
        else:
            regime = str(SYNTH_REGIMES[int(rng.choice(len(SYNTH_REGIMES), p=probs))])
        tasks.append((seed * 1000 + i, regime, chunk_s, use_fp16))

    if workers > 1 and len(tasks) >= 16:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            samples = list(ex.map(_synth_worker, tasks, chunksize=8))
    else:
        samples = [_synth_worker(t) for t in tasks]

    if cache_path is not None and samples:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        stacked = {k: np.stack([s[k] for s in samples], axis=0) for k in samples[0]}
        stacked["count"] = np.int64(len(samples))
        np.savez(cache_path, **stacked)
    return samples


def _augment_feature_sample(sample: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Apply dynamic-range, EQ tilt, SpecAugment frequency & short time-masking without shifting time."""
    out = dict(sample)
    f200 = sample["feat_200"].astype(np.float32, copy=True)
    f400 = sample["feat_400"].astype(np.float32, copy=True)

    # Mild additive Gaussian jitter & gain scaling preserving Local-AGC & silence floor semantics
    f200 += rng.normal(0.0, 0.035, f200.shape).astype(np.float32)
    f400 += rng.normal(0.0, 0.035, f400.shape).astype(np.float32)

    scale = float(rng.uniform(0.75, 1.25))
    f200 *= scale
    f400 *= scale
    if rng.random() < 0.55:
        mel_offset = float(rng.uniform(-0.45, 0.45))
        tilt = np.linspace(-1.0, 1.0, 80, dtype=np.float32) * float(rng.uniform(-0.30, 0.30))
        f200[:80, :] += (mel_offset + tilt)[:, None]

    # Augment retained macro loudness channels (138: e_rel_global, 139: e_above_floor) so quiet active strips generalize
    if f200.shape[0] >= 140 and rng.random() < 0.45:
        f200[138, :] += float(rng.uniform(-0.50, 0.30))
        f200[139, :] += float(rng.uniform(-0.35, 0.35))

    # Random mel band mask (up to 12 bins inside the 80 log-mel channels)
    if rng.random() < 0.50:
        width = int(rng.integers(2, 13))
        lo = int(rng.integers(0, max(1, 80 - width)))
        f200[lo : lo + width, :] = 0.0
    if rng.random() < 0.30:
        width_hf = int(rng.integers(1, 5))
        lo_hf = int(rng.integers(0, max(1, 16 - width_hf)))
        f400[lo_hf : lo_hf + width_hf, :] = 0.0

    # Short temporal masking (15-40 ms) encourages multi-beat Conformer context over single-click reliance
    if rng.random() < 0.30 and f200.shape[1] >= 200:
        for _ in range(int(rng.integers(1, 3))):
            tw = int(rng.integers(3, 9))
            t0 = int(rng.integers(0, f200.shape[1] - tw))
            f200[:, t0 : t0 + tw] = 0.0

    out["feat_200"] = np.clip(f200, -6.5, 6.5).astype(np.float32)
    out["feat_400"] = np.clip(f400, -6.5, 6.5).astype(np.float32)
    return out


def _sample_mixed_batch(
    cfg: TrainConfig,
    rng: np.random.Generator,
    gt_tracks: list[CachedGTTrack],
    synth_pool: list[dict[str, np.ndarray]],
    chart_pool: list[dict[str, np.ndarray]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    items: list[dict[str, np.ndarray]] = []
    pair_specs: list[tuple[int, int, np.ndarray, np.ndarray]] = []

    n_gt = min(cfg.n_gt_per_batch, cfg.batch_size) if gt_tracks else 0
    n_chart = min(cfg.n_chart_per_batch, cfg.batch_size - n_gt) if chart_pool else 0
    n_synth = max(0, cfg.batch_size - n_gt - n_chart)

    gt_items, gt_pairs = sample_gt_batch_items(gt_tracks, n_gt, cfg.chunk_s, rng, _augment_feature_sample)
    items.extend(gt_items)
    pair_specs.extend(gt_pairs)

    chart_off = len(items)
    ch_items, ch_pairs = sample_chart_batch_items(chart_pool, n_chart, rng, _augment_feature_sample)
    items.extend(ch_items)
    pair_specs.extend((w + chart_off, c + chart_off, d, m) for w, c, d, m in ch_pairs)

    for _ in range(n_synth):
        raw = synth_pool[int(rng.integers(0, len(synth_pool)))]
        items.append(_augment_feature_sample(raw, rng))

    bsz = len(items)
    t200_len = int(items[0]["disp_lag_s"].shape[0])
    pair_clean_idx = np.full(bsz, -1, dtype=np.int64)
    pair_delta_s = np.zeros((bsz, t200_len), dtype=np.float32)
    pair_mask = np.zeros((bsz, t200_len), dtype=np.float32)
    for w_i, c_i, d_arr, m_arr in pair_specs:
        pair_clean_idx[w_i] = c_i
        pair_delta_s[w_i] = d_arr
        pair_mask[w_i] = m_arr

    batch: dict[str, torch.Tensor] = {}
    pin = device.type == "cuda"
    for k in items[0]:
        tensor = torch.from_numpy(np.stack([it[k] for it in items], axis=0))
        batch[k] = (tensor.pin_memory() if pin else tensor).to(device=device, non_blocking=pin)
    for k, np_arr in (
        ("disp_pair_clean_idx", pair_clean_idx),
        ("disp_pair_delta_s", pair_delta_s),
        ("disp_pair_mask", pair_mask),
    ):
        t_pair = torch.from_numpy(np_arr)
        batch[k] = (t_pair.pin_memory() if pin else t_pair).to(device=device, non_blocking=pin)
    return batch


@torch.no_grad()
def _evaluate_validation_pool(
    model: PhiThetaNet,
    val_pool: list[dict[str, np.ndarray]],
    device: torch.device,
    batch_size: int = 16,
    *,
    collect_diag: bool = False,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    diag_buckets: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(val_pool), batch_size):
        chunk = val_pool[start : start + batch_size]
        batch: dict[str, torch.Tensor] = {}
        for k in chunk[0]:
            arr = np.stack([c[k] for c in chunk], axis=0)
            if k in ("feat_200", "feat_400") and arr.dtype != np.float32:
                arr = arr.astype(np.float32)
            batch[k] = torch.from_numpy(arr).to(device)
        preds = model(batch["feat_200"], batch["feat_400"])
        _, m = compute_multitask_loss(preds, batch)
        for k, v in m.items():
            totals[k] = totals.get(k, 0.0) + v
            counts[k] = counts.get(k, 0) + 1
        if collect_diag:
            accumulate_val_diagnostics(preds, batch, diag_buckets)
    model.train()
    out = {k: totals[k] / max(1, counts[k]) for k in totals}
    if collect_diag:
        out.update(finalize_val_diagnostics(diag_buckets))
    return out


def _lr_for_step(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
    prog = float(step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def save_checkpoint(
    path: Path,
    model: PhiThetaNet,
    train_cfg: TrainConfig,
    step: int,
    val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "ensomi.rhythm_v2.phi_theta.v1",
            "step": int(step),
            "val_loss": float(val_loss),
            "model_config": model.config.to_dict(),
            "train_config": asdict(train_cfg),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        path,
    )


def _sync_checkpoint_file(local_path: Path, cfg: TrainConfig) -> None:
    if not local_path.is_file():
        return
    if cfg.drive_ckpt_dir:
        try:
            dest_dir = Path(cfg.drive_ckpt_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_path, dest_dir / local_path.name)
        except Exception as exc:
            print(f"  [warn] drive_ckpt_dir sync failed: {exc}", flush=True)
    if cfg.rclone_ckpt_dest:
        try:
            subprocess.run(
                ["rclone", "copy", str(local_path), cfg.rclone_ckpt_dest],
                check=False,
                capture_output=True,
                timeout=120,
            )
        except Exception as exc:
            print(f"  [warn] rclone sync failed: {exc}", flush=True)


def _load_training_pools(
    cfg: TrainConfig,
    cache_dir: Path,
) -> tuple[
    list[CachedGTTrack],
    list[dict[str, np.ndarray]],
    list[dict[str, np.ndarray]],
    list[dict[str, np.ndarray]],
    list[dict[str, np.ndarray]],
    dict[str, Any],
]:
    gt_tracks: list[CachedGTTrack] = []
    if cfg.use_gt_tracks:
        if cfg.gt_pack_path is not None and Path(cfg.gt_pack_path).is_file():
            gt_tracks = load_packed_train_gt_bundle(Path(cfg.gt_pack_path))
        elif DEFAULT_GT_BATCH_DIR.is_dir():
            gt_tracks = load_train_gt_tracks(cache_dir=cache_dir / "gt_train")

    use_fp16_cache = cfg.synth_clips >= 1000 or cfg.chart_chunks >= 1000
    synth_pool = prepare_synthetic_pool(
        cfg.synth_clips,
        chunk_s=cfg.chunk_s,
        seed=cfg.seed + 11,
        cache_path=None if use_fp16_cache else (cache_dir / f"synth_train_{cfg.synth_clips}_{int(cfg.chunk_s)}s.npz"),
        workers=cfg.prep_workers,
        use_fp16=use_fp16_cache,
    )
    val_synth_pool = prepare_synthetic_pool(
        cfg.val_synth_clips,
        chunk_s=cfg.chunk_s,
        seed=cfg.seed + 9999,
        cache_path=None if use_fp16_cache else (cache_dir / f"synth_val_{cfg.val_synth_clips}_{int(cfg.chunk_s)}s.npz"),
        workers=cfg.prep_workers,
        use_fp16=use_fp16_cache,
    )

    chart_pool: list[dict[str, np.ndarray]] = []
    val_chart_pool: list[dict[str, np.ndarray]] = []
    chart_stats: dict[str, Any] = {}
    roots = tuple(Path(r) for r in cfg.chart_roots) if cfg.chart_roots else DEFAULT_CHART_ROOTS
    if cfg.use_chart_corpus and cfg.chart_chunks > 0 and any(r.is_dir() for r in roots):
        if cfg.exclusions_json is not None or cfg.val_chart_chunks > 0 or cfg.chart_chunks >= 1000:
            excl = load_holdout_exclusion_index(Path(cfg.exclusions_json)) if cfg.exclusions_json else None
            chart_pool, val_chart_pool, chart_stats = prepare_chart_train_val_pools(
                num_train_chunks=cfg.chart_chunks,
                num_val_chunks=cfg.val_chart_chunks,
                chunk_s=cfg.chunk_s,
                roots=roots,
                exclusions=excl,
                hpss_prob=cfg.hpss_prob,
                disperser_prob=cfg.disperser_prob,
                use_fp16=use_fp16_cache,
                workers=cfg.prep_workers,
                seed=cfg.seed + 23,
            )
        else:
            chart_pool = prepare_chart_chunk_cache(
                cache_dir / f"chart_chunks_{cfg.chart_chunks}_{int(cfg.chunk_s)}s.npz",
                num_chunks=cfg.chart_chunks,
                chunk_s=cfg.chunk_s,
                roots=roots,
                hard_holdout_path=DEFAULT_HARD_HOLDOUT_PATH,
                hpss_prob=cfg.hpss_prob,
                disperser_prob=cfg.disperser_prob,
                workers=cfg.prep_workers,
                seed=cfg.seed + 23,
            )
    return gt_tracks, synth_pool, val_synth_pool, chart_pool, val_chart_pool, chart_stats


def _train_step(
    model: PhiThetaNet,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    cfg: TrainConfig,
    amp_dtype: torch.dtype | None,
    scaler: torch.amp.GradScaler | None,
) -> dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    if amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            preds = model(batch["feat_200"], batch["feat_400"])
            loss, step_m = compute_multitask_loss(preds, batch)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
    else:
        preds = model(batch["feat_200"], batch["feat_400"])
        loss, step_m = compute_multitask_loss(preds, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
    return step_m


ValProbeCallback = Callable[[PhiThetaNet, list[CachedGTTrack], torch.device, int, dict[str, float]], dict[str, float] | None]


@torch.no_grad()
def _evaluate_gt_mask_diagnostics(
    model: PhiThetaNet,
    gt_tracks: list[CachedGTTrack],
    device: torch.device,
    *,
    window_frames: int = 3200,
) -> dict[str, float]:
    """Generic mask-driven Guardrail #9 diagnostics over GT tracks (break, quiet/soft beats, disperser)."""
    if not gt_tracks:
        return {}
    was_training = model.training
    model.eval()
    win = max(200, (int(window_frames) // 4) * 4)
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}

    def _acc(key: str, vals: torch.Tensor) -> None:
        if vals.numel() > 0:
            sums[key] = sums.get(key, 0.0) + float(vals.sum().item())
            counts[key] = counts.get(key, 0.0) + float(vals.numel())

    try:
        for tr in gt_tracks:
            t_len = (int(tr.feat_200.shape[1]) // 4) * 4
            has_macro = tr.feat_200.shape[0] >= 140
            for i0 in range(0, t_len, win):
                i1 = min(t_len, i0 + win)
                if i1 - i0 < 200:
                    continue
                x200 = torch.from_numpy(np.ascontiguousarray(tr.feat_200[None, :, i0:i1], dtype=np.float32)).to(device)
                x400 = torch.from_numpy(np.ascontiguousarray(tr.feat_400[None, :, i0 * 2 : i1 * 2], dtype=np.float32)).to(device)
                preds = model(x200, x400)
                p_act = torch.sigmoid(preds["pulse_active_logit"][0].float())
                p_pa = torch.sigmoid(preds["pulse_attack_logit"][0].float())
                p_disp = preds["disp_lag_s"][0].float()
                act_t = torch.from_numpy(tr.pulse_active[i0:i1]).to(device)
                pa_pk = (torch.from_numpy(tr.pulse_attack[i0:i1]).to(device) >= 0.85) & (torch.from_numpy(tr.pulse_attack_mask[i0:i1]).to(device) > 0.5)
                sig_t = torch.from_numpy(tr.sigma_pcenter[i0:i1]).to(device)
                if tr.variant == "clean":
                    brk_m, active_m = act_t < 0.1, act_t > 0.5
                    _acc("gt_brk_act_mean", p_act[brk_m])
                    _acc("gt_brk_fpr_052", (p_act[brk_m] >= 0.52).float())
                    _acc("gt_active_act_mean", p_act[active_m])
                    _acc("gt_clean_disp_ms", p_disp[active_m] * 1000.0)
                    soft_m = active_m & (sig_t >= 0.018)
                    _acc("gt_soft_act_mean", p_act[soft_m])
                    _acc("gt_soft_pk_mean", p_pa[soft_m & pa_pk])
                    _acc("gt_sharp_pk_mean", p_pa[active_m & (sig_t < 0.018) & pa_pk])
                    if has_macro:
                        quiet_m = active_m & (torch.from_numpy(tr.feat_200[138, i0:i1].astype(np.float32, copy=False)).to(device) <= -0.8)
                        _acc("gt_quiet_act_mean", p_act[quiet_m])
                        _acc("gt_quiet_pk_mean", p_pa[quiet_m & pa_pk])
                if tr.disp_mask is not None and tr.disp_lag_s is not None:
                    d_t = torch.from_numpy(tr.disp_lag_s[i0:i1]).to(device)
                    d_pos = (torch.from_numpy(tr.disp_mask[i0:i1]).to(device) > 0.5) & (d_t > 0.005)
                    _acc("gt_disp_mae_ms", (p_disp[d_pos] - d_t[d_pos]).abs() * 1000.0)
    finally:
        if was_training:
            model.train()
    return {k: sums[k] / counts[k] for k in sums if counts.get(k, 0.0) > 0.0}


def _run_validation_step(
    model: PhiThetaNet,
    val_synth_pool: list[dict[str, np.ndarray]],
    val_chart_pool: list[dict[str, np.ndarray]],
    gt_tracks: list[CachedGTTrack],
    device: torch.device,
    batch_size: int,
    step: int,
    *,
    val_probe_callback: ValProbeCallback | None = None,
) -> tuple[float, dict[str, float]]:
    val_m = _evaluate_validation_pool(model, val_synth_pool, device, batch_size=batch_size, collect_diag=True)
    val_loss = float(val_m.get("loss", float("inf")))
    if val_chart_pool:
        val_cm = _evaluate_validation_pool(model, val_chart_pool, device, batch_size=batch_size)
        val_m["val_chart_loss"] = float(val_cm.get("loss", 0.0))
        val_m["val_chart_disp_mae_ms"] = float(val_cm.get("chart_disp_mae_ms", 0.0))
        val_loss = val_loss + 0.5 * val_m["val_chart_loss"]
        val_m["combined_loss"] = val_loss
    if gt_tracks:
        val_m.update(_evaluate_gt_mask_diagnostics(model, gt_tracks, device))
    probe_extra: dict[str, float] = {}
    if val_probe_callback is not None:
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                cb_out = val_probe_callback(model, gt_tracks, device, step, dict(val_m))
        finally:
            if was_training:
                model.train()
        if cb_out:
            probe_extra = {str(k): float(v) for k, v in cb_out.items()}
            val_m.update(probe_extra)
    print(
        f"  [val @ step {step}] val_loss={val_loss:.4f} pulse={val_m.get('l_pulse', 0.0):.4f} "
        f"cons={val_m.get('l_cons', 0.0):.3f} brk_fpr={val_m.get('brk_fpr_052', 0.0):.4f} "
        f"gt_brk_fpr={val_m.get('gt_brk_fpr_052', 0.0):.4f} gt_quiet_act={val_m.get('gt_quiet_act_mean', 0.0):.3f} "
        f"soft_pk={val_m.get('soft_pk_mean', 0.0):.3f} sharp_pk={val_m.get('sharp_pk_mean', 0.0):.3f} "
        f"int_r={val_m.get('sharp_int_ratio', 0.0):.2f}/{val_m.get('soft_int_ratio', 0.0):.2f} "
        f"acc_r={val_m.get('ah_int_ratio', 0.0):.2f}/{val_m.get('as_int_ratio', 0.0):.2f} "
        f"disp_ms={val_m.get('disp_mae_ms', 0.0):.1f} gt_disp_ms={val_m.get('gt_disp_mae_ms', 0.0):.1f}",
        flush=True,
    )
    if probe_extra:
        print(f"  [probe @ step {step}] " + " ".join(f"{k}={v:.4f}" for k, v in sorted(probe_extra.items())), flush=True)
    return val_loss, val_m


def _maybe_warm_start(model: PhiThetaNet, init_ckpt: str | None, device: torch.device) -> int | None:
    if not init_ckpt:
        return None
    ckpt_path = Path(init_ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {ckpt_path}")
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"], strict=True)
    src_step = int(payload.get("step", -1))
    print(f"[init] Warm-started weights from {ckpt_path.name} (source step={src_step})", flush=True)
    return src_step


def run_training(
    cfg: TrainConfig,
    model_cfg: PhiThetaModelConfig | None = None,
    *,
    val_probe_callback: ValProbeCallback | None = None,
) -> dict[str, Any]:
    """Execute full multi-task N1 Phi_theta training with strict blind-holdout guards."""
    assert_not_holdout(GT_TRAIN_TRACK_IDS)
    assert_not_holdout(NEURAL_TRAIN_GT_TRACK_IDS)
    verify_neural_train_split(NEURAL_TRAIN_GT_TRACK_IDS)

    t_wall_start = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    device = select_torch_device(cfg.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg.cache_dir) if cfg.cache_dir is not None else (out_dir / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    gt_tracks, synth_pool, val_synth_pool, chart_pool, val_chart_pool, chart_stats = _load_training_pools(cfg, cache_dir)
    data_prep_s = time.perf_counter() - t_wall_start
    print(
        f"[prep done in {data_prep_s:.1f}s] gt_views={len(gt_tracks)} synth={len(synth_pool)} "
        f"chart={len(chart_pool)} val_synth={len(val_synth_pool)} val_chart={len(val_chart_pool)}",
        flush=True,
    )

    model = PhiThetaNet(model_cfg or PhiThetaModelConfig()).to(device)
    warm_src_step = _maybe_warm_start(model, cfg.init_ckpt, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if (cfg.use_amp_cuda and device.type == "cuda") else None
    scaler = torch.amp.GradScaler("cuda", enabled=True) if amp_dtype == torch.float16 else None

    best_ckpt = out_dir / f"{cfg.ckpt_prefix}_best.pt"
    last_ckpt = out_dir / f"{cfg.ckpt_prefix}_last.pt"
    history: list[dict[str, Any]] = []
    if warm_src_step is not None and val_synth_pool:
        _, init_val_m = _run_validation_step(
            model, val_synth_pool, val_chart_pool, gt_tracks, device, cfg.batch_size, 0, val_probe_callback=val_probe_callback
        )
        history.append({"step": 0, "val": {k: round(v, 5) for k, v in init_val_m.items()}})
    best_val = float("inf")
    t_train_start = time.perf_counter()
    model.train()

    for step in range(1, cfg.max_steps + 1):
        lr_now = _lr_for_step(step - 1, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        batch = _sample_mixed_batch(cfg, rng, gt_tracks, synth_pool, chart_pool, device)
        step_m = _train_step(model, optimizer, batch, cfg, amp_dtype, scaler)

        if step == 1 or step % cfg.log_every == 0 or step == cfg.max_steps:
            rec = {"step": step, "lr": round(lr_now, 7), "elapsed_s": round(time.perf_counter() - t_train_start, 2)}
            rec.update({k: round(v, 5) for k, v in step_m.items()})
            history.append(rec)
            print(
                f"[step {step:5d}/{cfg.max_steps}] loss={rec['loss']:.4f} "
                f"pulse={rec.get('l_pulse', 0.0):.4f} disp_ms={rec.get('disp_mae_ms', 0.0):.1f} "
                f"lr={lr_now:.2e} elapsed={rec['elapsed_s']:.1f}s",
                flush=True,
            )

        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            val_loss, val_m = _run_validation_step(
                model, val_synth_pool, val_chart_pool, gt_tracks, device, cfg.batch_size, step, val_probe_callback=val_probe_callback
            )
            history.append({"step": step, "val": {k: round(v, 5) for k, v in val_m.items()}})
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(best_ckpt, model, cfg, step, val_loss)

        if cfg.sync_every > 0 and step % cfg.sync_every == 0:
            step_ckpt = out_dir / f"{cfg.ckpt_prefix}_step_{step:05d}.pt"
            save_checkpoint(step_ckpt, model, cfg, step, best_val)
            _sync_checkpoint_file(best_ckpt, cfg)
            _sync_checkpoint_file(step_ckpt, cfg)

    save_checkpoint(last_ckpt, model, cfg, cfg.max_steps, best_val)
    _sync_checkpoint_file(best_ckpt, cfg)
    _sync_checkpoint_file(last_ckpt, cfg)
    summary = {
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "param_count": model.parameter_count(),
        "gt_train_tracks": sorted({t.track_id for t in gt_tracks}),
        "gt_train_views": len(gt_tracks),
        "synth_train_clips": len(synth_pool),
        "synth_val_clips": len(val_synth_pool),
        "chart_chunks": len(chart_pool),
        "val_chart_chunks": len(val_chart_pool),
        "chart_stats": chart_stats,
        "data_prep_s": round(data_prep_s, 2),
        "train_elapsed_s": round(time.perf_counter() - t_train_start, 2),
        "total_wall_s": round(time.perf_counter() - t_wall_start, 2),
        "best_val_loss": round(best_val, 6),
        "best_ckpt": str(best_ckpt),
        "last_ckpt": str(last_ckpt),
        "config": asdict(cfg),
        "history": history,
    }
    hist_path = out_dir / "train_history.json"
    hist_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _sync_checkpoint_file(hist_path, cfg)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train unfolded multi-task N1 Phi_theta front-end.")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--chunk-s", type=float, default=8.0)
    parser.add_argument("--synth-clips", type=int, default=600)
    parser.add_argument("--chart-chunks", type=int, default=500)
    parser.add_argument("--val-synth-clips", type=int, default=42)
    parser.add_argument("--val-chart-chunks", type=int, default=0)
    parser.add_argument("--n-gt-per-batch", type=int, default=4)
    parser.add_argument("--n-chart-per-batch", type=int, default=5)
    parser.add_argument("--gt-pack", type=str, default=None)
    parser.add_argument("--chart-roots", type=str, nargs="*", default=None)
    parser.add_argument("--exclusions-json", type=str, default=None)
    parser.add_argument("--hpss-prob", type=float, default=0.35)
    parser.add_argument("--disperser-prob", type=float, default=0.20)
    parser.add_argument("--prep-workers", type=int, default=1)
    parser.add_argument("--drive-ckpt-dir", type=str, default=None)
    parser.add_argument("--rclone-ckpt-dest", type=str, default=None)
    parser.add_argument("--sync-every", type=int, default=2000)
    parser.add_argument("--ckpt-prefix", type=str, default="phi_theta")
    parser.add_argument("--init-ckpt", type=str, default=None)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-gt", action="store_true")
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args(argv)

    cfg = TrainConfig(
        out_dir=args.out_dir, cache_dir=args.cache_dir, device=args.device, max_steps=args.max_steps,
        batch_size=args.batch_size, lr=args.lr, chunk_s=args.chunk_s, synth_clips=args.synth_clips,
        chart_chunks=args.chart_chunks, val_synth_clips=args.val_synth_clips, val_chart_chunks=args.val_chart_chunks,
        n_gt_per_batch=args.n_gt_per_batch, n_chart_per_batch=args.n_chart_per_batch, gt_pack_path=args.gt_pack,
        chart_roots=tuple(args.chart_roots) if args.chart_roots else (), exclusions_json=args.exclusions_json,
        hpss_prob=args.hpss_prob, disperser_prob=args.disperser_prob, prep_workers=args.prep_workers,
        drive_ckpt_dir=args.drive_ckpt_dir, rclone_ckpt_dest=args.rclone_ckpt_dest, sync_every=args.sync_every,
        ckpt_prefix=args.ckpt_prefix, init_ckpt=args.init_ckpt, eval_every=args.eval_every,
        log_every=args.log_every, seed=args.seed, use_gt_tracks=not args.no_gt, use_chart_corpus=not args.no_charts,
    )
    summary = run_training(cfg)
    print(f"DONE: best_val_loss={summary['best_val_loss']:.5f}, ckpt={summary['best_ckpt']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
