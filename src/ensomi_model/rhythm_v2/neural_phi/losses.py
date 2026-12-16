# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Multi-task losses for N1 Phi_theta training.

Includes:
- Class-balanced focal BCE for sparse onset / accent / roll / bar-novelty heads.
- Exact global-song-offset delta_song marginalization via LogSumExp over [-25, +25] ms
  for ranked chart note-head supervision (zero inferred downbeats).
- Heteroscedastic uncertainty & dispersion-lag calibration losses.
- Multi-bar InfoNCE contrastive loss for L2-normalized 50 Hz `sim_embed_50`.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
import torch.nn.functional as F

from .base import (
    TARGET_ACCENT_SIGMA_FRAMES_200,
    TARGET_PULSE_SIGMA_FRAMES_200,
    TARGET_TATUM_SIGMA_FRAMES_200,
    gaussian_peak_to_hz_gain,
)
from .features import FPS_200

CHART_SHIFT_FRAMES: tuple[int, ...] = (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)  # [-25, +25] ms @ 200 Hz
_PULSE_FRAME_MASS_GAIN: float = gaussian_peak_to_hz_gain(TARGET_PULSE_SIGMA_FRAMES_200, FPS_200) / FPS_200
_ACCENT_FRAME_MASS_GAIN: float = gaussian_peak_to_hz_gain(TARGET_ACCENT_SIGMA_FRAMES_200, FPS_200) / FPS_200
_TATUM_FRAME_MASS_GAIN: float = gaussian_peak_to_hz_gain(TARGET_TATUM_SIGMA_FRAMES_200, FPS_200) / FPS_200


def focal_pos_weighted_bce(
    logits: Tensor,
    targets: Tensor,
    mask: Tensor | None = None,
    *,
    pos_weight: float = 6.0,
    gamma: float = 1.5,
    peak_power: float = 1.5,
) -> Tensor:
    """Focal BCE with peak-centered positive weighting for sharp sparse event localization."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    focal = (1.0 - p_t).clamp(min=1e-4) ** gamma
    peak_w = targets.clamp(0.0, 1.0).pow(peak_power).to(logits.dtype)
    weights = 1.0 + (pos_weight - 1.0) * peak_w
    loss = focal * weights * bce
    if mask is not None:
        m = mask.to(logits.dtype)
        denom = m.sum().clamp(min=1.0)
        return (loss * m).sum() / denom
    return loss.mean()


def offset_marginalized_chart_bce(
    logits_list: tuple[Tensor, ...],
    targets_list: tuple[Tensor, ...],
    masks_list: tuple[Tensor, ...],
    pos_weights: tuple[float, ...],
    *,
    shifts: tuple[int, ...] = CHART_SHIFT_FRAMES,
    prior_sigma_frames: float = 2.4,
    temperature: float = 8.0,
) -> Tensor:
    """Exact LogSumExp marginalization over global song offset delta_song in [-25, +25] ms.

    Jointly shifts all chart-supervised heads by the same discrete song offset k per item
    in the batch, letting posterior shift responsibilities align chart note-heads to physical
    audio transients without blurring peaks or inferring fake downbeats.
    """
    bsz, seq_len = logits_list[0].shape
    max_shift = max(abs(s) for s in shifts)
    if seq_len <= 2 * max_shift + 4:
        return torch.zeros((), device=logits_list[0].device, dtype=logits_list[0].dtype)

    sl_lo = max_shift
    sl_hi = seq_len - max_shift
    core_len = float(sl_hi - sl_lo)
    shift_losses: list[Tensor] = []

    for shift in shifts:
        per_item_nll = torch.zeros(bsz, device=logits_list[0].device, dtype=logits_list[0].dtype)
        for logits, targets, mask, pw in zip(logits_list, targets_list, masks_list, pos_weights, strict=True):
            z = logits[:, sl_lo:sl_hi]
            y = targets[:, sl_lo + shift : sl_hi + shift]
            m = mask[:, sl_lo + shift : sl_hi + shift].to(z.dtype)
            bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
            w = 1.0 + (pw - 1.0) * y.clamp(0.0, 1.0).pow(1.5).to(z.dtype)
            per_item_nll = per_item_nll + (bce * w * m).sum(dim=1)
        prior_pen = 0.5 * (float(shift) / prior_sigma_frames) ** 2
        shift_losses.append(per_item_nll / core_len + prior_pen * (1.0 / core_len))

    stacked = torch.stack(shift_losses, dim=1)  # (B, K)
    # Soft-min (exact negative LogSumExp marginalization over discrete global offset grid)
    neg_scaled = -stacked * (core_len / temperature)
    log_k = math.log(float(len(shifts)))
    marg = -(torch.logsumexp(neg_scaled, dim=1) - log_k) * (temperature / core_len)
    return marg.mean()


def multibar_contrastive_loss(
    sim_embed_50: Tensor,
    bar_phase_50: Tensor,
    bar_index_50: Tensor,
    valid_mask_50: Tensor,
    *,
    temperature: float = 0.14,
    max_anchors_per_item: int = 32,
) -> Tensor:
    """InfoNCE contrastive loss aligning homologous bar-phase frames inside `sim_embed_50`."""
    device = sim_embed_50.device
    dtype = sim_embed_50.dtype
    bsz, t50, _ = sim_embed_50.shape
    total_loss = torch.zeros((), device=device, dtype=dtype)
    used = 0

    for b in range(bsz):
        valid = valid_mask_50[b] > 0.5
        if int(valid.sum().item()) < 24:
            continue
        emb = sim_embed_50[b, valid]  # (N, 32), already L2-normalized
        phase = bar_phase_50[b, valid]  # (N,) in [0, 1)
        bidx = bar_index_50[b, valid]  # (N,) integer bar index
        n_pts = emb.shape[0]
        if n_pts > max_anchors_per_item * 3:
            step = max(1, n_pts // (max_anchors_per_item * 3))
            emb = emb[::step]
            phase = phase[::step]
            bidx = bidx[::step]
            n_pts = emb.shape[0]
        if n_pts < 12:
            continue

        # Circular phase distance on [0, 1)
        dp = torch.abs(phase[:, None] - phase[None, :])
        circ_dp = torch.minimum(dp, 1.0 - dp)
        diff_bar = bidx[:, None] != bidx[None, :]
        pos_mask = (circ_dp <= 0.045) & diff_bar
        neg_mask = circ_dp >= 0.14

        has_pos = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        if not bool(has_pos.any().item()):
            continue

        sim = torch.matmul(emb, emb.transpose(0, 1)) / temperature
        eye = torch.eye(n_pts, device=device, dtype=torch.bool)
        sim_masked = sim.masked_fill(eye, -1e4)

        # Multi-positive InfoNCE: log(sum_{pos} exp(s)) - log(sum_{pos U neg} exp(s))
        pos_logits = sim_masked.masked_fill(~pos_mask, -1e4)
        denom_mask = pos_mask | neg_mask
        denom_logits = sim_masked.masked_fill(~denom_mask, -1e4)

        log_pos = torch.logsumexp(pos_logits[has_pos], dim=1)
        log_den = torch.logsumexp(denom_logits[has_pos], dim=1)
        total_loss = total_loss + (log_den - log_pos).mean()
        used += 1

    if used == 0:
        return torch.zeros((), device=device, dtype=dtype)
    return total_loss / float(used)


def _weighted_disperser_loss(pred: Tensor, target: Tensor, mask: Tensor) -> tuple[Tensor, float]:
    """Scale-calibrated SmoothL1 (beta=10 ms) with 4.5x upweighting on active Disperser frames."""
    m = mask.to(pred.dtype)
    if float(m.sum().item()) < 1.0:
        return torch.zeros((), device=pred.device, dtype=pred.dtype), 0.0
    active_disp = (target > 0.005).to(pred.dtype)
    w = m * (1.0 + 3.5 * active_disp)
    raw = F.smooth_l1_loss(pred, target, beta=0.01, reduction="none")
    loss = (raw * w).sum() / w.sum().clamp(min=1.0)
    pos_m = m * active_disp
    pos_sum = float(pos_m.sum().item())
    mae_ms = (
        float(((pred - target).abs() * pos_m).sum().item() / pos_sum * 1000.0)
        if pos_sum >= 1.0
        else 0.0
    )
    return loss, mae_ms


def pairwise_disperser_delta_loss(
    pred_disp: Tensor,
    clean_idx: Tensor,
    delta_target: Tensor,
    pair_mask: Tensor,
    *,
    clean_sparse_weight: float = 0.06,
) -> tuple[Tensor, float]:
    """Pairwise physical group-delay delta loss: (pred_wet - pred_clean) ~= added_delta_lag_s.

    Eliminates the real-vs-synth domain shortcut without zero-poisoning tracks with native
    Disperser: cascaded all-pass group delays add linearly regardless of clean baseline lag.
    """
    valid_rows = clean_idx >= 0
    if not bool(valid_rows.any().item()):
        return torch.zeros((), device=pred_disp.device, dtype=pred_disp.dtype), 0.0
    wet_rows = torch.nonzero(valid_rows, as_tuple=False).squeeze(-1)
    cln_rows = clean_idx[wet_rows].long()
    p_wet = pred_disp[wet_rows]
    p_cln = pred_disp[cln_rows]
    d_tgt = delta_target[wet_rows]
    m = pair_mask[wet_rows].to(pred_disp.dtype)
    m_sum = float(m.sum().item())
    if m_sum < 1.0:
        return torch.zeros((), device=pred_disp.device, dtype=pred_disp.dtype), 0.0

    pred_delta = p_wet - p_cln
    raw_delta = F.smooth_l1_loss(pred_delta, d_tgt, beta=0.01, reduction="none")
    # Weak L1 baseline sparsity breaks constant-offset degeneracy (p_cln + c, p_wet + c)
    # while remaining ~16x weaker than physical delta + synth Disperser supervision.
    raw_sparse = F.smooth_l1_loss(p_cln, torch.zeros_like(p_cln), beta=0.01, reduction="none")
    loss_delta = (raw_delta * m).sum() / m.sum().clamp(min=1.0)
    loss_sparse = (raw_sparse * m).sum() / m.sum().clamp(min=1.0)
    mae_ms = float(((pred_delta - d_tgt).abs() * m).sum().item() / m_sum * 1000.0)
    return loss_delta + clean_sparse_weight * loss_sparse, mae_ms


def _balanced_pulse_active_loss(
    logits: Tensor,
    target: Tensor,
    sigma_pcenter: Tensor,
) -> Tensor:
    """Break-vs-active balanced BCE with soft-attack active emphasis for calibrated regime boundaries."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pos_m = (target > 0.5).to(logits.dtype)
    neg_m = (target <= 0.5).to(logits.dtype)
    soft_w = 1.0 + 0.5 * (sigma_pcenter >= 0.018).to(logits.dtype)
    pos_w = pos_m * soft_w

    has_pos = float(pos_m.sum().item()) >= 1.0
    has_neg = float(neg_m.sum().item()) >= 1.0
    if has_pos and has_neg:
        l_pos = (bce * pos_w).sum() / pos_w.sum().clamp(min=1.0)
        l_neg = (bce * neg_m).sum() / neg_m.sum().clamp(min=1.0)
        return 0.50 * l_pos + 0.50 * l_neg
    if has_neg:
        return (bce * neg_m).sum() / neg_m.sum().clamp(min=1.0)
    return (bce * pos_w).sum() / pos_w.sum().clamp(min=1.0)


def poisson_window_conservation_loss(
    logits: Tensor,
    targets: Tensor,
    mask: Tensor,
    *,
    frame_mass_gain: float = _PULSE_FRAME_MASS_GAIN,
    win_frames: int = 400,
) -> Tensor:
    """Enforce 2.0 s window Poisson integral conservation: integral(lambda(t) dt) ~= exact event count N_gt."""
    bsz, seq_len = logits.shape
    n_win = seq_len // win_frames
    if n_win < 1:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)
    t_use = n_win * win_frames

    prob = torch.sigmoid(logits[:, :t_use])
    tgt = targets[:, :t_use]
    m = mask[:, :t_use].to(logits.dtype)

    # Exact discrete peak count in targets (invariant to target Gaussian sigma_frames 0.68..1.00)
    t_pad = F.pad(tgt, (1, 1), value=0.0)
    is_pk = ((tgt >= 0.50) & (tgt >= t_pad[:, :-2]) & (tgt > t_pad[:, 2:])).to(logits.dtype)

    pred_ev = (prob * m * frame_mass_gain).reshape(bsz, n_win, win_frames).sum(dim=-1)
    gt_ev = (is_pk * m).reshape(bsz, n_win, win_frames).sum(dim=-1)
    win_valid = (m.reshape(bsz, n_win, win_frames).mean(dim=-1) >= 0.50).to(logits.dtype)
    if float(win_valid.sum().item()) < 1.0:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)

    win_s = float(win_frames) / FPS_200
    rate_err = F.smooth_l1_loss(pred_ev / win_s, gt_ev / win_s, beta=0.25, reduction="none")
    return (rate_err * win_valid).sum() / win_valid.sum().clamp(min=1.0)


def _break_quiet_onset_loss(
    preds: dict[str, Tensor],
    idx: Tensor,
    break_mask_200: Tensor,
) -> Tensor:
    """Non-focal suppression of onset, tatum, accent, and roll false positives inside unpulsed break spans."""
    denom_200 = break_mask_200.sum()
    if float(denom_200.item()) < 1.0:
        return torch.zeros((), device=break_mask_200.device, dtype=break_mask_200.dtype)
    zeros_200 = torch.zeros_like(break_mask_200)
    l_p = (
        F.binary_cross_entropy_with_logits(preds["pulse_attack_logit"][idx], zeros_200, reduction="none")
        * break_mask_200
    ).sum() / denom_200
    l_t = (
        F.binary_cross_entropy_with_logits(preds["tatum_fine_logit"][idx], zeros_200, reduction="none") * break_mask_200
    ).sum() / denom_200
    l_h = (
        F.binary_cross_entropy_with_logits(preds["accent_heavy_logit"][idx], zeros_200, reduction="none")
        * break_mask_200
    ).sum() / denom_200
    l_s = (
        F.binary_cross_entropy_with_logits(preds["accent_sec_logit"][idx], zeros_200, reduction="none") * break_mask_200
    ).sum() / denom_200
    break_400 = break_mask_200.repeat_interleave(2, dim=1)
    zeros_400 = torch.zeros_like(break_400)
    l_r = (
        F.binary_cross_entropy_with_logits(preds["roll_prob_400_logit"][idx], zeros_400, reduction="none") * break_400
    ).sum() / break_400.sum().clamp(min=1.0)
    return l_p + 0.75 * l_t + 0.35 * (l_h + l_s) + 0.50 * l_r


def _compute_exact_subset_loss(
    preds: dict[str, Tensor],
    batch: dict[str, Tensor],
    idx: Tensor,
) -> tuple[Tensor, dict[str, float]]:
    act_t = batch["pulse_active"][idx]
    sig_t = batch["sigma_pcenter"][idx]
    soft_active = ((act_t > 0.5) & (sig_t >= 0.018)).to(act_t.dtype)
    pulse_mask_w = batch["pulse_attack_mask"][idx] * (1.0 + 0.65 * soft_active)

    l_pulse = focal_pos_weighted_bce(
        preds["pulse_attack_logit"][idx],
        batch["pulse_attack"][idx],
        pulse_mask_w,
        pos_weight=11.5,
        gamma=1.25,
        peak_power=1.25,
    )
    l_heavy = focal_pos_weighted_bce(
        preds["accent_heavy_logit"][idx], batch["accent_heavy"][idx], batch["accent_mask"][idx], pos_weight=8.0
    )
    l_sec = focal_pos_weighted_bce(
        preds["accent_sec_logit"][idx], batch["accent_sec"][idx], batch["accent_mask"][idx], pos_weight=6.5
    )
    l_tatum = focal_pos_weighted_bce(
        preds["tatum_fine_logit"][idx], batch["tatum_fine"][idx], batch["tatum_mask"][idx], pos_weight=6.5
    )
    l_cons_pulse = poisson_window_conservation_loss(
        preds["pulse_attack_logit"][idx],
        batch["pulse_attack"][idx],
        batch["pulse_attack_mask"][idx],
        frame_mass_gain=_PULSE_FRAME_MASS_GAIN,
    )
    l_cons_heavy = poisson_window_conservation_loss(
        preds["accent_heavy_logit"][idx],
        batch["accent_heavy"][idx],
        batch["accent_mask"][idx],
        frame_mass_gain=_ACCENT_FRAME_MASS_GAIN,
    )
    l_cons_sec = poisson_window_conservation_loss(
        preds["accent_sec_logit"][idx],
        batch["accent_sec"][idx],
        batch["accent_mask"][idx],
        frame_mass_gain=_ACCENT_FRAME_MASS_GAIN,
    )
    l_cons_tatum = poisson_window_conservation_loss(
        preds["tatum_fine_logit"][idx],
        batch["tatum_fine"][idx],
        batch["tatum_mask"][idx],
        frame_mass_gain=_TATUM_FRAME_MASS_GAIN,
    )
    l_cons = l_cons_pulse + 0.90 * l_cons_heavy + 0.90 * l_cons_sec + 0.28 * l_cons_tatum
    l_active = _balanced_pulse_active_loss(preds["pulse_active_logit"][idx], act_t, sig_t)
    # Decouple onset suppression strictly to verified non-musical breaks (NEVER floating solo piano!)
    if "non_musical_break_mask" in batch:
        break_m = ((act_t < 0.1) & (batch["non_musical_break_mask"][idx] > 0.5)).to(act_t.dtype)
    else:
        break_m = (act_t < 0.1).to(act_t.dtype)
    l_break_quiet = _break_quiet_onset_loss(preds, idx, break_m)
    l_roll_d = focal_pos_weighted_bce(
        preds["hf_roll_density_logit"][idx], batch["hf_roll_density"][idx], batch["roll_mask"][idx], pos_weight=14.0
    )
    l_roll_p = focal_pos_weighted_bce(
        preds["roll_prob_400_logit"][idx], batch["roll_prob_400"][idx], batch["roll_mask"][idx], pos_weight=14.0
    )
    l_bar = focal_pos_weighted_bce(
        preds["bar_novelty_50_logit"][idx], batch["bar_novelty_50"][idx], batch["bar_mask_50"][idx], pos_weight=9.0
    )
    sig_mask = batch["sigma_mask"][idx]
    l_sigma = (
        F.smooth_l1_loss(preds["sigma_pcenter"][idx], sig_t, beta=0.005, reduction="none") * sig_mask
    ).sum() / sig_mask.sum().clamp(min=1.0)
    l_disp, disp_mae_ms = _weighted_disperser_loss(
        preds["disp_lag_s"][idx], batch["disp_lag_s"][idx], batch["disp_mask"][idx]
    )
    l_contrast = multibar_contrastive_loss(
        preds["sim_embed_50"][idx],
        batch["bar_phase_50"][idx],
        batch["bar_index_50"][idx],
        batch["bar_mask_50"][idx],
    )

    exact_total = (
        1.85 * l_pulse
        + 1.0 * l_heavy
        + 0.8 * l_sec
        + 1.15 * l_tatum
        + 0.30 * l_cons
        + 1.45 * l_active
        + 0.45 * l_break_quiet
        + 1.2 * (l_roll_d + l_roll_p)
        + 0.8 * l_bar
        + 16.0 * l_sigma
        + 32.0 * l_disp
        + 0.35 * l_contrast
    )
    metrics = {
        "l_pulse": float(l_pulse.item()),
        "l_tatum": float(l_tatum.item()),
        "l_cons": float(l_cons.item()),
        "l_cons_heavy": float(l_cons_heavy.item()),
        "l_cons_sec": float(l_cons_sec.item()),
        "l_active": float(l_active.item()),
        "l_break_quiet": float(l_break_quiet.item()),
        "l_roll": float((l_roll_d + l_roll_p).item()),
        "l_disp": float(l_disp.item()),
        "l_contrast": float(l_contrast.item()),
    }
    if disp_mae_ms > 0.0:
        metrics["disp_mae_ms"] = disp_mae_ms
    return exact_total, metrics


def _compute_chart_subset_loss(
    preds: dict[str, Tensor],
    batch: dict[str, Tensor],
    cidx: Tensor,
) -> tuple[Tensor, dict[str, float]]:
    l_chart_marg = offset_marginalized_chart_bce(
        (preds["tatum_fine_logit"][cidx], preds["accent_heavy_logit"][cidx]),
        (batch["tatum_fine"][cidx], batch["accent_heavy"][cidx]),
        (batch["tatum_mask"][cidx], batch["accent_mask"][cidx]),
        (5.0, 7.5),
    )
    active_m = batch["pulse_active_mask"][cidx]
    active_t = batch["pulse_active"][cidx]
    l_chart_active = (
        F.binary_cross_entropy_with_logits(preds["pulse_active_logit"][cidx], active_t, reduction="none") * active_m
    ).sum() / active_m.sum().clamp(min=1.0)

    # Unverified >=3.5 s osu! chart gaps are NOT labeled as breaks (drop l_chart_break poisoning)
    l_chart_disp, chart_disp_mae = _weighted_disperser_loss(
        preds["disp_lag_s"][cidx], batch["disp_lag_s"][cidx], batch["disp_mask"][cidx]
    )
    total_chart = 0.90 * l_chart_marg + 0.45 * l_chart_active + 24.0 * l_chart_disp
    metrics = {"l_chart_marg": float(l_chart_marg.item()), "l_chart_disp": float(l_chart_disp.item())}
    if chart_disp_mae > 0.0:
        metrics["chart_disp_mae_ms"] = chart_disp_mae
    return total_chart, metrics


def compute_multitask_loss(
    preds: dict[str, Tensor],
    batch: dict[str, Tensor],
) -> tuple[Tensor, dict[str, float]]:
    """Compute unified multi-task loss for mixed GT, synthetic, and offset-marginalized chart batches."""
    preds_f32 = {k: v.float() for k, v in preds.items()}
    is_chart = batch["is_chart"] > 0.5
    is_exact = ~is_chart
    device = preds_f32["pulse_attack_logit"].device
    metrics: dict[str, float] = {}
    total = torch.zeros((), device=device, dtype=torch.float32)

    if bool(is_exact.any().item()):
        exact_loss, exact_metrics = _compute_exact_subset_loss(preds_f32, batch, is_exact)
        total = total + exact_loss
        metrics.update(exact_metrics)

    if bool(is_chart.any().item()):
        chart_loss, chart_metrics = _compute_chart_subset_loss(preds_f32, batch, is_chart)
        total = total + chart_loss
        metrics.update(chart_metrics)

    if "disp_pair_clean_idx" in batch:
        l_disp_delta, disp_delta_mae_ms = pairwise_disperser_delta_loss(
            preds_f32["disp_lag_s"],
            batch["disp_pair_clean_idx"],
            batch["disp_pair_delta_s"],
            batch["disp_pair_mask"],
        )
        total = total + 32.0 * l_disp_delta
        metrics["l_disp_delta"] = float(l_disp_delta.item())
        if disp_delta_mae_ms > 0.0:
            metrics["disp_delta_mae_ms"] = disp_delta_mae_ms

    metrics["loss"] = float(total.item())
    return total, metrics


@torch.no_grad()
def accumulate_val_diagnostics(
    preds: dict[str, Tensor],
    batch: dict[str, Tensor],
    buckets: dict[str, list[Tensor]],
) -> None:
    """Collect exact-batch frame predictions for mid-run break, soft-attack, sharp, and roll early warnings."""
    is_exact = batch["is_chart"] <= 0.5
    if not bool(is_exact.any().item()):
        return

    act_t = batch["pulse_active"][is_exact]
    sig_t = batch["sigma_pcenter"][is_exact]
    pa_t = batch["pulse_attack"][is_exact]
    pa_m = batch["pulse_attack_mask"][is_exact] > 0.5
    rp_t = batch["roll_prob_400"][is_exact]

    p_act = torch.sigmoid(preds["pulse_active_logit"][is_exact].float())
    p_pa = torch.sigmoid(preds["pulse_attack_logit"][is_exact].float())
    p_ah = torch.sigmoid(preds["accent_heavy_logit"][is_exact].float())
    p_as = torch.sigmoid(preds["accent_sec_logit"][is_exact].float())
    p_tat = torch.sigmoid(preds["tatum_fine_logit"][is_exact].float())
    p_rp = torch.sigmoid(preds["roll_prob_400_logit"][is_exact].float())

    acc_m = (act_t > 0.5) & (batch["accent_mask"][is_exact] > 0.5)
    if bool(acc_m.any().item()):
        for b_key, p_stream, t_stream in (
            ("ah_int_ratio", p_ah, batch["accent_heavy"][is_exact]),
            ("as_int_ratio", p_as, batch["accent_sec"][is_exact]),
        ):
            t_p = F.pad(t_stream, (1, 1), value=0.0)
            gt_pk_s = ((t_stream >= 0.50) & (t_stream >= t_p[:, :-2]) & (t_stream > t_p[:, 2:]) & acc_m).float()
            gt_c = float(gt_pk_s.sum().item())
            if gt_c >= 1.0:
                mass_s = float((p_stream[acc_m].sum().item()) * _ACCENT_FRAME_MASS_GAIN)
                buckets.setdefault(b_key, []).append(torch.tensor([mass_s / gt_c]))

    brk = act_t < 0.1
    soft_act = (act_t > 0.5) & (sig_t >= 0.018)
    sharp_act = (act_t > 0.5) & (sig_t < 0.018)

    if bool(brk.any().item()):
        buckets.setdefault("brk_act", []).append(p_act[brk].cpu())
        buckets.setdefault("brk_tat", []).append(p_tat[brk].cpu())
        brk_400 = brk.repeat_interleave(2, dim=1)
        buckets.setdefault("brk_roll", []).append(p_rp[brk_400].cpu())
    if bool(soft_act.any().item()):
        buckets.setdefault("soft_act", []).append(p_act[soft_act].cpu())
        s_pk = soft_act & pa_m & (pa_t >= 0.85)
        s_bg = soft_act & pa_m & (pa_t < 0.05)
        if bool(s_pk.any().item()):
            buckets.setdefault("soft_pk", []).append(p_pa[s_pk].cpu())
        if bool(s_bg.any().item()):
            buckets.setdefault("soft_bg", []).append(p_pa[s_bg].cpu())
        t_pad = F.pad(pa_t, (1, 1), value=0.0)
        gt_pk = ((pa_t >= 0.50) & (pa_t >= t_pad[:, :-2]) & (pa_t > t_pad[:, 2:]) & soft_act & pa_m).float()
        gt_cnt = float(gt_pk.sum().item())
        if gt_cnt >= 1.0:
            pred_mass = float((p_pa[soft_act & pa_m].sum().item()) * _PULSE_FRAME_MASS_GAIN)
            buckets.setdefault("soft_int_ratio", []).append(torch.tensor([pred_mass / gt_cnt]))
    if bool(sharp_act.any().item()):
        sh_pk = sharp_act & pa_m & (pa_t >= 0.85)
        sh_bg = sharp_act & pa_m & (pa_t < 0.05)
        if bool(sh_pk.any().item()):
            buckets.setdefault("sharp_pk", []).append(p_pa[sh_pk].cpu())
        if bool(sh_bg.any().item()):
            buckets.setdefault("sharp_bg", []).append(p_pa[sh_bg].cpu())
        t_pad = F.pad(pa_t, (1, 1), value=0.0)
        gt_pk = ((pa_t >= 0.50) & (pa_t >= t_pad[:, :-2]) & (pa_t > t_pad[:, 2:]) & sharp_act & pa_m).float()
        gt_cnt = float(gt_pk.sum().item())
        if gt_cnt >= 1.0:
            pred_mass = float((p_pa[sharp_act & pa_m].sum().item()) * _PULSE_FRAME_MASS_GAIN)
            buckets.setdefault("sharp_int_ratio", []).append(torch.tensor([pred_mass / gt_cnt]))
    r_pk = rp_t >= 0.85
    if bool(r_pk.any().item()):
        buckets.setdefault("roll_pk", []).append(p_rp[r_pk].cpu())


def finalize_val_diagnostics(buckets: dict[str, list[Tensor]]) -> dict[str, float]:
    """Summarize accumulated validation predictions into early-warning calibration metrics."""
    out: dict[str, float] = {}
    if "brk_act" in buckets:
        v = torch.cat(buckets["brk_act"])
        out["brk_act_mean"] = float(v.mean().item())
        out["brk_act_p85"] = float(torch.quantile(v, 0.85).item())
        out["brk_fpr_052"] = float((v >= 0.52).float().mean().item())
    if "brk_tat" in buckets:
        out["brk_tat_p95"] = float(torch.quantile(torch.cat(buckets["brk_tat"]), 0.95).item())
    if "brk_roll" in buckets:
        out["brk_roll_fp"] = float((torch.cat(buckets["brk_roll"]) >= 0.45).float().mean().item())
    if "soft_act" in buckets:
        out["soft_act_mean"] = float(torch.cat(buckets["soft_act"]).mean().item())
    if "soft_pk" in buckets:
        out["soft_pk_mean"] = float(torch.cat(buckets["soft_pk"]).mean().item())
    if "soft_bg" in buckets:
        out["soft_bg_p95"] = float(torch.quantile(torch.cat(buckets["soft_bg"]), 0.95).item())
    if "sharp_pk" in buckets:
        out["sharp_pk_mean"] = float(torch.cat(buckets["sharp_pk"]).mean().item())
    if "sharp_bg" in buckets:
        out["sharp_bg_p95"] = float(torch.quantile(torch.cat(buckets["sharp_bg"]), 0.95).item())
    if "roll_pk" in buckets:
        out["roll_pk_mean"] = float(torch.cat(buckets["roll_pk"]).mean().item())
    if "soft_int_ratio" in buckets:
        out["soft_int_ratio"] = float(torch.cat(buckets["soft_int_ratio"]).mean().item())
    if "sharp_int_ratio" in buckets:
        out["sharp_int_ratio"] = float(torch.cat(buckets["sharp_int_ratio"]).mean().item())
    if "ah_int_ratio" in buckets:
        out["ah_int_ratio"] = float(torch.cat(buckets["ah_int_ratio"]).mean().item())
    if "as_int_ratio" in buckets:
        out["as_int_ratio"] = float(torch.cat(buckets["as_int_ratio"]).mean().item())
    return out
