# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""PhiThetaNet (N1): Unfolded Multi-Resolution Dilated TCN + 2-Layer Local Conformer.

Maps stereo 200 Hz (Features v2, 150-ch) and 400 Hz >2.5 kHz (24-ch) acoustic features 1-to-1
onto every head of the frozen `PhiEvidence` contract without BPM folding anywhere in the
architecture or labels (~2.3M parameters, O(T) linear-time ONNX-exportable inference).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .features import FEAT_DIM_200, FEAT_DIM_400

OUTPUT_HEAD_NAMES: tuple[str, ...] = (
    "pulse_attack_logit",
    "accent_heavy_logit",
    "accent_sec_logit",
    "tatum_fine_logit",
    "pulse_active_logit",
    "sigma_pcenter",
    "disp_lag_s",
    "hf_roll_density_logit",
    "roll_prob_400_logit",
    "sim_embed_50",
    "bar_novelty_50_logit",
)


@dataclass(frozen=True)
class PhiThetaModelConfig:
    """Hyperparameters for the ~2.0M-parameter unfolded multi-resolution PhiThetaNet."""

    in_dim_200: int = FEAT_DIM_200
    in_dim_400: int = FEAT_DIM_400
    ch_200: int = 96
    ch_50: int = 192
    ch_400: int = 48
    tcn_dilations_50: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    conformer_layers: int = 2
    conformer_heads: int = 4
    conformer_window: int = 256  # 256 frames @ 50 Hz = 5.12 s local attention window (>=4 beats @ 50 BPM)
    conformer_ffn_mult: int = 2
    conformer_conv_kernel: int = 15
    embed_dim_50: int = 32
    dropout: float = 0.12
    down_kernel_200_to_50: int = 8
    upsample_mode: str = "linear"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhiThetaModelConfig:
        clean = dict(data)
        if "tcn_dilations_50" in clean:
            clean["tcn_dilations_50"] = tuple(int(d) for d in clean["tcn_dilations_50"])
        clean.setdefault("in_dim_200", 92)
        clean.setdefault("conformer_window", 100)
        clean.setdefault("down_kernel_200_to_50", 7)
        clean.setdefault("upsample_mode", "nearest")
        return cls(**clean)


class GatedDilatedTCNBlock(nn.Module):
    """Depthwise-separable dilated residual TCN block with GLU gating."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.norm = nn.GroupNorm(8, channels)
        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
        )
        self.pw_gate = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.pw_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        h = self.dw_conv(h)
        a, b = self.pw_gate(h).chunk(2, dim=1)
        h = a * torch.sigmoid(b)
        h = self.dropout(h)
        return x + self.pw_out(h)


class LocalWindowAttention(nn.Module):
    """O(T * W) local windowed multi-head self-attention with optional half-window shift."""

    def __init__(self, dim: int, num_heads: int, window_size: int, shift: int, dropout: float) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.shift = shift
        self.scale = float(self.head_dim) ** -0.5

        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_btc: Tensor) -> Tensor:
        bsz, seq_len, channels = x_btc.shape
        win = self.window_size
        h = self.norm(x_btc)

        if self.shift > 0:
            h = torch.roll(h, shifts=-self.shift, dims=1)

        pad_len = (win - (seq_len % win)) % win
        h = F.pad(h, (0, 0, 0, pad_len))

        t_pad = h.shape[1]
        n_win = t_pad // win
        h_win = h.reshape(bsz * n_win, win, channels)

        qkv = self.qkv(h_win).reshape(bsz * n_win, win, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, t_pad, channels)
        out = out[:, :seq_len, :]
        if self.shift > 0:
            out = torch.roll(out, shifts=self.shift, dims=1)
        return self.dropout(self.proj(out))


class LocalConformerLayer(nn.Module):
    """Macaron-style local Conformer block (FFN -> Windowed Attention -> Depthwise Conv -> FFN)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        shift: int,
        ffn_mult: int,
        conv_kernel: int,
        dropout: float,
    ) -> None:
        super().__init__()
        ffn_dim = dim * ffn_mult
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )
        self.attn = LocalWindowAttention(dim, num_heads, window_size, shift, dropout)
        self.conv_norm = nn.LayerNorm(dim)
        self.conv_pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.conv_dw = nn.Conv1d(
            dim,
            dim,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=dim,
        )
        self.conv_gn = nn.GroupNorm(8, dim)
        self.conv_pw2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x_bct: Tensor) -> Tensor:
        x = x_bct.transpose(1, 2)  # (B, T, C)
        x = x + 0.5 * self.ffn1(x)
        x = x + self.attn(x)

        c = self.conv_norm(x).transpose(1, 2)
        a, b = self.conv_pw1(c).chunk(2, dim=1)
        c = a * torch.sigmoid(b)
        c = F.silu(self.conv_gn(self.conv_dw(c)))
        c = self.conv_drop(self.conv_pw2(c)).transpose(1, 2)
        x = x + c

        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x).transpose(1, 2)


class PhiThetaNet(nn.Module):
    """Unfolded multi-task acoustic front-end mapping 200/400 Hz audio features to PhiEvidence heads."""

    def __init__(self, config: PhiThetaModelConfig | None = None) -> None:
        super().__init__()
        cfg = config or PhiThetaModelConfig()
        self.config = cfg

        # 200 Hz fine stem + 2 fine TCN blocks (preserves +-5 ms transient precision)
        self.stem_200 = nn.Sequential(
            nn.Conv1d(cfg.in_dim_200, cfg.ch_200, kernel_size=5, padding=2),
            nn.GroupNorm(8, cfg.ch_200),
            nn.SiLU(),
            GatedDilatedTCNBlock(cfg.ch_200, kernel_size=5, dilation=1, dropout=cfg.dropout),
            GatedDilatedTCNBlock(cfg.ch_200, kernel_size=5, dilation=2, dropout=cfg.dropout),
        )

        # Downsample 200 Hz -> 50 Hz (stride 4) + 6-layer multi-scale dilated TCN (>= 5 s RF)
        down_k = int(cfg.down_kernel_200_to_50)
        down_pad = 2 if down_k == 8 else (down_k // 2)
        self.down_200_to_50 = nn.Sequential(
            nn.Conv1d(cfg.ch_200, cfg.ch_50, kernel_size=down_k, stride=4, padding=down_pad),
            nn.GroupNorm(8, cfg.ch_50),
            nn.SiLU(),
        )
        self.tcn_50 = nn.Sequential(
            *[
                GatedDilatedTCNBlock(cfg.ch_50, kernel_size=5, dilation=d, dropout=cfg.dropout)
                for d in cfg.tcn_dilations_50
            ]
        )

        # 2-layer local windowed Conformer at 50 Hz (alternating unshifted & half-window shifted)
        self.conformers_50 = nn.ModuleList(
            [
                LocalConformerLayer(
                    dim=cfg.ch_50,
                    num_heads=cfg.conformer_heads,
                    window_size=cfg.conformer_window,
                    shift=0 if i % 2 == 0 else cfg.conformer_window // 2,
                    ffn_mult=cfg.conformer_ffn_mult,
                    conv_kernel=cfg.conformer_conv_kernel,
                    dropout=cfg.dropout,
                )
                for i in range(cfg.conformer_layers)
            ]
        )

        # 50 Hz structural & repeat embedding heads
        self.head_sim_embed_50 = nn.Conv1d(cfg.ch_50, cfg.embed_dim_50, kernel_size=1)
        self.head_bar_novelty_50 = nn.Conv1d(cfg.ch_50, 1, kernel_size=3, padding=1)

        # Upsample 50 Hz -> 200 Hz fusion with 200 Hz skip + refinement
        self.fuse_50_to_200 = nn.Sequential(
            nn.Conv1d(cfg.ch_50 + cfg.ch_200, cfg.ch_200, kernel_size=3, padding=1),
            nn.GroupNorm(8, cfg.ch_200),
            nn.SiLU(),
            GatedDilatedTCNBlock(cfg.ch_200, kernel_size=5, dilation=1, dropout=cfg.dropout),
            GatedDilatedTCNBlock(cfg.ch_200, kernel_size=5, dilation=2, dropout=cfg.dropout),
        )

        # 200 Hz multi-task heads (unfolded beat, accents, tatum, pulse_active, sigma_pcenter, disp_lag_s)
        self.head_200 = nn.Conv1d(cfg.ch_200, 7, kernel_size=1)

        # 400 Hz >2.5 kHz high-band fast-roll branch fused with 200 Hz context
        self.stem_400 = nn.Sequential(
            nn.Conv1d(cfg.in_dim_400, cfg.ch_400, kernel_size=5, padding=2),
            nn.GroupNorm(8, cfg.ch_400),
            nn.SiLU(),
            GatedDilatedTCNBlock(cfg.ch_400, kernel_size=5, dilation=1, dropout=cfg.dropout),
            GatedDilatedTCNBlock(cfg.ch_400, kernel_size=5, dilation=2, dropout=cfg.dropout),
            GatedDilatedTCNBlock(cfg.ch_400, kernel_size=5, dilation=4, dropout=cfg.dropout),
        )
        self.fuse_200_to_400 = nn.Sequential(
            nn.Conv1d(cfg.ch_400 + cfg.ch_200, cfg.ch_400, kernel_size=3, padding=1),
            nn.GroupNorm(8, cfg.ch_400),
            nn.SiLU(),
            GatedDilatedTCNBlock(cfg.ch_400, kernel_size=3, dilation=1, dropout=cfg.dropout),
        )
        self.head_400 = nn.Conv1d(cfg.ch_400, 2, kernel_size=1)

        self._init_head_biases()

    def _init_head_biases(self) -> None:
        # Sparse event heads start with negative prior logit (~0.05 prob) for stable early focal/BCE training
        with torch.no_grad():
            self.head_200.bias.zero_()
            self.head_200.bias[0] = -2.8  # pulse_attack
            self.head_200.bias[1] = -3.0  # accent_heavy
            self.head_200.bias[2] = -2.8  # accent_sec
            self.head_200.bias[3] = -2.2  # tatum_fine
            self.head_200.bias[4] = 1.0  # pulse_active (~0.73 prior)
            self.head_200.bias[5] = -1.2  # sigma_pcenter (~0.014 s prior)
            self.head_200.bias[6] = -3.0  # disp_lag_s (~0.007 s prior)
            self.head_400.bias.fill_(-3.5)
            self.head_bar_novelty_50.bias.fill_(-3.2)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_tuple(self, feat_200: Tensor, feat_400: Tensor) -> tuple[Tensor, ...]:
        """ONNX-friendly tuple forward pass returning all 11 PhiEvidence head tensors in canonical order."""
        t200 = feat_200.shape[2]
        t400 = feat_400.shape[2]

        # Pad 200 Hz sequence to multiple of 4 branchlessly so ONNX dynamic shapes work for every T
        pad_200 = (4 - (t200 % 4)) % 4
        x200 = F.pad(feat_200, (0, pad_200))

        h200_skip = self.stem_200(x200)
        h50 = self.down_200_to_50(h200_skip)
        h50 = self.tcn_50(h50)
        for layer in self.conformers_50:
            h50 = layer(h50)

        sim_50 = F.normalize(self.head_sim_embed_50(h50), p=2.0, dim=1, eps=1e-6).transpose(1, 2)  # (B, T50, 32)
        bar_nov_50 = self.head_bar_novelty_50(h50).squeeze(1)  # (B, T50)

        up_mode = self.config.upsample_mode
        if up_mode == "linear":
            h50_up = F.interpolate(h50, size=h200_skip.shape[2], mode="linear", align_corners=False)
        else:
            h50_up = F.interpolate(h50, size=h200_skip.shape[2], mode=up_mode)
        h200 = self.fuse_50_to_200(torch.cat([h200_skip, h50_up], dim=1))[:, :, :t200]

        out_200 = self.head_200(h200)
        pulse_attack_logit = out_200[:, 0, :]
        accent_heavy_logit = out_200[:, 1, :]
        accent_sec_logit = out_200[:, 2, :]
        tatum_fine_logit = out_200[:, 3, :]
        pulse_active_logit = out_200[:, 4, :]
        sigma_pcenter = 0.005 + 0.040 * torch.sigmoid(out_200[:, 5, :])
        disp_lag_s = 0.150 * torch.sigmoid(out_200[:, 6, :])

        h400_stem = self.stem_400(feat_400)
        if up_mode == "linear":
            h200_up400 = F.interpolate(h200, size=t400, mode="linear", align_corners=False)
        else:
            h200_up400 = F.interpolate(h200, size=t400, mode=up_mode)
        h400 = self.fuse_200_to_400(torch.cat([h400_stem, h200_up400], dim=1))
        out_400 = self.head_400(h400)
        hf_roll_density_logit = out_400[:, 0, :]
        roll_prob_400_logit = out_400[:, 1, :]

        return (
            pulse_attack_logit,
            accent_heavy_logit,
            accent_sec_logit,
            tatum_fine_logit,
            pulse_active_logit,
            sigma_pcenter,
            disp_lag_s,
            hf_roll_density_logit,
            roll_prob_400_logit,
            sim_50,
            bar_nov_50,
        )

    def forward(self, feat_200: Tensor, feat_400: Tensor) -> dict[str, Tensor]:
        outputs = self.forward_tuple(feat_200, feat_400)
        return dict(zip(OUTPUT_HEAD_NAMES, outputs, strict=True))
