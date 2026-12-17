# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stateless NeuralPhiExtractorV1 implementing the frozen PhiEvidence contract via ONNX or PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.ndimage import maximum_filter1d
import torch

from ..contracts import PhiEvidence
from .base import (
    DIGITAL_SILENCE_RMS_FLOOR,
    TARGET_ACCENT_SIGMA_FRAMES_200,
    TARGET_PULSE_SIGMA_FRAMES_200,
    TARGET_ROLL_SIGMA_FRAMES_400,
    TARGET_TATUM_SIGMA_FRAMES_200,
    NeuralPhiConfig,
    gaussian_peak_to_hz_gain,
)
from .export_onnx import load_phi_theta_checkpoint
from .features import FEAT_DIM_200, FEAT_DIM_200_V1, FPS_200, FPS_400, FPS_ENV_2K, extract_multirate_features
from .model import OUTPUT_HEAD_NAMES, PhiThetaModelConfig, PhiThetaNet

_PULSE_HZ_GAIN = gaussian_peak_to_hz_gain(TARGET_PULSE_SIGMA_FRAMES_200, FPS_200)
_ACCENT_HZ_GAIN = gaussian_peak_to_hz_gain(TARGET_ACCENT_SIGMA_FRAMES_200, FPS_200)
_TATUM_HZ_GAIN = gaussian_peak_to_hz_gain(TARGET_TATUM_SIGMA_FRAMES_200, FPS_200)
_ROLL_HZ_GAIN = gaussian_peak_to_hz_gain(TARGET_ROLL_SIGMA_FRAMES_400, FPS_400)
_SILENCE_ENV_WINDOW_S = 0.050  # 50 ms local peak RMS window (>2 cycles down to 40 Hz) for onset impulses
_PULSE_ACTIVE_SILENCE_WINDOW_S = 0.600  # 600 ms macro silence window prevents chopping pulse_active between dry hits


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x.astype(np.float32), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


def _cosine_crossfade_weights(length: int, left_ov: int, right_ov: int) -> np.ndarray:
    w = np.ones(length, dtype=np.float32)
    if left_ov > 0:
        n = min(left_ov, length)
        w[:n] = np.linspace(0.0, 1.0, n, dtype=np.float32)
    if right_ov > 0:
        n = min(right_ov, length)
        w[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return w


def _active_envelope_gate(
    env_2khz: np.ndarray,
    start_s: float,
    target_times: np.ndarray,
    *,
    window_s: float = _SILENCE_ENV_WINDOW_S,
) -> np.ndarray:
    """Return {0.0, 1.0} float32 mask suppressing pure digital silence below DIGITAL_SILENCE_RMS_FLOOR."""
    if env_2khz.size == 0:
        return np.zeros(len(target_times), dtype=np.float32)
    win_frames = max(1, min(int(env_2khz.size), int(round(window_s * FPS_ENV_2K)) | 1))
    local_peak = maximum_filter1d(env_2khz.astype(np.float32, copy=False), size=win_frames, mode="nearest")
    if local_peak.size == 1:
        active = np.full(len(target_times), float(local_peak[0]) > DIGITAL_SILENCE_RMS_FLOOR)
    else:
        env_times = float(start_s) + np.arange(local_peak.size, dtype=np.float64) / FPS_ENV_2K
        active = np.interp(target_times, env_times, local_peak.astype(np.float64)) > DIGITAL_SILENCE_RMS_FLOOR
    return active.astype(np.float32)


def _to_poisson_rate_hz(
    logits: np.ndarray,
    gain_hz: float,
    silence_gate: np.ndarray,
) -> np.ndarray:
    """Convert soft-peak logits to physical Poisson impulse density (Hz) via 1 / (sqrt(2*pi) * sigma_s)."""
    prob = _sigmoid_np(logits)
    return np.maximum(np.float32(0.0), prob * np.float32(gain_hz) * silence_gate).astype(np.float32)


def _to_fast_roll_rate_hz(
    density_logit: np.ndarray,
    span_prob_400: np.ndarray,
    silence_gate_400: np.ndarray,
) -> np.ndarray:
    """Convert 400 Hz roll logits to excess Poisson density (Hz) above the neutral log-odds floor."""
    pos_logit = np.clip(density_logit.astype(np.float32), 0.0, 40.0)
    pos_excess = np.tanh(np.float32(0.5) * pos_logit)
    gated = pos_excess * span_prob_400 * silence_gate_400
    return np.maximum(np.float32(0.0), gated * np.float32(_ROLL_HZ_GAIN)).astype(np.float32)


class NeuralPhiExtractorV1:
    """One-time whole-song N1 Phi_theta extractor emitting validated frozen PhiEvidence."""

    def __init__(
        self,
        config: NeuralPhiConfig | None = None,
        *,
        model: PhiThetaNet | None = None,
    ) -> None:
        self.config = config or NeuralPhiConfig()
        self._ort_session: ort.InferenceSession | None = None
        self._torch_model: PhiThetaNet | None = None
        self._device = torch.device(self.config.device)

        if model is not None:
            self._torch_model = model.to(self._device).eval()
        elif self.config.model_path is not None:
            path = Path(self.config.model_path)
            if not path.is_file():
                raise FileNotFoundError(f"NeuralPhi model file not found: {path}")
            if path.suffix.lower() == ".onnx":
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                self._ort_session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            else:
                self._torch_model = load_phi_theta_checkpoint(path, device=str(self._device))
        else:
            self._torch_model = PhiThetaNet(PhiThetaModelConfig()).to(self._device).eval()

        self._feature_version = self._detect_feature_version()

    def _detect_feature_version(self) -> str:
        """Auto-select 'v1' (92-ch) vs 'v2' (150-ch) from loaded ONNX/PyTorch input dimension."""
        expected_dim: int | None = None
        if self._ort_session is not None:
            inputs = self._ort_session.get_inputs()
            if inputs and len(inputs[0].shape) >= 2 and isinstance(inputs[0].shape[1], int):
                expected_dim = int(inputs[0].shape[1])
        elif self._torch_model is not None:
            cfg = getattr(self._torch_model, "config", None)
            if cfg is not None and hasattr(cfg, "in_dim_200"):
                expected_dim = int(cfg.in_dim_200)
        if expected_dim == FEAT_DIM_200_V1:
            return "v1"
        if expected_dim is None or expected_dim == FEAT_DIM_200:
            return "v2"
        raise ValueError(
            f"Unsupported PhiThetaNet feat_200 channel dim {expected_dim}; "
            f"expected {FEAT_DIM_200_V1} (v1) or {FEAT_DIM_200} (v2)"
        )

    def _unpack_ort_outputs(self, x200: np.ndarray, x400: np.ndarray) -> dict[str, np.ndarray]:
        """Run ORT inference seamlessly across legacy 7-channel/11-head and current 6-channel/10-head ONNX graphs."""
        assert self._ort_session is not None
        ort_names = [o.name for o in self._ort_session.get_outputs()]
        name_set = set(ort_names)
        feed = {"feat_200": x200, "feat_400": x400}
        if all(h in name_set for h in OUTPUT_HEAD_NAMES):
            outs = self._ort_session.run(list(OUTPUT_HEAD_NAMES), feed)
            return {k: np.asarray(v[0], dtype=np.float32) for k, v in zip(OUTPUT_HEAD_NAMES, outs, strict=True)}

        raw_outs = self._ort_session.run(None, feed)
        if len(raw_outs) == 11:
            kept = (*raw_outs[:6], *raw_outs[7:])
            return {k: np.asarray(v[0], dtype=np.float32) for k, v in zip(OUTPUT_HEAD_NAMES, kept, strict=True)}
        if len(raw_outs) == 10:
            return {k: np.asarray(v[0], dtype=np.float32) for k, v in zip(OUTPUT_HEAD_NAMES, raw_outs, strict=True)}

        # Packed 200 Hz tensor fallback: shape (B, 6 | 7, T200), discarding legacy channel 6 when C == 7
        by_name = {n: np.asarray(v[0], dtype=np.float32) for n, v in zip(ort_names, raw_outs, strict=True)}
        packed_200 = next((arr for arr in by_name.values() if arr.ndim == 2 and arr.shape[0] in (6, 7)), None)
        if packed_200 is None:
            raise ValueError(f"Unsupported PhiThetaNet ONNX output schema: {ort_names}")
        sig_ch = packed_200[5]
        sig_200 = sig_ch if (float(np.min(sig_ch)) >= 0.004 and float(np.max(sig_ch)) <= 0.046) else (
            np.float32(0.005) + np.float32(0.040) * _sigmoid_np(sig_ch)
        )
        out_map: dict[str, np.ndarray] = {
            "pulse_attack_logit": packed_200[0],
            "accent_heavy_logit": packed_200[1],
            "accent_sec_logit": packed_200[2],
            "tatum_fine_logit": packed_200[3],
            "pulse_active_logit": packed_200[4],
            "sigma_pcenter": sig_200.astype(np.float32),
        }
        for k in ("hf_roll_density_logit", "roll_prob_400_logit", "sim_embed_50", "bar_novelty_50_logit"):
            if k not in by_name:
                raise ValueError(f"Missing required ONNX output '{k}' in {ort_names}")
            out_map[k] = by_name[k]
        return out_map

    def _run_chunk(self, f200: np.ndarray, f400: np.ndarray) -> dict[str, np.ndarray]:
        x200 = np.ascontiguousarray(f200[None, :, :], dtype=np.float32)
        x400 = np.ascontiguousarray(f400[None, :, :], dtype=np.float32)
        if self._ort_session is not None:
            return self._unpack_ort_outputs(x200, x400)
        assert self._torch_model is not None
        with torch.no_grad():
            t200 = torch.from_numpy(x200).to(self._device)
            t400 = torch.from_numpy(x400).to(self._device)
            outs_t = self._torch_model.forward_tuple(t200, t400)
        return {k: v[0].detach().cpu().numpy().astype(np.float32) for k, v in zip(OUTPUT_HEAD_NAMES, outs_t, strict=True)}

    def _infer_full_sequence(self, feat_200: np.ndarray, feat_400: np.ndarray) -> dict[str, np.ndarray]:
        t200 = feat_200.shape[1]
        t400 = feat_400.shape[1]
        t50 = (t200 + 3) // 4
        chunk_t200 = max(400, (int(round(self.config.batch_chunk_s * FPS_200)) // 4) * 4)
        if t200 <= chunk_t200:
            return self._run_chunk(feat_200, feat_400)

        overlap_200 = min(400, chunk_t200 // 4)  # 2.0 s crossfade overlap
        step_200 = chunk_t200 - overlap_200

        acc_200 = {
            k: np.zeros(t200, dtype=np.float32)
            for k in (
                "pulse_attack_logit",
                "accent_heavy_logit",
                "accent_sec_logit",
                "tatum_fine_logit",
                "pulse_active_logit",
                "sigma_pcenter",
            )
        }
        w_200 = np.zeros(t200, dtype=np.float32)
        acc_400 = {k: np.zeros(t400, dtype=np.float32) for k in ("hf_roll_density_logit", "roll_prob_400_logit")}
        w_400 = np.zeros(t400, dtype=np.float32)
        acc_sim = np.zeros((t50, 32), dtype=np.float32)
        acc_bar = np.zeros(t50, dtype=np.float32)
        w_50 = np.zeros(t50, dtype=np.float32)

        lo = 0
        while lo < t200:
            hi = min(t200, lo + chunk_t200)
            out = self._run_chunk(feat_200[:, lo:hi], feat_400[:, lo * 2 : hi * 2])
            left_ov = overlap_200 if lo > 0 else 0
            right_ov = overlap_200 if hi < t200 else 0

            w2 = _cosine_crossfade_weights(hi - lo, left_ov, right_ov)
            for k, buf in acc_200.items():
                buf[lo:hi] += out[k] * w2
            w_200[lo:hi] += w2

            w4 = _cosine_crossfade_weights((hi - lo) * 2, left_ov * 2, right_ov * 2)
            for k, buf in acc_400.items():
                buf[lo * 2 : hi * 2] += out[k] * w4
            w_400[lo * 2 : hi * 2] += w4

            lo50 = lo // 4
            hi50 = min(t50, lo50 + out["bar_novelty_50_logit"].shape[0])
            n50 = hi50 - lo50
            w5 = _cosine_crossfade_weights(n50, left_ov // 4, right_ov // 4)
            acc_bar[lo50:hi50] += out["bar_novelty_50_logit"][:n50] * w5
            acc_sim[lo50:hi50] += out["sim_embed_50"][:n50] * w5[:, None]
            w_50[lo50:hi50] += w5

            if hi >= t200:
                break
            lo += step_200

        merged: dict[str, np.ndarray] = {k: buf / np.maximum(w_200, 1e-6) for k, buf in acc_200.items()}
        for k, buf in acc_400.items():
            merged[k] = buf / np.maximum(w_400, 1e-6)
        merged["bar_novelty_50_logit"] = acc_bar / np.maximum(w_50, 1e-6)
        sim = acc_sim / np.maximum(w_50[:, None], 1e-6)
        sim_norm = np.linalg.norm(sim, axis=1, keepdims=True)
        merged["sim_embed_50"] = (sim / np.maximum(sim_norm, 1e-6)).astype(np.float32)
        return merged

    def extract(
        self,
        audio_pcm: np.ndarray,
        sr: int,
        *,
        start_s: float = 0.0,
    ) -> PhiEvidence:
        """Run one-time whole-song N1 inference and return a validated frozen PhiEvidence bundle."""
        feats = extract_multirate_features(
            audio_pcm,
            sr,
            start_s=start_s,
            include_alignment_caches=True,
            feature_version=self._feature_version,
        )
        raw = self._infer_full_sequence(feats.feat_200, feats.feat_400)

        sim = raw["sim_embed_50"]
        sim_norm = np.linalg.norm(sim, axis=1, keepdims=True)
        sim_unit = (sim / np.maximum(sim_norm, 1e-6)).astype(np.float32)

        gate_200 = _active_envelope_gate(feats.env_2khz, feats.start_s, feats.times_200)
        gate_200_macro = _active_envelope_gate(
            feats.env_2khz, feats.start_s, feats.times_200, window_s=_PULSE_ACTIVE_SILENCE_WINDOW_S
        )
        gate_400 = _active_envelope_gate(feats.env_2khz, feats.start_s, feats.times_400)
        gate_50 = _active_envelope_gate(feats.env_2khz, feats.start_s, feats.times_50)
        roll_span_prob_400 = (_sigmoid_np(raw["roll_prob_400_logit"]) * gate_400).astype(np.float32)

        evidence = PhiEvidence(
            sr=feats.sr,
            start_s=feats.start_s,
            duration_s=feats.duration_s,
            times_200=feats.times_200,
            pulse_attack=_to_poisson_rate_hz(raw["pulse_attack_logit"], _PULSE_HZ_GAIN, gate_200),
            accent_heavy=_to_poisson_rate_hz(raw["accent_heavy_logit"], _ACCENT_HZ_GAIN, gate_200),
            accent_sec=_to_poisson_rate_hz(raw["accent_sec_logit"], _ACCENT_HZ_GAIN, gate_200),
            tatum_fine=_to_poisson_rate_hz(raw["tatum_fine_logit"], _TATUM_HZ_GAIN, gate_200),
            pulse_active=np.clip(_sigmoid_np(raw["pulse_active_logit"]) * gate_200_macro, 0.0, 1.0).astype(np.float32),
            sigma_pcenter=np.clip(raw["sigma_pcenter"], 0.005, 0.045).astype(np.float32),
            times_400=feats.times_400,
            hf_roll_density=_to_fast_roll_rate_hz(raw["hf_roll_density_logit"], roll_span_prob_400, gate_400),
            hf_retrig_wav=roll_span_prob_400,
            times_50=feats.times_50,
            sim_embed_50=sim_unit,
            bar_novelty_50=(_sigmoid_np(raw["bar_novelty_50_logit"]) * gate_50).astype(np.float32),
            sub_wav_44k=feats.sub_wav_44k,
            env_2khz=feats.env_2khz,
            backend_name=self.config.backend_name,
        )
        evidence.validate()
        return evidence
