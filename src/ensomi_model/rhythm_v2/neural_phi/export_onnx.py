# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""ONNX export, CPU numerical parity verification, and whole-song latency benchmark for N1 Phi_theta."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from torch import Tensor, nn

from .features import FEAT_DIM_200_V1, FPS_200, TARGET_SR, extract_multirate_features
from .model import OUTPUT_HEAD_NAMES, PhiThetaModelConfig, PhiThetaNet


@dataclass(frozen=True)
class OnnxExportReport:
    """Parity and Apple Silicon CPU latency receipt for an exported PhiThetaNet ONNX graph."""

    onnx_path: str
    param_count: int
    max_abs_diff: float
    per_head_max_diff: dict[str, float]
    parity_ok: bool
    onnx_cpu_180s_ms: float
    features_180s_ms: float
    total_whole_song_180s_ms: float


class _PhiThetaOnnxWrapper(nn.Module):
    """Thin wrapper exposing canonical tuple outputs for ONNX tracing."""

    def __init__(self, net: PhiThetaNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, feat_200: Tensor, feat_400: Tensor) -> tuple[Tensor, ...]:
        return self.net.forward_tuple(feat_200, feat_400)


def load_phi_theta_checkpoint(ckpt_path: str | Path, device: str = "cpu") -> PhiThetaNet:
    """Load a trained PhiThetaNet checkpoint strictly onto the requested device (accepting legacy 7-ch head_200)."""
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model_cfg = PhiThetaModelConfig.from_dict(payload["model_config"])
    model = PhiThetaNet(model_cfg)
    sd = dict(payload["state_dict"])
    if "head_200.weight" in sd and sd["head_200.weight"].shape[0] == 7 and model.head_200.out_channels == 6:
        sd["head_200.weight"] = sd["head_200.weight"][:6]
    if "head_200.bias" in sd and sd["head_200.bias"].shape[0] == 7 and model.head_200.out_channels == 6:
        sd["head_200.bias"] = sd["head_200.bias"][:6]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model


def export_phi_theta_onnx(
    model: PhiThetaNet,
    onnx_path: str | Path,
    *,
    opset_version: int = 17,
    verify_lengths_s: tuple[float, ...] = (4.0, 5.12, 7.315, 12.0),
    parity_atol: float = 1e-3,
    benchmark_song_s: float = 180.0,
) -> OnnxExportReport:
    """Export PhiThetaNet to ONNX, verify ORT CPU numerical parity, and measure 3-min CPU latency."""
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = model.to("cpu").eval()
    wrapper = _PhiThetaOnnxWrapper(cpu_model).eval()

    in_dim_200 = int(cpu_model.config.in_dim_200)
    in_dim_400 = int(cpu_model.config.in_dim_400)
    feat_ver = "v1" if in_dim_200 == FEAT_DIM_200_V1 else "v2"

    dummy_t200 = 1600  # 8.0 s @ 200 Hz
    dummy_200 = torch.randn(1, in_dim_200, dummy_t200, dtype=torch.float32)
    dummy_400 = torch.randn(1, in_dim_400, dummy_t200 * 2, dtype=torch.float32)

    dynamic_axes: dict[str, dict[int, str]] = {
        "feat_200": {0: "batch", 2: "t200"},
        "feat_400": {0: "batch", 2: "t400"},
    }
    for name in OUTPUT_HEAD_NAMES:
        if name == "sim_embed_50":
            dynamic_axes[name] = {0: "batch", 1: "t50"}
        elif name == "bar_novelty_50_logit":
            dynamic_axes[name] = {0: "batch", 1: "t50"}
        elif "400" in name or name == "hf_roll_density_logit":
            dynamic_axes[name] = {0: "batch", 1: "t400"}
        else:
            dynamic_axes[name] = {0: "batch", 1: "t200"}

    torch.onnx.export(
        wrapper,
        (dummy_200, dummy_400),
        str(out_path),
        opset_version=opset_version,
        input_names=["feat_200", "feat_400"],
        output_names=list(OUTPUT_HEAD_NAMES),
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
        dynamo=False,
    )

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(out_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Verify PyTorch <-> ONNXRuntime numerical parity across multiple dynamic sequence lengths
    rng = np.random.default_rng(12345)
    per_head_max: dict[str, float] = {k: 0.0 for k in OUTPUT_HEAD_NAMES}
    with torch.no_grad():
        for dur_s in verify_lengths_s:
            t200 = int(round(dur_s * FPS_200))
            x200_np = rng.standard_normal((1, in_dim_200, t200), dtype=np.float32)
            x400_np = rng.standard_normal((1, in_dim_400, t200 * 2), dtype=np.float32)
            pt_outs = cpu_model.forward_tuple(torch.from_numpy(x200_np), torch.from_numpy(x400_np))
            ort_outs = session.run(list(OUTPUT_HEAD_NAMES), {"feat_200": x200_np, "feat_400": x400_np})
            for name, pt_t, ort_a in zip(OUTPUT_HEAD_NAMES, pt_outs, ort_outs, strict=True):
                diff = float(np.max(np.abs(pt_t.numpy() - ort_a)))
                per_head_max[name] = max(per_head_max[name], diff)

    max_diff = max(per_head_max.values())
    parity_ok = max_diff < parity_atol

    # Benchmark whole-song (default 180 s = 3 min) CPU latency: feature extraction + ORT CPU inference
    n_samples = int(round(benchmark_song_s * TARGET_SR))
    bench_audio = rng.standard_normal((n_samples, 2), dtype=np.float32) * 0.1
    t0 = time.perf_counter()
    feats = extract_multirate_features(bench_audio, TARGET_SR, include_alignment_caches=True, feature_version=feat_ver)
    feat_ms = (time.perf_counter() - t0) * 1000.0

    # Run chunked 60 s windows (matches NeuralPhiConfig.batch_chunk_s=60.0) for fair streaming CPU timing
    chunk_t200 = int(60.0 * FPS_200)
    t_total = feats.feat_200.shape[1]
    # Warm up ORT once
    _ = session.run(
        list(OUTPUT_HEAD_NAMES),
        {
            "feat_200": feats.feat_200[None, :, : min(800, t_total)],
            "feat_400": feats.feat_400[None, :, : min(1600, t_total * 2)],
        },
    )
    t1 = time.perf_counter()
    for lo in range(0, t_total, chunk_t200):
        hi = min(t_total, lo + chunk_t200)
        _ = session.run(
            list(OUTPUT_HEAD_NAMES),
            {
                "feat_200": np.ascontiguousarray(feats.feat_200[None, :, lo:hi]),
                "feat_400": np.ascontiguousarray(feats.feat_400[None, :, lo * 2 : hi * 2]),
            },
        )
    ort_ms = (time.perf_counter() - t1) * 1000.0

    return OnnxExportReport(
        onnx_path=str(out_path),
        param_count=cpu_model.parameter_count(),
        max_abs_diff=max_diff,
        per_head_max_diff={k: round(v, 8) for k, v in per_head_max.items()},
        parity_ok=parity_ok,
        onnx_cpu_180s_ms=round(ort_ms, 2),
        features_180s_ms=round(feat_ms, 2),
        total_whole_song_180s_ms=round(feat_ms + ort_ms, 2),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export trained PhiThetaNet checkpoint to ONNX and benchmark CPU.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out-onnx", type=str, required=True)
    parser.add_argument("--report-json", type=str, default=None)
    parser.add_argument("--bench-s", type=float, default=180.0)
    args = parser.parse_args(argv)

    model = load_phi_theta_checkpoint(args.ckpt, device="cpu")
    report = export_phi_theta_onnx(model, args.out_onnx, benchmark_song_s=args.bench_s)
    payload: dict[str, Any] = {
        "onnx_path": report.onnx_path,
        "param_count": report.param_count,
        "max_abs_diff": report.max_abs_diff,
        "per_head_max_diff": report.per_head_max_diff,
        "parity_ok": report.parity_ok,
        "onnx_cpu_180s_ms": report.onnx_cpu_180s_ms,
        "features_180s_ms": report.features_180s_ms,
        "total_whole_song_180s_ms": report.total_whole_song_180s_ms,
    }
    print(json.dumps(payload, indent=2))
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0 if report.parity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
