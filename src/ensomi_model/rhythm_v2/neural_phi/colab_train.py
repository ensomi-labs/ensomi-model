# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Self-contained Google Colab A100/L4 GPU training launcher & notebook generator for N1 Phi_theta."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .train import TrainConfig


def _md_cell(lines: list[str]) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": [f"{ln}\n" for ln in lines]}


def _code_cell(lines: list[str]) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [f"{ln}\n" for ln in lines],
    }


def build_colab_notebook_dict(
    *,
    repo_drive_path: str = "/content/drive/MyDrive/ensomi-model",
    out_drive_dir: str = "/content/drive/MyDrive/ensomi-model/artifacts/rhythm-v2-phase-b-a100",
    max_steps: int = 25000,
    batch_size: int = 32,
    synth_clips: int = 4000,
    chart_chunks: int = 20000,
) -> dict[str, Any]:
    """Build a valid nbformat 4 Jupyter notebook ready for 1-click Colab A100/L4 scaling."""
    validated_cfg = TrainConfig(
        out_dir=out_drive_dir,
        device="cuda",
        max_steps=max_steps,
        batch_size=batch_size,
        lr=1.2e-3,
        synth_clips=synth_clips,
        chart_chunks=chart_chunks,
        eval_every=1000,
        log_every=100,
        use_amp_cuda=True,
    )
    cells = [
        _md_cell(
            [
                "# Ensomi Solver v2 — Phase B (`N1 Phi_theta`) A100 / L4 GPU Scaling Launcher",
                "",
                "Trains the unfolded `~2.2M`-parameter Multi-Resolution Dilated TCN + 2-Layer Local Conformer",
                "mapping 200/400/50 Hz acoustic features 1-to-1 onto frozen `PhiEvidence`.",
                "- **Strict Blind Holdout Guard:** `contracts.assert_not_holdout` + `hard-holdout-v1` exclusion enforced.",
                "- **Zero BPM Folding:** Unfolded `[24, 333] BPM` beat/tatum/roll supervision.",
            ]
        ),
        _code_cell(
            [
                "# 1. Mount Google Drive & verify CUDA GPU",
                "from google.colab import drive",
                "drive.mount('/content/drive')",
                "import torch",
                "assert torch.cuda.is_available(), 'Select Runtime -> Change runtime type -> A100 or L4 GPU'",
                "print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__)",
            ]
        ),
        _code_cell(
            [
                "# 2. Install lightweight runtime dependencies & point PYTHONPATH to rhythm_v2 worktree",
                "!pip -q install soundfile scipy onnxruntime",
                f"REPO = {repo_drive_path!r}",
                f"OUT_DIR = {out_drive_dir!r}",
                "import os, sys",
                "sys.path.insert(0, os.path.join(REPO, 'src'))",
                "os.environ['PYTHONPATH'] = os.path.join(REPO, 'src')",
            ]
        ),
        _code_cell(
            [
                "# 3. Verify Tier-1 architecture + blind holdout isolation before launching training",
                "!python3 $REPO/tools/check_rhythm_v2_arch.py",
                "from ensomi_model.rhythm_v2.contracts import GT_TRAIN_TRACK_IDS, assert_not_holdout",
                "assert_not_holdout(GT_TRAIN_TRACK_IDS)",
                "print('Verified train GT split:', sorted(GT_TRAIN_TRACK_IDS))",
            ]
        ),
        _code_cell(
            [
                "# 4. Run full-scale multi-task N1 Phi_theta training on A100/L4 GPU",
                "from ensomi_model.rhythm_v2.neural_phi.train import TrainConfig, run_training",
                "cfg = TrainConfig(",
                "    out_dir=OUT_DIR,",
                f"    device={validated_cfg.device!r},",
                f"    max_steps={validated_cfg.max_steps},",
                f"    batch_size={validated_cfg.batch_size},",
                f"    lr={validated_cfg.lr},",
                f"    synth_clips={validated_cfg.synth_clips},",
                f"    chart_chunks={validated_cfg.chart_chunks},",
                f"    eval_every={validated_cfg.eval_every},",
                f"    log_every={validated_cfg.log_every},",
                f"    use_amp_cuda={validated_cfg.use_amp_cuda},",
                ")",
                "summary = run_training(cfg)",
                "print('Best val loss:', summary['best_val_loss'], 'Elapsed s:', summary['train_elapsed_s'])",
            ]
        ),
        _code_cell(
            [
                "# 5. Export ONNX + verify CPU parity (<1e-3) + benchmark latency",
                "import os",
                "from ensomi_model.rhythm_v2.neural_phi.export_onnx import export_phi_theta_onnx, load_phi_theta_checkpoint",
                "model = load_phi_theta_checkpoint(os.path.join(OUT_DIR, 'phi_theta_best.pt'), device='cpu')",
                "rep = export_phi_theta_onnx(model, os.path.join(OUT_DIR, 'phi_theta.onnx'))",
                "print(rep)",
                "assert rep.parity_ok, f'ONNX parity drift: {rep.max_abs_diff}'",
            ]
        ),
        _code_cell(
            [
                "# 6. Run strictly blind Gate 4 evaluation on 4 held-out tracks + synthetic stress suite",
                "!python3 -m ensomi_model.rhythm_v2.neural_phi.eval_holdout \\",
                "    --model $OUT_DIR/phi_theta.onnx \\",
                "    --out-json $OUT_DIR/phase_b_gate4_report.json",
            ]
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
        },
        "cells": cells,
    }


def write_colab_notebook(out_path: str | Path, **kwargs: Any) -> Path:
    """Write the self-contained Colab GPU training launcher notebook to disk."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    nb = build_colab_notebook_dict(**kwargs)
    dest.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a 1-click Colab A100/L4 notebook for N1 Phi_theta.")
    parser.add_argument("--out-ipynb", type=str, required=True)
    parser.add_argument("--max-steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--synth-clips", type=int, default=4000)
    parser.add_argument("--chart-chunks", type=int, default=20000)
    args = parser.parse_args(argv)
    dest = write_colab_notebook(
        args.out_ipynb,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        synth_clips=args.synth_clips,
        chart_chunks=args.chart_chunks,
    )
    print(f"Wrote Colab launcher notebook: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
