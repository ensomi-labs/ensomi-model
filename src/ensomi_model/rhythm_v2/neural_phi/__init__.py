# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Learned unfolded N1 Phi_theta front-end subpackage."""

from __future__ import annotations

from .base import NeuralPhiConfig, NeuralPhiExtractor, verify_neural_train_split
from .colab_train import build_colab_notebook_dict, write_colab_notebook
from .export_onnx import OnnxExportReport, export_phi_theta_onnx, load_phi_theta_checkpoint
from .extractor import NeuralPhiExtractorV1
from .features import MultiRateFeatures, extract_multirate_features
from .model import OUTPUT_HEAD_NAMES, PhiThetaModelConfig, PhiThetaNet
from .synth_generator import SYNTH_REGIMES, SynthTargetBundle, generate_synthetic_clip
from .train import TrainConfig, run_training

__all__ = [
    "OUTPUT_HEAD_NAMES",
    "SYNTH_REGIMES",
    "MultiRateFeatures",
    "NeuralPhiConfig",
    "NeuralPhiExtractor",
    "NeuralPhiExtractorV1",
    "OnnxExportReport",
    "PhiThetaModelConfig",
    "PhiThetaNet",
    "SynthTargetBundle",
    "TrainConfig",
    "build_colab_notebook_dict",
    "export_phi_theta_onnx",
    "extract_multirate_features",
    "generate_synthetic_clip",
    "load_phi_theta_checkpoint",
    "run_training",
    "verify_neural_train_split",
    "write_colab_notebook",
]
