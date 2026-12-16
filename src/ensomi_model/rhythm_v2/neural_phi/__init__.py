# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Learned unfolded N1 Phi_theta front-end subpackage."""

from __future__ import annotations

from .base import (
    DIGITAL_SILENCE_RMS_FLOOR,
    TARGET_ACCENT_SIGMA_FRAMES_200,
    TARGET_PULSE_SIGMA_FRAMES_200,
    TARGET_ROLL_SIGMA_FRAMES_400,
    TARGET_TATUM_SIGMA_FRAMES_200,
    NeuralPhiConfig,
    NeuralPhiExtractor,
    gaussian_peak_to_hz_gain,
    verify_neural_train_split,
)
from .colab_train import build_colab_notebook_dict, write_colab_notebook
from .export_onnx import OnnxExportReport, export_phi_theta_onnx, load_phi_theta_checkpoint
from .extractor import NeuralPhiExtractorV1
from .features import MultiRateFeatures, extract_multirate_features
from .model import OUTPUT_HEAD_NAMES, PhiThetaModelConfig, PhiThetaNet
from .synth_generator import SYNTH_REGIMES, SynthTargetBundle, generate_synthetic_clip
from .train import TrainConfig, run_training

__all__ = [
    "DIGITAL_SILENCE_RMS_FLOOR",
    "OUTPUT_HEAD_NAMES",
    "SYNTH_REGIMES",
    "TARGET_ACCENT_SIGMA_FRAMES_200",
    "TARGET_PULSE_SIGMA_FRAMES_200",
    "TARGET_ROLL_SIGMA_FRAMES_400",
    "TARGET_TATUM_SIGMA_FRAMES_200",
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
    "gaussian_peak_to_hz_gain",
    "generate_synthetic_clip",
    "load_phi_theta_checkpoint",
    "run_training",
    "verify_neural_train_split",
    "write_colab_notebook",
]
