# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Frozen tensor contracts, holdout isolation guards, and solver DTOs for rhythm_v2.

This module sits at the root of the rhythm_v2 import DAG and may import ONLY
the Python standard library and numpy.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

# Blind 4-track holdout split vs 7-track development/train split (11 ear-verified GTs).
GT_HOLDOUT_TRACK_IDS: frozenset[str] = frozenset(
    {
        "b01",
        "b02",
        "botanica_returning",
        "take_rishu",
    }
)

GT_TRAIN_TRACK_IDS: frozenset[str] = frozenset(
    {
        "song8",
        "terminal11",
        "botanica_center",
        "botanica_biolab",
        "botanica_changemymind",
        "botanica_yusui",
        "rush_e",
    }
)


def assert_not_holdout(track_ids: Iterable[str] | str) -> None:
    """Raise ValueError if any track identifier belongs to GT_HOLDOUT_TRACK_IDS."""
    items = (track_ids,) if isinstance(track_ids, str) else tuple(track_ids)
    leaked: list[str] = []
    for raw_id in items:
        norm = str(raw_id).strip().lower()
        if norm in GT_HOLDOUT_TRACK_IDS:
            leaked.append(str(raw_id))
    if leaked:
        joined = ", ".join(sorted(set(leaked)))
        raise ValueError(f"Holdout track isolation violation; forbidden holdout track(s): {joined}")


def _check_1d_array(arr: Any, name: str, expected_dtype: np.dtype[Any], expected_len: int | None = None) -> int:
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"PhiEvidence.{name} must be a numpy.ndarray, got {type(arr).__name__}")
    if arr.ndim != 1:
        raise ValueError(f"PhiEvidence.{name} must be 1D, got shape {arr.shape}")
    if arr.dtype != expected_dtype:
        raise ValueError(f"PhiEvidence.{name} must have dtype {expected_dtype}, got {arr.dtype}")
    if arr.size == 0:
        raise ValueError(f"PhiEvidence.{name} must be non-empty")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"PhiEvidence.{name} length {arr.shape[0]} != expected {expected_len}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"PhiEvidence.{name} contains NaN or Inf values")
    return int(arr.shape[0])


def _check_time_grid(arr: np.ndarray, name: str) -> int:
    length = _check_1d_array(arr, name, np.dtype(np.float64))
    if length >= 2 and not bool(np.all(np.diff(arr) > 0.0)):
        raise ValueError(f"PhiEvidence.{name} must be strictly monotonically increasing")
    return length


def _check_bounds(arr: np.ndarray, name: str, lo: float, hi: float, eps: float = 1e-6) -> None:
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    if min_v < lo - eps or max_v > hi + eps:
        raise ValueError(f"PhiEvidence.{name} values [{min_v:.6g}, {max_v:.6g}] outside [{lo}, {hi}]")


@dataclass(frozen=True)
class PhiEvidence:
    """Immutable multi-rate acoustic front-end contract shared by Phase A (Phi_0-v2) and Phase B (N1 Phi_theta)."""

    sr: int
    start_s: float
    duration_s: float
    # 200 Hz (5 ms) uncensored calibrated streams
    times_200: np.ndarray
    pulse_attack: np.ndarray
    accent_heavy: np.ndarray
    accent_sec: np.ndarray
    tatum_fine: np.ndarray
    pulse_active: np.ndarray
    sigma_pcenter: np.ndarray
    disp_lag_s: np.ndarray
    # 400 Hz (2.5 ms) high-band sub-tatum stream for < 55 ms fast rolls
    times_400: np.ndarray
    hf_roll_density: np.ndarray
    hf_retrig_wav: np.ndarray
    # 50 Hz (20 ms) structural & repeat embedding
    times_50: np.ndarray
    sim_embed_50: np.ndarray
    bar_novelty_50: np.ndarray
    # Compact full-rate & 2 kHz alignment cache for sub-ms repeat locking
    sub_wav_44k: np.ndarray
    env_2khz: np.ndarray
    backend_name: str = "phi0_v2"

    def _validate_scalars(self) -> None:
        if isinstance(self.sr, bool) or not isinstance(self.sr, (int, np.integer)) or int(self.sr) <= 0:
            raise ValueError(f"PhiEvidence.sr must be a positive int, got {self.sr!r}")
        if not math.isfinite(float(self.start_s)) or float(self.start_s) < 0.0:
            raise ValueError(f"PhiEvidence.start_s must be finite and >= 0, got {self.start_s!r}")
        if not math.isfinite(float(self.duration_s)) or float(self.duration_s) <= 0.0:
            raise ValueError(f"PhiEvidence.duration_s must be finite and > 0, got {self.duration_s!r}")
        if not isinstance(self.backend_name, str) or not self.backend_name.strip():
            raise ValueError("PhiEvidence.backend_name must be a non-empty string")

    def _validate_200hz_streams(self) -> int:
        f32 = np.dtype(np.float32)
        t200 = _check_time_grid(self.times_200, "times_200")
        for stream_name in (
            "pulse_attack",
            "accent_heavy",
            "accent_sec",
            "tatum_fine",
            "pulse_active",
            "sigma_pcenter",
            "disp_lag_s",
        ):
            _check_1d_array(getattr(self, stream_name), stream_name, f32, expected_len=t200)
        _check_bounds(self.pulse_active, "pulse_active", 0.0, 1.0)
        _check_bounds(self.sigma_pcenter, "sigma_pcenter", 0.005, 0.045)
        if float(np.min(self.disp_lag_s)) < -1e-6:
            raise ValueError("PhiEvidence.disp_lag_s must be non-negative")
        return t200

    def _validate_50hz_and_alignment_streams(self, t400: int) -> None:
        f32 = np.dtype(np.float32)
        n_samples = _check_1d_array(self.sub_wav_44k, "sub_wav_44k", f32)
        _check_1d_array(self.env_2khz, "env_2khz", f32)
        retrig_len = _check_1d_array(self.hf_retrig_wav, "hf_retrig_wav", f32)
        if retrig_len not in (n_samples, t400):
            raise ValueError(
                f"PhiEvidence.hf_retrig_wav length {retrig_len} must match sub_wav_44k ({n_samples}) or times_400 ({t400})"
            )

        t50 = _check_time_grid(self.times_50, "times_50")
        _check_1d_array(self.bar_novelty_50, "bar_novelty_50", f32, expected_len=t50)
        if not isinstance(self.sim_embed_50, np.ndarray):
            raise ValueError("PhiEvidence.sim_embed_50 must be a numpy.ndarray")
        if self.sim_embed_50.dtype != f32:
            raise ValueError(f"PhiEvidence.sim_embed_50 must have dtype float32, got {self.sim_embed_50.dtype}")
        if self.sim_embed_50.shape != (t50, 32):
            raise ValueError(f"PhiEvidence.sim_embed_50 shape {self.sim_embed_50.shape} != expected ({t50}, 32)")
        if not bool(np.all(np.isfinite(self.sim_embed_50))):
            raise ValueError("PhiEvidence.sim_embed_50 contains NaN or Inf values")

    def validate(self) -> None:
        """Validate all stream shapes, dtypes, finiteness, monotonicity, and probability/uncertainty ranges."""
        self._validate_scalars()
        self._validate_200hz_streams()
        t400 = _check_time_grid(self.times_400, "times_400")
        _check_1d_array(self.hf_roll_density, "hf_roll_density", np.dtype(np.float32), expected_len=t400)
        self._validate_50hz_and_alignment_streams(t400)


@dataclass(frozen=True)
class SolverV2Config:
    """Configuration parameters for the compositional Solver v2 engine."""

    min_period_us: int = 180_000
    max_period_us: int = 2_600_000
    top_k_l1_beam: int = 6
    top_k_offers: int = 3
    repeat_match_threshold: float = 0.66
    enable_layer3_surface: bool = False
    max_polish_iters: int = 40
    tatum_denominators: tuple[int, ...] = (1, 2, 3, 4)
    supported_meters: tuple[int, ...] = (2, 3, 4, 5, 6, 7)


@dataclass(frozen=True)
class L3ScoreBreakdown:
    """Unified nat-currency energy breakdown for Layer 1 + Layer 2 metrical hypotheses (lower = better)."""

    total_nats: float
    e_poisson_200: float = 0.0
    e_roll_400: float = 0.0
    e_beat_quality: float = 0.0
    e_pulse_vs_break: float = 0.0
    e_kinematics: float = 0.0
    e_phys: float = 0.0
    e_bar_ssm: float = 0.0
    e_mdl_l1: float = 0.0
    e_mdl_l2: float = 0.0
    e_soft_intent: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "total_nats": float(self.total_nats),
            "e_poisson_200": float(self.e_poisson_200),
            "e_roll_400": float(self.e_roll_400),
            "e_beat_quality": float(self.e_beat_quality),
            "e_pulse_vs_break": float(self.e_pulse_vs_break),
            "e_kinematics": float(self.e_kinematics),
            "e_phys": float(self.e_phys),
            "e_bar_ssm": float(self.e_bar_ssm),
            "e_mdl_l1": float(self.e_mdl_l1),
            "e_mdl_l2": float(self.e_mdl_l2),
            "e_soft_intent": float(self.e_soft_intent),
        }


@dataclass(frozen=True)
class ClockHypothesis:
    """Candidate macro clock & meter state on the bidirectional (T_bar, P, P/D) lattice."""

    period_us: int
    phase01: float
    anchor_us: int
    meter_numerator: int | None = None
    meter_denominator: int = 4
    tatum_division: int = 1
    bar_ssm_score: float = 0.0
    comb_ll: float = 0.0
    joint_score: float = 0.0
    source: str = "bidirectional_ssm"

    @property
    def bpm(self) -> float:
        return 60_000_000.0 / float(max(1, int(self.period_us)))


@dataclass(frozen=True)
class RepeatMatch:
    """Sub-millisecond homologous section match produced by the 50 Hz + 44.1 kHz Repeat Graph."""

    seed_range_us: tuple[int, int]
    target_range_us: tuple[int, int]
    lag_us: int
    cosine_similarity: float
    bar_count: int
    propagated_period_us: int
    meter_numerator: int | None = None
    meter_denominator: int = 4
    base_division: int | None = None
    swing_ratio: float | None = None


@dataclass(frozen=True)
class Layer12Proposal:
    """Competing non-Tabu Layer 1 + Layer 2 metrical hypothesis returned by CompositionalSolver."""

    proposal_id: str
    label: str
    scope_us: tuple[int, int]
    document: Any
    score: L3ScoreBreakdown
    primary_clock: ClockHypothesis | None = None
    repeat_matches: tuple[RepeatMatch, ...] = field(default_factory=tuple)
    signature_key: str = ""


@dataclass(frozen=True)
class Layer3SurfaceResult:
    """Output of the conditional post-L1/L2 bar-by-bar surface accent decoder."""

    scope_us: tuple[int, int]
    document: Any
    decoded_bar_count: int
    log_posterior: float = 0.0
    bar_pattern_ids: tuple[str, ...] = field(default_factory=tuple)
