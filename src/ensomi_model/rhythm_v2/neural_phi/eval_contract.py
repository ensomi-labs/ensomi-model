# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Primary evaluation axis and noise-floor guard for rhythm_v2 promotion decisions."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

PRIMARY_EVAL_AXIS = "HITL"
NOISE_FLOOR_Z = 2.0

METRIC_ROLES: dict[str, str] = {
    "hitl_top1": "primary",
    "hitl_top3": "primary",
    "hitl_propagation_gain": "primary",
    "cold_top1": "diagnostic_only",
}


def metric_role(metric_name: str, roles: dict[str, str] | None = None) -> str:
    """Return the declared role ('primary' or 'diagnostic_only') for a metric."""
    registry = METRIC_ROLES if roles is None else roles
    if metric_name not in registry:
        raise ValueError(f"Unknown eval metric {metric_name!r}; declare its role explicitly in METRIC_ROLES.")
    role = registry[metric_name]
    if role not in ("primary", "diagnostic_only"):
        raise ValueError(f"Invalid role {role!r} for metric {metric_name!r}; expected 'primary' or 'diagnostic_only'.")
    return role


def _to_finite(value: Any, label: str, *, non_negative: bool = False) -> float:
    if isinstance(value, (bool, str, bytes, bytearray)):
        raise ValueError(f"{label} must be finite numeric, got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite, got {value!r}") from exc
    if not math.isfinite(val) or (non_negative and val < 0.0):
        raise ValueError(f"{label} must be finite{' and >= 0.0' if non_negative else ''}, got {value!r}")
    return val


def evaluate_promotion_decision(
    metric_name: str,
    delta: float,
    se: float,
    *,
    ckpt_sd: float | None = None,
    higher_is_better: bool = True,
    roles: dict[str, str] | None = None,
) -> str:
    """Gate promotion on a primary HITL metric outside the 2*SE noise floor (WITHIN_NOISE/PROMOTE/REGRESS)."""
    if metric_role(metric_name, roles=roles) == "diagnostic_only":
        raise ValueError(f"Cannot gate/block promotion on diagnostic_only metric {metric_name!r} (primary_axis={PRIMARY_EVAL_AXIS!r}).")
    d_val = _to_finite(delta, "delta")
    eff_se = _to_finite(se, "se", non_negative=True)
    if ckpt_sd is not None:
        eff_se = max(eff_se, _to_finite(ckpt_sd, "ckpt_sd", non_negative=True))
    if eff_se <= 0.0:
        raise ValueError("Noise floor (se / ckpt_sd) must be strictly > 0.0 for promotion decisions.")
    if abs(d_val) < NOISE_FLOOR_Z * eff_se:
        return "WITHIN_NOISE"
    signed = d_val if higher_is_better else -d_val
    return "PROMOTE" if signed > 0.0 else "REGRESS"


def format_eval_summary(
    metrics: Mapping[str, Mapping[str, float | None]],
    *,
    primary_axis: str = PRIMARY_EVAL_AXIS,
    ckpt_sd: float | None = None,
    roles: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate and format an evaluation summary with explicit roles and ±SE metadata."""
    if primary_axis != PRIMARY_EVAL_AXIS:
        raise ValueError(f"primary_axis must be {PRIMARY_EVAL_AXIS!r}, got {primary_axis!r}")
    if not isinstance(metrics, Mapping):
        raise ValueError(f"metrics must be a mapping, got {type(metrics).__name__}")
    top_ckpt_sd = None if ckpt_sd is None else _to_finite(ckpt_sd, "ckpt_sd", non_negative=True)
    registry = dict(METRIC_ROLES if roles is None else roles)
    formatted: dict[str, dict[str, Any]] = {}
    for name, entry in metrics.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"Metric entry for {name!r} must be a mapping, got {type(entry).__name__}")
        role = metric_role(name, roles=registry)
        raw_val, raw_se = entry.get("value"), entry.get("se")
        raw_sd = entry.get("ckpt_sd", top_ckpt_sd)
        val = None if raw_val is None else _to_finite(raw_val, f"{name}.value")
        se_val = None if raw_se is None else _to_finite(raw_se, f"{name}.se", non_negative=True)
        sd_val = None if raw_sd is None else _to_finite(raw_sd, f"{name}.ckpt_sd", non_negative=True)
        display = f"{val:.4f} ± {se_val:.4f}" if (val is not None and se_val is not None) else None
        formatted[name] = {"role": role, "value": val, "se": se_val, "ckpt_sd": sd_val, "formatted": display}
    return {
        "schema": "ensomi.rhythm_v2.eval_contract.v1", "primary_axis": PRIMARY_EVAL_AXIS,
        "noise_floor_z": NOISE_FLOOR_Z, "ckpt_sd": top_ckpt_sd,
        "metric_roles": registry, "metrics": formatted,
    }


def build_holdout_eval_contract(
    holdout_tracks: Mapping[str, Any],
    *,
    hitl_metrics: Mapping[str, Mapping[str, float | None]] | None = None,
    ckpt_sd: float | None = None,
) -> dict[str, Any]:
    """Attach the HITL primary-axis contract and noise-floor envelope to a Gate 4 report."""
    summary = format_eval_summary(hitl_metrics or {}, ckpt_sd=ckpt_sd)
    summary["holdout_track_count"] = len(holdout_tracks)
    return summary
