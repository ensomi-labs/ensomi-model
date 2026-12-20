#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Executable Pre-Audition Hygiene & Unmocked-Seam Gate for rhythm_v2.

Verifies a JSON pre-audition receipt before inviting Layer-4 human ear audit.
Exits 0 only if all mandatory invariants hold; exits 1 with failing check IDs
and measured values on any violation or missing/malformed field (fail-closed).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

MAX_ONBEAT_FALSE_CONFUSER_RATE = 0.15
MAX_RANDOM_NULL_EMERGENT_PASS_RATE = 0.05
MAX_BACKGROUND_NULL_FPR = 0.05
MAX_TURN0_ACTIVE_OCCUPANCY = 0.50
MAX_STACKED_GE2_RATE = 0.35
MIN_VISUAL_COLOR_DELTA_E = 0.16
MAX_CLICK_4WAY_PEAK_DBFS = -0.5


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _req_bool(data: dict[str, Any], key: str, expected: bool, check_id: str, failures: list[str]) -> None:
    if key not in data or not isinstance(data[key], bool):
        failures.append(f"[{check_id}] missing or non-bool '{key}' (got {data.get(key)!r}, expected {expected})")
    elif data[key] is not expected:
        failures.append(f"[{check_id}] {key}={data[key]!r} (required {expected!r})")


def _req_int_eq(data: dict[str, Any], key: str, expected: int, check_id: str, failures: list[str]) -> None:
    if key not in data or not _is_strict_int(data[key]):
        failures.append(f"[{check_id}] missing or non-int '{key}' (got {data.get(key)!r}, expected {expected})")
    elif data[key] != expected:
        failures.append(f"[{check_id}] {key}={data[key]} (required == {expected})")


def _req_rate_le(
    data: dict[str, Any], key: str, limit: float, check_id: str, failures: list[str]
) -> float | None:
    val = data.get(key)
    if key not in data or not _is_finite_num(val):
        failures.append(f"[{check_id}] missing or non-numeric '{key}' (got {val!r})")
        return None
    fval = float(val)
    if fval < 0.0 or fval > 1.0:
        failures.append(f"[{check_id}] {key}={fval:.4f} out of [0, 1] range")
    elif fval > limit:
        failures.append(f"[{check_id}] {key}={fval:.4f} > {limit:.4f}")
    return fval


def _req_rate_le_waivable(
    data: dict[str, Any], key: str, waiver_key: str, limit: float, check_id: str, failures: list[str]
) -> None:
    val = data.get(key)
    reason = data.get(waiver_key)
    has_waiver = isinstance(reason, str) and bool(reason.strip())
    if key not in data or not _is_finite_num(val):
        failures.append(f"[{check_id}] missing or non-numeric '{key}' (got {val!r})")
    elif float(val) < 0.0 or float(val) > 1.0:
        failures.append(f"[{check_id}] {key}={float(val):.4f} out of [0, 1] range")
    elif float(val) > limit and not has_waiver:
        failures.append(f"[{check_id}] {key}={float(val):.4f} > {limit:.4f} without non-empty '{waiver_key}'")


def _iter_interactive_ops(raw_ops: Any, failures: list[str]) -> list[tuple[str, dict[str, Any]]]:
    if isinstance(raw_ops, dict):
        if not raw_ops:
            failures.append("[wire.interactive_ops_tested] must be non-empty")
            return []
        out: list[tuple[str, dict[str, Any]]] = []
        for k, v in raw_ops.items():
            if not isinstance(k, str) or not k.strip() or not isinstance(v, dict):
                failures.append(f"[wire.interactive_ops_tested] invalid entry for {k!r}")
            else:
                out.append((k, v))
        return out
    if isinstance(raw_ops, list):
        if not raw_ops:
            failures.append("[wire.interactive_ops_tested] must be non-empty")
            return []
        out = []
        for idx, item in enumerate(raw_ops):
            name = item.get("op") or item.get("gesture") or item.get("name") if isinstance(item, dict) else None
            if not isinstance(item, dict) or not isinstance(name, str) or not name.strip():
                failures.append(f"[wire.interactive_ops_tested] entry[{idx}] must be an object with non-empty op name")
            else:
                out.append((name, item))
        return out
    failures.append(f"[wire.interactive_ops_tested] missing or invalid type (got {type(raw_ops).__name__})")
    return []


def validate_pre_audition_receipt(receipt: Any) -> list[str]:
    """Return a list of failing check diagnostics; empty list means PASS."""
    if not isinstance(receipt, dict):
        return ["[receipt.schema] root JSON value must be an object"]

    failures: list[str] = []

    # 1. Provenance & Guardrail Integrity
    _req_int_eq(receipt, "osu_files_read", 0, "provenance.osu_files_read", failures)
    _req_int_eq(receipt, "holdout_gt_files_read", 0, "provenance.holdout_gt_files_read", failures)
    _req_int_eq(receipt, "nominal_instrument_tokens", 0, "provenance.nominal_instrument_tokens", failures)
    _req_bool(receipt, "static_paused_placement_only", True, "ux.static_paused_placement_only", failures)

    # 2. Unmocked Cross-Boundary Wire Contract
    for op_name, op_rec in _iter_interactive_ops(receipt.get("interactive_ops_tested"), failures):
        _req_bool(op_rec, "unmocked_roundtrip_mutated_state", True, f"wire.unmocked_roundtrip.{op_name}", failures)
        _req_bool(op_rec, "unknown_op_rejected_fast", True, f"wire.unknown_op_rejected_fast.{op_name}", failures)

    # 3. No Dead-Branch / Inverted-Polarity Traps
    fb_cnt = receipt.get("fallback_beat_count")
    if "fallback_beat_count" not in receipt or not _is_strict_int(fb_cnt) or fb_cnt < 0:
        failures.append(f"[polarity.fallback_beat_count] missing or invalid non-negative int (got {fb_cnt!r})")
    elif fb_cnt > 0:
        surv = receipt.get("fallback_beat_survival_rate")
        if "fallback_beat_survival_rate" not in receipt or not _is_finite_num(surv):
            failures.append(f"[polarity.fallback_beat_survival] missing or non-numeric (got {surv!r})")
        elif float(surv) <= 0.0 or float(surv) > 1.0:
            failures.append(
                f"[polarity.fallback_beat_survival] rate={float(surv):.4f} with count={fb_cnt} (required in (0, 1])"
            )
    _req_rate_le(receipt, "onbeat_false_confuser_rate", MAX_ONBEAT_FALSE_CONFUSER_RATE, "polarity.onbeat_false_confuser_rate", failures)

    # 4. Calibrated Null Distribution, Rank-0 Clutter & Lesion Integrity
    _req_rate_le(receipt, "random_null_emergent_pass_rate", MAX_RANDOM_NULL_EMERGENT_PASS_RATE, "null.random_null_emergent_pass_rate", failures)
    _req_rate_le(receipt, "background_null_fpr", MAX_BACKGROUND_NULL_FPR, "null.background_null_fpr", failures)
    _req_rate_le_waivable(receipt, "turn0_active_occupancy", "allow_high_occupancy_reason", MAX_TURN0_ACTIVE_OCCUPANCY, "null.turn0_active_occupancy", failures)
    _req_rate_le_waivable(receipt, "stacked_ge2_rate", "allow_high_stacking_reason", MAX_STACKED_GE2_RATE, "null.stacked_ge2_rate", failures)

    comps = receipt.get("engine_components")
    if (
        "engine_components" not in receipt
        or not isinstance(comps, list)
        or not comps
        or not all(isinstance(c, str) and bool(c.strip()) for c in comps)
    ):
        failures.append(f"[null.engine_components] missing or empty/invalid list[str] (got {comps!r})")
    _req_bool(receipt, "component_lesions_passed", True, "null.component_lesions_passed", failures)

    # 5. Triggered Signal-Contract Stress Probes (when has_acoustic_frontend == True)
    has_fe = receipt.get("has_acoustic_frontend")
    if "has_acoustic_frontend" not in receipt or not isinstance(has_fe, bool):
        failures.append(f"[signal.has_acoustic_frontend] missing or non-bool (got {has_fe!r})")
    elif has_fe:
        _req_bool(receipt, "causal_claims_impulse_verified", True, "signal.causal_claims_impulse_verified", failures)
        _req_bool(receipt, "event_feature_bg_invariance_passed", True, "signal.event_feature_bg_invariance_passed", failures)
        _req_bool(receipt, "polyphonic_mix_stress_passed", True, "signal.polyphonic_mix_stress_passed", failures)
        _req_bool(receipt, "stereo_pure_gain_verified", True, "signal.stereo_pure_gain_verified", failures)

    # 6. Audition Visual & Psychoacoustic Clarity (when has_ui_audition == True)
    has_ui = receipt.get("has_ui_audition")
    if "has_ui_audition" not in receipt or not isinstance(has_ui, bool):
        failures.append(f"[audition.has_ui_audition] missing or non-bool (got {has_ui!r})")
    elif has_ui:
        de = receipt.get("visual_color_min_delta_e")
        if "visual_color_min_delta_e" not in receipt or not _is_finite_num(de):
            failures.append(f"[audition.visual_color_min_delta_e] missing or non-numeric (got {de!r})")
        elif float(de) < MIN_VISUAL_COLOR_DELTA_E:
            failures.append(
                f"[audition.visual_color_min_delta_e] visual_color_min_delta_e={float(de):.4f} "
                f"< {MIN_VISUAL_COLOR_DELTA_E:.2f}"
            )
        _req_bool(receipt, "state_overwrites_track_hue", False, "audition.state_overwrites_track_hue", failures)
        _req_int_eq(receipt, "invisible_emitted_tracks", 0, "audition.invisible_emitted_tracks", failures)
        _req_bool(receipt, "click_modulo_aliasing", False, "audition.click_modulo_aliasing", failures)
        peak = receipt.get("click_4way_stack_peak_dbfs")
        if "click_4way_stack_peak_dbfs" not in receipt or not _is_finite_num(peak):
            failures.append(f"[audition.click_4way_stack_peak_dbfs] missing or non-numeric (got {peak!r})")
        elif float(peak) > MAX_CLICK_4WAY_PEAK_DBFS:
            failures.append(
                f"[audition.click_4way_stack_peak_dbfs] click_4way_stack_peak_dbfs={float(peak):.2f} dBFS "
                f"> {MAX_CLICK_4WAY_PEAK_DBFS:.1f} dBFS"
            )
        _req_bool(receipt, "user_placed_hits_audible", True, "audition.user_placed_hits_audible", failures)

    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a rhythm_v2 pre-audition hygiene & unmocked-seam receipt.")
    parser.add_argument("receipt", type=Path, help="Path to JSON pre-audition receipt file.")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.receipt.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: [receipt.load] unable to read/parse {args.receipt}: {exc}", file=sys.stderr)
        return 1

    failures = validate_pre_audition_receipt(payload)
    if failures:
        print(f"FAIL: {len(failures)} pre-audition invariant(s) violated in {args.receipt}:")
        for msg in failures:
            print(f"  - {msg}")
        return 1
    print(f"OK: pre-audition receipt passed all hygiene & unmocked-seam checks ({args.receipt}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
