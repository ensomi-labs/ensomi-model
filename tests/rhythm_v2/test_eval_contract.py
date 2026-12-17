# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Unit tests for rhythm_v2 primary-eval HITL contract and noise-floor guard."""

from __future__ import annotations

import pytest

from ensomi_model.rhythm_v2.neural_phi.eval_contract import (
    METRIC_ROLES,
    NOISE_FLOOR_Z,
    PRIMARY_EVAL_AXIS,
    build_holdout_eval_contract,
    evaluate_promotion_decision,
    format_eval_summary,
    metric_role,
)


def test_primary_axis_and_metric_roles_contract() -> None:
    assert PRIMARY_EVAL_AXIS == "HITL"
    assert NOISE_FLOOR_Z == 2.0
    assert metric_role("hitl_top1") == "primary"
    assert metric_role("hitl_top3") == "primary"
    assert metric_role("hitl_propagation_gain") == "primary"
    assert metric_role("cold_top1") == "diagnostic_only"
    assert METRIC_ROLES["cold_top1"] == "diagnostic_only"

    with pytest.raises(ValueError, match="Unknown eval metric"):
        metric_role("unregistered_metric")


def test_promotion_decision_rejects_cold_top1_and_diagnostic_only_metrics() -> None:
    with pytest.raises(ValueError, match="diagnostic_only"):
        evaluate_promotion_decision("cold_top1", delta=0.25, se=0.01)

    with pytest.raises(ValueError, match="diagnostic_only"):
        evaluate_promotion_decision("cold_top1", delta=-0.30, se=0.01)

    custom_roles = {"custom_diag": "diagnostic_only"}
    with pytest.raises(ValueError, match="diagnostic_only"):
        evaluate_promotion_decision("custom_diag", delta=0.5, se=0.01, roles=custom_roles)


def test_promotion_decision_noise_floor_with_ckpt_sd_0056() -> None:
    # ±0.056 checkpoint SD -> 2 * SE = 0.112; deltas strictly below 0.112 are WITHIN_NOISE.
    assert evaluate_promotion_decision("hitl_top1", delta=0.04, se=0.056) == "WITHIN_NOISE"
    assert evaluate_promotion_decision("hitl_top1", delta=-0.11, se=0.056) == "WITHIN_NOISE"
    # Even when sample se is small, ckpt_sd=0.056 enforces the checkpoint noise floor.
    assert evaluate_promotion_decision("hitl_top3", delta=0.08, se=0.01, ckpt_sd=0.056) == "WITHIN_NOISE"
    # Exceeding 2 * 0.056 = 0.112 decides PROMOTE / REGRESS cleanly.
    assert evaluate_promotion_decision("hitl_top1", delta=0.12, se=0.056) == "PROMOTE"
    assert evaluate_promotion_decision("hitl_top1", delta=-0.12, se=0.056) == "REGRESS"
    assert evaluate_promotion_decision("hitl_propagation_gain", delta=0.15, se=0.02, ckpt_sd=0.056) == "PROMOTE"
    # Lower-is-better metric direction inversion.
    assert evaluate_promotion_decision("hitl_top1", delta=-0.15, se=0.056, higher_is_better=False) == "PROMOTE"
    assert evaluate_promotion_decision("hitl_top1", delta=0.15, se=0.056, higher_is_better=False) == "REGRESS"


def test_promotion_decision_rejects_invalid_noise_metadata() -> None:
    with pytest.raises(ValueError, match="strictly > 0.0"):
        evaluate_promotion_decision("hitl_top1", delta=0.1, se=0.0)
    with pytest.raises(ValueError, match="finite and >= 0.0"):
        evaluate_promotion_decision("hitl_top1", delta=0.1, se=-0.02)
    with pytest.raises(ValueError, match="finite"):
        evaluate_promotion_decision("hitl_top1", delta=float("nan"), se=0.05)
    with pytest.raises(ValueError, match="finite"):
        evaluate_promotion_decision("hitl_top1", delta=None, se=0.05)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        evaluate_promotion_decision("hitl_top1", delta=0.1, se=None)  # type: ignore[arg-type]


def test_format_eval_summary_and_holdout_contract() -> None:
    summary = format_eval_summary(
        {
            "hitl_top1": {"value": 0.8125, "se": 0.056},
            "cold_top1": {"value": 0.625, "se": 0.04},
        },
        ckpt_sd=0.056,
    )
    assert summary["primary_axis"] == "HITL"
    assert summary["ckpt_sd"] == 0.056
    assert summary["metrics"]["hitl_top1"]["role"] == "primary"
    assert summary["metrics"]["hitl_top1"]["formatted"] == "0.8125 ± 0.0560"
    assert summary["metrics"]["hitl_top1"]["ckpt_sd"] == 0.056
    assert summary["metrics"]["cold_top1"]["role"] == "diagnostic_only"
    assert summary["metrics"]["cold_top1"]["formatted"] == "0.6250 ± 0.0400"

    with pytest.raises(ValueError, match="primary_axis must be 'HITL'"):
        format_eval_summary({}, primary_axis="COLD")

    holdout_contract = build_holdout_eval_contract({"b01": {}, "b02": {}}, ckpt_sd=0.056)
    assert holdout_contract["primary_axis"] == "HITL"
    assert holdout_contract["holdout_track_count"] == 2
    assert holdout_contract["metric_roles"]["cold_top1"] == "diagnostic_only"
    assert holdout_contract["metric_roles"]["hitl_top1"] == "primary"


def test_rejects_bool_string_bytes_and_non_mapping_inputs() -> None:
    for bad in (True, False, "0.20", b"0.20", bytearray(b"0.20")):
        with pytest.raises(ValueError, match="finite numeric"):
            evaluate_promotion_decision("hitl_top1", delta=bad, se=0.05)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite numeric"):
            evaluate_promotion_decision("hitl_top1", delta=0.2, se=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite numeric"):
            format_eval_summary({"hitl_top1": {"value": bad, "se": 0.05}})  # type: ignore[dict-item]

    with pytest.raises(ValueError, match="metrics must be a mapping"):
        format_eval_summary(["hitl_top1"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be a mapping"):
        format_eval_summary({"hitl_top1": 0.81})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must be a mapping"):
        format_eval_summary({"hitl_top1": ["not", "a", "dict"]})  # type: ignore[dict-item]
