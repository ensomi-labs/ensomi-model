# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Tests for tools/check_pre_audition_receipt.py including Stage-3A.1 witness."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_SCRIPT = REPO_ROOT / "tools" / "check_pre_audition_receipt.py"


def _compliant_receipt() -> dict[str, Any]:
    return {
        "osu_files_read": 0,
        "holdout_gt_files_read": 0,
        "nominal_instrument_tokens": 0,
        "static_paused_placement_only": True,
        "interactive_ops_tested": [
            {
                "op": "tap_pos",
                "unmocked_roundtrip_mutated_state": True,
                "unknown_op_rejected_fast": True,
            },
            {
                "op": "tap_neg",
                "unmocked_roundtrip_mutated_state": True,
                "unknown_op_rejected_fast": True,
            },
            {
                "op": "merge",
                "unmocked_roundtrip_mutated_state": True,
                "unknown_op_rejected_fast": True,
            },
        ],
        "fallback_beat_count": 456,
        "fallback_beat_survival_rate": 0.42,
        "onbeat_false_confuser_rate": 0.04,
        "random_null_emergent_pass_rate": 0.018,
        "background_null_fpr": 0.02,
        "turn0_active_occupancy": 0.24,
        "stacked_ge2_rate": 0.22,
        "engine_components": ["acoustic_channel", "structural_prior", "markov_regime", "emergent_birth"],
        "component_lesions_passed": True,
        "has_acoustic_frontend": True,
        "causal_claims_impulse_verified": True,
        "event_feature_bg_invariance_passed": True,
        "polyphonic_mix_stress_passed": True,
        "stereo_pure_gain_verified": True,
        "has_ui_audition": True,
        "visual_color_min_delta_e": 0.21,
        "state_overwrites_track_hue": False,
        "invisible_emitted_tracks": 0,
        "click_modulo_aliasing": False,
        "click_4way_stack_peak_dbfs": -1.4,
        "user_placed_hits_audible": True,
    }


def _stage3a1_measured_receipt() -> dict[str, Any]:
    """Exact measured Stage-3A.1 (:4182 @ af42e04) defects that slipped past mocked suites."""
    return {
        "osu_files_read": 0,
        "holdout_gt_files_read": 0,
        "nominal_instrument_tokens": 0,
        "static_paused_placement_only": False,  # live tapping along with playback re-proposed
        "interactive_ops_tested": {
            "tap_pos": {"unmocked_roundtrip_mutated_state": False, "unknown_op_rejected_fast": False},
            "merge": {"unmocked_roundtrip_mutated_state": False, "unknown_op_rejected_fast": False},
        },
        "fallback_beat_count": 456,
        "fallback_beat_survival_rate": 0.0,  # 0/456 survived due to hardcoded -6.5
        "onbeat_false_confuser_rate": 0.44,  # 44% kick c_glide polarity inversion
        "random_null_emergent_pass_rate": 0.8382,  # 83.82% white-noise S5 pass rate (g=4 <= 0.075)
        "background_null_fpr": 0.04,
        "turn0_active_occupancy": 0.31,
        "stacked_ge2_rate": 0.53,  # 45-61% over-stacking without waiver
        "engine_components": ["acoustic_channel", "structural_prior", "markov_regime", "emergent_birth"],
        "component_lesions_passed": False,
        "has_acoustic_frontend": False,
        "has_ui_audition": True,
        "visual_color_min_delta_e": 0.06,  # #56e39f / #c084fc hue collision
        "state_overwrites_track_hue": True,
        "invisible_emitted_tracks": 1,  # S5 dropped from canvas rendering
        "click_modulo_aliasing": True,  # S5 % 4 -> S1 click aliasing
        "click_4way_stack_peak_dbfs": 10.0,  # +10.0 dBFS mono clipping
        "user_placed_hits_audible": False,  # L1 clicks silenced by activeClickEvents
    }


def _run_gate(tmp_path: Path, payload: Any, name: str = "receipt.json") -> subprocess.CompletedProcess[str]:
    p = tmp_path / name
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(GATE_SCRIPT), str(p)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_compliant_receipt_passes_exit_zero(tmp_path: Path) -> None:
    res = _run_gate(tmp_path, _compliant_receipt())
    assert res.returncode == 0, f"Expected exit 0:\n{res.stdout}\n{res.stderr}"
    assert "OK: pre-audition receipt passed" in res.stdout


def test_stage3a1_measured_witness_fails_on_all_defects(tmp_path: Path) -> None:
    res = _run_gate(tmp_path, _stage3a1_measured_receipt(), "stage3a1.json")
    assert res.returncode == 1
    expected_check_ids = [
        "[ux.static_paused_placement_only]",
        "[wire.unmocked_roundtrip.tap_pos]",
        "[wire.unknown_op_rejected_fast.tap_pos]",
        "[wire.unmocked_roundtrip.merge]",
        "[wire.unknown_op_rejected_fast.merge]",
        "[polarity.fallback_beat_survival]",
        "[polarity.onbeat_false_confuser_rate]",
        "[null.random_null_emergent_pass_rate]",
        "[null.stacked_ge2_rate]",
        "[null.component_lesions_passed]",
        "[audition.visual_color_min_delta_e]",
        "[audition.state_overwrites_track_hue]",
        "[audition.invisible_emitted_tracks]",
        "[audition.click_modulo_aliasing]",
        "[audition.click_4way_stack_peak_dbfs]",
        "[audition.user_placed_hits_audible]",
    ]
    for check_id in expected_check_ids:
        assert check_id in res.stdout, f"Missing expected failure {check_id} in:\n{res.stdout}"


def _killtest1b_paradigm_ac_witness() -> dict[str, Any]:
    """Exact measured Kill-Test 1B (Paradigm A+C) defects that slipped past recall-only KT1/KT2."""
    rec = _compliant_receipt()
    rec.update(
        {
            "has_ui_audition": False,
            "turn0_active_occupancy": 0.8212,  # 3,335 / 4,061 = 24.69 hits/s on 01 c01 (missing rank-0 beta_bg)
            "background_null_fpr": 0.8212,  # rank-0 uncalibrated against background null
            "has_acoustic_frontend": True,
            "causal_claims_impulse_verified": False,  # symmetric FFT Gabor mask + reversed future-heavy asymmetric window leaked pre-ringing
            "event_feature_bg_invariance_passed": False,  # z_timbre used static mix erb_db instead of ΔE_attack
            "polyphonic_mix_stress_passed": False,  # mono autocorrelation hnr collapsed to 0.0 at SNR <= -2.7 dB
            "stereo_pure_gain_verified": False,  # 0.5*(L+R) mono flattening at paradigm_ac_frontend.py:640
        }
    )
    return rec


def test_killtest1b_paradigm_ac_witness_fails_on_all_defects(tmp_path: Path) -> None:
    res = _run_gate(tmp_path, _killtest1b_paradigm_ac_witness(), "killtest1b.json")
    assert res.returncode == 1
    for check_id in (
        "[null.turn0_active_occupancy]",
        "[null.background_null_fpr]",
        "[signal.causal_claims_impulse_verified]",
        "[signal.event_feature_bg_invariance_passed]",
        "[signal.polyphonic_mix_stress_passed]",
        "[signal.stereo_pure_gain_verified]",
    ):
        assert check_id in res.stdout, f"Missing expected Kill-Test 1B failure {check_id} in:\n{res.stdout}"


@pytest.mark.parametrize(
    "missing_key",
    [
        "osu_files_read",
        "holdout_gt_files_read",
        "nominal_instrument_tokens",
        "static_paused_placement_only",
        "interactive_ops_tested",
        "fallback_beat_count",
        "fallback_beat_survival_rate",
        "onbeat_false_confuser_rate",
        "random_null_emergent_pass_rate",
        "background_null_fpr",
        "turn0_active_occupancy",
        "stacked_ge2_rate",
        "engine_components",
        "component_lesions_passed",
        "has_acoustic_frontend",
        "causal_claims_impulse_verified",
        "event_feature_bg_invariance_passed",
        "polyphonic_mix_stress_passed",
        "stereo_pure_gain_verified",
        "has_ui_audition",
        "visual_color_min_delta_e",
        "state_overwrites_track_hue",
        "invisible_emitted_tracks",
        "click_modulo_aliasing",
        "click_4way_stack_peak_dbfs",
        "user_placed_hits_audible",
    ],
)
def test_missing_required_field_fails_closed(tmp_path: Path, missing_key: str) -> None:
    rec = _compliant_receipt()
    del rec[missing_key]
    res = _run_gate(tmp_path, rec, f"missing_{missing_key}.json")
    assert res.returncode == 1, f"Expected fail-closed for missing '{missing_key}'"


def test_provenance_and_type_strictness(tmp_path: Path) -> None:
    rec = _compliant_receipt()
    rec["osu_files_read"] = 1
    rec["holdout_gt_files_read"] = 2
    rec["nominal_instrument_tokens"] = 3
    res = _run_gate(tmp_path, rec)
    assert res.returncode == 1
    assert "[provenance.osu_files_read]" in res.stdout
    assert "[provenance.holdout_gt_files_read]" in res.stdout
    assert "[provenance.nominal_instrument_tokens]" in res.stdout

    # Bool must not satisfy int check (isinstance(False, int) trap).
    rec_bool = _compliant_receipt()
    rec_bool["osu_files_read"] = False
    res_bool = _run_gate(tmp_path, rec_bool, "bool_as_int.json")
    assert res_bool.returncode == 1
    assert "[provenance.osu_files_read]" in res_bool.stdout


def test_high_stacking_occupancy_waivers_and_non_ui_non_frontend_mode(tmp_path: Path) -> None:
    rec = _compliant_receipt()
    rec["stacked_ge2_rate"] = 0.52
    rec["allow_high_stacking_reason"] = "polyphonic marching drum-corps multi-snare fixture"
    rec["turn0_active_occupancy"] = 0.72
    rec["allow_high_occupancy_reason"] = "continuous 32nd-note taiko drum-roll showcase"
    rec["fallback_beat_count"] = 0
    del rec["fallback_beat_survival_rate"]
    rec["has_acoustic_frontend"] = False
    for k in (
        "causal_claims_impulse_verified",
        "event_feature_bg_invariance_passed",
        "polyphonic_mix_stress_passed",
        "stereo_pure_gain_verified",
    ):
        del rec[k]
    rec["has_ui_audition"] = False
    for k in (
        "visual_color_min_delta_e",
        "state_overwrites_track_hue",
        "invisible_emitted_tracks",
        "click_modulo_aliasing",
        "click_4way_stack_peak_dbfs",
        "user_placed_hits_audible",
    ):
        del rec[k]
    res = _run_gate(tmp_path, rec, "non_ui_non_fe_waived.json")
    assert res.returncode == 0, f"Expected exit 0:\n{res.stdout}\n{res.stderr}"


def test_empty_engine_components_fails_closed(tmp_path: Path) -> None:
    rec = _compliant_receipt()
    rec["engine_components"] = []
    res = _run_gate(tmp_path, rec, "empty_components.json")
    assert res.returncode == 1
    assert "[null.engine_components]" in res.stdout


def test_invalid_json_and_missing_file_fail_closed(tmp_path: Path) -> None:
    bad = tmp_path / "broken.json"
    bad.write_text("{not valid json", encoding="utf-8")
    res_bad = subprocess.run([sys.executable, str(GATE_SCRIPT), str(bad)], capture_output=True, text=True, check=False)
    assert res_bad.returncode == 1
    assert "[receipt.load]" in res_bad.stderr

    res_missing = subprocess.run(
        [sys.executable, str(GATE_SCRIPT), str(tmp_path / "does_not_exist.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing.returncode == 1
    assert "[receipt.load]" in res_missing.stderr


def test_empty_interactive_ops_fails_closed(tmp_path: Path) -> None:
    for empty in ([], {}):
        rec = copy.deepcopy(_compliant_receipt())
        rec["interactive_ops_tested"] = empty
        res = _run_gate(tmp_path, rec)
        assert res.returncode == 1
        assert "[wire.interactive_ops_tested]" in res.stdout


def test_script_stays_compact_and_stdlib_only() -> None:
    lines = GATE_SCRIPT.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 220, f"check_pre_audition_receipt.py exceeded 220 LOC ({len(lines)})"
