# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Gate 0 verification suite for Ensomi Solver v2 (rhythm_v2) Foundation Cut.

Verifies:
1. Tier-1 AST structural architecture checker passes on `src/ensomi_model/rhythm_v2/` & `tools/`
   and deterministically catches synthetic negative violations (forbidden DSP/Layer-3/legacy imports,
   holdout literal leaks, >800 LOC files, >120 LOC functions, >28 branch functions, missing SPDX).
2. `PhiEvidence.validate()` tensor contract checks (shape, dtype, NaN/Inf, monotonicity, bounds)
   and `assert_not_holdout()` 4-track holdout isolation.
3. Self-contained `rhythm-grammar-ir.v1` invariants: sparse `dq > 1` PCHIP, `quad_ramp`,
   `GroupingSpec` roles/weights/masks, fractional `SpanTupletSpec`, `sub_1_{d}` fine tiers,
   `ActiveKernelDoors`, `0 us` `Keep` / `FreePin` / `CueSnap` / `Unbeat`, and `0 us` odd-delta P8 shift.
4. 100% bit-identical validation (`0` errors) and rendered beat/micro-event/smooth parity (`0 us` diff)
   against sealed `M0.4.2` `rhythm_grammar_ir.py` across all 11 full-track ear-verified GT JSONs.
"""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from ensomi_model.rhythm_v2 import (
    GT_HOLDOUT_TRACK_IDS,
    GT_TRAIN_TRACK_IDS,
    ActiveKernelDoors,
    CueSnapLock,
    FreePinLock,
    GroupingSpec,
    L0EpochGauge,
    L1BeatKeyframe,
    L1BreakSpan,
    L1PulseEpoch,
    L2MicroSpan,
    L3HardLocks,
    MeterSpec,
    PhiEvidence,
    Rational,
    RhythmGrammarDocument,
    SpanTupletSpec,
    SwingSpec,
    UnbeatLock,
    assert_not_holdout,
    check_invariants,
    lock_keep_span,
    render_grammar,
    render_grammar_smooth,
    shift_ir,
    validate_ir,
    verify_neural_train_split,
)
from ensomi_model.rhythm_v2.ir.canonicalize import (
    _canonicalize_epoch_to_identity_gauge,
    _restrict_epoch_keyframes,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCH_CHECKER_PATH = REPO_ROOT / "tools" / "check_rhythm_v2_arch.py"

M042_IR_PATH = Path("/Users/l/ensomi/ensomi-model/artifacts/grammar-space-m042-20261214/rhythm_grammar_ir.py")
GT_BATCH_DIR = Path("/Users/l/ensomi/ensomi-model/artifacts/rhythm-gt-batch-20261214")
SONG8_META_PATH = Path(
    "/Users/l/Downloads/hard-songs/.ensomi-tempo/sessions/"
    "08-weyheyhey-i-m-your-daddy-extended-edition-blu-82bcf8f3/meta.json"
)

BATCH_TRACK_IDS: tuple[str, ...] = (
    "b01",
    "b02",
    "botanica_biolab",
    "botanica_center",
    "botanica_changemymind",
    "botanica_returning",
    "botanica_yusui",
    "rush_e",
    "take_rishu",
    "terminal11",
)

SPDX_PY_HEADER = "# SPDX-License-Identifier: Apache-2.0\n# Copyright 2026 Ensomi Labs\n\n"


def _load_python_module_readonly(module_name: str, file_path: Path) -> ModuleType:
    """Load a reference Python module without writing .pyc bytecode into sealed directories."""
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = prev_dont_write


def _make_valid_phi_evidence(*, retrig_at_400hz: bool = False) -> PhiEvidence:
    t200 = 40
    t400 = 80
    t50 = 10
    n_samples = 8820
    t2k = 400
    retrig_len = t400 if retrig_at_400hz else n_samples
    embed = np.zeros((t50, 32), dtype=np.float32)
    embed[:, 0] = 1.0
    return PhiEvidence(
        sr=44100,
        start_s=0.0,
        duration_s=0.2,
        times_200=np.arange(t200, dtype=np.float64) * 0.005,
        pulse_attack=np.full(t200, 0.25, dtype=np.float32),
        accent_heavy=np.full(t200, 0.20, dtype=np.float32),
        accent_sec=np.full(t200, 0.15, dtype=np.float32),
        tatum_fine=np.full(t200, 0.30, dtype=np.float32),
        pulse_active=np.full(t200, 0.85, dtype=np.float32),
        sigma_pcenter=np.full(t200, 0.012, dtype=np.float32),
        disp_lag_s=np.zeros(t200, dtype=np.float32),
        times_400=np.arange(t400, dtype=np.float64) * 0.0025,
        hf_roll_density=np.full(t400, 0.10, dtype=np.float32),
        hf_retrig_wav=np.zeros(retrig_len, dtype=np.float32),
        times_50=np.arange(t50, dtype=np.float64) * 0.020,
        sim_embed_50=embed,
        bar_novelty_50=np.full(t50, 0.05, dtype=np.float32),
        sub_wav_44k=np.zeros(n_samples, dtype=np.float32),
        env_2khz=np.full(t2k, 0.1, dtype=np.float32),
        backend_name="phi0_v2",
    )


def _make_rich_synthetic_ir_doc() -> RhythmGrammarDocument:
    """Build a self-contained v1 document exercising sparse dq>1 PCHIP, quad_ramp, roles, tuplets, and fine rolls."""
    return RhythmGrammarDocument(
        durationUs=10_000_000,
        sampleRateHz=44100,
        l0Gauges={
            "ep_pchip": L0EpochGauge(
                epochId="ep_pchip",
                meter=MeterSpec(numerator=4, denominator=4),
                downbeatModQ=0,
            ),
            "ep_groove": L0EpochGauge(
                epochId="ep_groove",
                meter=MeterSpec(numerator=5, denominator=4),
                downbeatModQ=0,
            ),
        },
        l1Timeline=[
            L1BreakSpan(id="brk_intro", rangeUs=(0, 500_000), label="intro"),
            L1PulseEpoch(
                id="ep_pchip",
                rangeUs=(500_000, 4_700_000),
                junctionFromPrev="post_break",
                keyframes=[
                    L1BeatKeyframe(qRef=0, atUs=500_000, interpToNext="pchip", downbeat=True),
                    L1BeatKeyframe(qRef=4, atUs=2_500_000, interpToNext="pchip"),
                    L1BeatKeyframe(
                        qRef=8,
                        atUs=4_100_000,
                        interpToNext="linear",
                        pinnedBeatId="fp_b8",
                        lockKind="free_pin",
                    ),
                ],
                tailBeatSpanUs=400_000,
                label="sparse_pchip",
            ),
            L1PulseEpoch(
                id="ep_groove",
                rangeUs=(4_700_000, 9_800_000),
                junctionFromPrev="phase_reset",
                keyframes=[
                    L1BeatKeyframe(qRef=0, atUs=4_700_000, interpToNext="quad_ramp", rampSkew=-0.12, downbeat=True),
                    L1BeatKeyframe(
                        qRef=5,
                        atUs=7_200_000,
                        interpToNext="linear",
                        pinnedBeatId="cs_b5",
                        lockKind="cue_snap",
                    ),
                    L1BeatKeyframe(qRef=10, atUs=9_700_000, interpToNext="linear"),
                ],
                tailBeatSpanUs=500_000,
                label="odd_groove",
            ),
        ],
        l2MicroSpans=[
            L2MicroSpan(
                id="ms_grp_pchip",
                epochId="ep_pchip",
                qStart=Rational(0, 1),
                qEnd=Rational(4, 1),
                divisions=[4],
                grouping=GroupingSpec(
                    baseDivision=4,
                    steps=[3, 3, 3, 3, 4],
                    emitSubdivisions=False,
                    activeStepMask=[True, True, False, True, True],
                    stepRoles=["heavy", "secondary", "pickup", "heavy", "secondary"],
                    stepWeights=[1.2, 0.8, 0.4, 1.0, 0.75],
                ),
            ),
            L2MicroSpan(
                id="ms_roll_24",
                epochId="ep_pchip",
                qStart=Rational(9, 2),
                qEnd=Rational(5, 1),
                divisions=[24],
            ),
            L2MicroSpan(
                id="ms_swing_tup",
                epochId="ep_groove",
                qStart=Rational(0, 1),
                qEnd=Rational(5, 1),
                divisions=[2],
                swing=SwingSpec(gridDiv=1, ratio=0.60),
                grouping=GroupingSpec(
                    baseDivision=2,
                    steps=[3, 3, 2, 2],
                    emitSubdivisions=False,
                    stepRoles=["heavy", "secondary", "heavy", "pickup"],
                ),
                spanTuplets=[SpanTupletSpec(spanBeats=Rational(5, 2), count=7)],
            ),
        ],
        l3HardLocks=L3HardLocks(
            freePins=[FreePinLock(beatId="fp_b8", atUs=4_100_000)],
            cueSnaps=[CueSnapLock(beatId="cs_b5", atUs=7_200_000)],
            unbeatLocks=[UnbeatLock(unbeatId="ub_break", atUs=250_000, hardRadiusUs=100_000)],
        ),
    )


def test_tier1_arch_checker_passes_on_workspace() -> None:
    res = subprocess.run(
        [sys.executable, str(ARCH_CHECKER_PATH)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"check_rhythm_v2_arch.py failed:\n{res.stdout}\n{res.stderr}"
    assert "OK: Tier-1 rhythm_v2 architecture checks passed" in res.stdout


def test_tier1_arch_checker_catches_negative_cases(tmp_path: Path) -> None:
    checker = _load_python_module_readonly("check_rhythm_v2_arch_mod", ARCH_CHECKER_PATH)

    pkg = tmp_path / "src" / "ensomi_model" / "rhythm_v2"
    tools = tmp_path / "tools"
    for sub in ("ir", "grounding", "neural_phi", "objective", "intent", "solver", "surface"):
        (pkg / sub).mkdir(parents=True)
        (pkg / sub / "__init__.py").write_text(SPDX_PY_HEADER, encoding="utf-8")
    tools.mkdir(parents=True)
    (pkg / "__init__.py").write_text(SPDX_PY_HEADER, encoding="utf-8")
    (pkg / "contracts.py").write_text(SPDX_PY_HEADER + "import numpy as np\n", encoding="utf-8")

    # Baseline clean skeleton passes with 0 violations
    assert checker.lint_rhythm_v2_tree(pkg, tools, tmp_path) == []

    # 1. Forbidden scipy.signal import in objective/ (both direct and from-import)
    (pkg / "objective" / "bad_dsp.py").write_text(
        SPDX_PY_HEADER + "from scipy import signal\n",
        encoding="utf-8",
    )
    # 2. Forbidden surface import in solver/
    (pkg / "solver" / "bad_layer3.py").write_text(
        SPDX_PY_HEADER + "from ..surface import base\n",
        encoding="utf-8",
    )
    # 3. Allowed scipy.optimize + torch in solver/polish.py, vs forbidden torch in solver/dp.py
    (pkg / "solver" / "polish.py").write_text(
        SPDX_PY_HEADER + "import scipy.optimize\nimport torch\n",
        encoding="utf-8",
    )
    (pkg / "solver" / "dp.py").write_text(
        SPDX_PY_HEADER + "import torch\n",
        encoding="utf-8",
    )
    # 4. File > 800 LOC
    (pkg / "ir" / "bloated.py").write_text(
        SPDX_PY_HEADER + ("x = 1\n" * 805),
        encoding="utf-8",
    )
    # 5. Missing SPDX header
    (pkg / "intent" / "no_license.py").write_text("x = 42\n", encoding="utf-8")
    # 6. Forbidden holdout literal inside neural_phi/train.py (while neural_phi/holdout_eval.py is permitted)
    (pkg / "neural_phi" / "train.py").write_text(
        SPDX_PY_HEADER + 'LEAK = "botanica_returning"\n',
        encoding="utf-8",
    )
    (pkg / "neural_phi" / "holdout_eval.py").write_text(
        SPDX_PY_HEADER + 'OK_EVAL = "botanica_returning"\n',
        encoding="utf-8",
    )
    # 7. Function > 120 LOC and function > 28 branches
    many_lines_fn = "def huge_fn():\n" + ("    a = 1\n" * 125)
    many_branches_fn = "def branchy_fn(x):\n" + "".join(f"    if x == {i}:\n        pass\n" for i in range(30))
    (pkg / "surface" / "complex.py").write_text(
        SPDX_PY_HEADER + many_lines_fn + "\n" + many_branches_fn,
        encoding="utf-8",
    )

    violations = checker.lint_rhythm_v2_tree(pkg, tools, tmp_path)
    by_file_and_rule = {(Path(v.path).name, v.rule) for v in violations}

    assert ("bad_dsp.py", "import-dag") in by_file_and_rule
    assert ("bad_layer3.py", "import-dag") in by_file_and_rule
    assert ("dp.py", "import-dag") in by_file_and_rule
    assert not any(Path(v.path).name == "polish.py" for v in violations)
    assert ("bloated.py", "max-file-lines") in by_file_and_rule
    assert ("no_license.py", "spdx-header") in by_file_and_rule
    assert ("train.py", "holdout-isolation") in by_file_and_rule
    assert not any(Path(v.path).name == "holdout_eval.py" for v in violations)
    assert ("complex.py", "max-func-lines") in by_file_and_rule
    assert ("complex.py", "max-func-branches") in by_file_and_rule


def test_phi_evidence_validate_and_holdout_guards() -> None:
    phi_a = _make_valid_phi_evidence(retrig_at_400hz=False)
    phi_a.validate()

    phi_b = _make_valid_phi_evidence(retrig_at_400hz=True)
    phi_b.validate()

    # Shape mismatch on 200 Hz stream
    with pytest.raises(ValueError, match="pulse_attack length"):
        replace(phi_a, pulse_attack=np.zeros(5, dtype=np.float32)).validate()

    # Wrong dtype
    with pytest.raises(ValueError, match="dtype"):
        replace(phi_a, accent_heavy=phi_a.accent_heavy.astype(np.float64)).validate()

    # NaN / Inf check
    bad_nan = phi_a.tatum_fine.copy()
    bad_nan[3] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        replace(phi_a, tatum_fine=bad_nan).validate()

    # Non-monotonic time grid
    bad_times = phi_a.times_200.copy()
    bad_times[5] = bad_times[4]
    with pytest.raises(ValueError, match="monotonically increasing"):
        replace(phi_a, times_200=bad_times).validate()

    # Probability & sigma_pcenter range bounds
    bad_active = phi_a.pulse_active.copy()
    bad_active[0] = 1.2
    with pytest.raises(ValueError, match="pulse_active"):
        replace(phi_a, pulse_active=bad_active).validate()

    bad_sigma = phi_a.sigma_pcenter.copy()
    bad_sigma[0] = 0.001
    with pytest.raises(ValueError, match="sigma_pcenter"):
        replace(phi_a, sigma_pcenter=bad_sigma).validate()

    # Embedding shape (T50, 32)
    with pytest.raises(ValueError, match="sim_embed_50 shape"):
        replace(phi_a, sim_embed_50=np.zeros((10, 16), dtype=np.float32)).validate()

    # Holdout split invariants (4 holdout + 7 train = 11 disjoint GT tracks)
    assert len(GT_HOLDOUT_TRACK_IDS) == 4
    assert len(GT_TRAIN_TRACK_IDS) == 7
    assert GT_HOLDOUT_TRACK_IDS.isdisjoint(GT_TRAIN_TRACK_IDS)

    assert_not_holdout(GT_TRAIN_TRACK_IDS)
    verify_neural_train_split(list(GT_TRAIN_TRACK_IDS))

    for holdout_id in GT_HOLDOUT_TRACK_IDS:
        with pytest.raises(ValueError, match="Holdout track isolation violation"):
            assert_not_holdout(holdout_id)
        with pytest.raises(ValueError, match="Holdout track isolation violation"):
            verify_neural_train_split(["song8", holdout_id.upper()])


def test_synthetic_ir_locks_doors_and_odd_us_p8_invariance() -> None:
    doc = _make_rich_synthetic_ir_doc()
    assert validate_ir(doc) == []

    base_rendered = render_grammar(doc)
    micro_kinds = {m.kind for m in base_rendered.microEvents}
    assert "group_head" in micro_kinds
    assert "sub_1_24" in micro_kinds
    assert "tuplet_7_5_2" in micro_kinds

    # Verify ActiveKernelDoors round-trip serialization
    doors = ActiveKernelDoors.from_dict(
        {
            "scopeUs": [0, 10_000_000],
            "coarseBeats": [{"atUs": 875_000, "intent": "observe"}],
            "freePins": [{"beatId": "fp_b8", "atUs": 4_100_000}],
            "breakRanges": [{"startUs": 0, "endUs": 500_000}],
        }
    )
    assert ActiveKernelDoors.from_dict(doors.to_dict()).to_dict() == doors.to_dict()

    # 1. Lock an interior Keep span across sparse PCHIP + fine div=24 roll (beats + micro)
    kept_1 = lock_keep_span(doc, 1_200_000, 4_650_000, verified_layers=("beats", "micro"))
    assert isinstance(kept_1, RhythmGrammarDocument)
    assert validate_ir(kept_1) == []

    # 2. Lock a 0-beat sub-beat micro Keep span inside ep_groove
    kept_2 = lock_keep_span(kept_1, 4_750_000, 5_100_000, verified_layers=("beats", "micro"))
    assert isinstance(kept_2, RhythmGrammarDocument)
    assert validate_ir(kept_2) == []

    rend_after = render_grammar(kept_2)
    assert [(b.atUs, b.sample, b.holdUs, b.downbeat, b.realization, b.kind) for b in rend_after.beats] == [
        (b.atUs, b.sample, b.holdUs, b.downbeat, b.realization, b.kind) for b in base_rendered.beats
    ]
    assert [(m.atUs, m.sample, m.kind, m.role, m.accentWeight) for m in rend_after.microEvents] == [
        (m.atUs, m.sample, m.kind, m.role, m.accentWeight) for m in base_rendered.microEvents
    ]

    # Verify G10 check_invariants including odd-microsecond P8 shifts (+17,321 us and +1 us)
    for odd_delta_us in (1, 17_321, 99_999):
        inv = check_invariants(doc, kept_2, check_shift_us=odd_delta_us)
        assert inv["ok"], f"G10 invariant violation at delta={odd_delta_us}: {inv['violations']}"
        shifted = shift_ir(kept_2, odd_delta_us)
        assert isinstance(shifted, RhythmGrammarDocument)
        s_rend = render_grammar(shifted)
        assert [b.atUs - odd_delta_us for b in s_rend.beats] == [b.atUs for b in rend_after.beats]
        assert [m.atUs - odd_delta_us for m in s_rend.microEvents] == [m.atUs for m in rend_after.microEvents]


def _collect_11_gt_specs() -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = [("song8", SONG8_META_PATH)]
    for tid in BATCH_TRACK_IDS:
        specs.append((tid, GT_BATCH_DIR / tid / "grammar_doc.json"))
    return specs


@pytest.mark.parametrize(("track_id", "gt_path"), _collect_11_gt_specs())
def test_bit_identical_parity_with_m042_across_all_11_gt_tracks(track_id: str, gt_path: Path) -> None:
    if not M042_IR_PATH.is_file():
        pytest.skip(f"Sealed M0.4.2 reference IR not present at {M042_IR_PATH}")
    if not gt_path.is_file():
        pytest.skip(f"Local GT file for '{track_id}' not present at {gt_path}")

    m042_ir = _load_python_module_readonly("m042_ref_rhythm_grammar_ir", M042_IR_PATH)

    raw_payload: dict[str, Any] = json.loads(gt_path.read_text(encoding="utf-8"))
    raw_doc_dict: dict[str, Any] = raw_payload["seedDoc"] if track_id == "song8" else raw_payload

    # 1. Zero validation errors in both M0.4.2 and rhythm_v2.ir
    ref_errs = m042_ir.validate_ir(raw_doc_dict)
    v2_errs = validate_ir(raw_doc_dict)
    assert ref_errs == []
    assert v2_errs == []

    # 2. Exact wire serialization round-trip parity
    ref_doc = m042_ir.RhythmGrammarDocument.from_dict(raw_doc_dict)
    v2_doc = RhythmGrammarDocument.from_dict(raw_doc_dict)
    assert v2_doc.to_dict() == ref_doc.to_dict()

    # 3. 100% bit-identical integer-Us rendered beats, micro-events, roles, weights, samples, and summaries
    ref_rend = m042_ir.render_grammar(ref_doc)
    v2_rend = render_grammar(v2_doc)
    assert v2_rend.to_dict() == ref_rend.to_dict()

    # Also verify against pre-rendered GT artifact on disk when present
    disk_rendered: dict[str, Any] | None = None
    if track_id == "song8" and "seedRendered" in raw_payload:
        disk_rendered = raw_payload["seedRendered"]
    else:
        rendered_gt_file = gt_path.parent / "rendered_gt.json"
        if rendered_gt_file.is_file():
            disk_rendered = json.loads(rendered_gt_file.read_text(encoding="utf-8"))
    if disk_rendered is not None:
        assert v2_rend.to_dict() == disk_rendered

    # 4. 100% bit-identical smooth float64 rendering parity
    ref_smooth = m042_ir.render_grammar_smooth(ref_doc)
    v2_smooth = render_grammar_smooth(v2_doc)
    assert np.array_equal(v2_smooth.beats_s, ref_smooth.beats_s)
    assert np.array_equal(v2_smooth.beat_holds_s, ref_smooth.beat_holds_s)
    assert np.array_equal(v2_smooth.effective_periods_s, ref_smooth.effective_periods_s)
    assert np.array_equal(v2_smooth.period_midpoints_s, ref_smooth.period_midpoints_s)
    assert np.array_equal(v2_smooth.micro_events_s, ref_smooth.micro_events_s)
    assert np.array_equal(v2_smooth.quad_rhos, ref_smooth.quad_rhos)
    assert np.array_equal(v2_smooth.pchip_slope_log_ratios, ref_smooth.pchip_slope_log_ratios)
    assert np.array_equal(v2_smooth.swing_ratios, ref_smooth.swing_ratios)
    assert v2_smooth.micro_roles == ref_smooth.micro_roles
    assert v2_smooth.beat_non_head_in_grouping == ref_smooth.beat_non_head_in_grouping

    # 5. Keep-lock + odd-us P8 shift invariance parity on interior 8-second window of every GT track
    mid_us = int(v2_doc.durationUs) // 2
    keep_lo = max(0, mid_us - 4_000_000)
    keep_hi = min(int(v2_doc.durationUs), mid_us + 4_000_000)
    ref_kept = m042_ir.lock_keep_span(ref_doc, keep_lo, keep_hi, verified_layers=("beats", "micro"))
    v2_kept = lock_keep_span(v2_doc, keep_lo, keep_hi, verified_layers=("beats", "micro"))
    ref_kept_rend = m042_ir.render_grammar(ref_kept)
    v2_kept_rend = render_grammar(v2_kept)

    # Guardrail #10 absolute invariance: lock_keep_span must preserve ALL beats, microEvents, and breaks of v2_doc
    assert [(b.atUs, b.holdUs, b.downbeat) for b in v2_kept_rend.beats] == [
        (b.atUs, b.holdUs, b.downbeat) for b in v2_rend.beats
    ]
    assert [
        (m.atUs, m.kind, m.division, m.groupStep, m.role, m.accentWeight) for m in v2_kept_rend.microEvents
    ] == [
        (m.atUs, m.kind, m.division, m.groupStep, m.role, m.accentWeight) for m in v2_rend.microEvents
    ]
    assert _merge_contiguous_ranges(v2_kept_rend.breakRangesUs) == _merge_contiguous_ranges(v2_rend.breakRangesUs)

    # Sealed M0.4.2 dropped 1 real unlocked tail `group_head` behind a spurious BreakSpan on b01 & take_rishu (B2 bug).
    # Enforce full M0.4.2 parity on all 9/11 non-bugged tracks and exact in-keep + full-beat parity on b01 & take_rishu.
    m042_dropped_tail_micro = len(ref_kept_rend.microEvents) < len(ref_rend.microEvents)
    if m042_dropped_tail_micro:
        assert track_id in {"b01", "take_rishu"}, f"Unexpected M0.4.2 micro drop on '{track_id}'"
        assert [b.atUs for b in v2_kept_rend.beats] == [b.atUs for b in ref_kept_rend.beats]
        assert [(b.atUs, b.kind) for b in v2_kept_rend.beats if keep_lo <= b.atUs <= keep_hi] == [
            (b.atUs, b.kind) for b in ref_kept_rend.beats if keep_lo <= b.atUs <= keep_hi
        ]
        assert [(m.atUs, m.kind) for m in v2_kept_rend.microEvents if keep_lo <= m.atUs <= keep_hi] == [
            (m.atUs, m.kind) for m in ref_kept_rend.microEvents if keep_lo <= m.atUs <= keep_hi
        ]
    else:
        assert v2_kept_rend.to_dict() == ref_kept_rend.to_dict()
        assert _strip_sub_us_offsets_for_schema_parity(v2_kept.to_dict(), ref_kept.to_dict(), max_sub_diff=1e-8)

    inv = check_invariants(v2_doc, v2_kept, check_shift_us=17_321)
    assert inv["ok"], f"Keep/P8 invariant failed on GT '{track_id}': {inv['violations']}"


def _merge_contiguous_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Coalesce adjacent/touching `[a, b]` + `[b, c]` break spans so split Keep breaks compare by interval union."""
    merged: list[tuple[int, int]] = []
    for a, b in sorted((int(lo), int(hi)) for lo, hi in ranges):
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _strip_sub_us_offsets_for_schema_parity(
    v2_dict: dict[str, Any],
    ref_dict: dict[str, Any],
    *,
    max_sub_diff: float,
) -> bool:
    """Verify exact Keep-split document equality apart from M0.4.2 float64 boundary subUsOffset cancellation noise."""
    v2_clean = json.loads(json.dumps(v2_dict))
    ref_clean = json.loads(json.dumps(ref_dict))
    for e_v2, e_ref in zip(v2_clean["l1Timeline"], ref_clean["l1Timeline"]):
        if e_v2.get("kind") == "pulse_epoch" and e_ref.get("kind") == "pulse_epoch":
            for k_v2, k_ref in zip(e_v2["keyframes"], e_ref["keyframes"]):
                s_v2 = float(k_v2.pop("subUsOffset", 0.0))
                s_ref = float(k_ref.pop("subUsOffset", 0.0))
                assert abs(s_v2 - s_ref) <= max_sub_diff, f"subUsOffset diff {s_v2} vs {s_ref}"
    return v2_clean == ref_clean


def test_guardrail10_linear_boundary_half_integer_and_large_atus_splits() -> None:
    """Guardrail #10: exact half-integer tie invariance and >300s multi-segment rational linear splits."""
    # 1. Exact live :4181 phi_theta_v03 reproduction:
    #    qRef=18 (atUs=5040730) -> qRef=36 (atUs=9176463) (dt=4135733, dq=18), split at qRef=30 -> qRef=27 == 7108597
    ep_repro = L1PulseEpoch(
        id="ep_repro",
        rangeUs=(5_000_000, 9_500_000),
        keyframes=[
            L1BeatKeyframe(qRef=18, atUs=5_040_730, interpToNext="linear"),
            L1BeatKeyframe(qRef=36, atUs=9_176_463, interpToNext="linear"),
        ],
        tailBeatSpanUs=229_763,
    )
    doc_repro = RhythmGrammarDocument(
        durationUs=10_000_000,
        sampleRateHz=44100,
        l0Gauges={"ep_repro": L0EpochGauge(epochId="ep_repro")},
        l1Timeline=[ep_repro],
        l2MicroSpans=[
            L2MicroSpan(
                id="ms_repro",
                epochId="ep_repro",
                qStart=Rational(18, 1),
                qEnd=Rational(36, 1),
                divisions=[2, 3],
            )
        ],
    )
    assert validate_ir(doc_repro) == []
    rend_repro = render_grammar(doc_repro)
    beats_repro = {b.q: b.atUs for b in rend_repro.beats}
    assert beats_repro[27] == 7_108_597

    kfs_left = _restrict_epoch_keyframes(ep_repro, {}, 18, 30, freeze_slopes_and_locks=False)
    kfs_right = _restrict_epoch_keyframes(ep_repro, {}, 30, 36, freeze_slopes_and_locks=False)
    assert kfs_left[-1].qRef == 30
    assert kfs_left[-1].atUs == 7_797_885
    assert kfs_left[-1].subUsOffset == 1.0 / 3.0
    assert kfs_right[0].atUs == 7_797_885
    assert kfs_right[0].subUsOffset == 1.0 / 3.0

    doc_split_30 = RhythmGrammarDocument(
        durationUs=10_000_000,
        sampleRateHz=44100,
        l0Gauges={
            "ep_left": L0EpochGauge(epochId="ep_left"),
            "ep_right": L0EpochGauge(epochId="ep_right"),
        },
        l1Timeline=[
            L1PulseEpoch(id="ep_left", rangeUs=(5_000_000, 7_900_000), keyframes=kfs_left, tailBeatSpanUs=229_763),
            L1PulseEpoch(
                id="ep_right",
                rangeUs=(7_900_001, 9_500_000),
                junctionFromPrev="phase_reset",
                keyframes=_restrict_epoch_keyframes(ep_repro, {}, 31, 36, freeze_slopes_and_locks=False),
                headBeatSpanUs=229_763,
                tailBeatSpanUs=229_763,
            ),
        ],
    )
    assert validate_ir(doc_split_30) == []
    rend_split_30 = render_grammar(doc_split_30)
    beats_split_30 = {b.q: b.atUs for b in rend_split_30.beats}
    assert beats_split_30[27] == 7_108_597
    assert beats_split_30 == beats_repro

    # Also verify lock_keep_span splitting across qRef=30 -> 31 preserves 0 us beat & micro invariance
    kept_repro = lock_keep_span(doc_repro, 7_850_000, 9_300_000, verified_layers=("beats", "micro"))
    assert isinstance(kept_repro, RhythmGrammarDocument)
    rend_kept_repro = render_grammar(kept_repro)
    assert [b.atUs for b in rend_kept_repro.beats] == [b.atUs for b in rend_repro.beats]
    assert [(m.atUs, m.kind) for m in rend_kept_repro.microEvents] == [
        (m.atUs, m.kind) for m in rend_repro.microEvents
    ]
    assert check_invariants(doc_repro, kept_repro, check_shift_us=17_321)["ok"]

    # 2. Large-atUs (> 300 s: 310 s .. 346 s, odd dt=36_000_013) 4-way sequential rational splits
    #    Old float64 subtraction drifted q=36 (half-integer midpoint) to 328_000_006 instead of 328_000_007.
    ep_large = L1PulseEpoch(
        id="ep_large",
        rangeUs=(310_000_000, 347_000_000),
        keyframes=[
            L1BeatKeyframe(qRef=0, atUs=310_000_000, interpToNext="linear"),
            L1BeatKeyframe(qRef=72, atUs=346_000_013, interpToNext="linear"),
        ],
        tailBeatSpanUs=500_000,
    )
    doc_large = RhythmGrammarDocument(
        durationUs=350_000_000,
        sampleRateHz=44100,
        l0Gauges={"ep_large": L0EpochGauge(epochId="ep_large")},
        l1Timeline=[ep_large],
    )
    orig_large_beats = {b.q: b.atUs for b in render_grammar(doc_large).beats}
    assert len(orig_large_beats) == 73
    assert orig_large_beats[36] == 328_000_007

    # Sequential multi-split: [0, 72] -> [15, 72] -> [29, 72] -> [29, 53] (both endpoints fractional around q=36)
    ep_15_72 = L1PulseEpoch(
        id="ep_15_72",
        rangeUs=(310_000_000, 347_000_000),
        keyframes=_restrict_epoch_keyframes(ep_large, {}, 15, 72, freeze_slopes_and_locks=False),
    )
    ep_29_72 = L1PulseEpoch(
        id="ep_29_72",
        rangeUs=(310_000_000, 347_000_000),
        keyframes=_restrict_epoch_keyframes(ep_15_72, {}, 29, 72, freeze_slopes_and_locks=False),
    )
    kfs_0_14 = _restrict_epoch_keyframes(ep_large, {}, 0, 14, freeze_slopes_and_locks=False)
    kfs_15_28 = _restrict_epoch_keyframes(ep_15_72, {}, 15, 28, freeze_slopes_and_locks=False)
    kfs_29_53 = _restrict_epoch_keyframes(ep_29_72, {}, 29, 53, freeze_slopes_and_locks=False)
    kfs_54_72 = _restrict_epoch_keyframes(ep_29_72, {}, 54, 72, freeze_slopes_and_locks=False)

    doc_4seg = RhythmGrammarDocument(
        durationUs=350_000_000,
        sampleRateHz=44100,
        l0Gauges={f"s{i}": L0EpochGauge(epochId=f"s{i}") for i in range(4)},
        l1Timeline=[
            L1PulseEpoch(id="s0", rangeUs=(310_000_000, kfs_0_14[-1].atUs), keyframes=kfs_0_14),
            L1PulseEpoch(
                id="s1",
                rangeUs=(kfs_0_14[-1].atUs + 1, kfs_15_28[-1].atUs),
                junctionFromPrev="phase_reset",
                keyframes=kfs_15_28,
            ),
            L1PulseEpoch(
                id="s2",
                rangeUs=(kfs_15_28[-1].atUs + 1, kfs_29_53[-1].atUs),
                junctionFromPrev="phase_reset",
                keyframes=kfs_29_53,
            ),
            L1PulseEpoch(
                id="s3",
                rangeUs=(kfs_29_53[-1].atUs + 1, 347_000_000),
                junctionFromPrev="phase_reset",
                keyframes=kfs_54_72,
                tailBeatSpanUs=500_000,
            ),
        ],
    )
    assert validate_ir(doc_4seg) == []
    rend_4seg = render_grammar(doc_4seg)
    beats_4seg = {b.q: b.atUs for b in rend_4seg.beats}
    assert beats_4seg[36] == 328_000_007
    assert beats_4seg == orig_large_beats

    # Non-identity L0 gauge canonicalization on >300s linear epoch shifted from repro
    ep_shifted = L1PulseEpoch(
        id="ep_g",
        rangeUs=(305_000_000, 309_500_000),
        keyframes=[
            L1BeatKeyframe(qRef=9, atUs=305_040_730, interpToNext="linear"),
            L1BeatKeyframe(qRef=18, atUs=309_176_463, interpToNext="linear"),
        ],
    )
    g_2x = L0EpochGauge(epochId="ep_g", scaleNum=2, scaleDen=1)
    doc_g_before = RhythmGrammarDocument(
        durationUs=315_000_000,
        sampleRateHz=44100,
        l0Gauges={"ep_g": g_2x},
        l1Timeline=[ep_shifted],
    )
    ep_g_can, g_can = _canonicalize_epoch_to_identity_gauge(ep_shifted, g_2x)
    kfs_g_split = _restrict_epoch_keyframes(ep_g_can, {}, 18, 30, freeze_slopes_and_locks=False)
    assert kfs_g_split[-1].subUsOffset == 1.0 / 3.0
    doc_g_split = RhythmGrammarDocument(
        durationUs=315_000_000,
        sampleRateHz=44100,
        l0Gauges={"ep_g": g_can},
        l1Timeline=[L1PulseEpoch(id="ep_g", rangeUs=(305_000_000, 308_000_000), keyframes=kfs_g_split)],
    )
    assert {b.q: b.atUs for b in render_grammar(doc_g_split).beats}[27] == {
        b.q: b.atUs for b in render_grammar(doc_g_before).beats
    }[27] == 307_108_597

    # Cross-language Py <-> TS ensomi renderGrammarDocument parity check on split documents
    ensomi_entry = Path("/Users/l/ensomi/ensomi/src/index.ts")
    node_bin = shutil.which("node")
    if ensomi_entry.is_file() and node_bin is not None:
        js = (
            f'import {{ normalizeGrammarDocument, renderGrammarDocument }} from "{ensomi_entry.as_posix()}";\n'
            "const payload = JSON.parse(process.argv[1]);\n"
            "const out = payload.map((d) => renderGrammarDocument(normalizeGrammarDocument(d)).beats.map((b) => b.atUs));\n"
            "process.stdout.write(JSON.stringify(out));\n"
        )
        docs_for_ts = [doc_split_30.to_dict(), kept_repro.to_dict(), doc_4seg.to_dict()]
        res = subprocess.run(
            [node_bin, "--input-type=module", "-e", js, json.dumps(docs_for_ts)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Node ensomi parity check failed:\n{res.stderr}"
        ts_beat_lists = json.loads(res.stdout)
        assert ts_beat_lists[0] == [b.atUs for b in rend_split_30.beats]
        assert ts_beat_lists[1] == [b.atUs for b in rend_kept_repro.beats]
        assert ts_beat_lists[2] == [b.atUs for b in rend_4seg.beats]
