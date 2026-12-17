# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Guardrail #10 tests for Rubato v1 3 Surgical Kernel Fixes & M1b_hermite_v1 Solver Activation."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from ensomi_model.rhythm_v2.contracts import ClockHypothesis, PhiEvidence, SolverV2Config
from ensomi_model.rhythm_v2.ir import (
    MAX_UNFOLDED_PERIOD_US,
    MIN_UNFOLDED_PERIOD_US,
    ActiveKernelDoors,
    EpochBoundaryBridgeSpan,
    FreePinLock,
    L0EpochGauge,
    L1BeatKeyframe,
    L1BreakSpan,
    L1PulseEpoch,
    L2MicroSpan,
    L3HardLocks,
    MeterSpec,
    Rational,
    RhythmGrammarDocument,
    UnbeatLock,
    check_invariants,
    eval_hermite_deriv,
    exact_hermite_deriv_bounds,
    lock_keep_span,
    render_grammar,
    shift_ir,
    validate_ir,
)
from ensomi_model.rhythm_v2.ir.canonicalize import _canonicalize_epoch_to_identity_gauge
from ensomi_model.rhythm_v2.objective import L3PhysObjective
from ensomi_model.rhythm_v2.solver.polish import polish_proposal_document
from ensomi_model.rhythm_v2.solver.rubato_fit import (
    auto_log_p_hermite_slopes,
    choose_rubato_knot_count,
    compress_beats_hermite_v1,
    eval_keyframes_beat_times_s,
    fit_hermite_v1_slopes_ls,
)
from ensomi_model.rhythm_v2.solver.switching_dbn import UnifiedSwitchingDBN

BATCH_DIR = Path("/Users/l/ensomi/ensomi-model/artifacts/rhythm-gt-batch-20261214")
ENSOMI_ROOT = Path("/Users/l/ensomi/ensomi")


def _make_phi(
    duration_s: float,
    beat_times_s: list[float],
    *,
    sigma_pcenter_s: float = 0.012,
    tatum_times_s: list[float] = (),
) -> PhiEvidence:
    n200 = int(round(duration_s * 200.0)) + 1
    n400 = int(round(duration_s * 400.0)) + 1
    n50 = int(round(duration_s * 50.0)) + 1
    t200 = np.linspace(0.0, duration_s, n200, dtype=np.float64)
    t400 = np.linspace(0.0, duration_s, n400, dtype=np.float64)
    t50 = np.linspace(0.0, duration_s, n50, dtype=np.float64)

    pa = np.zeros(n200, dtype=np.float32)
    ah = np.zeros(n200, dtype=np.float32)
    for idx, bt in enumerate(beat_times_s):
        z = (t200 - float(bt)) / 0.014
        g = np.exp(-0.5 * z * z).astype(np.float32)
        pa += np.float32(65.0) * g
        if idx % 4 == 0:
            ah += np.float32(50.0) * g
    tf = np.zeros(n200, dtype=np.float32)
    for tt in tatum_times_s:
        z = (t200 - float(tt)) / 0.010
        tf += np.float32(40.0) * np.exp(-0.5 * z * z).astype(np.float32)

    phi = PhiEvidence(
        start_s=0.0,
        duration_s=duration_s,
        sr=44_100,
        times_200=t200,
        pulse_attack=pa,
        accent_heavy=ah,
        accent_sec=np.zeros(n200, dtype=np.float32),
        tatum_fine=tf,
        pulse_active=np.full(n200, 0.92, dtype=np.float32),
        sigma_pcenter=np.full(n200, sigma_pcenter_s, dtype=np.float32),
        times_400=t400,
        hf_roll_density=np.zeros(n400, dtype=np.float32),
        hf_retrig_wav=np.zeros(n400, dtype=np.float32),
        times_50=t50,
        sim_embed_50=np.zeros((n50, 32), dtype=np.float32),
        bar_novelty_50=np.zeros(n50, dtype=np.float32),
        sub_wav_44k=np.zeros(128, dtype=np.float32),
        env_2khz=np.zeros(128, dtype=np.float32),
        backend_name="synthetic_rubato_v1",
    )
    phi.validate()
    return phi


def test_fix1_exact_hermite_deriv_validator_closes_inf_bpm_and_concave_loopholes() -> None:
    """Fix #1: exact analytical H'(u) bounds reject 0 ms (INF BPM), >2600 ms interior max, & negative troughs."""
    # 1. Analytical bounds match 10,001-point brute-force grid across degenerate & extreme cases
    u_grid = np.linspace(0.0, 1.0, 10001)
    for dy, dq, m0, m1 in (
        (1_000_000.0, 2.0, 500_000.0, 500_000.0),
        (1_000_000.0, 2.0, 300_000.0, 700_000.0),
        (4_400_000.0, 2.0, 1_000_000.0, 1_000_000.0),
        (3_600_000.0, 2.0, 5_310_000.0, 5_310_000.0),
        (1_000_000.0, 2.0, 500_000.0 + 1e-10, 500_000.0 - 1e-10 + 1e-13),
        (1_000_000.0, 2.0, 1_600_000.0, 1_600_000.0),
    ):
        mn, mx = exact_hermite_deriv_bounds(dy, dq, m0, m1)
        g_vals = np.array([eval_hermite_deriv(float(u), dy, dq, m0, m1) for u in u_grid])
        assert abs(mn - float(np.min(g_vals))) < 0.01
        assert abs(mx - float(np.max(g_vals))) < 0.01

    # 2. Rejects 0.000 ms (INF BPM) at midpoint even when endpoints are in [180, 2600] ms!
    doc_zero_mid = RhythmGrammarDocument(
        durationUs=5_000_000,
        l0Gauges={"ep": L0EpochGauge(epochId="ep")},
        l1Timeline=[
            L1PulseEpoch(
                id="ep",
                rangeUs=(0, 5_000_000),
                keyframes=[
                    L1BeatKeyframe(
                        qRef=0,
                        atUs=1_000_000,
                        interpToNext="pchip",
                        pinnedRightSlopeUsPerBeat=1_500_000.0,
                        pinnedNextLeftSlopeUsPerBeat=1_500_000.0,
                    ),
                    L1BeatKeyframe(qRef=2, atUs=2_000_000),
                ],
                tailBeatSpanUs=500_000,
            )
        ],
    )
    assert len(validate_ir(doc_zero_mid)) > 0

    # 3. Rejects concave-down interior max 2800 ms > 2600 ms (endpoints 1000 ms valid, delta 2200 ms valid!)
    doc_over_max = RhythmGrammarDocument(
        durationUs=8_000_000,
        l0Gauges={"ep": L0EpochGauge(epochId="ep")},
        l1Timeline=[
            L1PulseEpoch(
                id="ep",
                rangeUs=(0, 8_000_000),
                keyframes=[
                    L1BeatKeyframe(
                        qRef=0,
                        atUs=1_000_000,
                        interpToNext="pchip",
                        pinnedRightSlopeUsPerBeat=1_000_000.0,
                        pinnedNextLeftSlopeUsPerBeat=1_000_000.0,
                    ),
                    L1BeatKeyframe(qRef=2, atUs=5_400_000),
                ],
                tailBeatSpanUs=2_200_000,
            )
        ],
    )
    assert len(validate_ir(doc_over_max)) > 0

    # 4. Rejects invalid bridge span (H'(0.5) = 0 ms)
    doc_bad_bridge = RhythmGrammarDocument(
        durationUs=5_000_000,
        l0Gauges={"ep": L0EpochGauge(epochId="ep")},
        l1Timeline=[
            L1PulseEpoch(
                id="ep",
                rangeUs=(0, 5_000_000),
                keyframes=[L1BeatKeyframe(qRef=1, atUs=2_000_000)],
                tailBeatSpanUs=500_000,
                headBeatSpanUs=500_000,
                headBridgeSpan=EpochBoundaryBridgeSpan(
                    dyUs=500_000.0,
                    interp="pchip",
                    startSlopeUsPerBeat=1_500_000.0,
                    endSlopeUsPerBeat=1_500_000.0,
                ),
            )
        ],
    )
    assert len(validate_ir(doc_bad_bridge)) > 0


def test_fix1_all_407_gt_pchip_intervals_pass_with_zero_violations() -> None:
    """Fix #1: All existing ear-verified GT documents (including all 407 PCHIP intervals) pass with 0 violations."""
    if not BATCH_DIR.is_dir():
        return
    checked = 0
    for gd in sorted(BATCH_DIR.glob("*/grammar_doc.json")):
        doc = RhythmGrammarDocument.from_dict(json.loads(gd.read_text(encoding="utf-8")))
        errs = validate_ir(doc)
        assert errs == [], f"{gd.parent.name} failed validate_ir: {errs}"
        checked += 1
    assert checked >= 11


def test_fix2_physically_valid_high_curvature_cubic_splits_with_zero_drift() -> None:
    """Fix #2: Verifier's physically valid [195, 2580] ms cubic (drv/sec_sub = 3.1721 > 3.0) splits at 0 us drift."""
    ep_v = L1PulseEpoch(
        id="ep_phys_valid_b2",
        rangeUs=(0, 10_000_000),
        keyframes=[
            L1BeatKeyframe(
                qRef=0,
                atUs=1_000_000,
                interpToNext="pchip",
                pinnedRightSlopeUsPerBeat=2_580_000.0,
                pinnedNextLeftSlopeUsPerBeat=2_580_000.0,
                downbeat=True,
            ),
            L1BeatKeyframe(qRef=6, atUs=1_000_000 + 6 * 990_000),
        ],
        tailBeatSpanUs=2_580_000,
    )
    doc_v = RhythmGrammarDocument(
        durationUs=10_000_000,
        l0Gauges={"ep_phys_valid_b2": L0EpochGauge(epochId="ep_phys_valid_b2")},
        l1Timeline=[ep_v],
    )
    assert validate_ir(doc_v) == []
    beats_v = [b.atUs for b in render_grammar(doc_v).beats]

    # Site 1: _restrict_epoch_keyframes via lock_keep_span on [0, 5] (drv_a / sec_sub = 3.1721 > 3.0!)
    locked = lock_keep_span(doc_v, beats_v[0] - 5_000, beats_v[5] + 5_000, verified_layers=("beats",))
    assert isinstance(locked, RhythmGrammarDocument)
    assert validate_ir(locked) == []
    assert check_invariants(doc_v, locked)["ok"]
    assert [b.atUs for b in render_grammar(locked).beats] == beats_v

    # Site 2: _transfer_canonical_interval_interp under non-identity gauge phaseOffset=9/10!
    doc_g = RhythmGrammarDocument(
        durationUs=10_000_000,
        l0Gauges={"ep_phys_valid_b2": L0EpochGauge(epochId="ep_phys_valid_b2", phaseOffset=Rational(9, 10))},
        l1Timeline=[copy.deepcopy(ep_v)],
    )
    assert validate_ir(doc_g) == []
    ep_c, g_c = _canonicalize_epoch_to_identity_gauge(doc_g.l1Timeline[0], doc_g.gauge_for("ep_phys_valid_b2"))
    doc_gc = RhythmGrammarDocument(durationUs=10_000_000, l0Gauges={"ep_phys_valid_b2": g_c}, l1Timeline=[ep_c])
    assert validate_ir(doc_gc) == []
    assert [b.atUs for b in render_grammar(doc_g).beats] == [b.atUs for b in render_grammar(doc_gc).beats]


def test_fix3_bridge_spans_p8_shift_invariance_500_probes() -> None:
    """Fix #3 (Verifier Spec Bug #2): Integer-anchored headBridgeSpan has 0/500 P8 shift flips across 2s -> 125.5s."""
    shift_us = 123_456_789
    flips = 0
    for k in range(500):
        t_big = 2_000_000 + k * 7919
        dy = 500_000.3
        # Construct exact near-.5 us offset at alpha=0.5: H(0.5) = 0.5*dy + 0.125*(m0 - m1)
        diff_m = 8.0 * (0.5 * dy - 249_999.5 - 1.0e-8)
        m0 = 500_000.0 + 0.5 * diff_m
        m1 = 500_000.0 - 0.5 * diff_m
        doc0 = RhythmGrammarDocument(
            durationUs=t_big + 5_000_000,
            l0Gauges={"ep": L0EpochGauge(epochId="ep")},
            l1Timeline=[
                L1PulseEpoch(
                    id="ep",
                    rangeUs=(t_big - 1_000_000, t_big + 2_000_000),
                    keyframes=[L1BeatKeyframe(qRef=5, atUs=t_big)],
                    headBeatSpanUs=500_000,
                    tailBeatSpanUs=500_000,
                    headBridgeSpan=EpochBoundaryBridgeSpan(
                        dyUs=dy, interp="pchip", startSlopeUsPerBeat=m0, endSlopeUsPerBeat=m1
                    ),
                )
            ],
            l2MicroSpans=[
                L2MicroSpan(id="ms", epochId="ep", qStart=Rational(4, 1), qEnd=Rational(6, 1), divisions=[2])
            ],
        )
        r0 = render_grammar(doc0)
        doc_s = shift_ir(doc0, shift_us)
        assert isinstance(doc_s, RhythmGrammarDocument)
        rs = render_grammar(doc_s)
        if rs.microEvents[0].atUs - r0.microEvents[0].atUs != shift_us:
            flips += 1
    assert flips == 0, f"Expected 0/500 P8 shift flips on headBridgeSpan, got {flips}"


def test_fix3_mid_beat_splits_chained_resplits_non_identity_gauge_and_hold_guard() -> None:
    """Fix #3: 0 us closure & 0 MicroOverrides on mid-beat split, chained re-split, 2x gauge, and holdUs guard."""
    # 1. Synthetic steep dq=12 cubic with subdivisions + chained re-split + zero-beat middle slice
    ep_steep = L1PulseEpoch(
        id="ep_steep",
        rangeUs=(0, 12_000_000),
        keyframes=[
            L1BeatKeyframe(
                qRef=0,
                atUs=1_000_000,
                interpToNext="pchip",
                pinnedRightSlopeUsPerBeat=1_000_000.0,
                pinnedNextLeftSlopeUsPerBeat=350_000.0,
                downbeat=True,
            ),
            L1BeatKeyframe(qRef=12, atUs=8_500_000),
        ],
        headBeatSpanUs=1_000_000,
        tailBeatSpanUs=350_000,
    )
    doc = RhythmGrammarDocument(
        durationUs=12_000_000,
        l0Gauges={"ep_steep": L0EpochGauge(epochId="ep_steep", meter=MeterSpec(4, 4), downbeatModQ=0)},
        l1Timeline=[ep_steep],
        l2MicroSpans=[
            L2MicroSpan(id="ms_12", epochId="ep_steep", qStart=Rational(0, 1), qEnd=Rational(12, 1), divisions=[12])
        ],
    )
    r0 = render_grammar(doc)
    b4, b5 = r0.beats[4].atUs, r0.beats[5].atUs
    c1 = int(round(b4 + 0.35 * (b5 - b4)))
    c2 = int(round(b4 + 0.70 * (b5 - b4)))

    # First mid-beat split: 0 us drift & 0 MicroOverrides!
    d1 = lock_keep_span(doc, 0, c1, verified_layers=("beats", "micro"))
    assert isinstance(d1, RhythmGrammarDocument)
    assert check_invariants(doc, d1)["ok"]
    assert sum(len(ms.microOverrides) for ms in d1.l2MicroSpans) == 0

    # Chained re-split on right piece that ALREADY carries headBridgeSpan:
    # 0 us drift on ALL document beats & microEvents (both inside AND outside Keep locks!)
    d2 = lock_keep_span(d1, c2, doc.durationUs, verified_layers=("beats", "micro"))
    assert isinstance(d2, RhythmGrammarDocument)
    assert check_invariants(doc, d2)["ok"]
    r2 = render_grammar(d2)
    assert [b.atUs for b in r2.beats] == [b.atUs for b in r0.beats]
    assert [(m.atUs, m.kind) for m in r2.microEvents] == [(m.atUs, m.kind) for m in r0.microEvents]

    # Chained double-split isolating zero-beat middle slice [c1, c2]: 0 us drift on ALL beats & microEvents!
    d3 = lock_keep_span(d1, c1, c2, verified_layers=("beats", "micro"))
    assert isinstance(d3, RhythmGrammarDocument)
    assert check_invariants(doc, d3)["ok"]
    r3 = render_grammar(d3)
    assert [(m.atUs, m.kind) for m in r3.microEvents] == [(m.atUs, m.kind) for m in r0.microEvents]

    # 2. Non-identity L0EpochGauge (scale=2/1, phase=1/2) mid-beat split -> 0 us drift!
    doc_2x = RhythmGrammarDocument(
        durationUs=15_000_000,
        l0Gauges={
            "ep_2x": L0EpochGauge(
                epochId="ep_2x", scaleNum=2, scaleDen=1, phaseOffset=Rational(1, 2), meter=MeterSpec(4, 4), downbeatModQ=0
            )
        },
        l1Timeline=[
            L1PulseEpoch(
                id="ep_2x",
                rangeUs=(0, 15_000_000),
                keyframes=[
                    L1BeatKeyframe(
                        qRef=0,
                        atUs=1_000_000,
                        interpToNext="pchip",
                        pinnedRightSlopeUsPerBeat=2_000_000.0,
                        pinnedNextLeftSlopeUsPerBeat=900_000.0,
                        downbeat=True,
                    ),
                    L1BeatKeyframe(qRef=6, atUs=9_400_000),
                ],
                headBeatSpanUs=2_000_000,
                tailBeatSpanUs=900_000,
            )
        ],
        l2MicroSpans=[
            L2MicroSpan(id="ms_2x", epochId="ep_2x", qStart=Rational(0, 1), qEnd=Rational(13, 1), divisions=[4])
        ],
    )
    r2x = render_grammar(doc_2x)
    cut_2x = int(round(r2x.beats[5].atUs + 0.37 * (r2x.beats[6].atUs - r2x.beats[5].atUs)))
    d2x_lk = lock_keep_span(doc_2x, 0, cut_2x, verified_layers=("beats", "micro"))
    assert isinstance(d2x_lk, RhythmGrammarDocument)
    assert check_invariants(doc_2x, d2x_lk)["ok"]

    # 3. Held-beat guard: holdUs > 0 must NOT emit head/tail bridge span across held beat
    doc_hold = RhythmGrammarDocument(
        durationUs=10_000_000,
        l0Gauges={"ep_h": L0EpochGauge(epochId="ep_h")},
        l1Timeline=[
            L1PulseEpoch(
                id="ep_h",
                rangeUs=(0, 10_000_000),
                keyframes=[
                    L1BeatKeyframe(qRef=0, atUs=1_000_000, interpToNext="pchip"),
                    L1BeatKeyframe(qRef=2, atUs=2_500_000, holdUs=400_000, interpToNext="pchip"),
                    L1BeatKeyframe(qRef=5, atUs=5_200_000),
                ],
                tailBeatSpanUs=700_000,
            )
        ],
        l2MicroSpans=[
            L2MicroSpan(id="ms_h", epochId="ep_h", qStart=Rational(0, 1), qEnd=Rational(5, 1), divisions=[4])
        ],
    )
    d_hold_lk = lock_keep_span(doc_hold, 0, 3_100_000, verified_layers=("beats", "micro"))
    assert isinstance(d_hold_lk, RhythmGrammarDocument)
    assert check_invariants(doc_hold, d_hold_lk)["ok"]
    for el in d_hold_lk.l1Timeline:
        if isinstance(el, L1PulseEpoch) and el.keyframes[-1].holdUs > 0:
            assert el.tailBridgeSpan is None
        if isinstance(el, L1PulseEpoch) and el.keyframes[0].qRef == 3:
            assert el.headBridgeSpan is None

    # 4. Real GTs: c18 ep_act4 & terminal11 mid-beat splits -> 0 us drift & 0 MicroOverrides!
    if BATCH_DIR.is_dir():
        for tid, cut_us in (("c18_someone_in_the_crowd", 189_375_496), ("terminal11", 174_414_396)):
            d_gt = RhythmGrammarDocument.from_dict(json.loads((BATCH_DIR / tid / "grammar_doc.json").read_text()))
            d_lk = lock_keep_span(d_gt, 0, cut_us, verified_layers=("beats", "micro"))
            assert isinstance(d_lk, RhythmGrammarDocument)
            assert check_invariants(d_gt, d_lk)["ok"]
            assert sum(len(ms.microOverrides) for ms in d_lk.l2MicroSpans) == 0


def test_fix3_py_ts_wire_and_render_parity_on_bridged_and_high_curvature_doc() -> None:
    """Guardrail #10: Exact 0 us Python <-> TypeScript render parity on bridged & >3*sec_sub PCHIP doc."""
    if not (ENSOMI_ROOT / "src" / "grammar" / "index.ts").is_file():
        return
    ep = L1PulseEpoch(
        id="ep_parity",
        rangeUs=(0, 10_000_000),
        keyframes=[
            L1BeatKeyframe(
                qRef=1,
                atUs=2_500_000,
                interpToNext="pchip",
                pinnedRightSlopeUsPerBeat=2_580_000.0,
                pinnedNextLeftSlopeUsPerBeat=2_580_000.0,
            ),
            L1BeatKeyframe(qRef=7, atUs=2_500_000 + 6 * 990_000),
        ],
        headBeatSpanUs=600_000,
        tailBeatSpanUs=500_000,
        headBridgeSpan=EpochBoundaryBridgeSpan(
            dyUs=600_000.4, interp="pchip", startSlopeUsPerBeat=750_000.0, endSlopeUsPerBeat=450_000.0
        ),
        tailBridgeSpan=EpochBoundaryBridgeSpan(
            dyUs=500_000.6, interp="pchip", startSlopeUsPerBeat=620_000.0, endSlopeUsPerBeat=390_000.0
        ),
    )
    doc = RhythmGrammarDocument(
        durationUs=10_000_000,
        l0Gauges={"ep_parity": L0EpochGauge(epochId="ep_parity")},
        l1Timeline=[ep],
        l2MicroSpans=[
            L2MicroSpan(id="ms_p", epochId="ep_parity", qStart=Rational(0, 1), qEnd=Rational(8, 1), divisions=[6])
        ],
    )
    assert validate_ir(doc) == []
    py_r = render_grammar(doc)
    js_code = (
        'import { normalizeGrammarDocument, validateGrammarDocumentWire, renderGrammarDocument } from "./src/grammar/index.ts";'
        "const raw = JSON.parse(process.argv[1]);"
        "const doc = normalizeGrammarDocument(raw);"
        "const errs = validateGrammarDocumentWire(doc);"
        "const r = renderGrammarDocument(doc);"
        "console.log(JSON.stringify({ errs, beats: r.beats.map(b=>b.atUs), micro: r.microEvents.map(m=>[m.atUs, m.kind]) }));"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_code, json.dumps(doc.to_dict())],
        cwd=str(ENSOMI_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    ts_r = json.loads(proc.stdout)
    assert ts_r["errs"] == []
    assert ts_r["beats"] == [b.atUs for b in py_r.beats]
    assert [tuple(x) for x in ts_r["micro"]] == [(m.atUs, m.kind) for m in py_r.microEvents]


def test_m1b_hermite_v1_knot_budget_extreme_3x_and_short_dq1_regularization() -> None:
    """Part 2: Verifier Check B (K>=3 for >=2x, K>=4 for >=3x) & Caveat #5 (no 50 ms collapse on dq=1)."""
    # 1. Knot budget enforces K>=3 for >=2x and K>=4 for >=3x
    assert choose_rubato_knot_count(20, 2.0, "short_bend") >= 3
    assert choose_rubato_knot_count(20, 3.0, "short_bend") >= 4
    assert choose_rubato_knot_count(32, 3.5, "long_ramp") >= 4

    # 2. Extreme 3.5x lin_bpm ramp (60 -> 210 BPM over 32 beats) fits with < 10 ms MAE and 0 validator errors!
    n_b = 32
    qs = np.arange(0, n_b + 1, dtype=np.float64)
    bpms = np.linspace(60.0, 210.0, n_b + 1)
    # Exact analytical integral of 60 / B(q) where B(q) linear from 60 to 210
    r = math.log(210.0 / 60.0)
    t_s = np.array([1.0 + (n_b * 60.0 / 150.0) * math.log((60.0 + 150.0 * (q / n_b)) / 60.0) for q in qs])
    k_cnt = choose_rubato_knot_count(n_b, 3.5, "long_ramp")
    assert k_cnt >= 4
    q_k = np.round(np.linspace(0, n_b, k_cnt))
    t_k_us = np.interp(q_k, qs, t_s) * 1_000_000.0
    m_right, m_left_next = fit_hermite_v1_slopes_ls(q_k, t_k_us, qs, t_s * 1_000_000.0)
    kfs = [
        L1BeatKeyframe(
            qRef=int(q_k[i]),
            atUs=int(round(t_k_us[i])),
            interpToNext="pchip" if i < k_cnt - 1 else "linear",
            pinnedRightSlopeUsPerBeat=float(m_right[i]) if i < k_cnt - 1 else None,
            pinnedNextLeftSlopeUsPerBeat=float(m_left_next[i]) if i < k_cnt - 1 else None,
        )
        for i in range(k_cnt)
    ]
    doc_35x = RhythmGrammarDocument(
        durationUs=int(math.ceil((t_s[-1] + 2.0) * 1e6)),
        l0Gauges={"ep": L0EpochGauge(epochId="ep")},
        l1Timeline=[L1PulseEpoch(id="ep", rangeUs=(0, int(math.ceil((t_s[-1] + 2.0) * 1e6))), keyframes=kfs, tailBeatSpanUs=300_000)],
    )
    assert validate_ir(doc_35x) == []
    pred_s = eval_keyframes_beat_times_s(kfs)
    mae_ms = float(np.mean(np.abs(pred_s - t_s)) * 1000.0)
    assert mae_ms < 10.0, f"Expected <10 ms MAE on 3.5x lin_bpm ramp, got {mae_ms:.2f} ms"

    # 3. Short dq=1 Regime D span (underdetermined A): regularized toward m_prior, NEVER collapses to 50 ms floor!
    q_short = np.array([0.0, 1.0, 2.0, 3.0])
    t_short_us = np.array([1_000_000.0, 1_800_000.0, 2_450_000.0, 2_980_000.0])
    mr_s, ml_s = fit_hermite_v1_slopes_ls(q_short, t_short_us, q_short, t_short_us)
    assert np.all(mr_s >= MIN_UNFOLDED_PERIOD_US) and np.all(mr_s <= MAX_UNFOLDED_PERIOD_US)
    assert np.all(ml_s >= MIN_UNFOLDED_PERIOD_US) and np.all(ml_s <= MAX_UNFOLDED_PERIOD_US)

    # 4. Guardrail #6 uneven HITL pin asymmetry guard ([0, 10, 63] 5.3:1 ratio): no blow-up!
    q_asym = np.array([0.0, 10.0, 63.0])
    t_asym_us = np.array([0.0, 9_000_000.0, 35_500_000.0])  # slow 900ms intro + steady 500ms main
    m_auto = auto_log_p_hermite_slopes(q_asym, t_asym_us)
    assert 400_000.0 <= m_auto[-1] <= 750_000.0, f"Asymmetric right slope blew up: {m_auto}"


def test_m1b_hermite_v1_regimes_a_b_c_d_and_polish_sigma_pcenter() -> None:
    """Part 2: Regimes A/B/C/D propose valid M1b_hermite_v1 (no quad_ramp) via DBN, & polish reads sigma_pcenter + pins."""
    dbn = UnifiedSwitchingDBN()

    # Regime B: Breathing arch (100 -> 132 -> 98 BPM over ~10 s, non-monotonic!)
    p_arch = [0.60 - 0.145 * math.sin(math.pi * i / 18.0) for i in range(18)]
    t_arch = [0.6]
    for p in p_arch:
        t_arch.append(t_arch[-1] + p)
    dur_arch_us = int(round((t_arch[-1] + 0.8) * 1e6))
    phi_arch = _make_phi(t_arch[-1] + 1.0, t_arch)
    blank_arch = RhythmGrammarDocument(durationUs=dur_arch_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_arch_us))])
    off_b = dbn.solve(blank_arch, phi_arch, ActiveKernelDoors(scopeUs=(0, dur_arch_us)), top_k=1)[0]
    assert validate_ir(off_b.document) == []
    eps_b = [el for el in off_b.document.l1Timeline if isinstance(el, L1PulseEpoch)]
    assert eps_b and all(kf.interpToNext != "quad_ramp" for kf in eps_b[0].keyframes)
    assert any(kf.interpToNext == "pchip" and kf.pinnedRightSlopeUsPerBeat is not None for kf in eps_b[0].keyframes[:-1])

    # Regime D: Short transitional bend (2.8 s, 6 beats, 95 -> 145 BPM)
    p_short = np.linspace(0.63, 0.41, 6)
    t_short = [0.4]
    for p in p_short:
        t_short.append(t_short[-1] + float(p))
    dur_short_us = int(round((t_short[-1] + 0.5) * 1e6))
    phi_short = _make_phi(t_short[-1] + 0.6, t_short)
    blank_short = RhythmGrammarDocument(durationUs=dur_short_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_short_us))])
    off_d = dbn.solve(blank_short, phi_short, ActiveKernelDoors(scopeUs=(0, dur_short_us)), top_k=1)[0]
    assert validate_ir(off_d.document) == []
    eps_d = [el for el in off_d.document.l1Timeline if isinstance(el, L1PulseEpoch)]
    assert eps_d and any(kf.interpToNext == "pchip" and kf.pinnedRightSlopeUsPerBeat is not None for kf in eps_d[0].keyframes[:-1])

    # Regime C: Live-band mild drift (~1.06x wander over 16 beats) vs steady clock (2 linear keyframes!)
    p_drift = [0.50 * (1.0 + 0.032 * math.sin(2.0 * math.pi * i / 16.0)) for i in range(16)]
    t_drift = [0.5]
    for p in p_drift:
        t_drift.append(t_drift[-1] + p)
    kfs_c = compress_beats_hermite_v1(np.round(np.asarray(t_drift) * 1e6).astype(np.int64), {})
    assert any(kf.interpToNext == "pchip" and kf.pinnedRightSlopeUsPerBeat is not None for kf in kfs_c[:-1])

    t_steady = [0.5 + 0.5 * i for i in range(17)]
    kfs_steady = compress_beats_hermite_v1(np.round(np.asarray(t_steady) * 1e6).astype(np.int64), {})
    assert len(kfs_steady) == 2 and kfs_steady[0].interpToNext == "linear"

    # Polish Mode 2 HITL: ALL knots FreePin-locked on a 12-beat accelerando -> polish optimizes slopes at 0 us pin drift!
    n_acc = 12
    t_acc = [0.5]
    for i in range(n_acc):
        t_acc.append(t_acc[-1] + (0.72 - 0.03 * i))
    dur_acc_us = int(round((t_acc[-1] + 1.0) * 1e6))
    phi_acc = _make_phi(t_acc[-1] + 1.0, t_acc, sigma_pcenter_s=0.016)
    p0_us = int(round(t_acc[0] * 1e6))
    p1_us = int(round(t_acc[-1] * 1e6))
    mean_p = float(p1_us - p0_us) / float(n_acc)
    doc_pin = RhythmGrammarDocument(
        durationUs=dur_acc_us,
        l0Gauges={"ep": L0EpochGauge(epochId="ep")},
        l1Timeline=[
            L1PulseEpoch(
                id="ep",
                rangeUs=(0, dur_acc_us),
                keyframes=[
                    L1BeatKeyframe(
                        qRef=0,
                        atUs=p0_us,
                        interpToNext="pchip",
                        pinnedRightSlopeUsPerBeat=mean_p,
                        pinnedNextLeftSlopeUsPerBeat=mean_p,
                        pinnedBeatId="fp_0",
                        lockKind="free_pin",
                        downbeat=True,
                    ),
                    L1BeatKeyframe(qRef=n_acc, atUs=p1_us, pinnedBeatId="fp_1", lockKind="free_pin"),
                ],
                tailBeatSpanUs=int(round(mean_p)),
            )
        ],
        l3HardLocks=L3HardLocks(
            freePins=[FreePinLock(beatId="fp_0", atUs=p0_us), FreePinLock(beatId="fp_1", atUs=p1_us)],
            unbeatLocks=[UnbeatLock(unbeatId="ub_0", atUs=p0_us + 250_000, hardRadiusUs=30_000)],
        ),
    )
    assert validate_ir(doc_pin) == []
    before_beats = np.array([b.atUs for b in render_grammar(doc_pin).beats], dtype=np.float64) * 1e-6
    gt_arr = np.asarray(t_acc, dtype=np.float64)
    mae_before_ms = float(np.mean(np.abs(before_beats - gt_arr)) * 1000.0)

    obj = L3PhysObjective()
    pol_doc, _pol_sc = polish_proposal_document(doc_pin, phi_acc, obj, (0, dur_acc_us))
    assert validate_ir(pol_doc) == []
    assert check_invariants(doc_pin, pol_doc)["ok"]
    after_beats = np.array([b.atUs for b in render_grammar(pol_doc).beats], dtype=np.float64) * 1e-6
    mae_after_ms = float(np.mean(np.abs(after_beats - gt_arr)) * 1000.0)
    assert mae_after_ms < mae_before_ms * 0.5, f"Slope polish failed to improve pinned rubato: {mae_before_ms:.1f} -> {mae_after_ms:.1f} ms"


def test_b2_chained_mid_beat_keep_locks_preserve_all_document_micro_events() -> None:
    """B2 regression: chained mid-beat lock_keep_span & 2x/3_2 leading micros preserve ALL document microEvents (0 deleted, 0 phantom)."""
    # 1. Non-identity 2x phase=1/2 (leading micros before beat q=1) AND 3/2 phase=1/3 in BOTH chained directions!
    for s_num, s_den, phi, dy, m0, m1 in (
        (2, 1, Rational(1, 2), 9_000_000, 2_200_000.0, 850_000.0),
        (3, 2, Rational(1, 3), 6_600_000, 1_600_000.0, 600_000.0),
    ):
        dur = 16_000_000
        doc = RhythmGrammarDocument(
            durationUs=dur,
            l0Gauges={"ep": L0EpochGauge(epochId="ep", scaleNum=s_num, scaleDen=s_den, phaseOffset=phi, meter=MeterSpec(4, 4), downbeatModQ=0)},
            l1Timeline=[
                L1PulseEpoch(
                    id="ep",
                    rangeUs=(0, dur),
                    keyframes=[
                        L1BeatKeyframe(
                            qRef=0, atUs=1_000_000, interpToNext="pchip",
                            pinnedRightSlopeUsPerBeat=m0, pinnedNextLeftSlopeUsPerBeat=m1, downbeat=True,
                        ),
                        L1BeatKeyframe(qRef=6, atUs=1_000_000 + dy),
                    ],
                    headBeatSpanUs=int(round(m0)),
                    tailBeatSpanUs=int(round(m1)),
                )
            ],
            l2MicroSpans=[L2MicroSpan(id="ms", epochId="ep", qStart=Rational(0, 1), qEnd=Rational(13, 1), divisions=[12])],
        )
        r0 = render_grammar(doc)
        ref_beats = [b.atUs for b in r0.beats]
        ref_micro = [(m.atUs, m.kind) for m in r0.microEvents]

        # Leading micro preservation when locking starting right before beat 0!
        d_lead = lock_keep_span(doc, ref_beats[0] - 5_000, ref_beats[-2] + 5_000, verified_layers=("beats", "micro"))
        assert isinstance(d_lead, RhythmGrammarDocument)
        assert validate_ir(d_lead) == []
        r_lead = render_grammar(d_lead)
        assert [b.atUs for b in r_lead.beats] == ref_beats
        assert [(m.atUs, m.kind) for m in r_lead.microEvents] == ref_micro

        b3, b4 = ref_beats[3], ref_beats[4]
        t25 = int(round(b3 + 0.25 * (b4 - b3)))
        t50 = int(round(b3 + 0.50 * (b4 - b3)))
        t75 = int(round(b3 + 0.75 * (b4 - b3)))

        # Direction A: [0, t50] -> [t75, dur] (unlocked gap [t50+1, t75-1] inside headBridgeSpan!)
        d1 = lock_keep_span(doc, 0, t50, verified_layers=("beats", "micro"))
        assert isinstance(d1, RhythmGrammarDocument)
        d2a = lock_keep_span(d1, t75, dur, verified_layers=("beats", "micro"))
        assert isinstance(d2a, RhythmGrammarDocument)
        assert validate_ir(d2a) == []
        r2a = render_grammar(d2a)
        assert [b.atUs for b in r2a.beats] == ref_beats
        assert [(m.atUs, m.kind) for m in r2a.microEvents] == ref_micro

        # Direction B: [t50, dur] -> [0, t25] (unlocked gap [t25+1, t50-1] inside tailBridgeSpan!)
        d1b = lock_keep_span(doc, t50, dur, verified_layers=("beats", "micro"))
        assert isinstance(d1b, RhythmGrammarDocument)
        d2b = lock_keep_span(d1b, 0, t25, verified_layers=("beats", "micro"))
        assert isinstance(d2b, RhythmGrammarDocument)
        assert validate_ir(d2b) == []
        r2b = render_grammar(d2b)
        assert [b.atUs for b in r2b.beats] == ref_beats
        assert [(m.atUs, m.kind) for m in r2b.microEvents] == ref_micro

        # Chained zero-beat slice strictly inside already-bridged right epoch: [0, t50] -> [t60, t80]
        t60 = int(round(b3 + 0.60 * (b4 - b3)))
        t80 = int(round(b3 + 0.80 * (b4 - b3)))
        d2z = lock_keep_span(d1, t60, t80, verified_layers=("beats", "micro"))
        assert isinstance(d2z, RhythmGrammarDocument)
        assert validate_ir(d2z) == []
        r2z = render_grammar(d2z)
        assert [b.atUs for b in r2z.beats] == ref_beats
        assert [(m.atUs, m.kind) for m in r2z.microEvents] == ref_micro

    # 2. Real GT chained splits on c18 & terminal11 (BOTH directions!)
    if BATCH_DIR.is_dir():
        for tid, ep_substr in (("c18_someone_in_the_crowd", "act4"), ("terminal11", "rit")):
            d_gt = RhythmGrammarDocument.from_dict(json.loads((BATCH_DIR / tid / "grammar_doc.json").read_text()))
            r0 = render_grammar(d_gt)
            ep_beats = [i for i, b in enumerate(r0.beats) if ep_substr in b.epochId.lower()]
            bi = ep_beats[min(3, len(ep_beats) - 3)]
            blo, bhi = r0.beats[bi].atUs, r0.beats[bi + 1].atUs
            t25 = int(round(blo + 0.25 * (bhi - blo)))
            t50 = int(round(blo + 0.50 * (bhi - blo)))
            t75 = int(round(blo + 0.75 * (bhi - blo)))
            ref_b = [b.atUs for b in r0.beats]
            ref_m = [(m.atUs, m.kind) for m in r0.microEvents]

            da1 = lock_keep_span(d_gt, 0, t50, verified_layers=("beats", "micro"))
            assert isinstance(da1, RhythmGrammarDocument)
            da2 = lock_keep_span(da1, t75, d_gt.durationUs, verified_layers=("beats", "micro"))
            assert isinstance(da2, RhythmGrammarDocument)
            assert validate_ir(da2) == []
            ra2 = render_grammar(da2)
            assert [b.atUs for b in ra2.beats] == ref_b
            assert [(m.atUs, m.kind) for m in ra2.microEvents] == ref_m

            db1 = lock_keep_span(d_gt, t50, d_gt.durationUs, verified_layers=("beats", "micro"))
            assert isinstance(db1, RhythmGrammarDocument)
            db2 = lock_keep_span(db1, 0, t25, verified_layers=("beats", "micro"))
            assert isinstance(db2, RhythmGrammarDocument)
            assert validate_ir(db2) == []
            rb2 = render_grammar(db2)
            assert [b.atUs for b in rb2.beats] == ref_b
            assert [(m.atUs, m.kind) for m in rb2.microEvents] == ref_m


def test_b3_hold_us_pchip_splits_emit_zero_phantom_micro_events() -> None:
    """B3 regression: splitting inside or after a held PCHIP beat (holdUs > 0) emits 0 phantom micro events in both directions."""
    for end_us, m0_h, m1_h, check_right_keep in (
        (6_000_000, 850_000.0, 420_000.0, False),
        (6_000_128, 850_317.0, 420_173.0, True),
    ):
        doc_hold = RhythmGrammarDocument(
            durationUs=12_000_000,
            l0Gauges={"ep_h": L0EpochGauge(epochId="ep_h", meter=MeterSpec(4, 4), downbeatModQ=0)},
            l1Timeline=[
                L1PulseEpoch(
                    id="ep_h",
                    rangeUs=(0, 12_000_000),
                    keyframes=[
                        L1BeatKeyframe(
                            qRef=0, atUs=1_000_000, interpToNext="pchip",
                            pinnedRightSlopeUsPerBeat=900_000.0, pinnedNextLeftSlopeUsPerBeat=500_000.0, downbeat=True,
                        ),
                        L1BeatKeyframe(
                            qRef=3, atUs=3_100_000, holdUs=350_000, interpToNext="pchip",
                            pinnedRightSlopeUsPerBeat=m0_h, pinnedNextLeftSlopeUsPerBeat=m1_h,
                        ),
                        L1BeatKeyframe(qRef=7, atUs=end_us),
                    ],
                    tailBeatSpanUs=420_000,
                )
            ],
            l2MicroSpans=[L2MicroSpan(id="ms_h", epochId="ep_h", qStart=Rational(0, 1), qEnd=Rational(7, 1), divisions=[4])],
        )
        rh0 = render_grammar(doc_hold)
        ref_micro = [(m.atUs, m.kind) for m in rh0.microEvents]
        b2, b3, b4 = rh0.beats[2].atUs, rh0.beats[3].atUs, rh0.beats[4].atUs
        cuts = (
            b3 + 150_000,
            int(round(b3 + 350_000 + 0.5 * (b4 - (b3 + 350_000)))),
            int(round(0.5 * (b2 + b3))),
        )
        for hcut in cuts:
            dl = lock_keep_span(doc_hold, 0, hcut, verified_layers=("beats", "micro"))
            assert isinstance(dl, RhythmGrammarDocument)
            assert validate_ir(dl) == []
            rl = render_grammar(dl)
            assert [(m.atUs, m.kind) for m in rl.microEvents] == ref_micro

            if check_right_keep:
                dr = lock_keep_span(doc_hold, hcut, doc_hold.durationUs, verified_layers=("beats", "micro"))
                assert isinstance(dr, RhythmGrammarDocument)
                assert validate_ir(dr) == []
                rr = render_grammar(dr)
                assert [b.atUs for b in rr.beats] == [b.atUs for b in rh0.beats]
                assert [(m.atUs, m.kind) for m in rr.microEvents] == ref_micro


def test_b4_hermite_v1_compression_residual_cap_and_pin_invariance() -> None:
    """Residual-capped (<= 3.0 ms) M1b_hermite_v1 compression preserves interior pins at 0 us without linear collapse."""
    p_drift = [0.50 * (1.0 + 0.14 * math.sin(2.0 * math.pi * i / 20.0)) for i in range(20)]
    t_drift = [0.5]
    for p in p_drift:
        t_drift.append(t_drift[-1] + p)
    eb_us = np.round(np.asarray(t_drift) * 1e6).astype(np.int64)
    pin_us = int(eb_us[7])
    kfs = compress_beats_hermite_v1(eb_us, {pin_us: ("fp_7", "free_pin")}, max_dev_us=3000.0)
    assert 3 <= len(kfs) <= 12
    assert any(kf.atUs == pin_us and kf.pinnedBeatId == "fp_7" for kf in kfs)
    eval_us = eval_keyframes_beat_times_s(kfs) * 1e6
    assert float(np.max(np.abs(eval_us - eb_us))) <= 3000.0
    assert int(round(float(eval_us[7]))) == pin_us and abs(float(eval_us[7]) - float(pin_us)) < 1e-6


def test_nb1_zero_beat_carrier_rekeep_3rd_split_and_mixed_layers() -> None:
    """NB1 regression: 2-step Keep on b01/take_rishu & 3rd-split/mixed-layer Keep on 0-beat carriers never crash or add phantom beats."""
    # 1. Ordinary 2-step HITL Keep on real GTs b01 & take_rishu (Keep mid-8s -> Keep right-to-end / full-song / beats-only)
    if BATCH_DIR.is_dir():
        for tid in ("b01", "take_rishu"):
            d0 = RhythmGrammarDocument.from_dict(json.loads((BATCH_DIR / tid / "grammar_doc.json").read_text()))
            r0 = render_grammar(d0)
            mid_us = int(d0.durationUs) // 2
            k_lo, k_hi = max(0, mid_us - 4_000_000), min(int(d0.durationUs), mid_us + 4_000_000)
            d1 = lock_keep_span(d0, k_lo, k_hi, verified_layers=("beats", "micro"))
            assert isinstance(d1, RhythmGrammarDocument)

            for s2_lo, s2_hi, s2_layers in (
                (k_hi, d0.durationUs, ("beats", "micro")),
                (0, d0.durationUs, ("beats", "micro")),
                (k_hi, d0.durationUs, ("beats",)),
            ):
                d2 = lock_keep_span(d1, s2_lo, s2_hi, verified_layers=s2_layers)
                assert isinstance(d2, RhythmGrammarDocument)
                assert validate_ir(d2) == []
                r2 = render_grammar(d2)
                assert [b.atUs for b in r2.beats] == [b.atUs for b in r0.beats]
                assert [(m.atUs, m.kind) for m in r2.microEvents] == [(m.atUs, m.kind) for m in r0.microEvents]
                assert r2.breakRangesUs == r0.breakRangesUs

        # 2. 3rd-split on unlocked carrier of c18 & terminal11 (full, mid-covering, right-half excluding mid_us, beats-only)
        for tid, ep_substr in (("c18_someone_in_the_crowd", "act4"), ("terminal11", "rit")):
            d0 = RhythmGrammarDocument.from_dict(json.loads((BATCH_DIR / tid / "grammar_doc.json").read_text()))
            r0 = render_grammar(d0)
            ep_beats = [i for i, b in enumerate(r0.beats) if ep_substr in b.epochId.lower()]
            bi = ep_beats[min(3, len(ep_beats) - 3)]
            blo, bhi = r0.beats[bi].atUs, r0.beats[bi + 1].atUs
            t50 = int(round(blo + 0.50 * (bhi - blo)))
            t75 = int(round(blo + 0.75 * (bhi - blo)))
            d1 = lock_keep_span(d0, 0, t50, verified_layers=("beats", "micro"))
            assert isinstance(d1, RhythmGrammarDocument)
            d2 = lock_keep_span(d1, t75, d0.durationUs, verified_layers=("beats", "micro"))
            assert isinstance(d2, RhythmGrammarDocument)

            carrier = next(
                el
                for el in d2.l1Timeline
                if isinstance(el, L1PulseEpoch) and el.lockedByKeepSpanId is None and t50 <= el.rangeUs[0] <= t75
            )
            c_lo, c_hi = carrier.rangeUs
            c_mid = (c_lo + c_hi) // 2
            for w_lo, w_hi, w_layers in (
                (c_lo, c_hi, ("beats", "micro")),
                (c_lo, c_hi, ("beats",)),
                (c_lo + (c_hi - c_lo) // 4, c_hi - (c_hi - c_lo) // 4, ("beats", "micro")),
                (c_mid + 5_000, c_hi, ("beats", "micro")),
            ):
                if w_lo >= w_hi:
                    continue
                d3 = lock_keep_span(d2, w_lo, w_hi, verified_layers=w_layers)
                assert isinstance(d3, RhythmGrammarDocument)
                assert validate_ir(d3) == []
                r3 = render_grammar(d3)
                assert [b.atUs for b in r3.beats] == [b.atUs for b in r0.beats]
                assert [(m.atUs, m.kind) for m in r3.microEvents] == [(m.atUs, m.kind) for m in r0.microEvents]

    # 3. Mixed-layer ("beats",) Keep partially overlapping a LOCKED ("beats", "micro") zero-beat carrier
    doc_w = RhythmGrammarDocument(
        durationUs=12_000_000,
        l0Gauges={"ep": L0EpochGauge(epochId="ep")},
        l1Timeline=[
            L1PulseEpoch(
                id="ep",
                rangeUs=(0, 12_000_000),
                keyframes=[L1BeatKeyframe(qRef=0, atUs=1_000_000), L1BeatKeyframe(qRef=4, atUs=11_000_000)],
                headBeatSpanUs=2_500_000,
                tailBeatSpanUs=2_500_000,
            )
        ],
        l2MicroSpans=[L2MicroSpan(id="ms", epochId="ep", qStart=Rational(0, 1), qEnd=Rational(4, 1), divisions=[12])],
    )
    rw0 = render_grammar(doc_w)
    dw1 = lock_keep_span(doc_w, 3_600_000, 5_800_000, verified_layers=("beats", "micro"))
    assert isinstance(dw1, RhythmGrammarDocument)
    dw2 = lock_keep_span(dw1, 4_755_000, 6_500_000, verified_layers=("beats",))
    assert isinstance(dw2, RhythmGrammarDocument)
    assert validate_ir(dw2) == []
    rw2 = render_grammar(dw2)
    assert [b.atUs for b in rw2.beats] == [b.atUs for b in rw0.beats]
    assert [(m.atUs, m.kind) for m in rw2.microEvents] == [(m.atUs, m.kind) for m in rw0.microEvents]


def test_nb2_prime_carrier_phase_avoids_div32_div64_div101_collisions() -> None:
    """NB2 regression: zero-beat carriers pick prime phase (50/101 -> 51/103), avoiding div=[32]/[64]/[101] collisions."""
    for div in (32, 64, 101):
        doc = RhythmGrammarDocument(
            durationUs=10_000_000,
            l0Gauges={"ep": L0EpochGauge(epochId="ep")},
            l1Timeline=[
                L1PulseEpoch(
                    id="ep",
                    rangeUs=(0, 10_000_000),
                    keyframes=[L1BeatKeyframe(qRef=0, atUs=0), L1BeatKeyframe(qRef=8, atUs=8_000_000)],
                    tailBeatSpanUs=1_000_000,
                )
            ],
            l2MicroSpans=[L2MicroSpan(id=f"ms_{div}", epochId="ep", qStart=Rational(0, 1), qEnd=Rational(8, 1), divisions=[div])],
        )
        r0 = render_grammar(doc)
        ref_b = [b.atUs for b in r0.beats]
        ref_m = [(m.atUs, m.kind) for m in r0.microEvents]

        # Direct locked zero-beat slice [4_550_000, 4_900_000]
        d_dir = lock_keep_span(doc, 4_550_000, 4_900_000, verified_layers=("beats", "micro"))
        assert isinstance(d_dir, RhythmGrammarDocument)
        assert validate_ir(d_dir) == []
        r_dir = render_grammar(d_dir)
        assert [b.atUs for b in r_dir.beats] == ref_b
        assert [(m.atUs, m.kind) for m in r_dir.microEvents] == ref_m
        assert all(g.phaseOffset.den != 32 for g in d_dir.l0Gauges.values())

        # Chained unlocked gap [0, 4_550_000] -> [4_900_000, 10_000_000]
        d_c1 = lock_keep_span(doc, 0, 4_550_000, verified_layers=("beats", "micro"))
        assert isinstance(d_c1, RhythmGrammarDocument)
        d_c2 = lock_keep_span(d_c1, 4_900_000, 10_000_000, verified_layers=("beats", "micro"))
        assert isinstance(d_c2, RhythmGrammarDocument)
        assert validate_ir(d_c2) == []
        r_c2 = render_grammar(d_c2)
        assert [b.atUs for b in r_c2.beats] == ref_b
        assert [(m.atUs, m.kind) for m in r_c2.microEvents] == ref_m


def test_nb3_slow_23bpm_wide_zero_beat_carrier_splits_without_phantom_beats_or_breaks() -> None:
    """NB3 regression: 23.08 BPM (2.60 s = MAX_UNFOLDED_PERIOD_US) 2.59 s zero-beat slice has 0 phantom beats, 0 breaks, & TS parity."""
    for div in (2, 12, 48):
        doc = RhythmGrammarDocument(
            durationUs=14_000_000,
            l0Gauges={"ep": L0EpochGauge(epochId="ep")},
            l1Timeline=[
                L1PulseEpoch(
                    id="ep",
                    rangeUs=(0, 14_000_000),
                    keyframes=[L1BeatKeyframe(qRef=0, atUs=1_000_000), L1BeatKeyframe(qRef=4, atUs=11_400_000)],
                    headBeatSpanUs=2_600_000,
                    tailBeatSpanUs=2_600_000,
                )
            ],
            l2MicroSpans=[L2MicroSpan(id=f"ms_{div}", epochId="ep", qStart=Rational(0, 1), qEnd=Rational(4, 1), divisions=[div])],
        )
        assert validate_ir(doc) == []
        r0 = render_grammar(doc)
        assert len(r0.beats) == 5

        d_lk = lock_keep_span(doc, 3_605_000, 6_195_000, verified_layers=("beats", "micro"))
        assert isinstance(d_lk, RhythmGrammarDocument)
        assert validate_ir(d_lk) == []
        r_lk = render_grammar(d_lk)
        assert [b.atUs for b in r_lk.beats] == [b.atUs for b in r0.beats]
        assert [(m.atUs, m.kind) for m in r_lk.microEvents] == [(m.atUs, m.kind) for m in r0.microEvents]
        assert r_lk.breakRangesUs == r0.breakRangesUs

        # Also chained unlocked 2.59 s gap ([0, 3_605_000] -> [6_195_000, 14_000_000]) + 3rd-split!
        d_u1 = lock_keep_span(doc, 0, 3_605_000, verified_layers=("beats", "micro"))
        assert isinstance(d_u1, RhythmGrammarDocument)
        d_u2 = lock_keep_span(d_u1, 6_195_000, 14_000_000, verified_layers=("beats", "micro"))
        assert isinstance(d_u2, RhythmGrammarDocument)
        assert validate_ir(d_u2) == []
        r_u2 = render_grammar(d_u2)
        assert [b.atUs for b in r_u2.beats] == [b.atUs for b in r0.beats]
        assert [(m.atUs, m.kind) for m in r_u2.microEvents] == [(m.atUs, m.kind) for m in r0.microEvents]
        assert r_u2.breakRangesUs == r0.breakRangesUs

        if div == 12 and (ENSOMI_ROOT / "src" / "grammar" / "index.ts").is_file():
            js_code = (
                'import { normalizeGrammarDocument, validateGrammarDocumentWire, renderGrammarDocument } from "./src/grammar/index.ts";'
                "const doc = normalizeGrammarDocument(JSON.parse(process.argv[1]));"
                "const errs = validateGrammarDocumentWire(doc);"
                "const r = renderGrammarDocument(doc);"
                "console.log(JSON.stringify({ errs, beats: r.beats.map(b=>b.atUs), micro: r.microEvents.map(m=>[m.atUs, m.kind]) }));"
            )
            proc = subprocess.run(
                ["node", "--input-type=module", "-e", js_code, json.dumps(d_lk.to_dict())],
                cwd=str(ENSOMI_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            ts_r = json.loads(proc.stdout)
            assert ts_r["errs"] == []
            assert ts_r["beats"] == [b.atUs for b in r_lk.beats]
            assert [tuple(x) for x in ts_r["micro"]] == [(m.atUs, m.kind) for m in r_lk.microEvents]
