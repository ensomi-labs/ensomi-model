# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Production unit & regression suite for the Hybrid Path 1 + Path 2 L1 Core (`DecoupledL1EBM` + `UnifiedSwitchingDBN`)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from ensomi_model.rhythm_v2.contracts import PhiEvidence, SolverV2Config
from ensomi_model.rhythm_v2.intent import StatelessIntentCompiler
from ensomi_model.rhythm_v2.ir import (
    MIN_UNFOLDED_PERIOD_US,
    ActiveKernelDoors,
    FreePinLock,
    L0EpochGauge,
    L1BeatKeyframe,
    L1BreakSpan,
    L1PulseEpoch,
    L2MicroSpan,
    L3HardLocks,
    L3KeepLock,
    MeterSpec,
    Rational,
    RhythmGrammarDocument,
    UnbeatLock,
    render_grammar,
    validate_ir,
)
from ensomi_model.rhythm_v2.neural_phi import (
    NeuralPhiConfig,
    NeuralPhiExtractorV1,
    PhiThetaModelConfig,
    PhiThetaNet,
    export_phi_theta_onnx,
)
from ensomi_model.rhythm_v2.objective import (
    DEFAULT_L1_EBM_WEIGHTS,
    FEATURE_NAMES,
    DecoupledL1EBM,
    L3PhysObjective,
    decompose_l3_features,
)
from ensomi_model.rhythm_v2.solver import (
    CompositionalSolverV2,
    UnifiedSwitchingDBN,
    build_candidate_clock_lattice,
)
from ensomi_model.rhythm_v2.solver.rubato_fit import (
    compress_beats_hermite_v1,
    eval_keyframes_beat_times_s,
)

V03_ONNX = Path("/Users/l/ensomi/ensomi-model/artifacts/rhythm-v2-phase-b-v03-20261216/phi_theta_v03.onnx")
V041_ONNX = Path("/Users/l/ensomi/ensomi-model/artifacts/rhythm-v2-phase-b-v041-20261216/phi_theta_v041.onnx")


def _make_phi(
    dur_s: float,
    beat_times_s: list[float],
    *,
    sigma_s: float = 0.011,
    active_val: float | None = None,
    periodic_ssm_period_s: float = 2.0,
) -> PhiEvidence:
    t2 = np.arange(int(round(dur_s * 200.0)) + 1, dtype=np.float64) / 200.0
    t4 = np.arange(int(round(dur_s * 400.0)) + 1, dtype=np.float64) / 400.0
    t5 = np.arange(int(round(dur_s * 50.0)) + 1, dtype=np.float64) / 50.0
    pa = np.full(t2.shape, 0.04 if beat_times_s else 0.0, dtype=np.float32)
    ah = np.full(t2.shape, 0.02 if beat_times_s else 0.0, dtype=np.float32)
    for idx_b, bt in enumerate(beat_times_s):
        g = np.exp(-0.5 * ((t2 - bt) / sigma_s) ** 2).astype(np.float32)
        pa += np.float32(22.0) * g
        if idx_b % 4 == 0:
            ah += np.float32(14.0) * g
    eff_act = (0.92 if beat_times_s else 0.04) if active_val is None else active_val
    act = np.full(t2.shape, eff_act, dtype=np.float32)
    sim = np.zeros((t5.shape[0], 32), dtype=np.float32)
    ph = 2.0 * np.pi * t5 / max(0.5, periodic_ssm_period_s)
    for k in range(1, 5):
        sim[:, 2 * (k - 1)] = np.cos(k * ph).astype(np.float32)
        sim[:, 2 * (k - 1) + 1] = np.sin(k * ph).astype(np.float32)
    sim /= np.linalg.norm(sim, axis=1, keepdims=True) + 1e-6
    phi = PhiEvidence(
        sr=44_100,
        start_s=0.0,
        duration_s=dur_s,
        times_200=t2,
        pulse_attack=pa,
        accent_heavy=ah,
        accent_sec=(0.3 * pa).astype(np.float32),
        tatum_fine=(0.2 * pa).astype(np.float32),
        pulse_active=act,
        sigma_pcenter=np.full(t2.shape, sigma_s, dtype=np.float32),
        times_400=t4,
        hf_roll_density=np.zeros(t4.shape, dtype=np.float32),
        hf_retrig_wav=np.zeros(t4.shape, dtype=np.float32),
        times_50=t5,
        sim_embed_50=sim,
        bar_novelty_50=np.zeros(t5.shape, dtype=np.float32),
        sub_wav_44k=np.zeros(64, dtype=np.float32),
        env_2khz=np.zeros(64, dtype=np.float32),
        backend_name="hybrid_prod_test",
    )
    phi.validate()
    return phi


def _truncate_phi(phi: PhiEvidence, end_s: float) -> PhiEvidence:
    m2 = phi.times_200 <= end_s + 1e-9
    m4 = phi.times_400 <= end_s + 1e-9
    m5 = phi.times_50 <= end_s + 1e-9
    return PhiEvidence(
        sr=phi.sr,
        start_s=phi.start_s,
        duration_s=max(0.02, end_s - phi.start_s),
        times_200=phi.times_200[m2].copy(),
        pulse_attack=phi.pulse_attack[m2].copy(),
        accent_heavy=phi.accent_heavy[m2].copy(),
        accent_sec=phi.accent_sec[m2].copy(),
        tatum_fine=phi.tatum_fine[m2].copy(),
        pulse_active=phi.pulse_active[m2].copy(),
        sigma_pcenter=phi.sigma_pcenter[m2].copy(),
        times_400=phi.times_400[m4].copy(),
        hf_roll_density=phi.hf_roll_density[m4].copy(),
        hf_retrig_wav=phi.hf_retrig_wav[m4].copy(),
        times_50=phi.times_50[m5].copy(),
        sim_embed_50=phi.sim_embed_50[m5].copy(),
        bar_novelty_50=phi.bar_novelty_50[m5].copy(),
        sub_wav_44k=phi.sub_wav_44k.copy(),
        env_2khz=phi.env_2khz.copy(),
        backend_name=phi.backend_name,
    )


def test_a_strict_zero_lookahead_causal_streaming_invariance() -> None:
    """(a) `decode_causal` exhibits 0 beat diffs and 0.0 `p_tr` diff under on-grid & fractional prefix truncation and future noise."""
    dbn = UnifiedSwitchingDBN()
    gt_syn = list(np.arange(0.015, 23.80, 0.50))  # Includes beat at 12.015 s (+15 ms past 12.000 s cutoff!)
    phi_full = _make_phi(24.0, gt_syn, sigma_s=0.009)
    b_full, ptr_full = dbn.decode_causal(phi_full, 0, 24_000_000)
    assert len(b_full) >= 40

    rng = np.random.default_rng(20261217)
    for cut_s in (8.000, 11.987, 12.000, 12.011, 15.733):
        cut_us = int(round(cut_s * 1e6))
        b_trunc, ptr_trunc = dbn.decode_causal(_truncate_phi(phi_full, cut_s), 0, cut_us)

        phi_noise = copy.deepcopy(phi_full)
        fut = phi_noise.times_200 > cut_s + 1e-9
        phi_noise.pulse_attack[fut] = rng.uniform(0.0, 45.0, size=int(np.sum(fut))).astype(np.float32)
        phi_noise.accent_heavy[fut] = rng.uniform(0.0, 45.0, size=int(np.sum(fut))).astype(np.float32)
        phi_noise.pulse_active[fut] = 1.0
        phi_noise.sigma_pcenter[fut] = 0.032
        b_noise, ptr_noise = dbn.decode_causal(phi_noise, 0, 24_000_000)

        phi_zero = copy.deepcopy(phi_full)
        phi_zero.pulse_attack[fut] = 0.0
        phi_zero.accent_heavy[fut] = 0.0
        phi_zero.pulse_active[fut] = 0.0
        phi_zero.sigma_pcenter[fut] = 0.008
        b_zero, ptr_zero = dbn.decode_causal(phi_zero, 0, 24_000_000)

        expected_prefix = [b for b in b_full if b <= cut_us]
        assert b_trunc == expected_prefix
        assert [b for b in b_noise if b <= cut_us] == expected_prefix
        assert [b for b in b_zero if b <= cut_us] == expected_prefix

        n_h = len(ptr_trunc)
        assert float(np.max(np.abs(ptr_trunc - ptr_full[:n_h]))) == 0.0
        assert float(np.max(np.abs(ptr_noise[:n_h] - ptr_full[:n_h]))) == 0.0
        assert float(np.max(np.abs(ptr_zero[:n_h] - ptr_full[:n_h]))) == 0.0


def test_b_all_ten_adversarial_zero_us_hard_lock_and_c5_cases() -> None:
    """(b) All 10/10 adversarial `0 us` hard-lock & `C5` bounded-scope cases (`B1..B10` + straddling unlocked epoch)."""
    dbn = UnifiedSwitchingDBN()
    solver = CompositionalSolverV2()
    dur_us = 24_000_000
    gt_120 = list(np.arange(0.30, 23.85, 0.50))
    phi_120 = _make_phi(24.0, gt_120)
    full_doors = ActiveKernelDoors(scopeUs=(0, dur_us))

    def verify_case(
        cid: str,
        doc_in: RhythmGrammarDocument,
        phi: PhiEvidence,
        doors: ActiveKernelDoors,
        *,
        pins: tuple[int, ...] = (),
        keep: tuple[int, int, tuple[int, ...]] | None = None,
        ubs: tuple[tuple[int, int], ...] = (),
        oos_beats: tuple[int, ...] = (),
        oos_micro: tuple[tuple[int, str], ...] = (),
    ) -> None:
        off = dbn.solve(doc_in, phi, doors, top_k=1)[0]
        assert validate_ir(off.document) == [], f"{cid} DBN validate_ir failed"
        assert off.score > -1e15, f"{cid} Viterbi annihilated: {off.score}"
        rend = render_grammar(off.document)
        rb = [b.atUs for b in rend.beats]
        for p in pins:
            assert p in off.beats_us and p in rb, f"{cid} missing FreePin {p}"
        if keep is not None:
            k0, k1, kb = keep
            assert tuple(b for b in rb if k0 <= b <= k1) == kb, f"{cid} Keep drift"
        for u_at, u_rad in ubs:
            assert all(abs(b - u_at) >= u_rad for b in rb), f"{cid} UnbeatLock violated"
        for ob in oos_beats:
            assert ob in rb, f"{cid} erased out-of-scope beat {ob}"
        if oos_micro:
            lo_s, hi_s = doors.scopeUs
            got_oos_m = tuple((m.atUs, m.kind) for m in rend.microEvents if m.atUs < lo_s or m.atUs > hi_s)
            assert got_oos_m == oos_micro, f"{cid} mutated out-of-scope microEvents"
        if len(off.beats_us) >= 2:
            assert int(np.min(np.diff(off.beats_us))) >= MIN_UNFOLDED_PERIOD_US - 15

        props = solver.solve(doc_in, phi, doors=doors)
        assert len(props) >= 1 and validate_ir(props[0].document) == []

    # B1: Off-grid 200 ms FreePin pair
    verify_case(
        "B1",
        RhythmGrammarDocument(durationUs=dur_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_us))], l3HardLocks=L3HardLocks(freePins=[FreePinLock("fp1", 1_234_567), FreePinLock("fp2", 1_434_567)])),
        phi_120, full_doors, pins=(1_234_567, 1_434_567),
    )
    # B2: Exact 180.000 ms MIN_UNFOLDED_PERIOD_US FreePin pair
    verify_case(
        "B2",
        RhythmGrammarDocument(durationUs=dur_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_us))], l3HardLocks=L3HardLocks(freePins=[FreePinLock("fp1", 1_030_000), FreePinLock("fp2", 1_210_000)])),
        phi_120, full_doors, pins=(1_030_000, 1_210_000),
    )
    # B3: FreePin at 50 Hz frame t=0 (5,000 us)
    verify_case(
        "B3",
        RhythmGrammarDocument(durationUs=dur_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_us))], l3HardLocks=L3HardLocks(freePins=[FreePinLock("fp0", 5_000)])),
        phi_120, full_doors, pins=(5_000,),
    )
    # B4: Middle Keep span with +2 ms shift (<= 1.015 ratio, zero linear collapse)
    kb_b4 = tuple(int(round(t * 1e6)) + 2_000 for t in gt_120[14:20])
    kr_b4 = (kb_b4[0] - 50_000, kb_b4[-1] + 50_000)
    verify_case(
        "B4",
        RhythmGrammarDocument(durationUs=dur_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_us))], l3HardLocks=L3HardLocks(keepLocks=[L3KeepLock("kl_2ms", kr_b4, "human_accepted", ["beats"], expectedBeatTimesUs=kb_b4)])),
        phi_120, full_doors, keep=(kr_b4[0], kr_b4[1], kb_b4),
    )
    # B5: Middle Keep span with first kept beat 60 ms after exterior acoustic beat (< 180 ms guard)
    kb_b5 = tuple([7_360_000] + [int(round(t * 1e6)) + 60_000 for t in gt_120[15:20]])
    kr_b5 = (7_350_000, kb_b5[-1] + 40_000)
    verify_case(
        "B5",
        RhythmGrammarDocument(durationUs=dur_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_us))], l3HardLocks=L3HardLocks(keepLocks=[L3KeepLock("kl_edge", kr_b5, "human_accepted", ["beats"], expectedBeatTimesUs=kb_b5)])),
        phi_120, full_doors, keep=(kr_b5[0], kr_b5[1], kb_b5),
    )
    # B6: UnbeatLock on 1.300 s peak + legal FreePin at 1.329 s sharing 50 Hz bin
    verify_case(
        "B6",
        RhythmGrammarDocument(durationUs=dur_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_us))], l3HardLocks=L3HardLocks(unbeatLocks=[UnbeatLock("ub_pk", 1_300_000, 25_000)], freePins=[FreePinLock("fp_adj", 1_329_000)])),
        phi_120, full_doors, pins=(1_329_000,), ubs=((1_300_000, 25_000),),
    )
    # B7: Pure 0.0 silent 12 s scope
    verify_case(
        "B7",
        RhythmGrammarDocument(durationUs=12_000_000, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, 12_000_000))]),
        _make_phi(12.0, [], active_val=0.0), ActiveKernelDoors(scopeUs=(0, 12_000_000)),
    )
    # B8: Short 2.0 s accelerating rubato epoch
    verify_case(
        "B8",
        RhythmGrammarDocument(durationUs=2_000_000, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, 2_000_000))]),
        _make_phi(2.0, [0.25, 0.72, 1.13, 1.49, 1.80]), ActiveKernelDoors(scopeUs=(0, 2_000_000)),
    )
    # B9: Non-zero scope [10 s, 18 s] on blank doc + off-grid FreePin
    verify_case(
        "B9",
        RhythmGrammarDocument(durationUs=dur_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_us))], l3HardLocks=L3HardLocks(freePins=[FreePinLock("fp_nz", 12_345_678)])),
        phi_120, ActiveKernelDoors(scopeUs=(10_000_000, 18_000_000)), pins=(12_345_678,),
    )
    # B10 + Straddling unlocked L1PulseEpoch + L2MicroSpan C5 bounded-scope invariance
    doc_b10 = RhythmGrammarDocument(
        durationUs=dur_us,
        l0Gauges={"full_ep": L0EpochGauge(epochId="full_ep", meter=MeterSpec(4, 4))},
        l1Timeline=[
            L1PulseEpoch(
                id="full_ep",
                rangeUs=(0, dur_us),
                keyframes=[
                    L1BeatKeyframe(qRef=0, atUs=500_000, interpToNext="linear", downbeat=True),
                    L1BeatKeyframe(qRef=46, atUs=23_500_000, interpToNext="linear"),
                ],
                headBeatSpanUs=500_000,
                tailBeatSpanUs=500_000,
            )
        ],
        l2MicroSpans=[L2MicroSpan(id="ms_full", epochId="full_ep", qStart=Rational(0, 1), qEnd=Rational(46, 1), divisions=[2])],
        l3HardLocks=L3HardLocks(freePins=[FreePinLock("fp_out", 2_000_000)]),
    )
    ref_r = render_grammar(doc_b10)
    sc_b10 = (10_000_000, 18_000_000)
    oos_b = tuple(b.atUs for b in ref_r.beats if b.atUs < sc_b10[0] or b.atUs > sc_b10[1])
    oos_m = tuple((m.atUs, m.kind) for m in ref_r.microEvents if m.atUs < sc_b10[0] or m.atUs > sc_b10[1])
    verify_case("B10", doc_b10, phi_120, ActiveKernelDoors(scopeUs=sc_b10), oos_beats=oos_b, oos_micro=oos_m)


def test_c_multiregime_jump_splitting_hermite_compression_and_3x_lattice() -> None:
    """(c) Multi-regime DBN jump-splitting, <= 3.0 ms Hermite compression, and 3x/1_3 rational clock siblings."""
    dbn = UnifiedSwitchingDBN()
    # 1. Sudden STEADY jump: 100 BPM (0.60 s) for [0.4..9.4 s] -> 187.5 BPM (0.32 s) for [9.72..18.04 s]
    sec1 = list(np.arange(0.40, 9.45, 0.60))
    sec2 = list(np.arange(sec1[-1] + 0.32, 18.20, 0.32))
    gt_jump = sec1 + sec2
    dur_us = 18_800_000
    phi_jump = _make_phi(18.8, gt_jump, sigma_s=0.010)
    blank = RhythmGrammarDocument(durationUs=dur_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_us))])
    off = dbn.solve(blank, phi_jump, ActiveKernelDoors(scopeUs=(0, dur_us)), top_k=1)[0]
    assert validate_ir(off.document) == []
    pulse_eps = [el for el in off.document.l1Timeline if isinstance(el, L1PulseEpoch)]
    assert len(pulse_eps) >= 2, f"Expected STEADY tempo jump to split into >= 2 epochs, got {len(pulse_eps)}"
    for ep in pulse_eps:
        assert len(ep.keyframes) <= 12

    # 2. <= 3.0 ms Hermite compression on large accelerando + arch curve
    t_rub = [0.35]
    for i in range(36):
        p_i = 0.68 - 0.34 * (i / 35.0) + 0.05 * np.sin(2.0 * np.pi * i / 18.0)
        t_rub.append(t_rub[-1] + float(p_i))
    eb_us = np.round(np.asarray(t_rub) * 1e6).astype(np.int64)
    kfs = compress_beats_hermite_v1(eb_us, {}, max_dev_us=3000.0)
    assert 3 <= len(kfs) <= 12
    eval_us = eval_keyframes_beat_times_s(kfs) * 1e6
    assert float(np.max(np.abs(eval_us - eb_us))) <= 3000.0

    # 3. (1, 3) and (3, 1) rational siblings exist in build_candidate_clock_lattice
    cfg = SolverV2Config()
    doors_3x = ActiveKernelDoors(scopeUs=(0, 12_000_000), coarseBeats=[{"atUs": 1_000_000}, {"atUs": 1_656_000}, {"atUs": 2_312_000}])
    phi_3x = _make_phi(12.0, list(np.arange(0.344, 11.8, 0.2186)))
    compiled = StatelessIntentCompiler(config=cfg).compile(
        RhythmGrammarDocument(durationUs=12_000_000, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, 12_000_000))]),
        phi_3x,
        doors_3x,
    )
    clocks = build_candidate_clock_lattice(phi_3x, compiled, cfg)
    assert any(abs(c.period_us - 218_667) <= 6_000 for c in clocks), f"3x sibling missing from lattice: {[c.period_us for c in clocks]}"


def test_d_cold_pure_break_safety_and_positive_regime_weights() -> None:
    """(d) Frozen `DEFAULT_L1_EBM_WEIGHTS` has positive `break_act` & `pulse_quiet` and prevents Cold pure-break collapse."""
    w_dict = dict(zip(FEATURE_NAMES, DEFAULT_L1_EBM_WEIGHTS))
    assert w_dict["break_act"] > 0.0
    assert w_dict["pulse_quiet"] > 0.0

    ebm = DecoupledL1EBM()
    solver = CompositionalSolverV2()
    dur_us = 10_000_000
    doc_brk = RhythmGrammarDocument(durationUs=dur_us, l1Timeline=[L1BreakSpan(id="b", rangeUs=(0, dur_us))])
    doc_pulse = RhythmGrammarDocument(
        durationUs=dur_us,
        l0Gauges={"ep": L0EpochGauge(epochId="ep", meter=MeterSpec(4, 4))},
        l1Timeline=[
            L1PulseEpoch(
                id="ep",
                rangeUs=(0, dur_us),
                keyframes=[L1BeatKeyframe(0, 500_000, downbeat=True), L1BeatKeyframe(18, 9_500_000)],
                headBeatSpanUs=500_000,
                tailBeatSpanUs=500_000,
            )
        ],
    )

    # Quiet ambient / break audio: break must beat false pulse, and live Cold solver must emit 0 beats
    phi_quiet = _make_phi(10.0, [], active_val=0.06)
    assert ebm.evaluate_macro(doc_brk, phi_quiet).total_nats < ebm.evaluate_macro(doc_pulse, phi_quiet).total_nats
    cold_quiet_top1 = solver.solve(doc_brk, phi_quiet, doors=ActiveKernelDoors(scopeUs=(0, dur_us)))[0].document
    assert len(render_grammar(cold_quiet_top1).beats) == 0

    # Active 120 BPM audio: true pulse must beat pure break, and live Cold solver must emit active beats
    phi_active = _make_phi(10.0, list(np.arange(0.50, 9.55, 0.50)), active_val=0.94)
    assert ebm.evaluate_macro(doc_pulse, phi_active).total_nats < ebm.evaluate_macro(doc_brk, phi_active).total_nats
    cold_act_top1 = solver.solve(doc_brk, phi_active, doors=ActiveKernelDoors(scopeUs=(0, dur_us)))[0].document
    assert len(render_grammar(cold_act_top1).beats) >= 15


def test_e_f_decoupled_ebm_exact_identity_high_cv_bar_ssm_and_legacy_onnx(tmp_path: Path) -> None:
    """(e, f) Exact 16-feature additive identity, smooth `period_cv > 0.15` bar-SSM, and 11-head/10-head ONNX reader."""
    # Accelerando epoch with period_cv > 0.15 (periods 0.85 s -> 0.35 s, CV ~ 0.25 > 0.15)
    t_acc = [0.40]
    for i in range(18):
        t_acc.append(t_acc[-1] + (0.85 - 0.50 * (i / 17.0)))
    eb_us = np.round(np.asarray(t_acc) * 1e6).astype(np.int64)
    kfs = compress_beats_hermite_v1(eb_us, {})
    dur_us = int(eb_us[-1] + 600_000)
    doc_acc = RhythmGrammarDocument(
        durationUs=dur_us,
        l0Gauges={"ep": L0EpochGauge(epochId="ep", meter=MeterSpec(4, 4))},
        l1Timeline=[L1PulseEpoch(id="ep", rangeUs=(0, dur_us), keyframes=kfs, headBeatSpanUs=800_000, tailBeatSpanUs=360_000)],
        l2MicroSpans=[L2MicroSpan(id="ms", epochId="ep", qStart=Rational(0, 1), qEnd=Rational(18, 1), divisions=[2])],
    )
    phi_acc = _make_phi(dur_us * 1e-6, t_acc, periodic_ssm_period_s=2.4)

    f16 = decompose_l3_features(doc_acc, phi_acc)
    sc_l3 = L3PhysObjective().evaluate(doc_acc, phi_acc)
    sc_unit_ebm = DecoupledL1EBM(weights=(1.0,) * 16).evaluate(doc_acc, phi_acc)
    assert abs(float(np.sum(f16)) - sc_l3.total_nats) < 1e-12
    assert sc_unit_ebm == sc_l3
    # period_cv > 0.15 must NOT hard-zero bar_ssm_dom
    assert float(f16[FEATURE_NAMES.index("bar_ssm_dom")]) < -1.0

    # New 10-head ONNX export + legacy 11-head v0.3 & v0.4.1 ONNX backward compatibility
    pcm = np.zeros((44_100 * 2, 2), dtype=np.float32)
    net_10 = PhiThetaNet(PhiThetaModelConfig()).eval()
    onnx_10 = tmp_path / "phi_theta_10head.onnx"
    rep_10 = export_phi_theta_onnx(net_10, onnx_10, verify_lengths_s=(2.0,), benchmark_song_s=1.0)
    assert rep_10.parity_ok
    phi_10 = NeuralPhiExtractorV1(NeuralPhiConfig(model_path=str(onnx_10), device="cpu")).extract(pcm, 44_100)
    phi_10.validate()
    assert not hasattr(phi_10, "disp_lag_s")

    for legacy_onnx in (V03_ONNX, V041_ONNX):
        if legacy_onnx.is_file():
            phi_leg = NeuralPhiExtractorV1(NeuralPhiConfig(model_path=str(legacy_onnx), device="cpu")).extract(pcm, 44_100)
            phi_leg.validate()
            assert not hasattr(phi_leg, "disp_lag_s")
