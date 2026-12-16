# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Guardrail #10 regression tests for Invariants I1/I3, L2 decoder fixes, and rubato `has_pin` ramp fitting."""

from __future__ import annotations

import math

import numpy as np

from ensomi_model.rhythm_v2.contracts import PhiEvidence, SolverV2Config
from ensomi_model.rhythm_v2.ir import (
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
    Rational,
    RhythmGrammarDocument,
    UnbeatLock,
    check_invariants,
    lock_keep_span,
    render_grammar,
    validate_ir,
)
from ensomi_model.rhythm_v2.objective import L3PhysObjective
from ensomi_model.rhythm_v2.solver.l2_decoder import decode_l2_for_skeleton, is_epoch_l2_editable
from ensomi_model.rhythm_v2.solver.pipeline import CompositionalSolverV2
from ensomi_model.rhythm_v2.solver.skeleton_builder import detect_sparse_pchip_ramp_segment


def _gaussian_pulses(times: np.ndarray, event_times_s: list[float], amp: float, sigma_s: float) -> np.ndarray:
    arr = np.zeros_like(times, dtype=np.float32)
    for t_ev in event_times_s:
        z = (times - float(t_ev)) / float(sigma_s)
        arr += np.float32(amp) * np.exp(-0.5 * z * z).astype(np.float32)
    return arr


def _make_synthetic_phi(
    duration_s: float,
    beat_times_s: list[float],
    *,
    tatum_times_s: list[float] = (),
    tatum_amp: float = 55.0,
    sec_times_s: list[float] = (),
    sec_amp: float = 45.0,
    heavy_times_s: list[float] = (),
    heavy_amp: float = 50.0,
    tatum_sigma_s: float = 0.008,
) -> PhiEvidence:
    n200 = int(round(duration_s * 200.0)) + 1
    n400 = int(round(duration_s * 400.0)) + 1
    n50 = int(round(duration_s * 50.0)) + 1
    t200 = np.linspace(0.0, duration_s, n200, dtype=np.float64)
    t400 = np.linspace(0.0, duration_s, n400, dtype=np.float64)
    t50 = np.linspace(0.0, duration_s, n50, dtype=np.float64)

    pa = _gaussian_pulses(t200, beat_times_s, 65.0, 0.014)
    ah = _gaussian_pulses(t200, list(heavy_times_s) if heavy_times_s else beat_times_s[::4], heavy_amp, 0.015)
    asec = _gaussian_pulses(t200, list(sec_times_s), sec_amp, 0.012)
    tf = _gaussian_pulses(t200, list(tatum_times_s), tatum_amp, tatum_sigma_s)
    act = np.full(n200, 0.92, dtype=np.float32)
    hf400 = np.zeros(n400, dtype=np.float32)
    bar_nov = np.zeros(n50, dtype=np.float32)
    sim_embed = np.zeros((n50, 32), dtype=np.float32)
    phi = PhiEvidence(
        start_s=0.0,
        duration_s=duration_s,
        sr=44_100,
        times_200=t200,
        pulse_attack=pa,
        accent_heavy=ah,
        accent_sec=asec,
        tatum_fine=tf,
        pulse_active=act,
        sigma_pcenter=np.full(n200, 0.012, dtype=np.float32),
        disp_lag_s=np.zeros(n200, dtype=np.float32),
        times_400=t400,
        hf_roll_density=hf400,
        hf_retrig_wav=np.zeros(n400, dtype=np.float32),
        times_50=t50,
        sim_embed_50=sim_embed,
        bar_novelty_50=bar_nov,
        sub_wav_44k=np.zeros(128, dtype=np.float32),
        env_2khz=np.zeros(128, dtype=np.float32),
        backend_name="synthetic_guardrail10",
    )
    phi.validate()
    return phi


def _make_steady_doc(duration_us: int, period_us: int, *, first_beat_us: int = 500_000, div: int | None = None) -> RhythmGrammarDocument:
    n_beats = (duration_us - first_beat_us) // period_us
    last_beat_us = first_beat_us + n_beats * period_us
    ep = L1PulseEpoch(
        id="ep_main",
        rangeUs=(0, duration_us),
        junctionFromPrev="song_start",
        keyframes=[
            L1BeatKeyframe(qRef=0, atUs=first_beat_us, interpToNext="linear", downbeat=True),
            L1BeatKeyframe(qRef=n_beats, atUs=last_beat_us, interpToNext="linear"),
        ],
        headBeatSpanUs=period_us,
        tailBeatSpanUs=period_us,
    )
    ms_list: list[L2MicroSpan] = []
    if div is not None and div > 1:
        ms_list.append(
            L2MicroSpan(
                id="ms_init",
                epochId="ep_main",
                qStart=Rational(0, 1),
                qEnd=Rational(n_beats + 1, 1),
                divisions=[div],
                clipRangeUs=(0, duration_us),
            )
        )
    doc = RhythmGrammarDocument(
        durationUs=duration_us,
        sampleRateHz=44_100,
        l0Gauges={"ep_main": L0EpochGauge(epochId="ep_main", meter=MeterSpec(4, 4), downbeatModQ=0)},
        l1Timeline=[ep],
        l2MicroSpans=ms_list,
    )
    assert validate_ir(doc) == []
    return doc


def test_i1_keep_locks_disjoint_coalesced_and_latest_wins() -> None:
    """Repeated, upgraded, partially downgraded, and adjacent Keep locks stay disjoint, coalesced, and 0-us exact."""
    doc0 = _make_steady_doc(20_000_000, 500_000, div=2)

    # 1. Repeated Keep on identical range must NOT stack duplicate L3KeepLocks
    d1 = lock_keep_span(doc0, 0, 10_000_000, verified_layers=("beats",), stage="human_accepted")
    assert isinstance(d1, RhythmGrammarDocument)
    d2 = lock_keep_span(d1, 0, 10_000_000, verified_layers=("beats",), stage="human_accepted")
    assert isinstance(d2, RhythmGrammarDocument)
    assert len(d2.l3HardLocks.keepLocks) == 1
    assert d2.l3HardLocks.keepLocks[0].rangeUs == (0, 10_000_000)
    assert d2.l3HardLocks.keepLocks[0].verifiedLayers == ("beats",)

    # 2. Upgrade [0, 10s] to beats+micro via latest-wins
    d3 = lock_keep_span(d2, 0, 10_000_000, verified_layers=("beats", "micro"), stage="human_accepted")
    assert isinstance(d3, RhythmGrammarDocument)
    assert len(d3.l3HardLocks.keepLocks) == 1
    assert d3.l3HardLocks.keepLocks[0].verifiedLayers == ("beats", "micro")

    # 3. Partial downgrade [4s, 10s] -> beats-only splits cleanly into 2 disjoint locks & splits mixed epoch
    d4 = lock_keep_span(d3, 4_000_000, 10_000_000, verified_layers=("beats",), stage="human_accepted")
    assert isinstance(d4, RhythmGrammarDocument)
    assert validate_ir(d4) == []
    assert check_invariants(doc0, d4, check_shift_us=None)["ok"]
    keeps4 = [(k.rangeUs, k.verifiedLayers) for k in d4.l3HardLocks.keepLocks]
    assert keeps4 == [((0, 4_000_000), ("beats", "micro")), ((4_000_000, 10_000_000), ("beats",))]

    # Verify per-epoch L2 editability matches split Keep layers
    micro_locked_eps = [el for el in d4.l1Timeline if isinstance(el, L1PulseEpoch) and el.rangeUs[1] <= 4_000_000]
    beats_only_eps = [el for el in d4.l1Timeline if isinstance(el, L1PulseEpoch) and 4_000_000 <= el.rangeUs[0] and el.rangeUs[1] <= 10_000_000]
    assert micro_locked_eps and all(not is_epoch_l2_editable(d4, ep) for ep in micro_locked_eps)
    assert beats_only_eps and all(is_epoch_l2_editable(d4, ep) for ep in beats_only_eps)

    # 4. Adjacent same-layer Keep [10s, 16s] ("beats") coalesces with [4s, 10s] into [4s, 16s]
    d5 = lock_keep_span(d4, 10_000_000, 16_000_000, verified_layers=("beats",), stage="human_accepted")
    assert isinstance(d5, RhythmGrammarDocument)
    assert validate_ir(d5) == []
    assert check_invariants(doc0, d5, check_shift_us=None)["ok"]
    keeps5 = [(k.rangeUs, k.verifiedLayers) for k in d5.l3HardLocks.keepLocks]
    assert keeps5 == [((0, 4_000_000), ("beats", "micro")), ((4_000_000, 16_000_000), ("beats",))]


def test_i3_beats_only_keep_allows_l2_decode_with_zero_l1_drift_and_freezes_micro_keep() -> None:
    """Beats-only Keep allows diverse L2 decoding at 0-us L1 drift; beats+micro Keep freezes L2 completely."""
    dur_s = 12.0
    dur_us = 12_000_000
    beat_ts = [0.5 + 0.5 * i for i in range(22)]
    offbeat_ts = [bt + 0.25 for bt in beat_ts[:-1]]
    phi = _make_synthetic_phi(dur_s, beat_ts, tatum_times_s=offbeat_ts, tatum_amp=14.0, sec_times_s=offbeat_ts, sec_amp=8.0)

    skel = _make_steady_doc(dur_us, 500_000, first_beat_us=500_000, div=None)
    beats_locked = lock_keep_span(skel, 0, dur_us, verified_layers=("beats",), stage="human_accepted")
    assert isinstance(beats_locked, RhythmGrammarDocument)
    ref_beats = [(b.atUs, b.downbeat) for b in render_grammar(beats_locked).beats]

    solver = CompositionalSolverV2(config=SolverV2Config(top_k_offers=3))
    obj = L3PhysObjective()
    props = solver.solve(
        beats_locked,
        phi,
        doors=ActiveKernelDoors(scopeUs=(0, dur_us), keepLocks=list(beats_locked.l3HardLocks.keepLocks)),
        objective=obj,
    )
    assert len(props) >= 2, f"Expected >=2 diverse L2 proposals on beats-only Keep, got {len(props)}"
    sigs = [p.signature_key for p in props]
    assert len(set(sigs)) == len(sigs), f"Duplicate L2 signature_keys not deduplicated: {sigs}"

    # Top proposal must decode non-empty L2 (div=2 offbeats) while keeping L1 beats 100% invariant (0 us drift)
    assert len(props[0].document.l2MicroSpans) >= 1, "Expected L2 decode on beats-only Keep span"
    assert any(2 in ms.divisions for ms in props[0].document.l2MicroSpans)
    for p in props:
        assert validate_ir(p.document) == []
        assert check_invariants(beats_locked, p.document, check_shift_us=None)["ok"]
        got_beats = [(b.atUs, b.downbeat) for b in render_grammar(p.document).beats]
        assert got_beats == ref_beats, "L1 beat drift detected on beats-only Keep!"

    # Now lock BOTH beats + micro on the same L1-only doc -> L2 must stay frozen at 0 micro events
    full_locked = lock_keep_span(skel, 0, dur_us, verified_layers=("beats", "micro"), stage="human_accepted")
    assert isinstance(full_locked, RhythmGrammarDocument)
    props_full = solver.solve(
        full_locked,
        phi,
        doors=ActiveKernelDoors(scopeUs=(0, dur_us), keepLocks=list(full_locked.l3HardLocks.keepLocks)),
        objective=obj,
    )
    assert len(props_full) >= 1
    for p in props_full:
        assert check_invariants(full_locked, p.document, check_shift_us=None)["ok"]
        assert render_grammar(p.document).microEvents == [], "Micro layer mutated under beats+micro Keep!"


def test_l2_decoder_grouping_spec_motifs_not_truncated() -> None:
    """Both motifs[0] (3+3+2) and motifs[1:] (3+3+3+3+4) reach objective.evaluate and are selectable."""
    dur_s = 8.5
    dur_us = 8_500_000
    beat_ts = [0.5 + 0.5 * i for i in range(16)]
    skel = _make_steady_doc(dur_us, 500_000, first_beat_us=500_000, div=None)
    obj = L3PhysObjective()

    # Case 1: motifs[2] in 4/4 -> baseDivision=4, steps=[3, 3, 3, 3, 4] (16th-grid group heads at 0, 3, 6, 9, 12)
    gh_33334: list[float] = []
    for bar in range(4):
        bar_t0 = 0.5 + bar * 2.0
        for step_idx in (0, 3, 6, 9, 12):
            gh_33334.append(bar_t0 + step_idx * 0.125)
    phi_33334 = _make_synthetic_phi(
        dur_s,
        gh_33334,
        tatum_times_s=gh_33334,
        tatum_amp=60.0,
        sec_times_s=gh_33334,
        sec_amp=60.0,
        heavy_times_s=gh_33334,
        heavy_amp=60.0,
    )
    dec_33334 = decode_l2_for_skeleton(skel, phi_33334, obj, (0, dur_us))
    assert validate_ir(dec_33334) == []
    assert any(
        ms.grouping is not None and ms.grouping.baseDivision == 4 and ms.grouping.steps == [3, 3, 3, 3, 4]
        for ms in dec_33334.l2MicroSpans
    ), f"Expected GroupingSpec 3+3+3+3+4 to be selected, got: {dec_33334.l2MicroSpans}"

    # Case 2: motifs[0] in 4/4 -> baseDivision=2, steps=[3, 3, 2] (8th-grid group heads at 0, 3, 6)
    gh_332: list[float] = []
    for bar in range(4):
        bar_t0 = 0.5 + bar * 2.0
        for step_idx in (0, 3, 6):
            gh_332.append(bar_t0 + step_idx * 0.25)
    phi_332 = _make_synthetic_phi(
        dur_s,
        gh_332,
        tatum_times_s=gh_332,
        tatum_amp=60.0,
        sec_times_s=gh_332,
        sec_amp=60.0,
        heavy_times_s=gh_332,
        heavy_amp=60.0,
    )
    dec_332 = decode_l2_for_skeleton(skel, phi_332, obj, (0, dur_us))
    assert validate_ir(dec_332) == []
    assert any(
        ms.grouping is not None and ms.grouping.baseDivision == 2 and ms.grouping.steps == [3, 3, 2]
        for ms in dec_332.l2MicroSpans
    ), f"Expected GroupingSpec 3+3+2 to be selected, got: {dec_332.l2MicroSpans}"


def test_l2_decoder_55_to_75ms_div6_div8_reachability_and_anticonfetti() -> None:
    """Close 55-75 ms (div=6, 8) blind spot at <= 136.3 BPM while keeping steady beats confetti-free."""
    obj = L3PhysObjective()

    # Case 1: 120 BPM (period=500ms) with strong div=8 (dt = 62.5 ms, inside old 55-75ms dead zone)
    dur_us_8 = 8_500_000
    beat_ts_8 = [0.5 + 0.5 * i for i in range(16)]
    sub8_ts = [bt + k * (0.5 / 8.0) for bt in beat_ts_8[:-1] for k in range(1, 8)]
    phi_div8 = _make_synthetic_phi(
        8.5, beat_ts_8, tatum_times_s=sub8_ts, tatum_amp=15.0, sec_times_s=sub8_ts, sec_amp=8.0, tatum_sigma_s=0.006
    )
    skel_8 = _make_steady_doc(dur_us_8, 500_000, first_beat_us=500_000, div=None)
    dec_8 = decode_l2_for_skeleton(skel_8, phi_div8, obj, (0, dur_us_8))
    assert validate_ir(dec_8) == []
    assert any(8 in ms.divisions for ms in dec_8.l2MicroSpans), f"div=8 (62.5ms) missed: {dec_8.l2MicroSpans}"

    # Case 2: 150 BPM (period=400ms) with strong div=6 (dt = 66.67 ms, inside old 55-75ms dead zone)
    dur_us_6 = 8_400_000
    beat_ts_6 = [0.4 + 0.4 * i for i in range(19)]
    sub6_ts = [bt + k * (0.4 / 6.0) for bt in beat_ts_6[:-1] for k in range(1, 6)]
    phi_div6 = _make_synthetic_phi(
        8.4, beat_ts_6, tatum_times_s=sub6_ts, tatum_amp=15.0, sec_times_s=sub6_ts, sec_amp=8.0, tatum_sigma_s=0.006
    )
    skel_6 = _make_steady_doc(dur_us_6, 400_000, first_beat_us=400_000, div=None)
    dec_6 = decode_l2_for_skeleton(skel_6, phi_div6, obj, (0, dur_us_6))
    assert validate_ir(dec_6) == []
    assert any(6 in ms.divisions for ms in dec_6.l2MicroSpans), f"div=6 (66.7ms) missed: {dec_6.l2MicroSpans}"

    # Case 3: Anti-confetti guard — steady 120 BPM quarter-note beats with ZERO inter-beat onsets
    phi_clean = _make_synthetic_phi(8.5, beat_ts_8, tatum_times_s=(), sec_times_s=())
    dec_clean = decode_l2_for_skeleton(skel_8, phi_clean, obj, (0, dur_us_8))
    assert validate_ir(dec_clean) == []
    assert dec_clean.l2MicroSpans == [], f"Confetti emitted on clean quarter-note track: {dec_clean.l2MicroSpans}"


def test_rubato_has_pin_preserves_pchip_ramp_with_zero_pin_drift() -> None:
    """Dropping 1 or 2 FreePin/CueSnap pins inside an accelerando preserves PCHIP ramp fitting at 0-us pin drift."""
    # Smooth accelerando from period=0.70s (~85.7 BPM) down to period=0.38s (~157.9 BPM) across ~14s
    true_beats_s: list[float] = [0.40]
    for k in range(25):
        frac = min(1.0, float(k) / 24.0)
        p_k = 0.70 * (1.0 - frac) + 0.38 * frac
        nxt = true_beats_s[-1] + p_k
        if nxt > 14.2:
            break
        true_beats_s.append(nxt)

    dur_s = 14.5
    dur_us = 14_500_000
    phi = _make_synthetic_phi(dur_s, true_beats_s, heavy_times_s=true_beats_s[::4])
    cfg = SolverV2Config()

    mid_pin_us = int(round(true_beats_s[len(true_beats_s) // 2] * 1_000_000.0))
    early_pin_us = int(round(true_beats_s[4] * 1_000_000.0))
    late_pin_us = int(round(true_beats_s[-5] * 1_000_000.0))

    cases = [
        ("single_free_pin", L3HardLocks(freePins=[FreePinLock(beatId="fp_mid", atUs=mid_pin_us)])),
        (
            "dual_pin_and_cuesnap",
            L3HardLocks(
                freePins=[FreePinLock(beatId="fp_early", atUs=early_pin_us)],
                cueSnaps=[CueSnapLock(beatId="cs_late", atUs=late_pin_us, role="transient")],
            ),
        ),
    ]

    blank = RhythmGrammarDocument(
        durationUs=dur_us,
        sampleRateHz=44_100,
        l1Timeline=[L1BreakSpan(id="init_brk", rangeUs=(0, dur_us))],
    )
    solver = CompositionalSolverV2(config=cfg)
    obj = L3PhysObjective()

    for label, locks in cases:
        seg = detect_sparse_pchip_ramp_segment(phi, 0, dur_us, locks, cfg)
        assert seg is not None, f"{label}: detect_sparse_pchip_ramp_segment collapsed to None on pinned rubato!"
        assert seg.kind == "ramp"
        assert any(kf.interpToNext == "pchip" for kf in seg.keyframes)
        for fp in locks.freePins:
            assert any(kf.atUs == fp.atUs and kf.pinnedBeatId == fp.beatId for kf in seg.keyframes), f"{label}: FreePin missing"
        for cs in locks.cueSnaps:
            assert any(kf.atUs == cs.atUs and kf.pinnedBeatId == cs.beatId for kf in seg.keyframes), f"{label}: CueSnap missing"

        doors = ActiveKernelDoors(
            scopeUs=(0, dur_us),
            freePins=[{"beatId": fp.beatId, "atUs": fp.atUs} for fp in locks.freePins],
            cueSnaps=[{"beatId": cs.beatId, "atUs": cs.atUs, "role": cs.role} for cs in locks.cueSnaps],
        )
        props = solver.solve(blank, phi, doors=doors, objective=obj)
        assert len(props) >= 1
        ramp_props = []
        for p in props:
            assert validate_ir(p.document) == []
            assert check_invariants(blank, p.document, check_shift_us=None, target_locks=locks)["ok"], f"{label}: invariant failed"
            rend = render_grammar(p.document)
            bt = [b.atUs for b in rend.beats]
            if len(bt) >= 4:
                ibis = np.diff(np.asarray(bt, dtype=np.float64))
                if float(np.max(ibis)) / max(float(np.min(ibis)), 1.0) >= 1.20:
                    ramp_props.append(p)
        assert ramp_props, f"{label}: CompositionalSolverV2 failed to emit any variable-tempo PCHIP ramp proposal!"


def test_b2_interior_pchip_unbeat_lock_rejects_violating_ramp() -> None:
    """Guardrail #10 (B2): UnbeatLock on an interior non-keyframe PCHIP beat must reject the violating ramp."""
    syn_beats_s: list[float] = [0.45]
    for k in range(30):
        frac = min(1.0, float(k) / 28.0)
        p_k = 0.75 * (1.0 - frac) + 0.375 * frac
        nxt = syn_beats_s[-1] + p_k
        if nxt > 16.0:
            break
        syn_beats_s.append(nxt)
    dur_s = 16.5
    dur_us = 16_500_000
    phi = _make_synthetic_phi(dur_s, syn_beats_s, heavy_times_s=syn_beats_s[::4])
    beats_us = [int(round(t * 1_000_000.0)) for t in syn_beats_s]
    cfg = SolverV2Config()

    base_locks = L3HardLocks(freePins=[FreePinLock(beatId="fp_mid", atUs=beats_us[len(beats_us) // 2])])
    seg_ref = detect_sparse_pchip_ramp_segment(phi, 0, dur_us, base_locks, cfg)
    assert seg_ref is not None
    doc_ref = RhythmGrammarDocument(
        durationUs=dur_us,
        sampleRateHz=44_100,
        l0Gauges={"ep_ref": L0EpochGauge(epochId="ep_ref", meter=MeterSpec(4, 4), downbeatModQ=0)},
        l1Timeline=[
            L1PulseEpoch(id="ep_ref", rangeUs=(0, dur_us), junctionFromPrev="song_start", keyframes=list(seg_ref.keyframes))
        ],
    )
    kf_qs = {kf.qRef for kf in seg_ref.keyframes}
    interior_non_kf = [b for b in render_grammar(doc_ref).beats if b.q not in kf_qs]
    assert interior_non_kf
    target_ub = interior_non_kf[len(interior_non_kf) // 2]

    locks_ub = L3HardLocks(
        freePins=[FreePinLock(beatId="fp_mid", atUs=beats_us[len(beats_us) // 2])],
        unbeatLocks=[UnbeatLock(unbeatId="ub_interior", atUs=target_ub.atUs, hardRadiusUs=35_000)],
    )
    assert detect_sparse_pchip_ramp_segment(phi, 0, dur_us, locks_ub, cfg) is None, (
        "detect_sparse_pchip_ramp_segment must reject PCHIP ramp violating an interior UnbeatLock"
    )

    blank = RhythmGrammarDocument(
        durationUs=dur_us,
        sampleRateHz=44_100,
        l1Timeline=[L1BreakSpan(id="init_brk", rangeUs=(0, dur_us))],
    )
    doors = ActiveKernelDoors(
        scopeUs=(0, dur_us),
        freePins=[{"beatId": "fp_mid", "atUs": beats_us[len(beats_us) // 2]}],
        unbeats=[{"unbeatId": "ub_interior", "atUs": target_ub.atUs, "hardRadiusUs": 35_000}],
    )
    props = CompositionalSolverV2(config=cfg).solve(blank, phi, doors=doors, objective=L3PhysObjective())
    for p in props:
        assert validate_ir(p.document) == []
        assert check_invariants(blank, p.document, check_shift_us=None, target_locks=locks_ub)["ok"]


def test_b3_b4_nested_downgrade_splits_and_exact_rational_long_track_parity() -> None:
    """Guardrail #10 (B3 & B4): 0 us beat & micro invariance across >300s/>600s nested downgrade & same-layer splits."""
    cases = [
        ("320s_117.37bpm_1x", 320, 117.37, 1, 1, 0, 1, 4),
        ("320s_133.333bpm_2x_phi1_2", 320, 133.333, 2, 1, 1, 2, 3),
        ("640s_173.11bpm_1x", 640, 173.11, 1, 1, 0, 1, 4),
        ("640s_127.777bpm_2x_phi1_3", 640, 127.777, 2, 1, 1, 3, 2),
    ]
    for name, dur_s, bpm, s_num, s_den, phi_num, phi_den, div in cases:
        dur_us = dur_s * 1_000_000
        exact_p_us = 60_000_000.0 / bpm
        first_us = 371_235
        n_q = int(round((dur_us - 1_500_000) / exact_p_us))
        last_us = first_us + int(round(n_q * exact_p_us))
        if (last_us - first_us) % 2 == 0:
            last_us += 1
        n_act = int(math.floor(n_q * (s_num / s_den))) + 2

        doc0 = RhythmGrammarDocument(
            durationUs=dur_us,
            sampleRateHz=44_100,
            l0Gauges={
                "ep_long": L0EpochGauge(
                    epochId="ep_long",
                    scaleNum=s_num,
                    scaleDen=s_den,
                    phaseOffset=Rational(phi_num, phi_den),
                    meter=MeterSpec(4, 4),
                    downbeatModQ=0,
                )
            },
            l1Timeline=[
                L1PulseEpoch(
                    id="ep_long",
                    rangeUs=(0, dur_us),
                    junctionFromPrev="song_start",
                    keyframes=[
                        L1BeatKeyframe(qRef=0, atUs=first_us, interpToNext="linear", downbeat=True),
                        L1BeatKeyframe(qRef=n_q, atUs=last_us, interpToNext="linear"),
                    ],
                    headBeatSpanUs=int(round(exact_p_us)),
                    tailBeatSpanUs=int(round(exact_p_us)),
                )
            ],
            l2MicroSpans=[
                L2MicroSpan(
                    id="ms_long",
                    epochId="ep_long",
                    qStart=Rational(0, 1),
                    qEnd=Rational(n_act, 1),
                    divisions=[div],
                    clipRangeUs=(0, dur_us),
                )
            ],
        )
        assert validate_ir(doc0) == []
        r0 = render_grammar(doc0)
        ref_beats = [b.atUs for b in r0.beats]
        ref_micro = [(m.atUs, m.kind) for m in r0.microEvents]

        if name == "640s_127.777bpm_2x_phi1_3":
            b2267 = next(b for b in r0.beats if b.q == 2267)
            assert b2267.atUs == 532_548_388, f"Expected exact half-up 532548388 at q=2267, got {b2267.atUs}"

        w_base = 280_000_000 if dur_s >= 600 else 140_000_000
        windows = [
            (w_base + 123_457, dur_us - 5_111_111),
            (w_base + 20_333_333, dur_us - 25_777_777),
            (w_base + 40_654_321, dur_us - 45_222_223),
            (w_base + 60_987_653, dur_us - 65_444_447),
            (w_base + 80_111_119, dur_us - 85_888_889),
        ]

        # Alternating ("beats","micro") -> ("beats",) nested downgrade splits (B3 + B4)
        cur_alt = doc0
        for idx_w, (wlo, whi) in enumerate(windows):
            lyrs = ("beats", "micro") if idx_w % 2 == 0 else ("beats",)
            nxt = lock_keep_span(cur_alt, wlo, whi, verified_layers=lyrs, stage="human_accepted")
            assert isinstance(nxt, RhythmGrammarDocument)
            assert validate_ir(nxt) == [], f"{name} alt level {idx_w} invalid"
            cur_alt = nxt
        r_alt = render_grammar(cur_alt)
        assert [b.atUs for b in r_alt.beats] == ref_beats, f"{name}: L1 beat drift after alternating splits"
        assert [(m.atUs, m.kind) for m in r_alt.microEvents] == ref_micro, f"{name}: L2 micro drift after alternating splits"

        # Same-layer ("beats","micro") nested splits (B4)
        cur_same = doc0
        for wlo, whi in windows:
            nxt = lock_keep_span(cur_same, wlo, whi, verified_layers=("beats", "micro"), stage="human_accepted")
            assert isinstance(nxt, RhythmGrammarDocument)
            assert validate_ir(nxt) == []
            cur_same = nxt
        r_same = render_grammar(cur_same)
        assert [b.atUs for b in r_same.beats] == ref_beats, f"{name}: L1 beat drift after same-layer splits"
        assert [(m.atUs, m.kind) for m in r_same.microEvents] == ref_micro, f"{name}: L2 micro drift after same-layer splits"


def test_c1_reconcile_micro_span_no_double_override_with_emit_subdivisions() -> None:
    """Guardrail #10 (Caveat C1): 0 crash & 0 us drift when divisions + GroupingSpec(emitSubdivisions=True) share qRational."""
    dur_us = 320 * 1_000_000
    exact_p_us = 60_000_000.0 / 117.37
    first_us = 371_235
    n_q = int(round((dur_us - 1_500_000) / exact_p_us))
    last_us = first_us + int(round(n_q * exact_p_us))
    if (last_us - first_us) % 2 == 0:
        last_us += 1

    doc0 = RhythmGrammarDocument(
        durationUs=dur_us,
        sampleRateHz=44_100,
        l0Gauges={
            "ep_long": L0EpochGauge(
                epochId="ep_long",
                scaleNum=1,
                scaleDen=1,
                phaseOffset=Rational(0, 1),
                meter=MeterSpec(4, 4),
                downbeatModQ=0,
            )
        },
        l1Timeline=[
            L1PulseEpoch(
                id="ep_long",
                rangeUs=(0, dur_us),
                junctionFromPrev="song_start",
                keyframes=[
                    L1BeatKeyframe(qRef=0, atUs=first_us, interpToNext="linear", downbeat=True),
                    L1BeatKeyframe(qRef=n_q, atUs=last_us, interpToNext="linear"),
                ],
                headBeatSpanUs=int(round(exact_p_us)),
                tailBeatSpanUs=int(round(exact_p_us)),
            )
        ],
        l2MicroSpans=[
            L2MicroSpan(
                id="ms_c1",
                epochId="ep_long",
                qStart=Rational(0, 1),
                qEnd=Rational(n_q + 2, 1),
                divisions=[2, 4],
                grouping=GroupingSpec(baseDivision=2, steps=[3, 3, 2], emitSubdivisions=True),
                clipRangeUs=(0, dur_us),
            )
        ],
    )
    assert validate_ir(doc0) == []
    r0 = render_grammar(doc0)
    coinciding_547 = sorted(m.kind for m in r0.microEvents if m.qRational == Rational(547, 2))
    assert coinciding_547 == ["group_head", "sub_1_2"], f"Expected coinciding kinds at 547/2, got {coinciding_547}"
    ref_beats = [b.atUs for b in r0.beats]
    ref_micro = [(m.atUs, m.kind) for m in r0.microEvents]

    # Single splits hitting +-1 us head/tailBeatSpanUs reconciliation on coinciding qRationals
    # (without seen_qs guard, 142_750_000 crashes lock_keep_span with IRValidationError keep_micro_violation)
    for wlo, whi in [(142_750_000, dur_us - 7_861_111), (143_000_000, dur_us - 8_111_111)]:
        d_single = lock_keep_span(doc0, wlo, whi, verified_layers=("beats", "micro"), stage="human_accepted")
        assert isinstance(d_single, RhythmGrammarDocument)
        assert validate_ir(d_single) == []
        for ms in d_single.l2MicroSpans:
            for ov in ms.microOverrides:
                assert abs(ov.deltaUs) <= 1, f"Double-applied MicroOverride on {ms.id}: deltaUs={ov.deltaUs}"
        r_single = render_grammar(d_single)
        assert [b.atUs for b in r_single.beats] == ref_beats
        assert [(m.atUs, m.kind) for m in r_single.microEvents] == ref_micro
        assert check_invariants(doc0, d_single, check_shift_us=None)["ok"]

    windows = [
        (142_750_000, dur_us - 7_861_111),
        (163_000_000, dur_us - 28_111_111),
        (183_333_333, dur_us - 48_222_223),
        (203_654_321, dur_us - 68_444_447),
        (223_987_653, dur_us - 88_888_889),
    ]

    for mode in ("alternating", "same_layer"):
        cur = doc0
        for idx_w, (wlo, whi) in enumerate(windows):
            lyrs = ("beats", "micro") if (mode == "same_layer" or idx_w % 2 == 0) else ("beats",)
            nxt = lock_keep_span(cur, wlo, whi, verified_layers=lyrs, stage="human_accepted")
            assert isinstance(nxt, RhythmGrammarDocument)
            assert validate_ir(nxt) == [], f"Caveat C1 {mode} level {idx_w} invalid"
            for ms in nxt.l2MicroSpans:
                for ov in ms.microOverrides:
                    assert abs(ov.deltaUs) <= 1, f"Double-applied MicroOverride on {ms.id}: deltaUs={ov.deltaUs}"
            cur = nxt
        r_after = render_grammar(cur)
        assert [b.atUs for b in r_after.beats] == ref_beats, f"Caveat C1 {mode}: L1 beat drift"
        assert [(m.atUs, m.kind) for m in r_after.microEvents] == ref_micro, f"Caveat C1 {mode}: L2 micro drift"
        assert check_invariants(doc0, cur, check_shift_us=None)["ok"]

