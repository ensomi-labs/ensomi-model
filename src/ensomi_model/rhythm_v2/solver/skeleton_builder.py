# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stage-1 segment keyframe builders, sparse PCHIP ramp fitter, and IR document splicer."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math

import numpy as np

from ..contracts import ClockHypothesis, PhiEvidence, SolverV2Config
from ..ir import (
    MAX_UNFOLDED_PERIOD_US,
    MIN_UNFOLDED_PERIOD_US,
    L0EpochGauge,
    L1BeatKeyframe,
    L1BreakSpan,
    L1PulseEpoch,
    L1TimelineElement,
    L3HardLocks,
    MeterSpec,
    RhythmGrammarDocument,
    eval_hermite_offset,
    lock_keep_span,
    pchip_slopes,
    validate_ir,
)


@dataclass(frozen=True)
class RampDetectionParams:
    """Calibrated short-time autocorrelation trajectory & sparse PCHIP knot fitting parameters."""

    stft_window_s: float = 2.40
    stft_hop_s: float = 0.60
    max_ramp_period_s: float = 1.10
    min_ramp_span_s: float = 3.50
    tatum_onset_blend: float = 0.55
    acf_min_overlap: float = 0.30
    octave_unfold_ac_ratio: float = 0.62
    min_ac_peak: float = 0.16
    traj_margin_s: float = 0.50
    monotonic_log_deadband: float = 0.01
    min_period_ratio_span: float = 1.22
    min_monotonic_frac: float = 0.55
    phase_scan_steps: int = 12
    min_ramp_beats: int = 5


@dataclass(frozen=True)
class SegmentHypothesis:
    """Decoded Stage-1 segment covering `[start_us, end_us]`."""

    kind: str  # "break" | "clock" | "ramp"
    start_us: int
    end_us: int
    clock: ClockHypothesis | None = None
    keyframes: tuple[L1BeatKeyframe, ...] = ()
    meter_num: int = 4
    meter_den: int = 4


def det_elem_id(prefix: str, lo_us: int, hi_us: int, tag: str) -> str:
    digest = hashlib.sha256(f"{prefix}|{lo_us}|{hi_us}|{tag}".encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def violates_unbeats(beat_us: int, hard_locks: L3HardLocks) -> bool:
    return any(
        ub.hardRadiusUs > 0 and abs(beat_us - int(ub.atUs)) < int(ub.hardRadiusUs)
        for ub in hard_locks.unbeatLocks
    )


def build_clock_keyframes_for_segment(
    clock: ClockHypothesis,
    seg_lo_us: int,
    seg_hi_us: int,
    hard_locks: L3HardLocks,
) -> list[L1BeatKeyframe] | None:
    """Build lock-satisfying `L1BeatKeyframe`s for `clock` over `[seg_lo_us, seg_hi_us]` (None if infeasible)."""
    p_us = int(clock.period_us)
    pins: list[tuple[int, str, str]] = []
    for fp in hard_locks.freePins:
        if seg_lo_us <= int(fp.atUs) <= seg_hi_us:
            pins.append((int(fp.atUs), str(fp.beatId), "free_pin"))
    for cs in hard_locks.cueSnaps:
        if seg_lo_us <= int(cs.atUs) <= seg_hi_us:
            pins.append((int(cs.atUs), str(cs.beatId), "cue_snap"))
    pins.sort(key=lambda x: x[0])

    if not pins:
        k_first = int(math.ceil((seg_lo_us - int(clock.anchor_us)) / float(p_us)))
        t_first = int(clock.anchor_us) + k_first * p_us
        if t_first > seg_hi_us:
            t_first = max(seg_lo_us, min(seg_hi_us, (seg_lo_us + seg_hi_us) // 2))
        n_beats = max(0, (seg_hi_us - t_first) // p_us)
        t_last = t_first + n_beats * p_us
        for q_chk in range(n_beats + 1):
            if violates_unbeats(t_first + q_chk * p_us, hard_locks):
                return None
        if n_beats == 0:
            return [L1BeatKeyframe(qRef=0, atUs=t_first, interpToNext="linear", downbeat=True)]
        return [
            L1BeatKeyframe(qRef=0, atUs=t_first, interpToNext="linear", downbeat=True),
            L1BeatKeyframe(qRef=n_beats, atUs=t_last, interpToNext="linear"),
        ]

    kfs: list[L1BeatKeyframe] = []
    p0_t, p0_id, p0_kind = pins[0]
    n_lead = max(0, (p0_t - seg_lo_us) // p_us)
    q_cursor = 0
    if n_lead >= 1:
        t_head = p0_t - n_lead * p_us
        if not violates_unbeats(t_head, hard_locks):
            kfs.append(L1BeatKeyframe(qRef=0, atUs=t_head, interpToNext="linear", downbeat=True))
            q_cursor = n_lead

    kfs.append(L1BeatKeyframe(qRef=q_cursor, atUs=p0_t, interpToNext="linear", pinnedBeatId=p0_id, lockKind=p0_kind))
    for idx in range(1, len(pins)):
        pt, pid, pkind = pins[idx]
        dt = pt - kfs[-1].atUs
        if dt <= 0:
            continue
        dq = max(1, int(round(float(dt) / float(p_us))))
        mean_p = float(dt) / float(dq)
        if not (MIN_UNFOLDED_PERIOD_US <= mean_p <= MAX_UNFOLDED_PERIOD_US):
            return None
        q_cursor += dq
        kfs.append(L1BeatKeyframe(qRef=q_cursor, atUs=pt, interpToNext="linear", pinnedBeatId=pid, lockKind=pkind))

    n_tail = max(0, (seg_hi_us - kfs[-1].atUs) // p_us)
    if n_tail >= 1:
        t_end = kfs[-1].atUs + n_tail * p_us
        if not violates_unbeats(t_end, hard_locks):
            kfs.append(L1BeatKeyframe(qRef=q_cursor + n_tail, atUs=t_end, interpToNext="linear"))

    for ki in range(len(kfs) - 1):
        ka, kb = kfs[ki], kfs[ki + 1]
        dq_i = kb.qRef - ka.qRef
        for step in range(dq_i + 1):
            t_chk = int(round(ka.atUs + (kb.atUs - ka.atUs) * (float(step) / float(dq_i))))
            if violates_unbeats(t_chk, hard_locks):
                return None
    return kfs


def _estimate_short_time_period_trajectory(
    t200: np.ndarray,
    ons: np.ndarray,
    fps: float,
    config: SolverV2Config,
    params: RampDetectionParams,
) -> tuple[np.ndarray, np.ndarray] | None:
    win_f = int(round(params.stft_window_s * fps))
    hop_f = int(round(params.stft_hop_s * fps))
    min_p_s = float(config.min_period_us) * 1e-6
    max_p_s = min(params.max_ramp_period_s, float(config.max_period_us) * 1e-6)
    min_l = max(3, int(round(min_p_s * fps)))
    max_l = min(win_f - 8, int(round(max_p_s * fps)))
    if max_l <= min_l + 4:
        return None

    win_times: list[float] = []
    win_periods: list[float] = []
    for st in range(0, max(1, ons.shape[0] - win_f + 1), hop_f):
        en = min(ons.shape[0], st + win_f)
        if en - st < max_l + 6:
            continue
        seg = ons[st:en] - float(np.mean(ons[st:en]))
        n_fft = 1 << (2 * seg.shape[0] - 1).bit_length()
        fo = np.fft.rfft(seg, n=n_fft)
        ac = np.fft.irfft(fo * np.conj(fo), n=n_fft)[: seg.shape[0]]
        if ac[0] <= 1e-8:
            continue
        ov = np.arange(seg.shape[0], 0, -1, dtype=np.float64) / float(seg.shape[0])
        ac_n = (ac / ac[0]) / np.maximum(ov, params.acf_min_overlap)
        best_l = min_l + int(np.argmax(ac_n[min_l:max_l]))
        if best_l // 2 >= min_l and ac_n[best_l // 2] >= params.octave_unfold_ac_ratio * ac_n[best_l]:
            best_l = best_l // 2
        if float(ac_n[best_l]) >= params.min_ac_peak:
            win_times.append(0.5 * float(t200[st] + t200[en - 1]))
            win_periods.append(float(best_l) / fps)

    if len(win_periods) < 4:
        return None
    p_arr = np.asarray(win_periods, dtype=np.float64)
    p_sm = np.array(
        [float(np.median(p_arr[max(0, i - 1) : min(p_arr.shape[0], i + 2)])) for i in range(p_arr.shape[0])],
        dtype=np.float64,
    )
    return np.asarray(win_times, dtype=np.float64), p_sm


def precompute_interval_period_trajectory(
    phi: PhiEvidence,
    f_lo_us: int,
    f_hi_us: int,
    config: SolverV2Config,
    params: RampDetectionParams | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Precompute 1D short-time period trajectory `(win_times_s, p_sm_s)` once per free interval."""
    prm = params or RampDetectionParams()
    if (f_hi_us - f_lo_us) * 1e-6 < prm.min_ramp_span_s:
        return None
    m200 = (phi.times_200 >= f_lo_us * 1e-6) & (phi.times_200 <= f_hi_us * 1e-6)
    t200 = phi.times_200[m200]
    if t200.shape[0] < 140:
        return None
    fps = 1.0 / float(t200[1] - t200[0])
    ons = phi.pulse_attack[m200].astype(np.float64) + prm.tatum_onset_blend * phi.tatum_fine[m200].astype(np.float64)
    return _estimate_short_time_period_trajectory(t200, ons, fps, config, prm)


def _collect_segment_pins(
    seg_lo_us: int,
    seg_hi_us: int,
    hard_locks: L3HardLocks,
) -> list[tuple[int, str, str]]:
    """Collect deduplicated `(atUs, beatId, lockKind)` pins inside `[seg_lo_us, seg_hi_us]`."""
    raw: list[tuple[int, str, str]] = []
    for fp in hard_locks.freePins:
        if seg_lo_us <= int(fp.atUs) <= seg_hi_us:
            raw.append((int(fp.atUs), str(fp.beatId), "free_pin"))
    for cs in hard_locks.cueSnaps:
        if seg_lo_us <= int(cs.atUs) <= seg_hi_us:
            raw.append((int(cs.atUs), str(cs.beatId), "cue_snap"))
    raw.sort(key=lambda x: x[0])
    out: list[tuple[int, str, str]] = []
    for pin in raw:
        if not out or pin[0] > out[-1][0]:
            out.append(pin)
    return out


def _build_pinned_ramp_phase(
    t200: np.ndarray,
    phase_raw: np.ndarray,
    pins: list[tuple[int, str, str]],
) -> tuple[np.ndarray, list[int]] | None:
    """Warp integrated ramp phase monotonically so every `FreePin`/`CueSnap` lands on an exact integer beat."""
    raw_pin_ph = [float(np.interp(float(pt) * 1e-6, t200, phase_raw)) for pt, _pid, _pk in pins]
    u = phase_raw - raw_pin_ph[0]
    pin_qs: list[int] = [0]
    for i in range(1, len(pins)):
        dt = pins[i][0] - pins[i - 1][0]
        dq_min = max(1, int(math.ceil(float(dt) / float(MAX_UNFOLDED_PERIOD_US))))
        dq_max = int(math.floor(float(dt) / float(MIN_UNFOLDED_PERIOD_US)))
        if dq_min > dq_max:
            return None
        est_dq = max(1, int(round(raw_pin_ph[i] - raw_pin_ph[i - 1])))
        pin_qs.append(pin_qs[-1] + max(dq_min, min(dq_max, est_dq)))

    if len(pins) == 1:
        return u, pin_qs

    u_pins = np.asarray([ph - raw_pin_ph[0] for ph in raw_pin_ph], dtype=np.float64)
    q_pins = np.asarray(pin_qs, dtype=np.float64)
    du = np.diff(u_pins)
    dq = np.diff(q_pins)
    if np.any(du <= 1e-6):
        return None
    scales = dq / du
    if np.any((scales < 0.35) | (scales > 2.85)):
        return None

    phase_pinned = np.interp(u, u_pins, q_pins)
    left_mask = u < u_pins[0]
    if bool(np.any(left_mask)):
        phase_pinned[left_mask] = q_pins[0] + (u[left_mask] - u_pins[0]) * float(scales[0])
    right_mask = u > u_pins[-1]
    if bool(np.any(right_mask)):
        phase_pinned[right_mask] = q_pins[-1] + (u[right_mask] - u_pins[-1]) * float(scales[-1])
    return phase_pinned, pin_qs


def _assemble_ramp_keyframes(
    seg_lo_us: int,
    seg_hi_us: int,
    total_beats: int,
    beat_ts: np.ndarray,
    pin_by_q: dict[int, tuple[int, str, str]],
    hard_locks: L3HardLocks,
) -> list[L1BeatKeyframe] | None:
    """Build sparse PCHIP ramp keyframes hitting every pin at `0 us` drift and honoring `Unbeat` & period bounds."""
    n_knots = min(7, max(4, total_beats // 5 + 2))
    raw_base = [int(x) for x in np.round(np.linspace(0, total_beats, n_knots))]
    pin_qs_set = set(pin_by_q.keys())
    kept_base = {
        bi
        for bi in raw_base
        if bi in pin_qs_set or bi in (0, total_beats) or all(abs(bi - pq) > 1 for pq in pin_qs_set)
    }
    knot_idxs = sorted(kept_base | pin_qs_set)

    raw_pts: list[tuple[int, int, str | None, str]] = []
    for bi in knot_idxs:
        if bi in pin_by_q:
            pt, pid, pk = pin_by_q[bi]
            raw_pts.append((bi, pt, pid, pk))
        else:
            t_u = max(seg_lo_us, min(seg_hi_us, int(round(float(beat_ts[bi]) * 1_000_000.0))))
            raw_pts.append((bi, t_u, None, "none"))

    # Prune any non-pin knot that collides with or reverses ordering against a pin knot
    cleaned: list[tuple[int, int, str | None, str]] = []
    for item in raw_pts:
        bi, t_u, pid, pk = item
        if cleaned and t_u <= cleaned[-1][1]:
            if pid is None:
                continue
            if cleaned[-1][2] is None:
                cleaned.pop()
            else:
                return None
        if cleaned and t_u <= cleaned[-1][1]:
            return None
        cleaned.append(item)

    if len(cleaned) < 3 or any(pq not in {it[0] for it in cleaned} for pq in pin_qs_set):
        return None

    kfs = [
        L1BeatKeyframe(
            qRef=bi,
            atUs=t_u,
            interpToNext="pchip" if idx_i < len(cleaned) - 1 else "linear",
            downbeat=(idx_i == 0),
            pinnedBeatId=pid,
            lockKind=pk,
        )
        for idx_i, (bi, t_u, pid, pk) in enumerate(cleaned)
    ]
    for ki in range(len(kfs) - 1):
        dq_i = kfs[ki + 1].qRef - kfs[ki].qRef
        if dq_i <= 0 or kfs[ki + 1].atUs <= kfs[ki].atUs:
            return None
        mean_p = float(kfs[ki + 1].atUs - kfs[ki].atUs) / float(dq_i)
        if not (MIN_UNFOLDED_PERIOD_US <= mean_p <= MAX_UNFOLDED_PERIOD_US):
            return None

    if hard_locks.unbeatLocks:
        qs_f = [float(kf.qRef) for kf in kfs]
        ys_f = [float(kf.atUs - kfs[0].atUs) for kf in kfs]
        slopes = pchip_slopes(qs_f, ys_f)
        for ki in range(len(kfs) - 1):
            ka, kb = kfs[ki], kfs[ki + 1]
            dq_i = kb.qRef - ka.qRef
            dy_i = float(kb.atUs - ka.atUs)
            sec_i = dy_i / float(dq_i)
            m0 = min(max(0.0, slopes[ki]), 3.0 * sec_i)
            m1 = min(max(0.0, slopes[ki + 1]), 3.0 * sec_i)
            for step in range(dq_i + 1):
                alpha = float(step) / float(dq_i)
                if ka.interpToNext == "pchip":
                    off_f = eval_hermite_offset(alpha, dy_i, float(dq_i), m0, m1)
                else:
                    off_f = dy_i * alpha
                t_chk = ka.atUs + int(math.floor(off_f + 0.5))
                if violates_unbeats(t_chk, hard_locks):
                    return None
    return kfs


def detect_sparse_pchip_ramp_segment(
    phi: PhiEvidence,
    seg_lo_us: int,
    seg_hi_us: int,
    hard_locks: L3HardLocks,
    config: SolverV2Config,
    precomputed_traj: tuple[np.ndarray, np.ndarray] | None = None,
    params: RampDetectionParams | None = None,
) -> SegmentHypothesis | None:
    """Detect smooth variable-tempo accelerando/ritardando and fit sparse `dq > 1` `pchip` control knots."""
    prm = params or RampDetectionParams()
    if (seg_hi_us - seg_lo_us) * 1e-6 < prm.min_ramp_span_s:
        return None
    pins = _collect_segment_pins(seg_lo_us, seg_hi_us, hard_locks)

    if precomputed_traj is not None:
        wt_all, p_all = precomputed_traj
        m_w = (wt_all >= seg_lo_us * 1e-6 - prm.traj_margin_s) & (wt_all <= seg_hi_us * 1e-6 + prm.traj_margin_s)
        if int(np.sum(m_w)) < 4:
            return None
        win_times, p_sm = wt_all[m_w], p_all[m_w]
    else:
        traj = precompute_interval_period_trajectory(phi, seg_lo_us, seg_hi_us, config, prm)
        if traj is None:
            return None
        win_times, p_sm = traj

    m200 = (phi.times_200 >= seg_lo_us * 1e-6) & (phi.times_200 <= seg_hi_us * 1e-6)
    t200 = phi.times_200[m200]
    if t200.shape[0] < 100:
        return None
    fps = 1.0 / float(t200[1] - t200[0])

    ratio_span = float(np.max(p_sm) / max(float(np.min(p_sm)), 1e-4))
    diffs = np.diff(np.log(p_sm))
    same_sign_frac = max(
        float(np.mean(diffs > prm.monotonic_log_deadband)),
        float(np.mean(diffs < -prm.monotonic_log_deadband)),
    )
    if ratio_span < prm.min_period_ratio_span or same_sign_frac < prm.min_monotonic_frac:
        return None

    min_p_s = float(config.min_period_us) * 1e-6
    ons_seg = phi.pulse_attack[m200].astype(np.float64) + prm.tatum_onset_blend * phi.tatum_fine[m200].astype(np.float64)
    p_interp = np.interp(t200, win_times, p_sm)
    phase_raw = np.cumsum((1.0 / fps) / np.maximum(p_interp, min_p_s))

    pin_by_q: dict[int, tuple[int, str, str]] = {}
    if pins:
        pinned_res = _build_pinned_ramp_phase(t200, phase_raw, pins)
        if pinned_res is None:
            return None
        phase_cum, pin_qs = pinned_res
        q_first = min(pin_qs[0], int(math.ceil(float(phase_cum[0]))))
        q_last = max(pin_qs[-1], int(math.floor(float(phase_cum[-1]))))
        pin_by_q = {q_p - q_first: pin for q_p, pin in zip(pin_qs, pins)}
    else:
        best_phi0 = 0.0
        best_on_sc = -1e9
        for phi0 in np.linspace(0.0, 1.0, prm.phase_scan_steps, endpoint=False):
            ph_c = phase_raw + float(phi0)
            q_st, q_en = int(math.ceil(float(ph_c[0]))), int(math.floor(float(ph_c[-1])))
            if q_en - q_st < prm.min_ramp_beats - 1:
                continue
            bts = np.interp(np.arange(q_st, q_en + 1, dtype=np.float64), ph_c, t200)
            sc = float(np.mean(np.interp(bts, t200, ons_seg)))
            if sc > best_on_sc:
                best_on_sc = sc
                best_phi0 = float(phi0)
        phase_cum = phase_raw + best_phi0
        q_first, q_last = int(math.ceil(float(phase_cum[0]))), int(math.floor(float(phase_cum[-1])))

    total_beats = q_last - q_first
    if total_beats < prm.min_ramp_beats:
        return None

    beat_qs = np.arange(0, total_beats + 1, dtype=np.int64)
    beat_ts = np.interp((beat_qs + q_first).astype(np.float64), phase_cum, t200)
    kfs = _assemble_ramp_keyframes(seg_lo_us, seg_hi_us, total_beats, beat_ts, pin_by_q, hard_locks)
    if kfs is None:
        return None

    p_mid_us = max(config.min_period_us, min(config.max_period_us, int(round(float(np.median(p_sm)) * 1_000_000.0))))
    ramp_clock = ClockHypothesis(
        period_us=p_mid_us, phase01=0.0, anchor_us=kfs[0].atUs, meter_numerator=4, meter_denominator=4, source="pchip_ramp"
    )
    return SegmentHypothesis(
        kind="ramp", start_us=seg_lo_us, end_us=seg_hi_us, clock=ramp_clock, keyframes=tuple(kfs), meter_num=4, meter_den=4
    )


def prepare_base_and_free_intervals(
    base_doc: RhythmGrammarDocument,
    scope_us: tuple[int, int],
    hard_locks: L3HardLocks,
) -> tuple[RhythmGrammarDocument, list[tuple[int, int]]]:
    """Materialize any unsplit or layer-updated `Keep` spans on `base_doc` and compute editable intervals in `scope_us`."""
    prepared = copy.deepcopy(base_doc)
    existing_keep_specs = {(kl.rangeUs, tuple(kl.verifiedLayers)) for kl in prepared.l3HardLocks.keepLocks}
    for kl in hard_locks.keepLocks:
        spec = (kl.rangeUs, tuple(kl.verifiedLayers))
        if kl.validity == "valid" and spec not in existing_keep_specs:
            locked = lock_keep_span(
                prepared, kl.rangeUs[0], kl.rangeUs[1], verified_layers=kl.verifiedLayers, stage=kl.stage, keep_id=kl.id
            )
            assert isinstance(locked, RhythmGrammarDocument)
            prepared = locked
            existing_keep_specs = {(k.rangeUs, tuple(k.verifiedLayers)) for k in prepared.l3HardLocks.keepLocks}

    lo_us, hi_us = scope_us
    protected = sorted(
        (int(kl.rangeUs[0]), int(kl.rangeUs[1]))
        for kl in prepared.l3HardLocks.keepLocks
        if kl.validity == "valid" and kl.rangeUs[1] > lo_us and kl.rangeUs[0] < hi_us
    )
    merged_prot: list[tuple[int, int]] = []
    for p0, p1 in protected:
        c0, c1 = max(lo_us, p0), min(hi_us, p1)
        if merged_prot and c0 <= merged_prot[-1][1] + 1:
            merged_prot[-1] = (merged_prot[-1][0], max(merged_prot[-1][1], c1))
        else:
            merged_prot.append((c0, c1))

    free_ivs: list[tuple[int, int]] = []
    cur = lo_us
    for p0, p1 in merged_prot:
        if p0 - 1 > cur + 100_000:
            free_ivs.append((cur, p0 - 1))
        cur = p1 + 1
    if hi_us > cur + 100_000:
        free_ivs.append((cur, hi_us))
    return prepared, free_ivs


def assemble_skeleton_document(
    prepared_base: RhythmGrammarDocument,
    scope_us: tuple[int, int],
    segments_by_free_iv: list[tuple[tuple[int, int], list[SegmentHypothesis]]],
    hard_locks: L3HardLocks,
    variant_tag: str,
) -> RhythmGrammarDocument | None:
    """Splice decoded Stage-1 segments into `prepared_base` preserving exterior & `Keep` spans to `0 us`."""
    lo_us, hi_us = scope_us
    doc = copy.deepcopy(prepared_base)
    doc.l3HardLocks = copy.deepcopy(hard_locks)

    preserved_tl: list[L1TimelineElement] = []
    preserved_ep_ids: set[str] = set()
    for el in doc.l1Timeline:
        if isinstance(el, (L1BreakSpan, L1PulseEpoch)):
            r0, r1 = el.rangeUs
            if el.lockedByKeepSpanId is not None or r1 <= lo_us or r0 >= hi_us:
                preserved_tl.append(copy.deepcopy(el))
                if isinstance(el, L1PulseEpoch):
                    preserved_ep_ids.add(el.id)
            else:
                if r0 < lo_us and isinstance(el, L1BreakSpan):
                    preserved_tl.append(L1BreakSpan(id=det_elem_id("brk_pre", r0, lo_us, variant_tag), rangeUs=(r0, lo_us)))
                if r1 > hi_us and isinstance(el, L1BreakSpan):
                    preserved_tl.append(L1BreakSpan(id=det_elem_id("brk_post", hi_us, r1, variant_tag), rangeUs=(hi_us, r1)))
        elif el.lockedByKeepSpanId is not None or el.atUs < lo_us or el.atUs > hi_us:
            preserved_tl.append(copy.deepcopy(el))

    new_gauges = {eid: copy.deepcopy(g) for eid, g in doc.l0Gauges.items() if eid in preserved_ep_ids}
    new_ms = [copy.deepcopy(ms) for ms in doc.l2MicroSpans if ms.epochId in preserved_ep_ids]

    emitted_els: list[L1TimelineElement] = []
    for (_f_lo, _f_hi), segs in segments_by_free_iv:
        for s_idx, seg in enumerate(segs):
            if seg.end_us <= seg.start_us:
                continue
            if seg.kind == "break":
                emitted_els.append(
                    L1BreakSpan(id=det_elem_id("brk", seg.start_us, seg.end_us, f"{variant_tag}_{s_idx}"), rangeUs=(seg.start_us, seg.end_us))
                )
            else:
                eid = det_elem_id("ep", seg.start_us, seg.end_us, f"{variant_tag}_{s_idx}")
                p_tail = int(seg.clock.period_us) if seg.clock is not None else 500_000
                if len(seg.keyframes) >= 2:
                    ka, kb = seg.keyframes[-2], seg.keyframes[-1]
                    p_tail = int(round(float(kb.atUs - ka.atUs) / float(max(1, kb.qRef - ka.qRef))))
                p_tail = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, p_tail))

                p_head = p_tail
                if len(seg.keyframes) >= 2:
                    k0, k1 = seg.keyframes[0], seg.keyframes[1]
                    p_head = int(round(float(k1.atUs - k0.atUs) / float(max(1, k1.qRef - k0.qRef))))
                p_head = max(MIN_UNFOLDED_PERIOD_US, min(MAX_UNFOLDED_PERIOD_US, p_head))

                junc = (
                    "song_start"
                    if seg.start_us == 0
                    else ("post_break" if (s_idx > 0 and segs[s_idx - 1].kind == "break") else "phase_reset")
                )
                emitted_els.append(
                    L1PulseEpoch(
                        id=eid,
                        rangeUs=(seg.start_us, seg.end_us),
                        junctionFromPrev=junc,
                        keyframes=copy.deepcopy(list(seg.keyframes)),
                        tailBeatSpanUs=p_tail,
                        headBeatSpanUs=p_head,
                    )
                )
                new_gauges[eid] = L0EpochGauge(
                    epochId=eid,
                    meter=MeterSpec(numerator=seg.meter_num, denominator=seg.meter_den),
                    downbeatModQ=int(seg.keyframes[0].qRef % max(1, seg.meter_num)) if seg.keyframes else 0,
                )

    all_els = sorted(preserved_tl + emitted_els, key=lambda el: (el.atUs, el.atUs) if hasattr(el, "atUs") else el.rangeUs)
    doc.l1Timeline = all_els
    doc.l0Gauges = new_gauges
    doc.l2MicroSpans = new_ms
    doc.l3ObservationMasks = [m for m in doc.l3ObservationMasks if m.epochId in preserved_ep_ids]
    return None if validate_ir(doc) else doc
