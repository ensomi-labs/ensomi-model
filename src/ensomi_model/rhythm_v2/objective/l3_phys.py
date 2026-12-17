# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibrated generative Layer 1 + Layer 2 metrical objective (`L3PhysObjective`).

Evaluates `(doc, phi, scope_us)` in unified nat currency (lower = better) using ONLY
`PhiEvidence` streams and `rhythm-grammar-ir.v1` rendering (zero raw DSP imports,
zero Layer-3 bar-by-bar surface accent leakage). Also exposes the exact 16-feature
additive vector decomposition consumed by `DecoupledL1EBM`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from ..contracts import L3ScoreBreakdown, PhiEvidence
from ..ir import (
    MAX_UNFOLDED_PERIOD_US, MIN_UNFOLDED_PERIOD_US, L1BreakSpan, L1PulseEpoch,
    RenderedBeat, RenderedGrammar, RenderedMicroEvent, RhythmGrammarDocument, render_grammar,
)
from ..ir.render import _render_grammar_unchecked
from .l3_cache import ScopeAcousticCache, _phi_cache_fingerprint, get_scope_cache

_AFF_BEAT = np.array([0.34, 0.26, 0.24, 0.16], dtype=np.float64) * 0.58
_AFF_GHEAD = np.array([0.28, 0.30, 0.24, 0.18], dtype=np.float64) * 0.56
_AFF_TUPLET = np.array([0.22, 0.18, 0.38, 0.22], dtype=np.float64) * 0.48
_AFF_SUB_HALF = np.array([0.20, 0.20, 0.26, 0.34], dtype=np.float64) * 0.46
_AFF_SUB_SLOW = np.array([0.10, 0.12, 0.24, 0.54], dtype=np.float64) * 0.40
_LAM_BG_200 = np.array([1.40, 1.35, 1.35, 1.45], dtype=np.float64)

_POISSON_200_WEIGHT, _UNVOICED_GROUPED_BEAT_SCALE, _COINCIDENT_DEDUP_TOL_S = 0.55, 0.15, 0.010
_BEAT_SIGMA_S, _ACCENT_SIGMA_S, _SUB_SIGMA_MIN_S, _SUB_SIGMA_MAX_S = 0.014, 0.013, 0.006, 0.011
_SIGMA_CAP_MAX_S, _SUB_SIGMA_DT_RATIO, _FAST_ROLL_CUTOFF_S = 0.045, 0.25, 0.055

_ROLL_400_WEIGHT, _ROLL_BG_RATE_400, _ROLL_COMPENSATOR = 0.58, 2.00, 0.46
_ROLL_SIGMA_MIN_S, _ROLL_SIGMA_MAX_S, _ROLL_RETRIG_FLOOR, _ROLL_RETRIG_GAIN = 0.0025, 0.0070, 0.18, 1.32
_ROLL_CPREV_LO, _ROLL_CPREV_SPAN = 0.16, 0.34
_RETRIG_MIN_DT_S, _RETRIG_MAX_DT_S, _RETRIG_MAX_WIN_S, _RETRIG_MAX_SHIFT_S, _RETRIG_ENV_SCALE = 0.006, 0.070, 0.025, 0.0015, 0.88

_BEAT_QUALITY_WEIGHT, _BEAT_REF_PERIOD_S, _BEAT_BASELINE_FLOOR, _BEAT_BASELINE_MARGIN = 1.45, 0.55, 0.20, 0.08
_VIRTUAL_BEAT_COST, _BEAT_SOFTMIN_TEMP = 0.03, 0.25
_REGIME_MEAN_BLEND, _REGIME_P85_BLEND, _BREAK_LLR_WEIGHT, _BREAK_EQUILIBRIUM = 0.55, 0.45, 3.40, 0.52
_PULSE_QUIET_FLOOR, _PULSE_QUIET_WEIGHT = 0.48, 3.00

_KIN_CURVATURE_WEIGHT, _PHYS_BOUND_WEIGHT, _PHYS_LOW_SCALE_S, _PHYS_HIGH_SCALE_S = 12.0, 20.0, 0.050, 0.250
_MDL_SEGMENT_NATS, _MDL_KNOT_NATS = 1.45, 0.80
_MDL_DIV_LOG2_BITS, _MDL_GROUP_DIV_LOG2_BITS, _MDL_SUBSTRATE_WEIGHT, _MDL_ROLL_SPAN_NATS = 0.80, 0.60, 0.50, 0.90

_SSM_BAR_WEIGHT, _SSM_MIN_BAR_S, _SSM_MAX_BAR_S = 36.0, 0.68, 5.40
_SSM_1BAR_WEIGHT, _SSM_2BAR_WEIGHT = 0.65, 0.35
_SSM_HYPER_MIN_HALF_S, _SSM_HYPER_RATIO, _SSM_HYPER_WEIGHT = 1.30, 0.45, 0.50
_SSM_SELF_WEIGHT, _SSM_SELF_FLOOR = 0.65, 0.03
_SSM_SUBBAR_CUTOFF_S, _SSM_SUBBAR_RATIO, _SSM_SUBBAR_WEIGHT = 1.25, 1.25, 0.45
_SSM_EXPLICIT_METER_BONUS, _SSM_MAX_PERIOD_CV = 0.015, 0.15
_SSM_SUBHARM_MIN_P_S, _SSM_SUBHARM_MIN_SUB_S, _SSM_SUBHARM_AC_FLOOR = 0.52, 0.185, 0.13
_SSM_SUBHARM_RATIO, _SSM_SUBHARM_OFFSET, _SSM_SUBHARM_REF_P_S, _SSM_SUBHARM_WEIGHT = 0.52, 0.09, 0.65, 16.0

_HIT_SIGMA_S, _HIT_OUTLIER_EPS, _HIT_MIN_TATUM_S = 0.016, 0.02, 0.075
_HIT_MACRO_BONUS, _HIT_FIRST_MACRO_BONUS, _HIT_PRECISION_WEIGHT, _HIT_FALLBACK_NATS = 0.28, 0.32, 2.20, 12.0
_Q_EPS, _SAFE_FLOOR = 1e-9, 1e-4


_RETRIG_PAIR_CACHE: dict[tuple[int, int, int, int], float] = {}


def _compute_retrigger_coherence(phi: PhiEvidence, event_times_s: np.ndarray) -> np.ndarray:
    """Evaluate `cPrev` in [0, 1] from Phase B `(T400,)` roll prob or Phase A `hf_retrig_wav` / `hf_roll_density`."""
    n_ev = event_times_s.shape[0]
    if n_ev == 0:
        return np.zeros(0, dtype=np.float64)
    if phi.hf_retrig_wav.shape[0] == phi.times_400.shape[0]:
        return np.clip(np.interp(event_times_s, phi.times_400, phi.hf_retrig_wav.astype(np.float64)), 0.0, 1.0)

    out = np.zeros(n_ev, dtype=np.float64)
    hf_wav = phi.hf_retrig_wav
    n_wav = hf_wav.shape[0]
    if n_ev < 2 or n_wav < 128:
        return out
    dts = np.diff(event_times_s)
    fast_idx = np.where((dts >= _RETRIG_MIN_DT_S) & (dts <= _RETRIG_MAX_DT_S))[0]
    if fast_idx.size == 0:
        return out

    sr = float(phi.sr)
    max_shift = max(2, int(round(_RETRIG_MAX_SHIFT_S * sr)))
    shift_step = max(1, max_shift // 6)
    t4, d4 = phi.times_400, phi.hf_roll_density
    fps_400 = (1.0 / float(t4[1] - t4[0])) if t4.shape[0] >= 2 else 400.0
    wav_id = id(hf_wav)

    for i in fast_idx.tolist():
        dt_s = float(dts[i])
        eff_win_s = min(dt_s * 0.85, _RETRIG_MAX_WIN_S)
        win_len = max(32, int(round(eff_win_s * sr)))
        i0, i1 = int(round((float(event_times_s[i]) - phi.start_s) * sr)), int(round((float(event_times_s[i + 1]) - phi.start_s) * sr))
        if min(i0, i1) < max_shift or max(i0, i1) + win_len + max_shift >= n_wav:
            continue
        p_key = (wav_id, i0, i1, win_len)
        best_r = _RETRIG_PAIR_CACHE.get(p_key)
        if best_r is None:
            aw = hf_wav[i0 : i0 + win_len].astype(np.float64)
            aw -= float(np.mean(aw))
            naw = float(np.linalg.norm(aw))
            if naw < 1e-6:
                continue
            bw_mat = np.lib.stride_tricks.sliding_window_view(hf_wav[i1 - max_shift : i1 + max_shift + win_len], win_len)[::shift_step].astype(np.float64)
            bw_c = bw_mat - np.mean(bw_mat, axis=1, keepdims=True)
            nbw = np.linalg.norm(bw_c, axis=1)
            valid_b = nbw > 1e-6
            best_r = float(np.max(np.abs((bw_c[valid_b] @ aw) / (naw * nbw[valid_b])))) if bool(np.any(valid_b)) else 0.0
            w4 = max(3, int(round(eff_win_s * fps_400)))
            j0, j1 = int(np.searchsorted(t4, float(event_times_s[i]))), int(np.searchsorted(t4, float(event_times_s[i + 1])))
            if 0 <= min(j0, j1) and max(j0, j1) + w4 <= d4.shape[0]:
                ad, bd = d4[j0 : j0 + w4].astype(np.float64), d4[j1 : j1 + w4].astype(np.float64)
                nad, nbd = float(np.linalg.norm(ad)), float(np.linalg.norm(bd))
                if min(nad, nbd) > 1e-6:
                    best_r = max(best_r, _RETRIG_ENV_SCALE * float(np.dot(ad, bd)) / (nad * nbd))
            if len(_RETRIG_PAIR_CACHE) >= 2048:
                _RETRIG_PAIR_CACHE.clear()
            _RETRIG_PAIR_CACHE[p_key] = best_r
        out[i], out[i + 1] = max(out[i], best_r), max(out[i + 1], best_r)
    return np.clip(out, 0.0, 1.0)


def _partition_200_and_400_events(
    doc: RhythmGrammarDocument, beats_in: list[RenderedBeat], micro_in: list[RenderedMicroEvent]
) -> tuple[list[float], list[np.ndarray], list[float], list[float]]:
    """Partition rendered Layer 1+2 events into 200 Hz macro/sub events and <55 ms 400 Hz fast-roll ticks."""
    grouped_ivs = [
        (ms.epochId, ms.qStart.to_float(), ms.qEnd.to_float())
        for ms in doc.l2MicroSpans
        if ms.grouping is not None or ms.spanTuplets
    ]
    gh_ts = np.array([m.atUs * 1e-6 for m in micro_in if m.kind == "group_head"], dtype=np.float64)
    ev_200_t: list[float] = []
    ev_200_aff: list[np.ndarray] = []
    ev_200_sig: list[float] = []

    for b in beats_in:
        bt = b.atUs * 1e-6
        if gh_ts.size > 0 and float(np.min(np.abs(gh_ts - bt))) <= _COINCIDENT_DEDUP_TOL_S:
            continue
        in_grp = any(eid == b.epochId and q0 - _Q_EPS <= b.q < q1 - _Q_EPS for eid, q0, q1 in grouped_ivs)
        ev_200_t.append(bt)
        ev_200_aff.append(_AFF_BEAT * _UNVOICED_GROUPED_BEAT_SCALE if in_grp else _AFF_BEAT)
        ev_200_sig.append(_BEAT_SIGMA_S)

    sub_by_span: dict[str, list[RenderedMicroEvent]] = {}
    for m in micro_in:
        mt = m.atUs * 1e-6
        if m.kind == "group_head":
            ev_200_t.append(mt)
            ev_200_aff.append(_AFF_GHEAD)
            ev_200_sig.append(_ACCENT_SIGMA_S)
        elif m.kind.startswith("tuplet_"):
            ev_200_t.append(mt)
            ev_200_aff.append(_AFF_TUPLET)
            ev_200_sig.append(_ACCENT_SIGMA_S)
        elif m.kind.startswith("sub_1_"):
            sub_by_span.setdefault(m.microSpanId, []).append(m)

    beats_ts = np.array([b.atUs * 1e-6 for b in beats_in], dtype=np.float64)
    fast_400_t: list[float] = []
    for ms_evs in sub_by_span.values():
        ordered = sorted(ms_evs, key=lambda x: x.atUs)
        ts_sp = np.array([x.atUs * 1e-6 for x in ordered], dtype=np.float64)
        div_val = int(ordered[0].division or 4)
        if ts_sp.shape[0] >= 2:
            dt_sp = float(np.median(np.diff(ts_sp)))
        elif beats_ts.shape[0] >= 2:
            dt_sp = float(np.median(np.diff(beats_ts))) / float(max(1, div_val))
        else:
            dt_sp = 0.5 / float(max(1, div_val))

        if dt_sp < _FAST_ROLL_CUTOFF_S:
            fast_400_t.extend(float(t_v) for t_v in ts_sp)
        else:
            sig_sub = min(_SUB_SIGMA_MAX_S, max(_SUB_SIGMA_MIN_S, _SUB_SIGMA_DT_RATIO * dt_sp))
            for ev_m, t_v in zip(ordered, ts_sp):
                if gh_ts.size > 0 and float(np.min(np.abs(gh_ts - t_v))) <= _COINCIDENT_DEDUP_TOL_S:
                    continue
                is_half_beat = div_val >= 4 and abs((float(ev_m.q) % 1.0) - 0.5) <= _HIT_OUTLIER_EPS
                ev_200_t.append(float(t_v))
                ev_200_aff.append(_AFF_SUB_HALF if is_half_beat else _AFF_SUB_SLOW)
                ev_200_sig.append(sig_sub)
    return ev_200_t, ev_200_aff, ev_200_sig, fast_400_t


def _score_poisson_200_terms(
    cache: ScopeAcousticCache, ev_t: list[float], ev_aff: list[np.ndarray], ev_sig: list[float]
) -> tuple[float, float, float, float, float]:
    """Vectorized 200 Hz 4-stream Functional Poisson compensator & per-stream rewards."""
    ts_sc = cache.ts_200
    n_sc = ts_sc.shape[0]
    if n_sc < 2 or not ev_t:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    dt_200, y_200, t0 = cache.dt_200, cache.y_200, float(ts_sc[0])
    ev_t_arr = np.asarray(ev_t, dtype=np.float64)
    ev_aff_mat = np.asarray(ev_aff, dtype=np.float64)
    ev_sig_base = np.asarray(ev_sig, dtype=np.float64)
    comp = float(np.sum(ev_aff_mat))

    if cache.sigma_200.shape[0] == n_sc:
        sig_at_ev = np.clip(np.interp(ev_t_arr, ts_sc, cache.sigma_200), _SUB_SIGMA_MIN_S, _SIGMA_CAP_MAX_S)
        ratio = sig_at_ev / max(_BEAT_SIGMA_S, _SAFE_FLOOR)
        sub_cap = np.where(ev_sig_base >= 0.0125, _SIGMA_CAP_MAX_S, np.minimum(_SIGMA_CAP_MAX_S, 2.5 * ev_sig_base))
        ev_sig_arr = np.clip(ev_sig_base * ratio, _SUB_SIGMA_MIN_S, sub_cap)
    else:
        ev_sig_arr = ev_sig_base

    centers = np.round((ev_t_arr - t0) / dt_200).astype(np.int64)
    idx_mat = centers[:, None] + np.arange(-30, 31, dtype=np.int64)[None, :]
    valid = (idx_mat >= 0) & (idx_mat < n_sc)
    idx_clamped = np.clip(idx_mat, 0, n_sc - 1)
    z = (ts_sc[idx_clamped] - ev_t_arr[:, None]) / ev_sig_arr[:, None]
    raw_k = np.where(valid, np.exp(-0.5 * z * z), 0.0)
    area = np.sum(raw_k, axis=1, keepdims=True) * dt_200
    kern = np.where(area > _Q_EPS, raw_k / np.maximum(area, _Q_EPS), 0.0)

    lam_sig = np.zeros_like(y_200)
    flat_idx = idx_clamped.reshape(-1)
    for c_idx in range(4):
        np.add.at(lam_sig[c_idx], flat_idx, (ev_aff_mat[:, c_idx : c_idx + 1] * kern).reshape(-1))
    rew = np.sum(y_200 * np.log1p(lam_sig / _LAM_BG_200[:, None]), axis=1) * dt_200
    w = _POISSON_200_WEIGHT
    return float(w * comp), float(-w * rew[0]), float(-w * rew[1]), float(-w * rew[2]), float(-w * rew[3])


def _score_roll_400(phi: PhiEvidence, cache: ScopeAcousticCache, fast_400_t: list[float]) -> float:
    if not fast_400_t or cache.ts_400.shape[0] < 2:
        return 0.0
    ts_sc4, dt_400, y_400 = cache.ts_400, cache.dt_400, cache.y_400
    n_sc4, t0_4 = ts_sc4.shape[0], float(ts_sc4[0])
    fast_ts = np.sort(np.asarray(fast_400_t, dtype=np.float64))
    cprev = _compute_retrigger_coherence(phi, fast_ts)
    if fast_ts.shape[0] >= 2:
        gaps = np.diff(fast_ts)
        f_dts = np.minimum(np.concatenate([[gaps[0]], gaps]), np.concatenate([gaps, [gaps[-1]]]))
    else:
        f_dts = np.array([0.030], dtype=np.float64)

    lam_sig_400 = np.zeros_like(y_400)
    comp_400 = 0.0
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for tk, cp_k, dtk in zip(fast_ts, cprev, f_dts):
        sig_k = min(_ROLL_SIGMA_MAX_S, max(_ROLL_SIGMA_MIN_S, _SUB_SIGMA_DT_RATIO * float(dtk)))
        g_retrig = _ROLL_RETRIG_FLOOR + _ROLL_RETRIG_GAIN * float(np.clip((float(cp_k) - _ROLL_CPREV_LO) / _ROLL_CPREV_SPAN, 0.0, 1.0))
        alpha_sig = _ROLL_COMPENSATOR * g_retrig
        rad = 4.0 * sig_k
        i0 = max(0, int(math.floor((float(tk) - rad - t0_4) / dt_400)))
        i1 = min(n_sc4, int(math.ceil((float(tk) + rad - t0_4) / dt_400)) + 1)
        if i1 > i0:
            z = (ts_sc4[i0:i1] - float(tk)) / sig_k
            lam_sig_400[i0:i1] += alpha_sig * np.exp(-0.5 * z * z) * (inv_sqrt2pi / sig_k)
            comp_400 += _ROLL_COMPENSATOR
    reward_400 = float(np.sum(y_400 * np.log1p(lam_sig_400 / _ROLL_BG_RATE_400)) * dt_400)
    return _ROLL_400_WEIGHT * (comp_400 - reward_400)


def _score_beat_quality_and_regime_terms(
    doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    cache: ScopeAcousticCache,
    beats_in: list[RenderedBeat],
    lo_s: float,
    hi_s: float,
) -> tuple[float, float, float]:
    """Compute intensive L1 beat quality (`e_beat_q`), break-span LLR (`e_break_act`), and quiet pulse penalty (`e_pulse_quiet`)."""
    t_sc = cache.ts_200
    if t_sc.shape[0] < 4:
        return 0.0, 0.0, 0.0
    e_beat_q = 0.0
    if beats_in:
        by_ep: dict[str, list[float]] = {}
        for b in beats_in:
            by_ep.setdefault(b.epochId, []).append(b.atUs * 1e-6)
        for el in doc.l1Timeline:
            if not isinstance(el, L1PulseEpoch):
                continue
            ep_ts = by_ep.get(el.id, [])
            dur_ep = max(0.0, min(hi_s, el.rangeUs[1] * 1e-6) - max(lo_s, el.rangeUs[0] * 1e-6))
            if not ep_ts or dur_ep <= _PHYS_LOW_SCALE_S:
                continue
            bt_arr = np.asarray(ep_ts, dtype=np.float64)
            med_p = float(np.median(np.diff(bt_arr))) if bt_arr.shape[0] >= 2 else 0.5
            cov_scale = min(1.0, _BEAT_REF_PERIOD_S / max(med_p, 0.10))
            vals = np.interp(bt_arr, t_sc, cache.s_peak_l1)
            e_anc = -(vals - max(_BEAT_BASELINE_FLOOR, cache.base_med_l1 + _BEAT_BASELINE_MARGIN))
            e_virt = np.full_like(e_anc, _VIRTUAL_BEAT_COST)
            free_b = -_BEAT_SOFTMIN_TEMP * np.logaddexp(-e_virt / _BEAT_SOFTMIN_TEMP, -e_anc / _BEAT_SOFTMIN_TEMP)
            e_beat_q += float(_BEAT_QUALITY_WEIGHT * dur_ep * cov_scale * float(np.mean(free_b)))

    e_break_act = e_pulse_quiet = 0.0
    p_act, t_all_200 = phi.pulse_active, phi.times_200
    for el in doc.l1Timeline:
        r0, r1 = max(lo_s, el.rangeUs[0] * 1e-6), min(hi_s, el.rangeUs[1] * 1e-6)
        if r1 - r0 <= 0.12:
            continue
        i0 = int(np.searchsorted(t_all_200, r0, side="left"))
        i1 = int(np.searchsorted(t_all_200, r1, side="right"))
        if i1 <= i0:
            continue
        seg_act = p_act[i0:i1].astype(np.float64)
        score_act = _REGIME_MEAN_BLEND * float(np.mean(seg_act)) + _REGIME_P85_BLEND * float(np.percentile(seg_act, 85))
        if isinstance(el, L1BreakSpan):
            e_break_act += (r1 - r0) * _BREAK_LLR_WEIGHT * (score_act - _BREAK_EQUILIBRIUM)
        elif isinstance(el, L1PulseEpoch):
            e_pulse_quiet += (r1 - r0) * _PULSE_QUIET_WEIGHT * float(np.mean(np.maximum(0.0, _PULSE_QUIET_FLOOR - seg_act)))
    return e_beat_q, e_break_act, e_pulse_quiet


def _score_l1_kinematics_phys_mdl(
    doc: RhythmGrammarDocument, beats_in: list[RenderedBeat], lo_us: int, hi_us: int
) -> tuple[float, float, float]:
    min_p_s, max_p_s = float(MIN_UNFOLDED_PERIOD_US) * 1e-6, float(MAX_UNFOLDED_PERIOD_US) * 1e-6
    by_ep: dict[str, list[float]] = {}
    for b in beats_in:
        by_ep.setdefault(b.epochId, []).append(b.atUs * 1e-6)
    e_kin = e_phys = 0.0
    for ts in by_ep.values():
        if len(ts) < 2:
            continue
        ps = np.diff(np.asarray(ts, dtype=np.float64))
        low_mask, high_mask = ps < min_p_s, ps > max_p_s
        if bool(np.any(low_mask)):
            e_phys += float(np.sum(_PHYS_BOUND_WEIGHT * (((min_p_s - ps[low_mask]) / _PHYS_LOW_SCALE_S) ** 3)))
        if bool(np.any(high_mask)):
            e_phys += float(np.sum(_PHYS_BOUND_WEIGHT * (((ps[high_mask] - max_p_s) / _PHYS_HIGH_SCALE_S) ** 3)))
        if ps.shape[0] >= 3:
            d2 = np.diff(np.log(np.maximum(ps, _SAFE_FLOOR)), n=2)
            e_kin += float(np.sum(_KIN_CURVATURE_WEIGHT * (d2 * d2)))

    n_segs = n_excess_knots = 0
    for el in doc.l1Timeline:
        r0, r1 = el.rangeUs
        if r1 <= lo_us + 50_000 or r0 >= hi_us - 50_000:
            continue
        n_segs += 1
        if isinstance(el, L1PulseEpoch):
            in_kfs = [kf for kf in el.keyframes if lo_us - 500_000 <= kf.atUs <= hi_us + 500_000]
            n_excess_knots += max(0, max(2, len(in_kfs)) - 2)
    return e_kin, e_phys, _MDL_SEGMENT_NATS * float(max(0, n_segs - 1)) + _MDL_KNOT_NATS * float(n_excess_knots)


def _query_lag_curve(lags: np.ndarray, curve: np.ndarray, target_s: float) -> float:
    n_c = curve.shape[0]
    if n_c == 0 or target_s < float(lags[0]) or target_s > float(lags[-1]):
        return 0.0
    step = float(lags[1] - lags[0]) if n_c >= 2 else float(lags[0])
    idx = max(0, min(n_c - 1, int(round((target_s - float(lags[0])) / max(step, _Q_EPS)))))
    return float(np.max(curve[max(0, idx - 1) : min(n_c, idx + 2)]))


def _query_onset_ac(ons_ac: np.ndarray, fps_200: float, lag_s: float) -> float:
    lf = int(round(lag_s * fps_200))
    if lf <= 3 or lf >= ons_ac.shape[0] - 4:
        return 0.0
    return float(np.max(ons_ac[max(1, lf - 2) : min(ons_ac.shape[0], lf + 3)]))


def _eval_single_period_bar_ssm(
    p_s: float,
    cand_ms: tuple[int, ...],
    explicit_m: int | None,
    ssm_lags: np.ndarray,
    ssm_c: np.ndarray,
    ons_ac: np.ndarray,
    fps_200: float,
) -> tuple[float, float]:
    best_dom = 0.0
    max_lag_s = float(ssm_lags[-1]) if ssm_lags.size > 0 else 0.0
    for m in cand_ms:
        t_bar = float(m) * p_s
        if not (_SSM_MIN_BAR_S <= t_bar <= _SSM_MAX_BAR_S):
            continue
        s1 = _query_lag_curve(ssm_lags, ssm_c, t_bar)
        s2 = _query_lag_curve(ssm_lags, ssm_c, 2.0 * t_bar) if (2.0 * t_bar <= max_lag_s) else s1
        s_half = _query_lag_curve(ssm_lags, ssm_c, 0.5 * t_bar) if (0.5 * t_bar >= _SSM_HYPER_MIN_HALF_S) else 0.0
        hyper_pen = _SSM_HYPER_WEIGHT * s_half if (s_half >= _SSM_HYPER_RATIO * max(s1, _HIT_OUTLIER_EPS)) else 0.0
        s_self = _query_lag_curve(ssm_lags, ssm_c, p_s) if p_s >= _SSM_MIN_BAR_S else 0.0
        self_pen = _SSM_SELF_WEIGHT * max(0.0, s_self - _SSM_SELF_FLOOR)
        sub_bar_pen = (
            _SSM_SUBBAR_WEIGHT * (s2 - s1)
            if (t_bar < _SSM_SUBBAR_CUTOFF_S and s2 > _SSM_SUBBAR_RATIO * max(s1, _COINCIDENT_DEDUP_TOL_S))
            else 0.0
        )
        best_dom = max(best_dom, _SSM_1BAR_WEIGHT * s1 + _SSM_2BAR_WEIGHT * s2 - hyper_pen - self_pen - sub_bar_pen)

    meter_bonus = _SSM_EXPLICIT_METER_BONUS if explicit_m is not None else 0.0
    ac_p = _query_onset_ac(ons_ac, fps_200, p_s)
    sub_pen = 0.0
    if p_s >= _SSM_SUBHARM_MIN_P_S:
        sub_acs = [_query_onset_ac(ons_ac, fps_200, p_s / float(k)) for k in (2, 3, 4, 5, 6) if p_s / float(k) >= _SSM_SUBHARM_MIN_SUB_S]
        if sub_acs:
            max_sub = max(sub_acs)
            if max_sub > _SSM_SUBHARM_AC_FLOOR and max_sub >= _SSM_SUBHARM_RATIO * max(ac_p, _PHYS_LOW_SCALE_S):
                sub_pen = _SSM_SUBHARM_WEIGHT * (max_sub - _SSM_SUBHARM_OFFSET) * min(1.8, p_s / _SSM_SUBHARM_REF_P_S)
    return -_SSM_BAR_WEIGHT * max(0.0, best_dom + meter_bonus), sub_pen


def _score_bar_ssm_terms(doc: RhythmGrammarDocument, phi: PhiEvidence, cache: ScopeAcousticCache, beats_in: list[RenderedBeat]) -> tuple[float, float]:
    """Meter-general {2..7}P multi-bar SSM reward + sub-harmonic penalty (activity-gated; quartile smooth when `cv > 0.15`)."""
    if not beats_in:
        return 0.0, 0.0
    by_ep: dict[str, list[float]] = {}
    for b in beats_in:
        by_ep.setdefault(b.epochId, []).append(b.atUs * 1e-6)
    ssm_lags, ssm_c, ons_ac, fps_200 = cache.ssm_lags, cache.ssm_contrast, cache.ons_ac, cache.fps_200
    t_all_200, p_act = phi.times_200, phi.pulse_active
    total_beats, total_dom, total_sub = float(max(1, len(beats_in))), 0.0, 0.0

    for eid, ts in by_ep.items():
        if len(ts) < 3:
            continue
        ps = np.diff(np.asarray(ts, dtype=np.float64))
        med_p = float(np.median(ps))
        cv = float(np.std(ps)) / max(med_p, _SAFE_FLOOR)
        i0, i1 = int(np.searchsorted(t_all_200, ts[0], side="left")), int(np.searchsorted(t_all_200, ts[-1], side="right"))
        ep_w = (float(len(ts)) / total_beats) * (float(np.mean(p_act[i0:i1])) if i1 > i0 else 0.0)
        gauge = doc.l0Gauges.get(eid)
        explicit_m = int(gauge.meter.numerator) if (gauge is not None and gauge.meter is not None) else None
        cand_ms = (explicit_m,) if (explicit_m is not None and 2 <= explicit_m <= 12) else (2, 3, 4, 5, 6, 7)
        if cv <= _SSM_MAX_PERIOD_CV:
            e_dom, e_sub = _eval_single_period_bar_ssm(med_p, cand_ms, explicit_m, ssm_lags, ssm_c, ons_ac, fps_200)
        else:
            q_terms = [
                _eval_single_period_bar_ssm(float(qp), cand_ms, explicit_m, ssm_lags, ssm_c, ons_ac, fps_200)
                for qp in np.quantile(ps, (_SUB_SIGMA_DT_RATIO, 0.5, 3.0 * _SUB_SIGMA_DT_RATIO))
            ]
            cv_damp = 1.0 / (1.0 + 1.5 * (cv - _SSM_MAX_PERIOD_CV))
            e_dom, e_sub = cv_damp * float(np.mean([qt[0] for qt in q_terms])), cv_damp * float(np.mean([qt[1] for qt in q_terms]))
        total_dom += ep_w * e_dom
        total_sub += ep_w * e_sub
    return total_dom, total_sub


def _score_l2_substrate_mdl(doc: RhythmGrammarDocument, rend: RenderedGrammar, lo_us: int, hi_us: int) -> float:
    """Layer-2 structural substrate MDL (fixes phantom `emitSubdivisions=False` divisions; zero Layer-3 leakage)."""
    active_ms_ids = {m.microSpanId for m in rend.microEvents if lo_us <= m.atUs <= hi_us}
    in_ep_beats: dict[str, set[int]] = {}
    for b in rend.beats:
        if lo_us <= b.atUs <= hi_us:
            in_ep_beats.setdefault(b.epochId, set()).add(b.q)

    unique_substrates: dict[tuple[object, ...], float] = {}
    n_roll_spans = 0
    for ms in doc.l2MicroSpans:
        qs_f, qe_f = ms.qStart.to_float(), ms.qEnd.to_float()
        if not (ms.id in active_ms_ids or any(qs_f - _Q_EPS <= qv < qe_f - _Q_EPS for qv in in_ep_beats.get(ms.epochId, set()))):
            continue
        emits_div = (ms.grouping is None) or bool(ms.grouping.emitSubdivisions)
        eff_divs = tuple(sorted({int(d) for d in ms.divisions if int(d) > 1})) if emits_div else ()
        base_div = int(ms.grouping.baseDivision) if ms.grouping is not None else 0
        sw_sig = (
            (int(ms.swing.gridDiv), round(float(ms.swing.ratio), 2))
            if (ms.swing is not None and abs(float(ms.swing.ratio) - 0.5) > 0.001)
            else None
        )
        tup_sig = tuple((str(st.spanBeats), int(st.count)) for st in ms.spanTuplets)
        sub_key: tuple[object, ...] = (eff_divs, base_div, sw_sig, tup_sig)
        if sub_key not in unique_substrates:
            bits = 0.0
            if eff_divs:
                bits += sum(_MDL_DIV_LOG2_BITS * math.log2(float(d)) for d in eff_divs)
            elif base_div > 1:
                bits += _MDL_GROUP_DIV_LOG2_BITS * math.log2(float(base_div))
            if sw_sig is not None:
                bits += 1.0
            if tup_sig:
                bits += float(len(tup_sig))
            unique_substrates[sub_key] = bits
        if eff_divs and any(d >= 6 for d in eff_divs) and (qe_f - qs_f <= 2.0):
            n_roll_spans += 1
    return _MDL_SUBSTRATE_WEIGHT * sum(unique_substrates.values()) + _MDL_ROLL_SPAN_NATS * float(n_roll_spans)


def _score_soft_intent_hits(rend: RenderedGrammar, lo_us: int, hi_us: int, soft_hits_us: Sequence[int] | None) -> float:
    """Exact Bayesian Occam rational-tatum negative log-likelihood on `soft_hits_us` (0.0 when empty)."""
    if not soft_hits_us:
        return 0.0
    hits_s = np.asarray([int(t) * 1e-6 for t in soft_hits_us if lo_us <= int(t) <= hi_us], dtype=np.float64)
    if hits_s.size == 0:
        return 0.0
    beats_s = np.sort(np.asarray([b.atUs * 1e-6 for b in rend.beats if lo_us - 500_000 <= b.atUs <= hi_us + 500_000], dtype=np.float64))
    if beats_s.size < 2:
        return _HIT_FALLBACK_NATS * float(hits_s.size)

    idxs = np.clip(np.searchsorted(beats_s, hits_s, side="right") - 1, 0, beats_s.size - 2)
    t_left = beats_s[idxs]
    p_loc = np.maximum(float(MIN_UNFOLDED_PERIOD_US) * 1e-6, beats_s[idxs + 1] - t_left)
    u_phase = ((hits_s - t_left) / p_loc) % 1.0
    sqrt2pi_sig = math.sqrt(2.0 * math.pi) * _HIT_SIGMA_S
    inv_2sig2 = 0.5 / (_HIT_SIGMA_S * _HIT_SIGMA_S)

    best_nll: float | None = None
    for d_int in (1, 2, 3, 4):
        d_f = float(d_int)
        deltas = p_loc / d_f
        if bool(np.any(deltas < _HIT_MIN_TATUM_S)):
            continue
        slot_near = np.round(u_phase * d_f)
        res_s = (u_phase - (slot_near / d_f)) * p_loc
        lik = (1.0 - _HIT_OUTLIER_EPS) * (deltas / sqrt2pi_sig) * np.exp(-(res_s * res_s) * inv_2sig2) + _HIT_OUTLIER_EPS
        llr = float(np.sum(np.log(lik)))
        on_macro = int(np.sum((slot_near.astype(np.int64) % d_int) == 0))
        first_macro = 1.0 if (int(slot_near[0]) % d_int == 0) else 0.0
        nll_d = -(llr + _HIT_MACRO_BONUS * float(on_macro) + _HIT_FIRST_MACRO_BONUS * first_macro - 0.5 * math.log(d_f))
        if best_nll is None or nll_d < best_nll:
            best_nll = nll_d
    return _HIT_PRECISION_WEIGHT * float(best_nll) if best_nll is not None else _HIT_FALLBACK_NATS * float(hits_s.size)


_L1_TERM_CACHE: dict[tuple[object, ...], tuple[float, float, float, float, float, float, float, float, float]] = {}


def _evaluate_l3_feature_vector(
    doc: RhythmGrammarDocument, phi: PhiEvidence, *,
    scope_us: tuple[int, int] | None = None, soft_hits_us: Sequence[int] | None = None, extra_soft_intent_nats: float = 0.0,
) -> np.ndarray:
    """Compute the exact 16-feature additive vector whose unit sum equals `L3PhysObjective.evaluate`."""
    lo_us = max(0, int(round(phi.start_s * 1e6))) if scope_us is None else max(0, int(scope_us[0]))
    hi_us = min(int(doc.durationUs), int(round((phi.start_s + phi.duration_s) * 1e6))) if scope_us is None else min(int(doc.durationUs), int(scope_us[1]))
    if hi_us <= lo_us:
        return np.zeros(16, dtype=np.float64)

    lo_s, hi_s = lo_us * 1e-6, hi_us * 1e-6
    cache = get_scope_cache(phi, lo_us, hi_us)
    rend = _render_grammar_unchecked(doc) if isinstance(doc, RhythmGrammarDocument) else render_grammar(doc)
    beats_in = [b for b in rend.beats if lo_us <= b.atUs <= hi_us]
    micro_in = [m for m in rend.microEvents if lo_us <= m.atUs <= hi_us]
    ev_200_t, ev_200_aff, ev_200_sig, fast_400_t = _partition_200_and_400_events(doc, beats_in, micro_in)

    p_aff, p_pa, p_ah, p_as, p_tf = _score_poisson_200_terms(cache, ev_200_t, ev_200_aff, ev_200_sig)
    e_roll_400 = _score_roll_400(phi, cache, fast_400_t)
    l1_key = (
        id(cache), _phi_cache_fingerprint(phi), lo_us, hi_us,
        tuple((b.epochId, b.atUs) for b in rend.beats if lo_us - 500_000 <= b.atUs <= hi_us + 500_000),
        tuple((type(el).__name__, el.rangeUs, len(el.keyframes) if isinstance(el, L1PulseEpoch) else 0) for el in doc.l1Timeline),
        tuple((k, g.meter.numerator if g.meter is not None else 0) for k, g in sorted(doc.l0Gauges.items())),
        tuple(int(t) for t in (soft_hits_us or ())),
    )
    l1_terms = _L1_TERM_CACHE.get(l1_key)
    if l1_terms is None:
        e_beat_q, e_break_act, e_pulse_quiet = _score_beat_quality_and_regime_terms(doc, phi, cache, beats_in, lo_s, hi_s)
        e_kin, e_phys, e_mdl_l1 = _score_l1_kinematics_phys_mdl(doc, beats_in, lo_us, hi_us)
        e_bar_dom, e_bar_sub = _score_bar_ssm_terms(doc, phi, cache, beats_in)
        e_soft_base = _score_soft_intent_hits(rend, lo_us, hi_us, soft_hits_us)
        l1_terms = (e_beat_q, e_break_act, e_pulse_quiet, e_kin, e_phys, e_mdl_l1, e_bar_dom, e_bar_sub, e_soft_base)
        if len(_L1_TERM_CACHE) >= 16:
            _L1_TERM_CACHE.pop(next(iter(_L1_TERM_CACHE)))
        _L1_TERM_CACHE[l1_key] = l1_terms
    e_beat_q, e_break_act, e_pulse_quiet, e_kin, e_phys, e_mdl_l1, e_bar_dom, e_bar_sub, e_soft_base = l1_terms
    e_mdl_l2 = _score_l2_substrate_mdl(doc, rend, lo_us, hi_us)
    e_soft = float(extra_soft_intent_nats) + e_soft_base
    return np.array(
        [p_aff, p_pa, p_ah, p_as, p_tf, e_roll_400, e_beat_q, e_break_act, e_pulse_quiet, e_kin, e_phys, e_mdl_l1, e_bar_dom, e_bar_sub, e_mdl_l2, e_soft],
        dtype=np.float64,
    )


def _breakdown_from_weighted_features(wf: np.ndarray) -> L3ScoreBreakdown:
    return L3ScoreBreakdown(
        total_nats=float(np.sum(wf)),
        e_poisson_200=float(wf[0] + wf[1] + wf[2] + wf[3] + wf[4]),
        e_roll_400=float(wf[5]),
        e_beat_quality=float(wf[6]),
        e_pulse_vs_break=float(wf[7] + wf[8]),
        e_kinematics=float(wf[9]),
        e_phys=float(wf[10]),
        e_bar_ssm=float(wf[12] + wf[13]),
        e_mdl_l1=float(wf[11]),
        e_mdl_l2=float(wf[14]),
        e_soft_intent=float(wf[15]),
    )


@dataclass(frozen=True)
class L3PhysObjective:
    """Production generative Layer 1 + Layer 2 metrical energy implementing `L3Objective`."""

    def evaluate(
        self, doc: RhythmGrammarDocument, phi: PhiEvidence, *,
        scope_us: tuple[int, int] | None = None, soft_hits_us: Sequence[int] | None = None, extra_soft_intent_nats: float = 0.0,
    ) -> L3ScoreBreakdown:
        """Score a Layer 1 + Layer 2 metrical hypothesis in unified nat currency (lower = better)."""
        return _breakdown_from_weighted_features(
            _evaluate_l3_feature_vector(doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats)
        )
