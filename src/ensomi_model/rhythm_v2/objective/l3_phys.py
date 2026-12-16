# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Calibrated generative Layer 1 + Layer 2 metrical objective (`L3PhysObjective`).

Evaluates `(doc, phi, scope_us)` in unified nat currency (lower = better) using ONLY
`PhiEvidence` streams and `rhythm-grammar-ir.v1` rendering (zero raw DSP imports,
zero Layer-3 bar-by-bar surface accent leakage).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np

from ..contracts import L3ScoreBreakdown, PhiEvidence
from ..ir import (
    MAX_UNFOLDED_PERIOD_US,
    MIN_UNFOLDED_PERIOD_US,
    L1BreakSpan,
    L1PulseEpoch,
    RenderedBeat,
    RenderedGrammar,
    RenderedMicroEvent,
    RhythmGrammarDocument,
    render_grammar,
)
from ..ir.render import _render_grammar_unchecked
from .l3_cache import L3PhysConfig, ScopeAcousticCache, get_scope_cache

# Calibrated 4-stream event affinities across [pulse_attack, accent_heavy, accent_sec, tatum_fine]
_AFF_BEAT = np.array([0.34, 0.26, 0.24, 0.16], dtype=np.float64) * 0.58
_AFF_GHEAD = np.array([0.28, 0.30, 0.24, 0.18], dtype=np.float64) * 0.56
_AFF_TUPLET = np.array([0.22, 0.18, 0.38, 0.22], dtype=np.float64) * 0.48
_AFF_SUB_HALF = np.array([0.20, 0.20, 0.26, 0.34], dtype=np.float64) * 0.46
_AFF_SUB_SLOW = np.array([0.10, 0.12, 0.24, 0.54], dtype=np.float64) * 0.40
_LAM_BG_200 = np.array([1.40, 1.35, 1.35, 1.45], dtype=np.float64)


def _compute_retrigger_coherence(
    phi: PhiEvidence,
    event_times_s: np.ndarray,
    cfg: L3PhysConfig,
) -> np.ndarray:
    """Evaluate `cPrev` in [0, 1] from either Phase B `(T400,)` roll prob or Phase A `hf_retrig_wav` / `hf_roll_density`."""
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

    sr = float(phi.sr)
    max_shift = max(2, int(round(cfg.retrig_max_shift_s * sr)))
    shift_step = max(1, max_shift // 6)
    t4 = phi.times_400
    d4 = phi.hf_roll_density
    fps_400 = (1.0 / float(t4[1] - t4[0])) if t4.shape[0] >= 2 else 400.0

    for i in range(n_ev - 1):
        dt_s = float(event_times_s[i + 1] - event_times_s[i])
        if dt_s < cfg.retrig_min_dt_s or dt_s > cfg.retrig_max_dt_s:
            continue
        win_len = max(32, int(round(min(dt_s * 0.85, cfg.retrig_max_win_s) * sr)))
        i0 = int(round((float(event_times_s[i]) - phi.start_s) * sr))
        i1 = int(round((float(event_times_s[i + 1]) - phi.start_s) * sr))
        if i0 < max_shift or i1 < max_shift or i0 + win_len + max_shift >= n_wav or i1 + win_len + max_shift >= n_wav:
            continue

        aw = hf_wav[i0 : i0 + win_len].astype(np.float64)
        aw -= float(np.mean(aw))
        naw = float(np.linalg.norm(aw))
        if naw < 1e-6:
            continue

        best_r = 0.0
        for sh in range(-max_shift, max_shift + 1, shift_step):
            bw = hf_wav[i1 + sh : i1 + sh + win_len].astype(np.float64)
            bw -= float(np.mean(bw))
            nbw = float(np.linalg.norm(bw))
            if nbw > 1e-6:
                best_r = max(best_r, abs(float(np.dot(aw, bw)) / (naw * nbw)))

        # Also compare pre-extracted 400 Hz `hf_roll_density` burst profiles between adjacent ticks
        w4 = max(3, int(round(min(dt_s * 0.85, cfg.retrig_max_win_s) * fps_400)))
        j0 = int(np.searchsorted(t4, float(event_times_s[i]), side="left"))
        j1 = int(np.searchsorted(t4, float(event_times_s[i + 1]), side="left"))
        if 0 <= j0 and j0 + w4 <= d4.shape[0] and 0 <= j1 and j1 + w4 <= d4.shape[0]:
            ad = d4[j0 : j0 + w4].astype(np.float64)
            bd = d4[j1 : j1 + w4].astype(np.float64)
            nad = float(np.linalg.norm(ad))
            nbd = float(np.linalg.norm(bd))
            if nad > 1e-6 and nbd > 1e-6:
                best_r = max(best_r, cfg.retrig_env_corr_scale * float(np.dot(ad, bd)) / (nad * nbd))

        out[i] = max(out[i], best_r)
        out[i + 1] = max(out[i + 1], best_r)
    return np.clip(out, 0.0, 1.0)


def _partition_200_and_400_events(
    doc: RhythmGrammarDocument,
    beats_in: list[RenderedBeat],
    micro_in: list[RenderedMicroEvent],
    cfg: L3PhysConfig,
) -> tuple[list[float], list[np.ndarray], list[float], list[float]]:
    """Partition rendered Layer 1+2 events into 200 Hz macro/sub events and <55 ms 400 Hz fast-roll ticks."""
    grouped_ivs: list[tuple[str, float, float]] = [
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
        if gh_ts.size > 0 and float(np.min(np.abs(gh_ts - bt))) <= cfg.coincident_dedup_tol_s:
            continue
        in_grp = any(eid == b.epochId and q0 - 1e-9 <= b.q < q1 - 1e-9 for eid, q0, q1 in grouped_ivs)
        ev_200_t.append(bt)
        ev_200_aff.append(_AFF_BEAT * cfg.unvoiced_grouped_beat_scale if in_grp else _AFF_BEAT)
        ev_200_sig.append(cfg.beat_sigma_s)

    sub_by_span: dict[str, list[RenderedMicroEvent]] = {}
    for m in micro_in:
        mt = m.atUs * 1e-6
        if m.kind == "group_head":
            ev_200_t.append(mt)
            ev_200_aff.append(_AFF_GHEAD)
            ev_200_sig.append(cfg.accent_or_tuplet_sigma_s)
        elif m.kind.startswith("tuplet_"):
            ev_200_t.append(mt)
            ev_200_aff.append(_AFF_TUPLET)
            ev_200_sig.append(cfg.accent_or_tuplet_sigma_s)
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

        if dt_sp < cfg.fast_roll_cutoff_s:
            fast_400_t.extend(float(t_v) for t_v in ts_sp)
        else:
            sig_sub = min(cfg.sub_sigma_max_s, max(cfg.sub_sigma_min_s, cfg.sub_sigma_dt_ratio * dt_sp))
            for ev_m, t_v in zip(ordered, ts_sp):
                if gh_ts.size > 0 and float(np.min(np.abs(gh_ts - t_v))) <= cfg.coincident_dedup_tol_s:
                    continue
                is_half_beat = div_val >= 4 and abs((float(ev_m.q) % 1.0) - 0.5) <= 0.02
                ev_200_t.append(float(t_v))
                ev_200_aff.append(_AFF_SUB_HALF if is_half_beat else _AFF_SUB_SLOW)
                ev_200_sig.append(sig_sub)

    return ev_200_t, ev_200_aff, ev_200_sig, fast_400_t


def _score_poisson_200(
    cache: ScopeAcousticCache,
    ev_t: list[float],
    ev_aff: list[np.ndarray],
    ev_sig: list[float],
    cfg: L3PhysConfig,
) -> float:
    """Vectorized continuous-time 200 Hz 4-stream Functional Poisson LLR (`< 0.15 ms` per evaluation)."""
    ts_sc = cache.ts_200
    n_sc = ts_sc.shape[0]
    if n_sc < 2 or not ev_t:
        return 0.0

    dt_200 = cache.dt_200
    y_200 = cache.y_200
    t0 = float(ts_sc[0])
    ev_t_arr = np.asarray(ev_t, dtype=np.float64)
    ev_aff_mat = np.asarray(ev_aff, dtype=np.float64)
    ev_sig_base = np.asarray(ev_sig, dtype=np.float64)
    comp = float(np.sum(ev_aff_mat))

    # Consume frozen PhiEvidence v1.0 sigma_pcenter(t) proportionally to canonical beat/sub widths
    if cache.sigma_200.shape[0] == n_sc:
        sig_at_ev = np.clip(np.interp(ev_t_arr, ts_sc, cache.sigma_200), 0.006, 0.045)
        ratio = sig_at_ev / max(cfg.beat_sigma_s, 1e-4)
        sub_cap = np.where(ev_sig_base >= 0.0125, 0.045, np.minimum(0.045, 2.5 * ev_sig_base))
        ev_sig_arr = np.clip(ev_sig_base * ratio, 0.006, sub_cap)
    else:
        ev_sig_arr = ev_sig_base

    # Expand window radius to +-30 frames (+-150 ms) with exact discrete unit-area normalization
    centers = np.round((ev_t_arr - t0) / dt_200).astype(np.int64)
    idx_mat = centers[:, None] + np.arange(-30, 31, dtype=np.int64)[None, :]
    valid = (idx_mat >= 0) & (idx_mat < n_sc)
    idx_clamped = np.clip(idx_mat, 0, n_sc - 1)

    z = (ts_sc[idx_clamped] - ev_t_arr[:, None]) / ev_sig_arr[:, None]
    raw_k = np.where(valid, np.exp(-0.5 * z * z), 0.0)
    area = np.sum(raw_k, axis=1, keepdims=True) * dt_200
    kern = np.where(area > 1e-9, raw_k / np.maximum(area, 1e-9), 0.0)

    lam_sig = np.zeros_like(y_200)
    flat_idx = idx_clamped.reshape(-1)
    for c_idx in range(4):
        np.add.at(lam_sig[c_idx], flat_idx, (ev_aff_mat[:, c_idx : c_idx + 1] * kern).reshape(-1))

    reward = float(np.sum(y_200 * np.log1p(lam_sig / _LAM_BG_200[:, None])) * dt_200)
    return cfg.poisson_200_weight * (comp - reward)


def _score_roll_400(
    phi: PhiEvidence,
    cache: ScopeAcousticCache,
    fast_400_t: list[float],
    cfg: L3PhysConfig,
) -> float:
    if not fast_400_t or cache.ts_400.shape[0] < 2:
        return 0.0
    ts_sc4 = cache.ts_400
    n_sc4 = ts_sc4.shape[0]
    dt_400 = cache.dt_400
    y_400 = cache.y_400
    fast_ts = np.sort(np.asarray(fast_400_t, dtype=np.float64))
    cprev = _compute_retrigger_coherence(phi, fast_ts, cfg)

    if fast_ts.shape[0] >= 2:
        gaps = np.diff(fast_ts)
        f_dts = np.minimum(np.concatenate([[gaps[0]], gaps]), np.concatenate([gaps, [gaps[-1]]]))
    else:
        f_dts = np.array([0.030], dtype=np.float64)

    lam_sig_400 = np.zeros_like(y_400)
    comp_400 = 0.0
    t0_4 = float(ts_sc4[0])
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)

    for tk, cp_k, dtk in zip(fast_ts, cprev, f_dts):
        sig_k = min(cfg.roll_sigma_max_s, max(cfg.roll_sigma_min_s, cfg.sub_sigma_dt_ratio * float(dtk)))
        g_retrig = cfg.roll_retrig_floor + cfg.roll_retrig_gain * float(
            np.clip((float(cp_k) - cfg.roll_cprev_lo) / cfg.roll_cprev_span, 0.0, 1.0)
        )
        alpha_sig = cfg.roll_compensator * g_retrig
        rad = 4.0 * sig_k
        i0 = max(0, int(math.floor((float(tk) - rad - t0_4) / dt_400)))
        i1 = min(n_sc4, int(math.ceil((float(tk) + rad - t0_4) / dt_400)) + 1)
        if i1 <= i0:
            continue
        z = (ts_sc4[i0:i1] - float(tk)) / sig_k
        lam_sig_400[i0:i1] += alpha_sig * np.exp(-0.5 * z * z) * (inv_sqrt2pi / sig_k)
        comp_400 += cfg.roll_compensator

    reward_400 = float(np.sum(y_400 * np.log1p(lam_sig_400 / cfg.roll_bg_rate_400)) * dt_400)
    return cfg.roll_400_weight * (comp_400 - reward_400)


def _score_beat_quality_and_regime(
    doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    cache: ScopeAcousticCache,
    beats_in: list[RenderedBeat],
    lo_s: float,
    hi_s: float,
    cfg: L3PhysConfig,
) -> tuple[float, float]:
    """Compute intensive L1 beat quality (`e_beat_quality`) and pulse-vs-break LLR (`e_pulse_vs_break`)."""
    t_sc = cache.ts_200
    if t_sc.shape[0] < 4:
        return 0.0, 0.0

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
            if not ep_ts or dur_ep <= 0.05:
                continue
            bt_arr = np.asarray(ep_ts, dtype=np.float64)
            med_p = float(np.median(np.diff(bt_arr))) if bt_arr.shape[0] >= 2 else 0.50
            cov_scale = min(1.0, cfg.beat_ref_period_s / max(med_p, 0.10))
            vals = np.interp(bt_arr, t_sc, cache.s_peak_l1)
            e_anc = -(vals - max(cfg.beat_baseline_floor, cache.base_med_l1 + cfg.beat_baseline_margin))
            e_virt = np.full_like(e_anc, cfg.virtual_beat_cost)
            tau_m = cfg.beat_softmin_temp
            free_b = -tau_m * np.logaddexp(-e_virt / tau_m, -e_anc / tau_m)
            e_beat_q += float(cfg.beat_quality_weight * dur_ep * cov_scale * float(np.mean(free_b)))

    e_regime = 0.0
    p_act = phi.pulse_active
    t_all_200 = phi.times_200
    for el in doc.l1Timeline:
        r0 = max(lo_s, el.rangeUs[0] * 1e-6)
        r1 = min(hi_s, el.rangeUs[1] * 1e-6)
        if r1 - r0 <= 0.12:
            continue
        i0 = int(np.searchsorted(t_all_200, r0, side="left"))
        i1 = int(np.searchsorted(t_all_200, r1, side="right"))
        if i1 <= i0:
            continue
        seg_act = p_act[i0:i1].astype(np.float64)
        score_act = cfg.regime_mean_blend * float(np.mean(seg_act)) + cfg.regime_p85_blend * float(np.percentile(seg_act, 85))
        if isinstance(el, L1BreakSpan):
            e_regime += (r1 - r0) * cfg.break_llr_weight * (score_act - cfg.break_equilibrium)
        elif isinstance(el, L1PulseEpoch):
            quiet_pen = float(np.mean(np.maximum(0.0, cfg.pulse_quiet_floor - seg_act)))
            e_regime += (r1 - r0) * cfg.pulse_quiet_weight * quiet_pen

    return e_beat_q, e_regime


def _score_l1_kinematics_phys_mdl(
    doc: RhythmGrammarDocument,
    beats_in: list[RenderedBeat],
    lo_us: int,
    hi_us: int,
    cfg: L3PhysConfig,
) -> tuple[float, float, float]:
    min_p_s = float(MIN_UNFOLDED_PERIOD_US) * 1e-6
    max_p_s = float(MAX_UNFOLDED_PERIOD_US) * 1e-6
    by_ep: dict[str, list[float]] = {}
    for b in beats_in:
        by_ep.setdefault(b.epochId, []).append(b.atUs * 1e-6)

    e_kin = 0.0
    e_phys = 0.0
    for ts in by_ep.values():
        if len(ts) < 2:
            continue
        ps = np.diff(np.asarray(ts, dtype=np.float64))
        low_mask = ps < min_p_s
        if bool(np.any(low_mask)):
            e_phys += float(np.sum(cfg.phys_bound_weight * (((min_p_s - ps[low_mask]) / cfg.phys_low_scale_s) ** 3)))
        high_mask = ps > max_p_s
        if bool(np.any(high_mask)):
            e_phys += float(np.sum(cfg.phys_bound_weight * (((ps[high_mask] - max_p_s) / cfg.phys_high_scale_s) ** 3)))
        if ps.shape[0] >= 3:
            d2 = np.diff(np.log(np.maximum(ps, 1e-4)), n=2)
            e_kin += float(np.sum(cfg.kin_curvature_weight * (d2 * d2)))

    n_segs = 0
    n_excess_knots = 0
    for el in doc.l1Timeline:
        r0, r1 = el.rangeUs
        if r1 <= lo_us + 50_000 or r0 >= hi_us - 50_000:
            continue
        n_segs += 1
        if isinstance(el, L1PulseEpoch):
            in_kfs = [kf for kf in el.keyframes if lo_us - 500_000 <= kf.atUs <= hi_us + 500_000]
            n_excess_knots += max(0, max(2, len(in_kfs)) - 2)

    e_mdl_l1 = cfg.mdl_segment_nats * float(max(0, n_segs - 1)) + cfg.mdl_knot_nats * float(n_excess_knots)
    return e_kin, e_phys, e_mdl_l1


def _query_lag_curve(lags: np.ndarray, curve: np.ndarray, target_s: float) -> float:
    if curve.shape[0] == 0 or target_s < float(lags[0]) or target_s > float(lags[-1]):
        return 0.0
    idx = int(np.argmin(np.abs(lags - target_s)))
    return float(np.max(curve[max(0, idx - 1) : min(curve.shape[0], idx + 2)]))


def _query_onset_ac(ons_ac: np.ndarray, fps_200: float, lag_s: float) -> float:
    lf = int(round(lag_s * fps_200))
    if lf <= 3 or lf >= ons_ac.shape[0] - 4:
        return 0.0
    return float(np.max(ons_ac[max(1, lf - 2) : min(ons_ac.shape[0], lf + 3)]))


def _score_bar_ssm(
    doc: RhythmGrammarDocument,
    cache: ScopeAcousticCache,
    beats_in: list[RenderedBeat],
    cfg: L3PhysConfig,
) -> float:
    """Meter-general {2..7}P multi-bar SSM with 2*T_bar -> T_bar unfolding and sub-period anti-aliasing."""
    if not beats_in:
        return 0.0
    by_ep: dict[str, list[float]] = {}
    for b in beats_in:
        by_ep.setdefault(b.epochId, []).append(b.atUs * 1e-6)

    ssm_lags, ssm_c, ons_ac, fps_200 = cache.ssm_lags, cache.ssm_contrast, cache.ons_ac, cache.fps_200
    total_beats = float(max(1, len(beats_in)))
    total_e = 0.0

    for eid, ts in by_ep.items():
        if len(ts) < 3:
            continue
        ps = np.diff(np.asarray(ts, dtype=np.float64))
        med_p = float(np.median(ps))
        if float(np.std(ps)) / max(med_p, 1e-4) > cfg.ssm_max_period_cv:
            continue
        frac_w = float(len(ts)) / total_beats

        gauge = doc.l0Gauges.get(eid)
        explicit_m = int(gauge.meter.numerator) if (gauge is not None and gauge.meter is not None) else None
        cand_ms = (explicit_m,) if (explicit_m is not None and 2 <= explicit_m <= 12) else (2, 3, 4, 5, 6, 7)

        best_dom = 0.0
        for m in cand_ms:
            t_bar = float(m) * med_p
            if t_bar < cfg.ssm_min_bar_s or t_bar > cfg.ssm_max_bar_s:
                continue
            s1 = _query_lag_curve(ssm_lags, ssm_c, t_bar)
            s2 = _query_lag_curve(ssm_lags, ssm_c, 2.0 * t_bar) if (2.0 * t_bar <= float(ssm_lags[-1])) else s1
            s_half = _query_lag_curve(ssm_lags, ssm_c, 0.5 * t_bar) if (0.5 * t_bar >= cfg.ssm_hyper_min_half_s) else 0.0
            hyper_pen = cfg.ssm_hyper_weight * s_half if (s_half >= cfg.ssm_hyper_ratio * max(s1, 0.02)) else 0.0
            s_self = _query_lag_curve(ssm_lags, ssm_c, med_p) if med_p >= cfg.ssm_min_bar_s else 0.0
            self_pen = cfg.ssm_self_weight * max(0.0, s_self - cfg.ssm_self_floor)
            sub_bar_pen = (
                cfg.ssm_subbar_weight * (s2 - s1)
                if (t_bar < cfg.ssm_subbar_cutoff_s and s2 > cfg.ssm_subbar_ratio * max(s1, 0.01))
                else 0.0
            )
            dom = cfg.ssm_1bar_weight * s1 + cfg.ssm_2bar_weight * s2 - hyper_pen - self_pen - sub_bar_pen
            if dom > best_dom:
                best_dom = dom

        meter_bonus = cfg.ssm_explicit_meter_bonus if explicit_m is not None else 0.0
        ac_p = _query_onset_ac(ons_ac, fps_200, med_p)
        sub_pen = 0.0
        if med_p >= cfg.ssm_subharm_min_p_s:
            sub_acs = [
                _query_onset_ac(ons_ac, fps_200, med_p / float(k))
                for k in (2, 3, 4, 5, 6)
                if med_p / float(k) >= cfg.ssm_subharm_min_sub_s
            ]
            if sub_acs:
                max_sub = max(sub_acs)
                if max_sub > cfg.ssm_subharm_ac_floor and max_sub >= cfg.ssm_subharm_ratio * max(ac_p, 0.05):
                    sub_pen = (
                        cfg.ssm_subharm_weight
                        * (max_sub - cfg.ssm_subharm_offset)
                        * min(1.8, med_p / cfg.ssm_subharm_ref_p_s)
                    )

        total_e += frac_w * (-cfg.ssm_bar_weight * max(0.0, best_dom + meter_bonus) + sub_pen)
    return total_e


def _score_l2_substrate_mdl(
    doc: RhythmGrammarDocument,
    rend: RenderedGrammar,
    lo_us: int,
    hi_us: int,
    cfg: L3PhysConfig,
) -> float:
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
        covers_b = any(qs_f - 1e-9 <= qv < qe_f - 1e-9 for qv in in_ep_beats.get(ms.epochId, set()))
        if not (ms.id in active_ms_ids or covers_b):
            continue

        emits_div = (ms.grouping is None) or bool(ms.grouping.emitSubdivisions)
        eff_divs = tuple(sorted({int(d) for d in ms.divisions if int(d) > 1})) if emits_div else ()
        base_div = int(ms.grouping.baseDivision) if ms.grouping is not None else 0
        sw_sig = (
            (int(ms.swing.gridDiv), round(float(ms.swing.ratio), 2))
            if (ms.swing is not None and abs(float(ms.swing.ratio) - 0.50) > 1e-3)
            else None
        )
        tup_sig = tuple((str(st.spanBeats), int(st.count)) for st in ms.spanTuplets)

        sub_key: tuple[object, ...] = (eff_divs, base_div, sw_sig, tup_sig)
        if sub_key not in unique_substrates:
            bits = 0.0
            if eff_divs:
                bits += sum(cfg.mdl_div_log2_bits * math.log2(float(d)) for d in eff_divs)
            elif base_div > 1:
                bits += cfg.mdl_group_div_log2_bits * math.log2(float(base_div))
            if sw_sig is not None:
                bits += cfg.mdl_swing_bits
            if tup_sig:
                bits += cfg.mdl_tuplet_bits * float(len(tup_sig))
            unique_substrates[sub_key] = bits

        if eff_divs and any(d >= 6 for d in eff_divs) and (qe_f - qs_f <= 2.0):
            n_roll_spans += 1

    return cfg.mdl_substrate_weight * sum(unique_substrates.values()) + cfg.mdl_roll_span_nats * float(n_roll_spans)


def _score_soft_intent_hits(
    rend: RenderedGrammar,
    lo_us: int,
    hi_us: int,
    soft_hits_us: Sequence[int] | None,
    cfg: L3PhysConfig,
) -> float:
    """Exact Bayesian Occam rational-tatum negative log-likelihood on `soft_hits_us` (0.0 when empty)."""
    if not soft_hits_us:
        return 0.0
    hits_s = np.asarray([int(t) * 1e-6 for t in soft_hits_us if lo_us <= int(t) <= hi_us], dtype=np.float64)
    if hits_s.size == 0:
        return 0.0

    beats_s = np.sort(
        np.asarray([b.atUs * 1e-6 for b in rend.beats if lo_us - 500_000 <= b.atUs <= hi_us + 500_000], dtype=np.float64)
    )
    if beats_s.size < 2:
        return cfg.hit_fallback_nats * float(hits_s.size)

    idxs = np.clip(np.searchsorted(beats_s, hits_s, side="right") - 1, 0, beats_s.size - 2)
    t_left = beats_s[idxs]
    p_loc = np.maximum(float(MIN_UNFOLDED_PERIOD_US) * 1e-6, beats_s[idxs + 1] - t_left)
    u_phase = ((hits_s - t_left) / p_loc) % 1.0

    sqrt2pi_sig = math.sqrt(2.0 * math.pi) * cfg.hit_sigma_s
    inv_2sig2 = 1.0 / (2.0 * cfg.hit_sigma_s * cfg.hit_sigma_s)
    eps_out = cfg.hit_outlier_eps

    best_nll = 1e9
    for d_int in (1, 2, 3, 4):
        d_f = float(d_int)
        deltas = p_loc / d_f
        if bool(np.any(deltas < cfg.hit_min_tatum_s)):
            continue
        slot_near = np.round(u_phase * d_f)
        res_s = (u_phase - (slot_near / d_f)) * p_loc
        lik = (1.0 - eps_out) * (deltas / sqrt2pi_sig) * np.exp(-(res_s * res_s) * inv_2sig2) + eps_out
        llr = float(np.sum(np.log(lik)))
        on_macro = int(np.sum((slot_near.astype(np.int64) % d_int) == 0))
        first_macro = 1.0 if (int(slot_near[0]) % d_int == 0) else 0.0
        nll_d = -(
            llr
            + cfg.hit_macro_bonus * float(on_macro)
            + cfg.hit_first_macro_bonus * first_macro
            - cfg.hit_denom_log_prior * math.log(d_f)
        )
        if nll_d < best_nll:
            best_nll = nll_d

    return cfg.hit_precision_weight * float(best_nll) if best_nll < 1e8 else cfg.hit_fallback_nats * float(hits_s.size)


@dataclass(frozen=True)
class L3PhysObjective:
    """Production generative Layer 1 + Layer 2 metrical energy implementing `L3Objective`."""

    config: L3PhysConfig = field(default_factory=L3PhysConfig)

    def evaluate(
        self,
        doc: RhythmGrammarDocument,
        phi: PhiEvidence,
        *,
        scope_us: tuple[int, int] | None = None,
        soft_hits_us: Sequence[int] | None = None,
        extra_soft_intent_nats: float = 0.0,
    ) -> L3ScoreBreakdown:
        """Score a Layer 1 + Layer 2 metrical hypothesis in unified nat currency (lower = better)."""
        if scope_us is None:
            lo_us = max(0, int(round(phi.start_s * 1_000_000.0)))
            hi_us = min(int(doc.durationUs), int(round((phi.start_s + phi.duration_s) * 1_000_000.0)))
        else:
            lo_us = max(0, int(scope_us[0]))
            hi_us = min(int(doc.durationUs), int(scope_us[1]))
        if hi_us <= lo_us:
            return L3ScoreBreakdown(total_nats=0.0)

        cfg = self.config
        lo_s, hi_s = lo_us * 1e-6, hi_us * 1e-6
        cache = get_scope_cache(phi, lo_us, hi_us)
        rend = _render_grammar_unchecked(doc) if isinstance(doc, RhythmGrammarDocument) else render_grammar(doc)
        beats_in = [b for b in rend.beats if lo_us <= b.atUs <= hi_us]
        micro_in = [m for m in rend.microEvents if lo_us <= m.atUs <= hi_us]
        ev_200_t, ev_200_aff, ev_200_sig, fast_400_t = _partition_200_and_400_events(doc, beats_in, micro_in, cfg)

        e_poisson_200 = _score_poisson_200(cache, ev_200_t, ev_200_aff, ev_200_sig, cfg)
        e_roll_400 = _score_roll_400(phi, cache, fast_400_t, cfg)
        e_beat_quality, e_pulse_vs_break = _score_beat_quality_and_regime(doc, phi, cache, beats_in, lo_s, hi_s, cfg)
        e_kinematics, e_phys, e_mdl_l1 = _score_l1_kinematics_phys_mdl(doc, beats_in, lo_us, hi_us, cfg)
        e_bar_ssm = _score_bar_ssm(doc, cache, beats_in, cfg)
        e_mdl_l2 = _score_l2_substrate_mdl(doc, rend, lo_us, hi_us, cfg)
        e_soft_intent = float(extra_soft_intent_nats) + _score_soft_intent_hits(rend, lo_us, hi_us, soft_hits_us, cfg)
        total = (
            e_poisson_200 + e_roll_400 + e_beat_quality + e_pulse_vs_break + e_kinematics
            + e_phys + e_bar_ssm + e_mdl_l1 + e_mdl_l2 + e_soft_intent
        )
        return L3ScoreBreakdown(
            total_nats=float(total),
            e_poisson_200=float(e_poisson_200),
            e_roll_400=float(e_roll_400),
            e_beat_quality=float(e_beat_quality),
            e_pulse_vs_break=float(e_pulse_vs_break),
            e_kinematics=float(e_kinematics),
            e_phys=float(e_phys),
            e_bar_ssm=float(e_bar_ssm),
            e_mdl_l1=float(e_mdl_l1),
            e_mdl_l2=float(e_mdl_l2),
            e_soft_intent=float(e_soft_intent),
        )
