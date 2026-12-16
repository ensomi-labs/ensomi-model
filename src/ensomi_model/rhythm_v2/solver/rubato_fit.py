# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Regularized C1 monotone cubic Hermite (`M1b_hermite_v1`) fitting & projection for Solver v2.

Activates existing `rhythm-grammar-ir.v1` `pinnedRightSlopeUsPerBeat` / `pinnedNextLeftSlopeUsPerBeat`
fields via fast (< 0.1 ms) prior-regularized closed-form KxK linear least squares with exact
analytical `H'(u) in [180, 2600] ms` projection and Verifier Check B knot-budget allocation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from ..contracts import ClockHypothesis, PhiEvidence
from ..ir import (
    MAX_UNFOLDED_PERIOD_US,
    MIN_UNFOLDED_PERIOD_US,
    L1BeatKeyframe,
    L3HardLocks,
    exact_hermite_deriv_bounds,
    pchip_slopes,
)


def choose_rubato_knot_count(total_beats: int, tempo_ratio: float, regime: str) -> int:
    """Allocate sparse `M1b_hermite_v1` knot count `K` (enforcing `K>=3` for `>=2x`, `K>=4` for `>=3x`)."""
    max_k = min(8, total_beats + 1)
    if total_beats <= 1:
        return max(2, total_beats + 1)
    if regime == "short_bend":
        k_base = 2 if tempo_ratio < 1.8 else 3
    elif regime == "live_drift":
        k_base = min(7, max(3, total_beats // 6 + 1))
    elif regime == "breathing_arch":
        k_base = min(7, max(3, total_beats // 6 + 2))
    else:
        k_base = min(7, max(3, total_beats // 8 + 2))
    if tempo_ratio >= 3.0:
        k_base = max(k_base, 4)
    elif tempo_ratio >= 2.0:
        k_base = max(k_base, 3)
    return max(2, min(max_k, k_base))


def auto_log_p_hermite_slopes(
    q_k: np.ndarray,
    t_k_us: np.ndarray,
    *,
    min_period_us: float = float(MIN_UNFOLDED_PERIOD_US) + 200.0,
    max_period_us: float = float(MAX_UNFOLDED_PERIOD_US) - 200.0,
) -> np.ndarray:
    """Compute geometric-mean log-space prior slopes (`v1_Hermite_LogAuto`) with span-asymmetry guard."""
    k_cnt = int(q_k.shape[0])
    if k_cnt < 2:
        return np.full(k_cnt, 500_000.0, dtype=np.float64)
    h = np.maximum(1.0, np.diff(q_k).astype(np.float64))
    deltas = np.clip(np.diff(t_k_us).astype(np.float64) / h, min_period_us, max_period_us)
    u_d = np.log(deltas)
    if k_cnt == 2:
        return np.array([deltas[0], deltas[0]], dtype=np.float64)

    u_k = np.empty(k_cnt, dtype=np.float64)
    for i in range(1, k_cnt - 1):
        u_k[i] = (h[i] * u_d[i - 1] + h[i - 1] * u_d[i]) / (h[i - 1] + h[i])

    # Guardrail #6: damp edge extrapolation when adjacent span-length ratio exceeds 3:1
    max_log_step = math.log(2.5)
    asym_l = max(float(h[0] / h[1]), float(h[1] / h[0]))
    damp_l = 1.0 if asym_l <= 3.0 else (3.0 / asym_l) ** 2
    du0 = damp_l * (float(h[0]) / float(h[0] + h[1])) * float(u_d[1] - u_d[0])
    u_k[0] = float(u_d[0]) - max(-max_log_step, min(max_log_step, du0))

    asym_r = max(float(h[-1] / h[-2]), float(h[-2] / h[-1]))
    damp_r = 1.0 if asym_r <= 3.0 else (3.0 / asym_r) ** 2
    du_end = damp_r * (float(h[-1]) / float(h[-1] + h[-2])) * float(u_d[-1] - u_d[-2])
    u_k[-1] = float(u_d[-1]) + max(-max_log_step, min(max_log_step, du_end))
    return np.clip(np.exp(u_k), min_period_us, max_period_us)


def _shrink_pair_to_valid_bounds(
    dy: float,
    dq: float,
    m0: float,
    m1: float,
    p_lo: float,
    p_hi: float,
) -> tuple[float, float]:
    mn, mx = exact_hermite_deriv_bounds(dy, dq, m0, m1)
    if p_lo <= mn and mx <= p_hi:
        return m0, m1
    sec = max(p_lo, min(p_hi, dy / dq))
    lo_t, hi_t = 0.0, 1.0
    for _ in range(20):
        mid = 0.5 * (lo_t + hi_t)
        c0 = sec + mid * (m0 - sec)
        c1 = sec + mid * (m1 - sec)
        cmn, cmx = exact_hermite_deriv_bounds(dy, dq, c0, c1)
        if p_lo <= cmn and cmx <= p_hi:
            lo_t = mid
        else:
            hi_t = mid
    return sec + lo_t * (m0 - sec), sec + lo_t * (m1 - sec)


def project_hermite_slopes_strict(
    q_k: np.ndarray,
    t_k_us: np.ndarray,
    m_raw_us: np.ndarray,
    *,
    min_period_us: float = float(MIN_UNFOLDED_PERIOD_US),
    max_period_us: float = float(MAX_UNFOLDED_PERIOD_US),
    margin_us: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project `C1` Hermite slopes strictly onto exact `H'(u) in [min_period_us, max_period_us]`.

    Returns `(m_right_us, m_left_next_us)` per interval (`K - 1`), maintaining exact `C1` equality
    `m_left_next[k - 1] == m_right[k]` whenever a joint `C1` feasible point exists.
    """
    k_cnt = int(q_k.shape[0])
    n_sp = k_cnt - 1
    p_lo = min_period_us + margin_us
    p_hi = max_period_us - margin_us
    m_shared = np.clip(np.asarray(m_raw_us, dtype=np.float64).copy(), p_lo, p_hi)

    dqs = np.maximum(1.0, np.diff(q_k).astype(np.float64))
    dys = np.diff(t_k_us).astype(np.float64)

    for _ in range(4):
        all_ok = True
        for k in range(n_sp):
            c0, c1 = _shrink_pair_to_valid_bounds(float(dys[k]), float(dqs[k]), float(m_shared[k]), float(m_shared[k + 1]), p_lo, p_hi)
            if abs(c0 - m_shared[k]) > 1e-6 or abs(c1 - m_shared[k + 1]) > 1e-6:
                m_shared[k] = c0
                m_shared[k + 1] = c1
                all_ok = False
        if all_ok:
            break

    m_right = m_shared[:-1].copy()
    m_left_next = m_shared[1:].copy()
    for k in range(n_sp):
        c0, c1 = _shrink_pair_to_valid_bounds(float(dys[k]), float(dqs[k]), float(m_right[k]), float(m_left_next[k]), p_lo, p_hi)
        m_right[k] = c0
        m_left_next[k] = c1
    return m_right, m_left_next


def fit_hermite_v1_slopes_ls(
    q_k: np.ndarray,
    t_k_us: np.ndarray,
    q_obs: np.ndarray,
    t_obs_us: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    prior_slopes_us: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form prior-regularized KxK linear LS for `M1b_hermite_v1` slopes (< 0.1 ms CPU)."""
    k_cnt = int(q_k.shape[0])
    m_prior_us = (
        np.asarray(prior_slopes_us, dtype=np.float64)
        if prior_slopes_us is not None
        else auto_log_p_hermite_slopes(q_k, t_k_us)
    )
    if k_cnt < 2 or q_obs.size == 0:
        return project_hermite_slopes_strict(q_k, t_k_us, m_prior_us)

    # Solve in seconds for clean numerical conditioning; regularize toward m_prior (never toward 0!)
    t_k_s = t_k_us.astype(np.float64) * 1e-6
    t_obs_s = t_obs_us.astype(np.float64) * 1e-6
    m_prior_s = m_prior_us * 1e-6

    n_obs = int(q_obs.shape[0])
    a_mat = np.zeros((n_obs, k_cnt), dtype=np.float64)
    rhs = np.zeros(n_obs, dtype=np.float64)
    span_idx = np.clip(np.searchsorted(q_k, q_obs, side="right") - 1, 0, k_cnt - 2)
    for k in range(k_cnt - 1):
        mask = span_idx == k
        if not bool(np.any(mask)):
            continue
        dq = float(q_k[k + 1] - q_k[k])
        dy = float(t_k_s[k + 1] - t_k_s[k])
        alpha = np.clip((q_obs[mask] - float(q_k[k])) / dq, 0.0, 1.0)
        a2 = alpha * alpha
        a3 = a2 * alpha
        h01 = -2.0 * a3 + 3.0 * a2
        h10 = a3 - 2.0 * a2 + alpha
        h11 = a3 - a2
        rhs[mask] = t_obs_s[mask] - (t_k_s[k] + h01 * dy)
        a_mat[mask, k] = h10 * dq
        a_mat[mask, k + 1] = h11 * dq

    if weights is not None:
        sw = np.sqrt(np.maximum(0.0, weights.astype(np.float64)))
        a_mat = a_mat * sw[:, None]
        rhs = rhs * sw

    mean_dq_sq = max(1.0, float(np.mean(np.diff(q_k).astype(np.float64) ** 2)))
    lam = 1e-3 * mean_dq_sq
    ata = a_mat.T @ a_mat + lam * np.eye(k_cnt, dtype=np.float64)
    atb = a_mat.T @ rhs + lam * m_prior_s
    try:
        m_sol_s = np.linalg.solve(ata, atb)
    except np.linalg.LinAlgError:
        m_sol_s = m_prior_s

    if not bool(np.all(np.isfinite(m_sol_s))):
        m_sol_s = m_prior_s
    return project_hermite_slopes_strict(q_k, t_k_us, m_sol_s * 1_000_000.0)


def eval_keyframes_beat_times_s(keyframes: Sequence[L1BeatKeyframe]) -> np.ndarray:
    """Vectorized beat timestamps (seconds) evaluating `linear`, `quad_ramp`, and `pchip` keyframes."""
    n_kf = len(keyframes)
    if n_kf == 0:
        return np.zeros(0, dtype=np.float64)
    if n_kf == 1:
        return np.array([(float(keyframes[0].atUs) + float(keyframes[0].subUsOffset)) * 1e-6], dtype=np.float64)

    has_unpinned_pchip = any(
        keyframes[i].interpToNext == "pchip"
        and (keyframes[i].pinnedRightSlopeUsPerBeat is None or keyframes[i].pinnedNextLeftSlopeUsPerBeat is None)
        for i in range(n_kf - 1)
    )
    auto_slopes: list[float] | None = None
    if has_unpinned_pchip:
        xs = [float(kf.qRef) for kf in keyframes]
        ys = [0.0]
        for i in range(n_kf - 1):
            ka, kb = keyframes[i], keyframes[i + 1]
            dy_i = float(int(kb.atUs) - (int(ka.atUs) + int(ka.holdUs))) + (float(kb.subUsOffset) - float(ka.subUsOffset))
            ys.append(ys[-1] + dy_i)
        auto_slopes = pchip_slopes(xs, ys)

    chunks: list[np.ndarray] = []
    for i in range(n_kf - 1):
        ka, kb = keyframes[i], keyframes[i + 1]
        dq_int = max(1, int(kb.qRef - ka.qRef))
        dq = float(dq_int)
        t_start = (float(ka.atUs) + float(ka.holdUs) + float(ka.subUsOffset)) * 1e-6
        dy_us = float(int(kb.atUs) - (int(ka.atUs) + int(ka.holdUs))) + (float(kb.subUsOffset) - float(ka.subUsOffset))
        alphas = np.arange(dq_int, dtype=np.float64) / dq
        if ka.interpToNext == "pchip":
            sec = dy_us / dq
            m0 = (
                float(ka.pinnedRightSlopeUsPerBeat)
                if ka.pinnedRightSlopeUsPerBeat is not None
                else min(max(0.0, auto_slopes[i] if auto_slopes is not None else sec), 3.0 * sec)
            )
            m1 = (
                float(ka.pinnedNextLeftSlopeUsPerBeat)
                if ka.pinnedNextLeftSlopeUsPerBeat is not None
                else min(max(0.0, auto_slopes[i + 1] if auto_slopes is not None else sec), 3.0 * sec)
            )
            a2 = alphas * alphas
            a3 = a2 * alphas
            off_us = (-2.0 * a3 + 3.0 * a2) * dy_us + (a3 - 2.0 * a2 + alphas) * dq * m0 + (a3 - a2) * dq * m1
            bts = t_start + off_us * 1e-6
        elif ka.interpToNext == "quad_ramp":
            sk = float(ka.rampSkew)
            bts = t_start + (((1.0 - sk) * alphas + sk * alphas * alphas) * dy_us) * 1e-6
        else:
            bts = t_start + (alphas * dy_us) * 1e-6
        bts[0] = (float(ka.atUs) + float(ka.subUsOffset)) * 1e-6
        chunks.append(bts)
    chunks.append(np.array([(float(keyframes[-1].atUs) + float(keyframes[-1].subUsOffset)) * 1e-6], dtype=np.float64))
    return np.concatenate(chunks)


@dataclass(frozen=True)
class BarDriftParams:
    """Configuration for Regime C bar-level `M1b_hermite_v1` drift refinement.

    Centralizes onset-blending, peak-gating, knot/interior snap radii, knot-sparsity bounds,
    and LS observation weighting so live-band drift detection stays explicit and configurable.
    """

    min_segment_duration_s: float = 5.0
    min_segment_beats: int = 12
    min_onset_frames_200hz: int = 100
    accent_heavy_weight: float = 0.55
    min_onset_peak_abs: float = 2.0
    min_onset_peak_median_ratio: float = 1.8
    knot_snap_max_radius_s: float = 0.065
    knot_snap_period_frac: float = 0.20
    obs_snap_max_radius_s: float = 0.055
    obs_snap_period_frac: float = 0.18
    min_bar_step_beats: int = 4
    max_bar_intervals: int = 6
    min_knot_count: int = 3
    min_period_ratio: float = 1.03
    min_peak_dev_s: float = 0.012
    max_obs_weight: float = 4.0


DEFAULT_BAR_DRIFT_PARAMS = BarDriftParams()


def _snap_target_to_onset_peak(
    t_target_s: float,
    t200: np.ndarray,
    ons: np.ndarray,
    med_ons: float,
    radius_s: float,
    params: BarDriftParams = DEFAULT_BAR_DRIFT_PARAMS,
) -> tuple[float, float]:
    """Snap a target beat timestamp to the strongest local onset peak exceeding `params` salience floors."""
    i0 = int(np.searchsorted(t200, t_target_s - radius_s, side="left"))
    i1 = int(np.searchsorted(t200, t_target_s + radius_s, side="right"))
    if i1 <= i0:
        return t_target_s, 0.0
    sub_o = ons[i0:i1]
    pk_i = int(np.argmax(sub_o))
    pk_val = float(sub_o[pk_i])
    min_prominence = max(params.min_onset_peak_abs, params.min_onset_peak_median_ratio * med_ons)
    if pk_val < min_prominence:
        return t_target_s, 0.0
    return float(t200[i0 + pk_i]), pk_val


def _collect_bar_drift_observations(
    n_beats: int,
    p_s: float,
    q_arr: np.ndarray,
    t_arr: np.ndarray,
    t200: np.ndarray,
    ons: np.ndarray,
    med_ons: float,
    params: BarDriftParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Snap interior beat positions around bar-knot interpolation for regularized Hermite LS."""
    obs_radius_s = min(params.obs_snap_max_radius_s, params.obs_snap_period_frac * p_s)
    obs_qs: list[float] = []
    obs_ts: list[float] = []
    obs_ws: list[float] = []
    med_floor = max(med_ons, 1.0)
    for q_i in range(n_beats + 1):
        t_est_s = float(np.interp(float(q_i), q_arr, t_arr)) * 1e-6
        t_sn_s, conf = _snap_target_to_onset_peak(t_est_s, t200, ons, med_ons, obs_radius_s, params)
        if conf > 0.0:
            obs_qs.append(float(q_i))
            obs_ts.append(t_sn_s * 1_000_000.0)
            obs_ws.append(min(params.max_obs_weight, conf / med_floor))
    weights_arr = np.asarray(obs_ws, dtype=np.float64) if obs_ws else None
    return np.asarray(obs_qs, dtype=np.float64), np.asarray(obs_ts, dtype=np.float64), weights_arr


def build_bar_drift_pchip_keyframes(
    clock: ClockHypothesis,
    seg_lo_us: int,
    seg_hi_us: int,
    phi: PhiEvidence,
    hard_locks: L3HardLocks,
    *,
    params: BarDriftParams = DEFAULT_BAR_DRIFT_PARAMS,
    min_ratio: float | None = None,
    min_peak_dev_s: float | None = None,
) -> list[L1BeatKeyframe] | None:
    """Build bar-level `M1b_hermite_v1` drift refinement for Regime C live-band / gentle breathing epochs."""
    eff_min_ratio = params.min_period_ratio if min_ratio is None else float(min_ratio)
    eff_min_peak_dev_s = params.min_peak_dev_s if min_peak_dev_s is None else float(min_peak_dev_s)
    dur_s = float(seg_hi_us - seg_lo_us) * 1e-6
    if dur_s < params.min_segment_duration_s:
        return None
    p_us = int(clock.period_us)
    p_s = float(p_us) * 1e-6
    k_first = int(math.ceil((seg_lo_us - int(clock.anchor_us)) / float(p_us)))
    t_first = int(clock.anchor_us) + k_first * p_us
    if t_first > seg_hi_us:
        return None
    n_beats = (seg_hi_us - t_first) // p_us
    if n_beats < params.min_segment_beats:
        return None

    m200 = (phi.times_200 >= seg_lo_us * 1e-6) & (phi.times_200 <= seg_hi_us * 1e-6)
    t200 = phi.times_200[m200]
    if t200.shape[0] < params.min_onset_frames_200hz:
        return None
    ons = (
        phi.pulse_attack[m200].astype(np.float64)
        + params.accent_heavy_weight * phi.accent_heavy[m200].astype(np.float64)
    )
    med_ons = float(np.median(ons))
    knot_radius_s = min(params.knot_snap_max_radius_s, params.knot_snap_period_frac * p_s)

    pins: list[tuple[int, str, str]] = sorted(
        [(int(fp.atUs), str(fp.beatId), "free_pin") for fp in hard_locks.freePins if seg_lo_us <= int(fp.atUs) <= seg_hi_us]
        + [(int(cs.atUs), str(cs.beatId), "cue_snap") for cs in hard_locks.cueSnaps if seg_lo_us <= int(cs.atUs) <= seg_hi_us],
        key=lambda x: x[0],
    )
    pin_by_q: dict[int, tuple[int, str, str]] = {}
    for pt, pid, pk in pins:
        q_p = max(0, min(n_beats, int(round(float(pt - t_first) / float(p_us)))))
        if q_p not in pin_by_q:
            pin_by_q[q_p] = (pt, pid, pk)

    bar_step = max(params.min_bar_step_beats, int(clock.meter_numerator or params.min_bar_step_beats))
    if n_beats // bar_step > params.max_bar_intervals:
        bar_step = max(bar_step, int(math.ceil(float(n_beats) / float(params.max_bar_intervals))))
    knot_qs = sorted(set(range(0, n_beats, bar_step)) | {0, n_beats} | set(pin_by_q.keys()))
    if len(knot_qs) < params.min_knot_count:
        return None

    knot_ts_us: list[int] = []
    devs_s: list[float] = []
    for q_k in knot_qs:
        if q_k in pin_by_q:
            t_k = pin_by_q[q_k][0]
            devs_s.append(abs(float(t_k - (t_first + q_k * p_us)) * 1e-6))
            knot_ts_us.append(t_k)
        else:
            t_lin_s = float(t_first + q_k * p_us) * 1e-6
            t_sn_s, conf = _snap_target_to_onset_peak(t_lin_s, t200, ons, med_ons, knot_radius_s, params)
            t_u = max(seg_lo_us, min(seg_hi_us, int(round(t_sn_s * 1_000_000.0))))
            devs_s.append(abs(t_sn_s - t_lin_s) if conf > 0.0 else 0.0)
            knot_ts_us.append(t_u)

    q_arr = np.asarray(knot_qs, dtype=np.float64)
    t_arr = np.asarray(knot_ts_us, dtype=np.float64)
    if np.any(np.diff(t_arr) <= 0.0):
        return None
    secs = np.diff(t_arr) / np.diff(q_arr)
    if np.any((secs < MIN_UNFOLDED_PERIOD_US) | (secs > MAX_UNFOLDED_PERIOD_US)):
        return None
    ratio_span = float(np.max(secs) / max(float(np.min(secs)), 1.0))
    if ratio_span < eff_min_ratio or max(devs_s, default=0.0) < eff_min_peak_dev_s:
        return None

    obs_qs_arr, obs_ts_arr, obs_ws_arr = _collect_bar_drift_observations(
        n_beats, p_s, q_arr, t_arr, t200, ons, med_ons, params
    )
    m_right, m_left_next = fit_hermite_v1_slopes_ls(q_arr, t_arr, obs_qs_arr, obs_ts_arr, weights=obs_ws_arr)

    kfs: list[L1BeatKeyframe] = []
    for idx_i, (q_k, t_u) in enumerate(zip(knot_qs, knot_ts_us)):
        pid, pk = (pin_by_q[q_k][1], pin_by_q[q_k][2]) if q_k in pin_by_q else (None, "none")
        is_last = idx_i == len(knot_qs) - 1
        kfs.append(
            L1BeatKeyframe(
                qRef=int(q_k),
                atUs=int(t_u),
                interpToNext="linear" if is_last else "pchip",
                pinnedRightSlopeUsPerBeat=None if is_last else float(m_right[idx_i]),
                pinnedNextLeftSlopeUsPerBeat=None if is_last else float(m_left_next[idx_i]),
                pinnedBeatId=pid,
                lockKind=pk,
                downbeat=(idx_i == 0),
            )
        )

    if hard_locks.unbeatLocks:
        bt_us = np.round(eval_keyframes_beat_times_s(kfs) * 1_000_000.0).astype(np.int64)
        for ub in hard_locks.unbeatLocks:
            if ub.hardRadiusUs > 0 and bool(np.any(np.abs(bt_us - int(ub.atUs)) < int(ub.hardRadiusUs))):
                return None
    return kfs
