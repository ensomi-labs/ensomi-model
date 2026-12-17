# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Regularized C1 monotone cubic Hermite (`M1b_hermite_v1`) fitting, compression & projection.

Activates `rhythm-grammar-ir.v1` `pinnedRightSlopeUsPerBeat` / `pinnedNextLeftSlopeUsPerBeat`
via fast (< 0.1 ms) prior-regularized closed-form KxK linear least squares, exact analytical
`H'(u) in [180, 2600] ms` projection, and residual-capped (`<= 3.0 ms`) adaptive knot insertion.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..ir import MAX_UNFOLDED_PERIOD_US, MIN_UNFOLDED_PERIOD_US, L1BeatKeyframe, exact_hermite_deriv_bounds, pchip_slopes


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
    q_k: np.ndarray, t_k_us: np.ndarray, *,
    min_period_us: float = float(MIN_UNFOLDED_PERIOD_US), max_period_us: float = float(MAX_UNFOLDED_PERIOD_US),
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


def _shrink_pair_to_valid_bounds(dy: float, dq: float, m0: float, m1: float, p_lo: float, p_hi: float) -> tuple[float, float]:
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


def _span_deriv_bounds(dy: float, dq: float, min_period_us: float, max_period_us: float, margin_us: float) -> tuple[float, float]:
    sec = dy / max(dq, 1.0)
    eff_m = min(margin_us, 0.25 * max(0.0, sec - min_period_us), 0.25 * max(0.0, max_period_us - sec))
    return min_period_us + eff_m, max_period_us - eff_m


def project_hermite_slopes_strict(
    q_k: np.ndarray, t_k_us: np.ndarray, m_raw_us: np.ndarray, *,
    min_period_us: float = float(MIN_UNFOLDED_PERIOD_US), max_period_us: float = float(MAX_UNFOLDED_PERIOD_US), margin_us: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project `C1` Hermite slopes strictly onto exact `H'(u) in [min_period_us, max_period_us]`.

    Clamps `margin_us` proportionally when a span's secant lies near the legal boundary
    (e.g., an exact `180,000 us` `FreePin` pair) so slope projection never overshoots.
    """
    k_cnt = int(q_k.shape[0])
    n_sp = k_cnt - 1
    m_shared = np.clip(np.asarray(m_raw_us, dtype=np.float64).copy(), min_period_us, max_period_us)

    dqs = np.maximum(1.0, np.diff(q_k).astype(np.float64))
    dys = np.diff(t_k_us).astype(np.float64)
    bounds = [
        _span_deriv_bounds(float(dys[k]), float(dqs[k]), min_period_us, max_period_us, margin_us)
        for k in range(n_sp)
    ]

    for _ in range(4):
        all_ok = True
        for k in range(n_sp):
            p_lo_k, p_hi_k = bounds[k]
            c0, c1 = _shrink_pair_to_valid_bounds(
                float(dys[k]), float(dqs[k]), float(m_shared[k]), float(m_shared[k + 1]), p_lo_k, p_hi_k
            )
            if abs(c0 - m_shared[k]) > 1e-6 or abs(c1 - m_shared[k + 1]) > 1e-6:
                m_shared[k] = c0
                m_shared[k + 1] = c1
                all_ok = False
        if all_ok:
            break

    m_right = m_shared[:-1].copy()
    m_left_next = m_shared[1:].copy()
    for k in range(n_sp):
        p_lo_k, p_hi_k = bounds[k]
        c0, c1 = _shrink_pair_to_valid_bounds(
            float(dys[k]), float(dqs[k]), float(m_right[k]), float(m_left_next[k]), p_lo_k, p_hi_k
        )
        m_right[k] = c0
        m_left_next[k] = c1
    return m_right, m_left_next


def fit_hermite_v1_slopes_ls(
    q_k: np.ndarray, t_k_us: np.ndarray, q_obs: np.ndarray, t_obs_us: np.ndarray, *,
    weights: np.ndarray | None = None, prior_slopes_us: np.ndarray | None = None,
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


def _find_unbeat_violating_beat(
    eval_ts_us: np.ndarray,
    unbeats_us: Sequence[tuple[int, int]],
) -> int | None:
    if not unbeats_us:
        return None
    bt_i = np.round(eval_ts_us).astype(np.int64)
    for at_u, rad_u in unbeats_us:
        if rad_u <= 0:
            continue
        bad = np.where(np.abs(bt_i - int(at_u)) < int(rad_u))[0]
        if bad.size > 0:
            return int(bad[0])
    return None


def _build_hermite_kfs_for_knots(
    eb_us: np.ndarray,
    sorted_idxs: list[int],
    locks_by_us: dict[int, tuple[str | None, str]],
) -> tuple[list[L1BeatKeyframe], np.ndarray]:
    n_eb = int(eb_us.shape[0])
    q_k = np.asarray(sorted_idxs, dtype=np.float64)
    t_k_us = eb_us[sorted_idxs].astype(np.float64)
    q_obs = np.arange(n_eb, dtype=np.float64)
    m_right, m_left_next = fit_hermite_v1_slopes_ls(q_k, t_k_us, q_obs, eb_us.astype(np.float64))
    n_k = len(sorted_idxs)
    kfs: list[L1BeatKeyframe] = []
    for k_pos, bi in enumerate(sorted_idxs):
        t_u = int(eb_us[bi])
        pid, lk = locks_by_us.get(t_u, (None, "none"))
        is_last = k_pos == n_k - 1
        kfs.append(
            L1BeatKeyframe(
                qRef=int(bi), atUs=t_u, interpToNext="linear" if is_last else "pchip",
                pinnedRightSlopeUsPerBeat=None if is_last else float(m_right[k_pos]),
                pinnedNextLeftSlopeUsPerBeat=None if is_last else float(m_left_next[k_pos]),
                downbeat=(k_pos == 0), pinnedBeatId=pid, lockKind=lk,
            )
        )
    return kfs, eval_keyframes_beat_times_s(kfs) * 1_000_000.0


def compress_beats_hermite_v1(
    eb_us: np.ndarray, locks_by_us: dict[int, tuple[str | None, str]], unbeats_us: Sequence[tuple[int, int]] = (), *,
    max_dev_us: float = 3_000.0, max_knots: int = 14,
) -> list[L1BeatKeyframe]:
    """Compress an exact legal beat sequence into linear or `<= 3 ms` `M1b_hermite_v1` keyframes.

    Preserves every locked timestamp in `locks_by_us` (`FreePin`, `CueSnap`, `Keep`) at `0 us`
    by including all locked beat indices as mandatory keyframes and refusing linear collapse
    whenever interior locked beats exist.
    """
    n_eb = int(eb_us.shape[0])
    t0 = int(eb_us[0])
    p0_id, p0_lk = locks_by_us.get(t0, (None, "none"))
    if n_eb == 1:
        return [L1BeatKeyframe(qRef=0, atUs=t0, interpToNext="linear", downbeat=True, pinnedBeatId=p0_id, lockKind=p0_lk)]

    t_end = int(eb_us[-1])
    pe_id, pe_lk = locks_by_us.get(t_end, (None, "none"))
    mandatory = {0, n_eb - 1} | {idx for idx, t_v in enumerate(eb_us.tolist()) if int(t_v) in locks_by_us}
    dts = np.diff(eb_us).astype(np.float64)
    min_dt = max(1.0, float(np.min(dts)))
    max_dt = float(np.max(dts))
    mean_dt = float(t_end - t0) / float(n_eb - 1)

    if (
        len(mandatory) == 2
        and MIN_UNFOLDED_PERIOD_US <= mean_dt <= MAX_UNFOLDED_PERIOD_US
        and (max_dt / min_dt) <= 1.015
    ):
        lin_us = np.linspace(float(t0), float(t_end), n_eb, dtype=np.float64)
        if float(np.max(np.abs(eb_us.astype(np.float64) - lin_us))) <= min(2_500.0, max_dev_us):
            if _find_unbeat_violating_beat(lin_us, unbeats_us) is None:
                return [
                    L1BeatKeyframe(qRef=0, atUs=t0, interpToNext="linear", downbeat=True, pinnedBeatId=p0_id, lockKind=p0_lk),
                    L1BeatKeyframe(qRef=n_eb - 1, atUs=t_end, interpToNext="linear", pinnedBeatId=pe_id, lockKind=pe_lk),
                ]

    k_init = choose_rubato_knot_count(n_eb - 1, max_dt / min_dt, "breathing_arch")
    raw_init = [int(x) for x in np.round(np.linspace(0, n_eb - 1, k_init))]
    interior_mand = mandatory - {0, n_eb - 1}
    knot_set = set(mandatory) | {bi for bi in raw_init if all(abs(bi - mq) > 1 for mq in interior_mand)}
    knot_cap = max(len(knot_set), min(n_eb, int(max_knots)))

    kfs, eval_ts_us = _build_hermite_kfs_for_knots(eb_us, sorted(knot_set), locks_by_us)
    for _ in range(n_eb):
        bad_ub = _find_unbeat_violating_beat(eval_ts_us, unbeats_us)
        if bad_ub is not None and bad_ub not in knot_set:
            knot_set.add(bad_ub)
            kfs, eval_ts_us = _build_hermite_kfs_for_knots(eb_us, sorted(knot_set), locks_by_us)
            continue
        res_us = np.abs(eval_ts_us - eb_us.astype(np.float64))
        worst_idx = int(np.argmax(res_us))
        if float(res_us[worst_idx]) <= max_dev_us or len(knot_set) >= knot_cap or worst_idx in knot_set:
            break
        knot_set.add(worst_idx)
        kfs, eval_ts_us = _build_hermite_kfs_for_knots(eb_us, sorted(knot_set), locks_by_us)
    return kfs
