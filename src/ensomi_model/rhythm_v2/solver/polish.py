# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stage 3: Sparse Control-Knot & Continuous Swing Polish (`polish_proposal_document`)."""

from __future__ import annotations

import copy
import math
from typing import Sequence

import numpy as np
import scipy.optimize as sp_opt

from ..contracts import L3ScoreBreakdown, PhiEvidence, SolverV2Config
from ..ir import (
    MAX_UNFOLDED_PERIOD_US, MIN_UNFOLDED_PERIOD_US, L1PulseEpoch, RhythmGrammarDocument,
    check_invariants, exact_hermite_deriv_bounds, pchip_slopes, validate_ir,
)
from ..objective import L3Objective
from .l2_decoder import _eval_obj, is_epoch_l2_editable
from .rubato_fit import eval_keyframes_beat_times_s, project_hermite_slopes_strict

_KNOT_KERNEL_SIGMA_S, _SIGMA_MIN_S, _SIGMA_MAX_S = 0.014, 0.005, 0.045
_KNOT_ONSET_REWARD_WEIGHT, _KNOT_CURVATURE_WEIGHT, _KNOT_TRUST_REG_WEIGHT = 10.0, 6.0, 12.0
_SLOPE_TRUST_REG_WEIGHT, _PINNED_SLOPE_TRUST_REG_WEIGHT, _COARSE_SLOPE_SIGMA_S = 0.85, 0.12, 0.042
_SECONDARY_ONSET_BLEND, _ONSET_NORM_PERCENTILE, _BOUNDARY_EDGE_GAP_S = 0.45, 96.0, 0.25
_MAX_KNOT_SHIFT_S, _MAX_RUBATO_KNOT_SHIFT_S, _MAX_SLOPE_LOG_SHIFT, _MAX_GAP_SHIFT_FRACTION = 0.028, 0.085, 0.65, 0.18
_EPOCH_EDGE_MARGIN_S, _MIN_ACTIVE_BOUND_SPAN_S, _LBFGS_FTOL = 1e-4, 0.001, 1e-5
_SWING_RATIO_MIN, _SWING_RATIO_MAX, _SWING_STEP_DELTA = 0.46, 0.76, 0.012


def _is_keyframe_locked(ep: L1PulseEpoch, kf_idx: int, locked_point_times_us: set[int]) -> bool:
    if ep.lockedByKeepSpanId is not None:
        return True
    kf = ep.keyframes[kf_idx]
    return kf.lockKind != "none" or kf.pinnedBeatId is not None or int(kf.atUs) in locked_point_times_us


def _extract_sigma_grid(phi: PhiEvidence, m200: np.ndarray) -> np.ndarray | None:
    raw_sig = getattr(phi, "sigma_pcenter", None)
    if raw_sig is None:
        return None
    arr = np.asarray(raw_sig, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != phi.times_200.shape[0]:
        return None
    sub = arr[m200]
    return np.clip(sub, _SIGMA_MIN_S, _SIGMA_MAX_S) if (sub.size > 0 and bool(np.all(np.isfinite(sub)))) else None


def _extract_initial_c1_slopes_s(ep: L1PulseEpoch, base_ts: np.ndarray, qs: np.ndarray) -> np.ndarray:
    n_kfs = len(ep.keyframes)
    min_p_s, max_p_s = float(MIN_UNFOLDED_PERIOD_US) * 1e-6, float(MAX_UNFOLDED_PERIOD_US) * 1e-6
    slopes = np.clip(np.asarray(pchip_slopes(qs.tolist(), (base_ts - base_ts[0]).tolist()), dtype=np.float64), min_p_s, max_p_s)
    for k in range(n_kfs):
        vals: list[float] = []
        if k > 0 and ep.keyframes[k - 1].pinnedNextLeftSlopeUsPerBeat is not None:
            vals.append(float(ep.keyframes[k - 1].pinnedNextLeftSlopeUsPerBeat) * 1e-6)
        if k < n_kfs - 1 and ep.keyframes[k].pinnedRightSlopeUsPerBeat is not None:
            vals.append(float(ep.keyframes[k].pinnedRightSlopeUsPerBeat) * 1e-6)
        if vals:
            slopes[k] = float(np.clip(float(np.mean(vals)), min_p_s, max_p_s))
    return slopes


def _eval_polish_beats_and_feasible(
    cur_ts: np.ndarray, cur_slopes: np.ndarray | None, qs: np.ndarray, holds_s: np.ndarray, interps: tuple[str, ...], skews: tuple[float, ...]
) -> np.ndarray | None:
    min_p_s, max_p_s = float(MIN_UNFOLDED_PERIOD_US) * 1e-6, float(MAX_UNFOLDED_PERIOD_US) * 1e-6
    beat_times: list[np.ndarray] = []
    for i in range(cur_ts.shape[0] - 1):
        dq = max(1.0, float(qs[i + 1] - qs[i]))
        t_start = float(cur_ts[i]) + float(holds_s[i])
        dy = float(cur_ts[i + 1]) - t_start
        if not (min_p_s < dy / dq < max_p_s):
            return None
        alphas = np.arange(int(round(dq)), dtype=np.float64) / dq
        law = interps[i]
        if law == "pchip" and cur_slopes is not None:
            m0, m1 = float(cur_slopes[i]), float(cur_slopes[i + 1])
            mn_d, mx_d = exact_hermite_deriv_bounds(dy, dq, m0, m1)
            if mn_d < min_p_s or mx_d > max_p_s:
                return None
            a2 = alphas * alphas
            a3 = a2 * alphas
            bts = t_start + (-2.0 * a3 + 3.0 * a2) * dy + (a3 - 2.0 * a2 + alphas) * dq * m0 + (a3 - a2) * dq * m1
        elif law == "quad_ramp":
            sk = skews[i]
            bts = t_start + ((1.0 - sk) * alphas + sk * alphas * alphas) * dy
        else:
            bts = t_start + alphas * dy
        bts[0] = float(cur_ts[i])
        beat_times.append(bts)
    beat_times.append(np.array([cur_ts[-1]], dtype=np.float64))
    return np.concatenate(beat_times)


def _eval_knot_polish_loss(
    x_vec: np.ndarray, base_ts: np.ndarray, base_slopes: np.ndarray | None, qs: np.ndarray, holds_s: np.ndarray,
    interps: tuple[str, ...], skews: tuple[float, ...], free_time_indices: list[int], free_slope_indices: list[int],
    t_grid: np.ndarray, y_norm: np.ndarray, sig_grid: np.ndarray | None, t0_grid: float, dt_grid: float,
) -> float:
    n_t = len(free_time_indices)
    delta_t, delta_lm = x_vec[:n_t], x_vec[n_t:]
    cur_ts = base_ts.copy()
    for f_pos, k_idx in enumerate(free_time_indices):
        cur_ts[k_idx] += float(delta_t[f_pos])

    cur_slopes: np.ndarray | None = None
    if base_slopes is not None:
        cur_slopes = base_slopes.copy()
        for s_pos, k_idx in enumerate(free_slope_indices):
            cur_slopes[k_idx] = base_slopes[k_idx] * math.exp(float(delta_lm[s_pos]))

    bt_all = _eval_polish_beats_and_feasible(cur_ts, cur_slopes, qs, holds_s, interps, skews)
    if bt_all is None:
        return 1e6

    n_g = t_grid.shape[0]
    centers = np.round((bt_all - t0_grid) / dt_grid).astype(np.int64)
    idx_mat = centers[:, None] + np.arange(-9, 10, dtype=np.int64)[None, :]
    valid = (idx_mat >= 0) & (idx_mat < n_g)
    idx_cl = np.clip(idx_mat, 0, n_g - 1)
    sig_b = sig_grid[np.clip(centers, 0, n_g - 1)][:, None] if sig_grid is not None else _KNOT_KERNEL_SIGMA_S
    z = (t_grid[idx_cl] - bt_all[:, None]) / sig_b
    w = np.where(valid, np.exp(-0.5 * z * z), 0.0)
    val_sum = float(np.sum(np.sum(w * y_norm[idx_cl], axis=1) / (np.sum(w, axis=1) + 1e-8)))

    curv_pen = 0.0
    if bt_all.shape[0] >= 4:
        d2 = np.diff(np.log(np.maximum(float(MIN_UNFOLDED_PERIOD_US) * 1e-6, np.diff(bt_all))), n=2)
        curv_pen = _KNOT_CURVATURE_WEIGHT * float(np.sum(d2 * d2))
    reg_t = _KNOT_TRUST_REG_WEIGHT * float(np.sum(delta_t * delta_t))
    reg_m = (_PINNED_SLOPE_TRUST_REG_WEIGHT if n_t == 0 else _SLOPE_TRUST_REG_WEIGHT) * float(np.sum(delta_lm * delta_lm))
    return -(val_sum / float(max(1, bt_all.shape[0]))) * _KNOT_ONSET_REWARD_WEIGHT + curv_pen + reg_t + reg_m


def _warmstart_single_span_pchip_slopes(
    base_ts: np.ndarray, base_slopes: np.ndarray, qs: np.ndarray, holds_s: np.ndarray, interps: tuple[str, ...],
    skews: tuple[float, ...], free_time_indices: list[int], free_slope_indices: list[int], bounds: list[tuple[float, float]],
    t_grid: np.ndarray, y_norm: np.ndarray, t0_grid: float, dt_grid: float,
) -> np.ndarray:
    x0 = np.zeros(len(bounds), dtype=np.float64)
    n_t = len(free_time_indices)
    if base_ts.shape[0] != 2 or len(free_slope_indices) != 2:
        return x0
    lo0, hi0 = bounds[n_t]
    lo1, hi1 = bounds[n_t + 1]
    coarse_sig = np.full(t_grid.shape[0], _COARSE_SLOPE_SIGMA_S, dtype=np.float64)
    best_x = x0.copy()
    best_loss = _eval_knot_polish_loss(best_x, base_ts, base_slopes, qs, holds_s, interps, skews, free_time_indices, free_slope_indices, t_grid, y_norm, coarse_sig, t0_grid, dt_grid)
    probe = x0.copy()
    for lm0 in np.linspace(lo0, hi0, 9):
        probe[n_t] = float(lm0)
        for lm1 in np.linspace(lo1, hi1, 9):
            probe[n_t + 1] = float(lm1)
            loss = _eval_knot_polish_loss(probe, base_ts, base_slopes, qs, holds_s, interps, skews, free_time_indices, free_slope_indices, t_grid, y_norm, coarse_sig, t0_grid, dt_grid)
            if loss < best_loss:
                best_loss, best_x = loss, probe.copy()
    return best_x


def _apply_polished_epoch_params(
    ep: L1PulseEpoch, base_ts: np.ndarray, base_slopes: np.ndarray | None, qs: np.ndarray,
    free_time_indices: list[int], free_slope_indices: list[int], x_opt: np.ndarray, unbeats_us: list[tuple[int, int]],
) -> bool:
    orig_kfs = copy.deepcopy(ep.keyframes)
    n_t = len(free_time_indices)
    delta_t, delta_lm = x_opt[:n_t], x_opt[n_t:]
    moved = False

    for f_pos, k_idx in enumerate(free_time_indices):
        new_t_us_f = (base_ts[k_idx] + float(delta_t[f_pos])) * 1e6
        int_us = max(ep.rangeUs[0], min(ep.rangeUs[1], int(math.floor(new_t_us_f + 0.5))))
        sub_off = float(np.clip(new_t_us_f - float(int_us), -0.499, 0.499))
        if int_us != ep.keyframes[k_idx].atUs or abs(sub_off - ep.keyframes[k_idx].subUsOffset) > _EPOCH_EDGE_MARGIN_S:
            moved = True
        ep.keyframes[k_idx].atUs, ep.keyframes[k_idx].subUsOffset = int_us, sub_off

    n_kfs = len(ep.keyframes)
    for i in range(n_kfs - 1):
        ka, kb = ep.keyframes[i], ep.keyframes[i + 1]
        dy_i = float(int(kb.atUs) - (int(ka.atUs) + int(ka.holdUs))) + (float(kb.subUsOffset) - float(ka.subUsOffset))
        if dy_i <= 0.0 or not (MIN_UNFOLDED_PERIOD_US <= dy_i / float(max(1, kb.qRef - ka.qRef)) <= MAX_UNFOLDED_PERIOD_US):
            ep.keyframes = orig_kfs
            return False

    if base_slopes is not None and (free_slope_indices or moved):
        raw_m_us = base_slopes * 1e6
        for s_pos, k_idx in enumerate(free_slope_indices):
            raw_m_us[k_idx] = base_slopes[k_idx] * math.exp(float(delta_lm[s_pos])) * 1e6
        t_cur_us = np.array([float(kf.atUs) + float(kf.subUsOffset) for kf in ep.keyframes], dtype=np.float64)
        m_right, m_left_next = project_hermite_slopes_strict(qs, t_cur_us, raw_m_us)
        for i in range(n_kfs - 1):
            if ep.keyframes[i].interpToNext == "pchip":
                old_r, old_l = ep.keyframes[i].pinnedRightSlopeUsPerBeat, ep.keyframes[i].pinnedNextLeftSlopeUsPerBeat
                new_r, new_l = float(m_right[i]), float(m_left_next[i])
                if old_r is None or abs(old_r - new_r) > 1.0 or old_l is None or abs(old_l - new_l) > 1.0:
                    moved = True
                ep.keyframes[i].pinnedRightSlopeUsPerBeat, ep.keyframes[i].pinnedNextLeftSlopeUsPerBeat = new_r, new_l

    if unbeats_us:
        bt_us = np.round(eval_keyframes_beat_times_s(ep.keyframes) * 1e6).astype(np.int64)
        if any(rad_u > 0 and bool(np.any(np.abs(bt_us - at_u) < rad_u)) for at_u, rad_u in unbeats_us):
            ep.keyframes = orig_kfs
            return False
    return moved


def _polish_single_epoch_knots(
    ep: L1PulseEpoch,
    phi: PhiEvidence,
    scope_us: tuple[int, int],
    locked_point_times_us: set[int],
    unbeats_us: list[tuple[int, int]],
    max_iters: int,
) -> bool:
    """Optimize unlocked control knots & C1 Hermite slopes via per-frame `sigma_pcenter` onset correlation."""
    n_kfs = len(ep.keyframes)
    if n_kfs < 2 or ep.lockedByKeepSpanId is not None:
        return False
    lo_us, hi_us = scope_us
    m200 = (phi.times_200 >= max(lo_us, ep.rangeUs[0]) * 1e-6 - 0.10) & (phi.times_200 <= min(hi_us, ep.rangeUs[1]) * 1e-6 + 0.10)
    t_grid = phi.times_200[m200]
    if t_grid.shape[0] < 16:
        return False

    dt_grid, t0_grid = float(t_grid[1] - t_grid[0]), float(t_grid[0])
    onset_field = phi.pulse_attack[m200].astype(np.float64) + 0.5 * phi.accent_heavy[m200].astype(np.float64) + _SECONDARY_ONSET_BLEND * phi.accent_sec[m200].astype(np.float64)
    y_norm = onset_field / max(float(np.percentile(onset_field, _ONSET_NORM_PERCENTILE)), 1.0)
    sig_grid = _extract_sigma_grid(phi, m200)

    base_ts = np.array([float(kf.atUs) * 1e-6 + float(kf.subUsOffset) * 1e-6 for kf in ep.keyframes], dtype=np.float64)
    qs = np.array([float(kf.qRef) for kf in ep.keyframes], dtype=np.float64)
    holds_s = np.array([float(kf.holdUs) * 1e-6 for kf in ep.keyframes], dtype=np.float64)
    interps = tuple(kf.interpToNext for kf in ep.keyframes[:-1])
    skews = tuple(float(kf.rampSkew) for kf in ep.keyframes[:-1])
    has_pchip = "pchip" in interps
    base_slopes = _extract_initial_c1_slopes_s(ep, base_ts, qs) if has_pchip else None

    free_time_indices: list[int] = []
    free_slope_indices: list[int] = []
    bounds: list[tuple[float, float]] = []
    r0_s, r1_s = ep.rangeUs[0] * 1e-6, ep.rangeUs[1] * 1e-6
    shift_cap = _MAX_RUBATO_KNOT_SHIFT_S if has_pchip else _MAX_KNOT_SHIFT_S

    for idx in range(n_kfs):
        if _is_keyframe_locked(ep, idx, locked_point_times_us) or not (lo_us <= ep.keyframes[idx].atUs <= hi_us):
            continue
        left_gap = (base_ts[idx] - base_ts[idx - 1]) if idx > 0 else _BOUNDARY_EDGE_GAP_S
        right_gap = (base_ts[idx + 1] - base_ts[idx]) if idx < n_kfs - 1 else _BOUNDARY_EDGE_GAP_S
        max_sh = min(shift_cap, _MAX_GAP_SHIFT_FRACTION * min(left_gap, right_gap))
        lo_b = max(-max_sh, r0_s + _EPOCH_EDGE_MARGIN_S - base_ts[idx])
        hi_b = min(max_sh, r1_s - _EPOCH_EDGE_MARGIN_S - base_ts[idx])
        if hi_b - lo_b >= _MIN_ACTIVE_BOUND_SPAN_S:
            free_time_indices.append(idx)
            bounds.append((lo_b, hi_b))

    if has_pchip and base_slopes is not None and (n_kfs <= 4 or not free_time_indices):
        min_p_s = float(MIN_UNFOLDED_PERIOD_US) * 1e-6 + 5.0 * _EPOCH_EDGE_MARGIN_S
        max_p_s = float(MAX_UNFOLDED_PERIOD_US) * 1e-6 - 5.0 * _EPOCH_EDGE_MARGIN_S
        for idx in range(n_kfs):
            touches_pchip = (idx > 0 and interps[idx - 1] == "pchip") or (idx < n_kfs - 1 and interps[idx] == "pchip")
            if touches_pchip and (lo_us <= ep.keyframes[idx].atUs <= hi_us):
                lo_lm = max(-_MAX_SLOPE_LOG_SHIFT, math.log(min_p_s / max(base_slopes[idx], 1e-6)))
                hi_lm = min(_MAX_SLOPE_LOG_SHIFT, math.log(max_p_s / max(base_slopes[idx], 1e-6)))
                if hi_lm - lo_lm >= _MIN_ACTIVE_BOUND_SPAN_S:
                    free_slope_indices.append(idx)
                    bounds.append((lo_lm, hi_lm))

    if not free_time_indices and not free_slope_indices:
        return False

    x_init = (
        _warmstart_single_span_pchip_slopes(base_ts, base_slopes, qs, holds_s, interps, skews, free_time_indices, free_slope_indices, bounds, t_grid, y_norm, t0_grid, dt_grid)
        if (has_pchip and base_slopes is not None and n_kfs == 2 and len(free_slope_indices) == 2)
        else np.zeros(len(bounds), dtype=np.float64)
    )
    eff_iters = min(int(max_iters), 2 if (has_pchip and n_kfs > 4) else (16 if has_pchip else 4))
    res = sp_opt.minimize(
        _eval_knot_polish_loss, x_init,
        args=(base_ts, base_slopes, qs, holds_s, interps, skews, free_time_indices, free_slope_indices, t_grid, y_norm, sig_grid, t0_grid, dt_grid),
        method="L-BFGS-B", bounds=bounds, options={"maxiter": eff_iters, "ftol": _LBFGS_FTOL},
    )
    if not bool(np.all(np.isfinite(res.x))):
        return False
    return _apply_polished_epoch_params(ep, base_ts, base_slopes, qs, free_time_indices, free_slope_indices, res.x, unbeats_us)


def _polish_swing_ratios(
    doc: RhythmGrammarDocument, phi: PhiEvidence, objective: L3Objective,
    scope_us: tuple[int, int], soft_hits_us: Sequence[int], base_score: L3ScoreBreakdown | None,
) -> tuple[bool, L3ScoreBreakdown | None]:
    lo_us, hi_us = scope_us
    editable_eps = {el.id: el for el in doc.l1Timeline if isinstance(el, L1PulseEpoch) and is_epoch_l2_editable(doc, el)}
    active_swings = [
        ms for ms in doc.l2MicroSpans
        if ms.swing is not None and ms.epochId in editable_eps and (
            (ms.clipRangeUs[0] >= lo_us and ms.clipRangeUs[1] <= hi_us)
            if ms.clipRangeUs is not None
            else (editable_eps[ms.epochId].rangeUs[0] >= lo_us and editable_eps[ms.epochId].rangeUs[1] <= hi_us)
        )
    ]
    if not active_swings:
        return False, base_score
    cur_sc = base_score if base_score is not None else _eval_obj(objective, doc, phi, scope_us, soft_hits_us)
    changed = False
    for ms in active_swings:
        assert ms.swing is not None
        r_init, best_r, best_sc = float(ms.swing.ratio), float(ms.swing.ratio), cur_sc
        for delta_r in (-_SWING_STEP_DELTA, _SWING_STEP_DELTA):
            r_cand = float(np.clip(r_init + delta_r, _SWING_RATIO_MIN, _SWING_RATIO_MAX))
            ms.swing.ratio = r_cand
            sc_c = _eval_obj(objective, doc, phi, scope_us, soft_hits_us)
            if sc_c.total_nats < best_sc.total_nats:
                best_sc, best_r = sc_c, round(r_cand, 4)
        ms.swing.ratio = best_r
        if best_r != r_init:
            changed = True
            cur_sc = best_sc
    return changed, cur_sc


def polish_proposal_document(
    doc: RhythmGrammarDocument, phi: PhiEvidence, objective: L3Objective, scope_us: tuple[int, int], *,
    soft_hits_us: Sequence[int] = (), initial_score: L3ScoreBreakdown | None = None,
    config: SolverV2Config | None = None, polish_swing: bool = True,
) -> tuple[RhythmGrammarDocument, L3ScoreBreakdown]:
    """Run Stage-3 sparse control-knot + continuous swing polish with strict `0 us` lock verification."""
    cfg = config or SolverV2Config()
    before_score = initial_score if initial_score is not None else _eval_obj(objective, doc, phi, scope_us, soft_hits_us)
    if cfg.max_polish_iters <= 0:
        return doc, before_score

    cand = copy.deepcopy(doc)
    hl = cand.l3HardLocks
    has_locks = bool(hl.keepLocks or hl.freePins or hl.cueSnaps or hl.unbeatLocks or hl.clampedBoundariesUs)
    locked_pts = {int(fp.atUs) for fp in hl.freePins} | {int(cs.atUs) for cs in hl.cueSnaps}
    unbeats = [(int(u.atUs), int(u.hardRadiusUs)) for u in hl.unbeatLocks]
    knots_changed = False
    for el in cand.l1Timeline:
        if isinstance(el, L1PulseEpoch) and el.lockedByKeepSpanId is None:
            if _polish_single_epoch_knots(el, phi, scope_us, locked_pts, unbeats, cfg.max_polish_iters):
                knots_changed = True
    swing_changed, latest_sc = (
        _polish_swing_ratios(cand, phi, objective, scope_us, soft_hits_us, None if knots_changed else before_score)
        if polish_swing
        else (False, None if knots_changed else before_score)
    )
    if not knots_changed and not swing_changed:
        return doc, before_score
    if validate_ir(cand) or (has_locks and not check_invariants(doc, cand, check_shift_us=None)["ok"]):
        return doc, before_score
    after_score = latest_sc if latest_sc is not None else _eval_obj(objective, cand, phi, scope_us, soft_hits_us)
    return (cand, after_score) if after_score.total_nats <= before_score.total_nats else (doc, before_score)
