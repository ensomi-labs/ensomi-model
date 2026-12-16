# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stage 3: Sparse Control-Knot & Continuous Swing Polish (`polish_proposal_document`).

Continuously optimizes unlocked sparse keyframe offsets (`2-8` knots/epoch, supporting
native `v1` `linear`, `quad_ramp`, and `dq > 1` `pchip`) and continuous `SwingSpec.ratio`
via bounded `scipy.optimize` (`L-BFGS-B`) while strictly preserving `0 us` `Keep`,
`FreePin`, `CueSnap`, `Unbeat`, and `P8` invariants.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import scipy.optimize as sp_opt

from ..contracts import L3ScoreBreakdown, PhiEvidence, SolverV2Config
from ..ir import (
    MAX_UNFOLDED_PERIOD_US,
    MIN_UNFOLDED_PERIOD_US,
    L1PulseEpoch,
    RhythmGrammarDocument,
    check_invariants,
    exact_hermite_deriv_bounds,
    pchip_slopes,
    validate_ir,
)
from ..objective import L3Objective
from .l2_decoder import is_epoch_l2_editable
from .rubato_fit import eval_keyframes_beat_times_s, project_hermite_slopes_strict


@dataclass(frozen=True)
class PolishParams:
    """Calibrated continuous control-knot L-BFGS-B and swing-ratio refinement hyperparameters."""

    knot_kernel_sigma_s: float = 0.014
    sigma_pcenter_min_s: float = 0.005
    sigma_pcenter_max_s: float = 0.045
    knot_onset_reward_weight: float = 10.0
    knot_curvature_weight: float = 6.0
    knot_trust_reg_weight: float = 12.0
    slope_trust_reg_weight: float = 0.85
    pinned_slope_trust_reg_weight: float = 0.12
    coarse_slope_sigma_s: float = 0.042
    infeasible_period_loss: float = 1e6
    heavy_onset_blend: float = 0.50
    secondary_onset_blend: float = 0.45
    onset_norm_percentile: float = 96.0
    boundary_edge_gap_s: float = 0.25
    max_knot_shift_s: float = 0.028
    max_rubato_knot_shift_s: float = 0.085
    max_slope_log_shift: float = 0.65
    max_gap_shift_fraction: float = 0.18
    epoch_edge_margin_s: float = 1e-4
    min_active_bound_span_s: float = 0.001
    lbfgs_ftol: float = 1e-5
    swing_ratio_min: float = 0.46
    swing_ratio_max: float = 0.76
    swing_step_delta: float = 0.012


def _is_keyframe_locked(
    ep: L1PulseEpoch,
    kf_idx: int,
    locked_point_times_us: set[int],
) -> bool:
    if ep.lockedByKeepSpanId is not None:
        return True
    kf = ep.keyframes[kf_idx]
    if kf.lockKind != "none" or kf.pinnedBeatId is not None:
        return True
    return int(kf.atUs) in locked_point_times_us


def _extract_sigma_grid(phi: PhiEvidence, m200: np.ndarray, prm: PolishParams) -> np.ndarray | None:
    """Read per-frame `phi.sigma_pcenter` cleanly if present and valid; return None for 14 ms fallback."""
    raw_sig = getattr(phi, "sigma_pcenter", None)
    if raw_sig is None:
        return None
    arr = np.asarray(raw_sig, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != phi.times_200.shape[0]:
        return None
    sub = arr[m200]
    if sub.size == 0 or not bool(np.all(np.isfinite(sub))):
        return None
    return np.clip(sub, prm.sigma_pcenter_min_s, prm.sigma_pcenter_max_s)


def _extract_initial_c1_slopes_s(ep: L1PulseEpoch, base_ts: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """Extract initial per-knot `C1` Hermite slopes (seconds/beat) from pinned fields or Fritsch-Carlson."""
    n_kfs = len(ep.keyframes)
    auto_m = np.asarray(pchip_slopes(qs.tolist(), (base_ts - base_ts[0]).tolist()), dtype=np.float64)
    min_p_s = float(MIN_UNFOLDED_PERIOD_US) * 1e-6
    max_p_s = float(MAX_UNFOLDED_PERIOD_US) * 1e-6
    slopes = np.clip(auto_m, min_p_s, max_p_s)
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
    cur_ts: np.ndarray,
    cur_slopes: np.ndarray | None,
    qs: np.ndarray,
    holds_s: np.ndarray,
    interps: tuple[str, ...],
    skews: tuple[float, ...],
) -> np.ndarray | None:
    min_p_s = float(MIN_UNFOLDED_PERIOD_US) * 1e-6
    max_p_s = float(MAX_UNFOLDED_PERIOD_US) * 1e-6
    n_kfs = cur_ts.shape[0]
    beat_times: list[np.ndarray] = []
    for i in range(n_kfs - 1):
        dq = max(1.0, float(qs[i + 1] - qs[i]))
        t_start = float(cur_ts[i]) + float(holds_s[i])
        dy = float(cur_ts[i + 1]) - t_start
        p_i = dy / dq
        if p_i <= min_p_s or p_i >= max_p_s:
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
    x_vec: np.ndarray,
    base_ts: np.ndarray,
    base_slopes: np.ndarray | None,
    qs: np.ndarray,
    holds_s: np.ndarray,
    interps: tuple[str, ...],
    skews: tuple[float, ...],
    free_time_indices: list[int],
    free_slope_indices: list[int],
    t_grid: np.ndarray,
    y_norm: np.ndarray,
    sig_grid: np.ndarray | None,
    t0_grid: float,
    dt_grid: float,
    prm: PolishParams,
) -> float:
    n_t = len(free_time_indices)
    delta_t = x_vec[:n_t]
    delta_lm = x_vec[n_t:]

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
        return prm.infeasible_period_loss

    n_g = t_grid.shape[0]
    centers = np.round((bt_all - t0_grid) / dt_grid).astype(np.int64)
    idx_mat = centers[:, None] + np.arange(-9, 10, dtype=np.int64)[None, :]
    valid = (idx_mat >= 0) & (idx_mat < n_g)
    idx_cl = np.clip(idx_mat, 0, n_g - 1)
    if sig_grid is not None:
        sig_b = sig_grid[np.clip(centers, 0, n_g - 1)][:, None]
    else:
        sig_b = prm.knot_kernel_sigma_s
    z = (t_grid[idx_cl] - bt_all[:, None]) / sig_b
    w = np.where(valid, np.exp(-0.5 * z * z), 0.0)
    val_sum = float(np.sum(np.sum(w * y_norm[idx_cl], axis=1) / (np.sum(w, axis=1) + 1e-8)))

    # 2nd-order log-period curvature penalty (zero penalty on steady accelerando/ritardando!)
    curv_pen = 0.0
    if bt_all.shape[0] >= 4:
        beat_ps = np.maximum(float(MIN_UNFOLDED_PERIOD_US) * 1e-6, np.diff(bt_all))
        d2 = np.diff(np.log(beat_ps), n=2)
        curv_pen = prm.knot_curvature_weight * float(np.sum(d2 * d2))

    reg_t = prm.knot_trust_reg_weight * float(np.sum(delta_t * delta_t))
    s_reg_w = prm.pinned_slope_trust_reg_weight if n_t == 0 else prm.slope_trust_reg_weight
    reg_m = s_reg_w * float(np.sum(delta_lm * delta_lm))
    return -(val_sum / float(max(1, bt_all.shape[0]))) * prm.knot_onset_reward_weight + curv_pen + reg_t + reg_m


def _warmstart_single_span_pchip_slopes(
    base_ts: np.ndarray,
    base_slopes: np.ndarray,
    qs: np.ndarray,
    holds_s: np.ndarray,
    interps: tuple[str, ...],
    skews: tuple[float, ...],
    free_time_indices: list[int],
    free_slope_indices: list[int],
    bounds: list[tuple[float, float]],
    t_grid: np.ndarray,
    y_norm: np.ndarray,
    t0_grid: float,
    dt_grid: float,
    prm: PolishParams,
) -> np.ndarray:
    """Fast `<0.5 ms` coarse 2D slope warm-start on single-span PCHIP epochs to escape wide `>0.5`-beat bows."""
    x0 = np.zeros(len(bounds), dtype=np.float64)
    n_t = len(free_time_indices)
    if base_ts.shape[0] != 2 or len(free_slope_indices) != 2:
        return x0
    lo0, hi0 = bounds[n_t]
    lo1, hi1 = bounds[n_t + 1]
    coarse_sig = np.full(t_grid.shape[0], prm.coarse_slope_sigma_s, dtype=np.float64)
    best_x = x0.copy()
    best_loss = _eval_knot_polish_loss(
        best_x, base_ts, base_slopes, qs, holds_s, interps, skews,
        free_time_indices, free_slope_indices, t_grid, y_norm, coarse_sig, t0_grid, dt_grid, prm,
    )
    probe = x0.copy()
    for lm0 in np.linspace(lo0, hi0, 9):
        probe[n_t] = float(lm0)
        for lm1 in np.linspace(lo1, hi1, 9):
            probe[n_t + 1] = float(lm1)
            loss = _eval_knot_polish_loss(
                probe, base_ts, base_slopes, qs, holds_s, interps, skews,
                free_time_indices, free_slope_indices, t_grid, y_norm, coarse_sig, t0_grid, dt_grid, prm,
            )
            if loss < best_loss:
                best_loss = loss
                best_x = probe.copy()
    return best_x


def _apply_polished_epoch_params(
    ep: L1PulseEpoch,
    base_ts: np.ndarray,
    base_slopes: np.ndarray | None,
    qs: np.ndarray,
    free_time_indices: list[int],
    free_slope_indices: list[int],
    x_opt: np.ndarray,
    unbeats_us: list[tuple[int, int]],
) -> bool:
    orig_kfs = copy.deepcopy(ep.keyframes)
    n_t = len(free_time_indices)
    delta_t = x_opt[:n_t]
    delta_lm = x_opt[n_t:]
    moved = False

    for f_pos, k_idx in enumerate(free_time_indices):
        new_t_us_f = (base_ts[k_idx] + float(delta_t[f_pos])) * 1_000_000.0
        int_us = max(ep.rangeUs[0], min(ep.rangeUs[1], int(math.floor(new_t_us_f + 0.5))))
        sub_off = float(np.clip(new_t_us_f - float(int_us), -0.499, 0.499))
        if int_us != ep.keyframes[k_idx].atUs or abs(sub_off - ep.keyframes[k_idx].subUsOffset) > 1e-4:
            moved = True
        ep.keyframes[k_idx].atUs = int_us
        ep.keyframes[k_idx].subUsOffset = sub_off

    n_kfs = len(ep.keyframes)
    for i in range(n_kfs - 1):
        ka, kb = ep.keyframes[i], ep.keyframes[i + 1]
        dy_i = float(int(kb.atUs) - (int(ka.atUs) + int(ka.holdUs))) + (float(kb.subUsOffset) - float(ka.subUsOffset))
        if dy_i <= 0.0:
            ep.keyframes = orig_kfs
            return False
        p_mean = dy_i / float(max(1, kb.qRef - ka.qRef))
        if not (MIN_UNFOLDED_PERIOD_US <= p_mean <= MAX_UNFOLDED_PERIOD_US):
            ep.keyframes = orig_kfs
            return False

    if base_slopes is not None and free_slope_indices:
        raw_m_us = base_slopes * 1_000_000.0
        for s_pos, k_idx in enumerate(free_slope_indices):
            raw_m_us[k_idx] = base_slopes[k_idx] * math.exp(float(delta_lm[s_pos])) * 1_000_000.0
        t_cur_us = np.array([float(kf.atUs) + float(kf.subUsOffset) for kf in ep.keyframes], dtype=np.float64)
        m_right, m_left_next = project_hermite_slopes_strict(qs, t_cur_us, raw_m_us)
        for i in range(n_kfs - 1):
            if ep.keyframes[i].interpToNext == "pchip":
                old_r = ep.keyframes[i].pinnedRightSlopeUsPerBeat
                old_l = ep.keyframes[i].pinnedNextLeftSlopeUsPerBeat
                new_r, new_l = float(m_right[i]), float(m_left_next[i])
                if old_r is None or abs(old_r - new_r) > 1.0 or old_l is None or abs(old_l - new_l) > 1.0:
                    moved = True
                ep.keyframes[i].pinnedRightSlopeUsPerBeat = new_r
                ep.keyframes[i].pinnedNextLeftSlopeUsPerBeat = new_l

    if unbeats_us:
        bt_us = np.round(eval_keyframes_beat_times_s(ep.keyframes) * 1_000_000.0).astype(np.int64)
        for at_u, rad_u in unbeats_us:
            if rad_u > 0 and bool(np.any(np.abs(bt_us - at_u) < rad_u)):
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
    prm: PolishParams,
) -> bool:
    """Optimize unlocked control knots & C1 Hermite slopes via per-frame `sigma_pcenter` onset correlation."""
    n_kfs = len(ep.keyframes)
    if n_kfs < 2 or ep.lockedByKeepSpanId is not None:
        return False

    lo_us, hi_us = scope_us
    ep_lo_s = max(lo_us, ep.rangeUs[0]) * 1e-6 - 0.10
    ep_hi_s = min(hi_us, ep.rangeUs[1]) * 1e-6 + 0.10
    m200 = (phi.times_200 >= ep_lo_s) & (phi.times_200 <= ep_hi_s)
    t_grid = phi.times_200[m200]
    if t_grid.shape[0] < 16:
        return False

    dt_grid = float(t_grid[1] - t_grid[0])
    t0_grid = float(t_grid[0])
    onset_field = (
        phi.pulse_attack[m200].astype(np.float64)
        + prm.heavy_onset_blend * phi.accent_heavy[m200].astype(np.float64)
        + prm.secondary_onset_blend * phi.accent_sec[m200].astype(np.float64)
    )
    y_norm = onset_field / max(float(np.percentile(onset_field, prm.onset_norm_percentile)), 1.0)
    sig_grid = _extract_sigma_grid(phi, m200, prm)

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
    shift_cap = prm.max_rubato_knot_shift_s if has_pchip else prm.max_knot_shift_s

    for idx in range(n_kfs):
        if _is_keyframe_locked(ep, idx, locked_point_times_us) or not (lo_us <= ep.keyframes[idx].atUs <= hi_us):
            continue
        left_gap = (base_ts[idx] - base_ts[idx - 1]) if idx > 0 else prm.boundary_edge_gap_s
        right_gap = (base_ts[idx + 1] - base_ts[idx]) if idx < n_kfs - 1 else prm.boundary_edge_gap_s
        max_sh = min(shift_cap, prm.max_gap_shift_fraction * min(left_gap, right_gap))
        lo_b = max(-max_sh, r0_s + prm.epoch_edge_margin_s - base_ts[idx])
        hi_b = min(max_sh, r1_s - prm.epoch_edge_margin_s - base_ts[idx])
        if hi_b - lo_b >= prm.min_active_bound_span_s:
            free_time_indices.append(idx)
            bounds.append((lo_b, hi_b))

    if has_pchip and base_slopes is not None:
        min_p_s = float(MIN_UNFOLDED_PERIOD_US) * 1e-6 + 5e-4
        max_p_s = float(MAX_UNFOLDED_PERIOD_US) * 1e-6 - 5e-4
        for idx in range(n_kfs):
            touches_pchip = (idx > 0 and interps[idx - 1] == "pchip") or (idx < n_kfs - 1 and interps[idx] == "pchip")
            if not touches_pchip or not (lo_us <= ep.keyframes[idx].atUs <= hi_us):
                continue
            lo_lm = max(-prm.max_slope_log_shift, math.log(min_p_s / max(base_slopes[idx], 1e-6)))
            hi_lm = min(prm.max_slope_log_shift, math.log(max_p_s / max(base_slopes[idx], 1e-6)))
            if hi_lm - lo_lm >= 1e-3:
                free_slope_indices.append(idx)
                bounds.append((lo_lm, hi_lm))

    if not free_time_indices and not free_slope_indices:
        return False

    x_init = (
        _warmstart_single_span_pchip_slopes(
            base_ts, base_slopes, qs, holds_s, interps, skews,
            free_time_indices, free_slope_indices, bounds, t_grid, y_norm, t0_grid, dt_grid, prm,
        )
        if (has_pchip and base_slopes is not None and n_kfs == 2 and len(free_slope_indices) == 2)
        else np.zeros(len(bounds), dtype=np.float64)
    )
    eff_iters = min(int(max_iters), 16 if has_pchip else int(max_iters))
    res = sp_opt.minimize(
        _eval_knot_polish_loss,
        x_init,
        args=(
            base_ts,
            base_slopes,
            qs,
            holds_s,
            interps,
            skews,
            free_time_indices,
            free_slope_indices,
            t_grid,
            y_norm,
            sig_grid,
            t0_grid,
            dt_grid,
            prm,
        ),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": eff_iters, "ftol": prm.lbfgs_ftol},
    )
    if not bool(np.all(np.isfinite(res.x))):
        return False
    return _apply_polished_epoch_params(
        ep, base_ts, base_slopes, qs, free_time_indices, free_slope_indices, res.x, unbeats_us
    )


def _eval_doc_score(
    objective: L3Objective,
    doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    scope_us: tuple[int, int],
    soft_hits_us: Sequence[int],
) -> L3ScoreBreakdown:
    try:
        return objective.evaluate(doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us)  # type: ignore[call-arg]
    except TypeError:
        return objective.evaluate(doc, phi, scope_us=scope_us)


def _polish_swing_ratios(
    doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    objective: L3Objective,
    scope_us: tuple[int, int],
    soft_hits_us: Sequence[int],
    prm: PolishParams,
    base_score: L3ScoreBreakdown | None,
) -> tuple[bool, L3ScoreBreakdown | None]:
    """Refine L2-editable `SwingSpec.ratio` parameters strictly under `L3Objective`."""
    lo_us, hi_us = scope_us
    editable_eps = {
        el.id: el for el in doc.l1Timeline if isinstance(el, L1PulseEpoch) and is_epoch_l2_editable(doc, el)
    }
    active_swings = [
        ms
        for ms in doc.l2MicroSpans
        if ms.swing is not None
        and ms.epochId in editable_eps
        and (
            (ms.clipRangeUs[0] >= lo_us and ms.clipRangeUs[1] <= hi_us)
            if ms.clipRangeUs is not None
            else (editable_eps[ms.epochId].rangeUs[0] >= lo_us and editable_eps[ms.epochId].rangeUs[1] <= hi_us)
        )
    ]
    if not active_swings:
        return False, base_score

    cur_sc = base_score if base_score is not None else _eval_doc_score(objective, doc, phi, scope_us, soft_hits_us)
    changed = False
    for ms in active_swings:
        assert ms.swing is not None
        r_init = float(ms.swing.ratio)
        best_r = r_init
        best_sc = cur_sc
        for delta_r in (-prm.swing_step_delta, prm.swing_step_delta):
            r_cand = float(np.clip(r_init + delta_r, prm.swing_ratio_min, prm.swing_ratio_max))
            ms.swing.ratio = r_cand
            sc_c = _eval_doc_score(objective, doc, phi, scope_us, soft_hits_us)
            if sc_c.total_nats < best_sc.total_nats:
                best_sc = sc_c
                best_r = round(r_cand, 4)
        ms.swing.ratio = best_r
        if best_r != r_init:
            changed = True
            cur_sc = _eval_doc_score(objective, doc, phi, scope_us, soft_hits_us)
    return changed, cur_sc


def polish_proposal_document(
    doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    objective: L3Objective,
    scope_us: tuple[int, int],
    *,
    soft_hits_us: Sequence[int] = (),
    initial_score: L3ScoreBreakdown | None = None,
    config: SolverV2Config | None = None,
    params: PolishParams | None = None,
) -> tuple[RhythmGrammarDocument, L3ScoreBreakdown]:
    """Run Stage-3 sparse control-knot + continuous swing polish with strict `0 us` lock verification."""
    cfg = config or SolverV2Config()
    prm = params or PolishParams()
    before_score = (
        initial_score
        if initial_score is not None
        else _eval_doc_score(objective, doc, phi, scope_us, soft_hits_us)
    )

    if cfg.max_polish_iters <= 0:
        return doc, before_score

    cand = copy.deepcopy(doc)
    locked_pts = {int(fp.atUs) for fp in cand.l3HardLocks.freePins} | {int(cs.atUs) for cs in cand.l3HardLocks.cueSnaps}
    unbeats = [(int(u.atUs), int(u.hardRadiusUs)) for u in cand.l3HardLocks.unbeatLocks]

    knots_changed = False
    for el in cand.l1Timeline:
        if isinstance(el, L1PulseEpoch) and el.lockedByKeepSpanId is None:
            if _polish_single_epoch_knots(el, phi, scope_us, locked_pts, unbeats, cfg.max_polish_iters, prm):
                knots_changed = True

    swing_changed, latest_sc = _polish_swing_ratios(
        cand,
        phi,
        objective,
        scope_us,
        soft_hits_us,
        prm,
        None if knots_changed else before_score,
    )
    if not knots_changed and not swing_changed:
        return doc, before_score

    if validate_ir(cand):
        return doc, before_score
    if not check_invariants(doc, cand, check_shift_us=None)["ok"]:
        return doc, before_score

    after_score = latest_sc if latest_sc is not None else _eval_doc_score(objective, cand, phi, scope_us, soft_hits_us)
    if after_score.total_nats <= before_score.total_nats:
        return cand, after_score
    return doc, before_score
