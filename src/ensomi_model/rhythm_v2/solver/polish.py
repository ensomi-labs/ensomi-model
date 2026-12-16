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
    validate_ir,
)
from ..objective import L3Objective
from .l2_decoder import is_epoch_l2_editable


@dataclass(frozen=True)
class PolishParams:
    """Calibrated continuous control-knot L-BFGS-B and swing-ratio refinement hyperparameters."""

    knot_kernel_sigma_s: float = 0.014
    knot_onset_reward_weight: float = 10.0
    knot_curvature_weight: float = 6.0
    knot_trust_reg_weight: float = 12.0
    infeasible_period_loss: float = 1e6
    heavy_onset_blend: float = 0.50
    secondary_onset_blend: float = 0.45
    onset_norm_percentile: float = 96.0
    boundary_edge_gap_s: float = 0.25
    max_knot_shift_s: float = 0.028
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


def _eval_knot_polish_loss(
    delta_vec: np.ndarray,
    base_ts: np.ndarray,
    qs: np.ndarray,
    free_indices: list[int],
    t_grid: np.ndarray,
    y_norm: np.ndarray,
    t0_grid: float,
    dt_grid: float,
    prm: PolishParams,
) -> float:
    min_p_s = float(MIN_UNFOLDED_PERIOD_US) * 1e-6
    max_p_s = float(MAX_UNFOLDED_PERIOD_US) * 1e-6
    cur_ts = base_ts.copy()
    for f_pos, k_idx in enumerate(free_indices):
        cur_ts[k_idx] += float(delta_vec[f_pos])

    n_kfs = cur_ts.shape[0]
    beat_times: list[np.ndarray] = []
    seg_periods: list[float] = []
    for i in range(n_kfs - 1):
        dq = max(1.0, qs[i + 1] - qs[i])
        dy = cur_ts[i + 1] - cur_ts[i]
        p_i = dy / dq
        if p_i <= min_p_s or p_i >= max_p_s:
            return prm.infeasible_period_loss
        seg_periods.append(p_i)
        alphas = np.arange(int(round(dq)), dtype=np.float64) / dq
        beat_times.append(cur_ts[i] + alphas * dy)
    beat_times.append(np.array([cur_ts[-1]], dtype=np.float64))
    bt_all = np.concatenate(beat_times)

    sig_w = prm.knot_kernel_sigma_s
    n_g = t_grid.shape[0]
    centers = np.round((bt_all - t0_grid) / dt_grid).astype(np.int64)
    idx_mat = centers[:, None] + np.arange(-8, 9, dtype=np.int64)[None, :]
    valid = (idx_mat >= 0) & (idx_mat < n_g)
    idx_cl = np.clip(idx_mat, 0, n_g - 1)
    z = (t_grid[idx_cl] - bt_all[:, None]) / sig_w
    w = np.where(valid, np.exp(-0.5 * z * z), 0.0)
    val_sum = float(np.sum(np.sum(w * y_norm[idx_cl], axis=1) / (np.sum(w, axis=1) + 1e-8)))

    curv_pen = 0.0
    if len(seg_periods) >= 2:
        d1 = np.diff(np.log(np.asarray(seg_periods, dtype=np.float64)))
        curv_pen = prm.knot_curvature_weight * float(np.sum(d1 * d1))
    reg = prm.knot_trust_reg_weight * float(np.sum(delta_vec * delta_vec))
    return -(val_sum / float(max(1, bt_all.shape[0]))) * prm.knot_onset_reward_weight + curv_pen + reg


def _polish_single_epoch_knots(
    ep: L1PulseEpoch,
    phi: PhiEvidence,
    scope_us: tuple[int, int],
    locked_point_times_us: set[int],
    unbeats_us: list[tuple[int, int]],
    max_iters: int,
    prm: PolishParams,
) -> bool:
    """Optimize unlocked control knots of `ep` in-place via smooth Gaussian onset correlation + curvature."""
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

    base_ts = np.array([float(kf.atUs) * 1e-6 + float(kf.subUsOffset) * 1e-6 for kf in ep.keyframes], dtype=np.float64)
    qs = np.array([float(kf.qRef) for kf in ep.keyframes], dtype=np.float64)

    free_indices: list[int] = []
    bounds: list[tuple[float, float]] = []
    r0_s, r1_s = ep.rangeUs[0] * 1e-6, ep.rangeUs[1] * 1e-6

    for idx in range(n_kfs):
        if _is_keyframe_locked(ep, idx, locked_point_times_us) or not (lo_us <= ep.keyframes[idx].atUs <= hi_us):
            continue
        left_gap = (base_ts[idx] - base_ts[idx - 1]) if idx > 0 else prm.boundary_edge_gap_s
        right_gap = (base_ts[idx + 1] - base_ts[idx]) if idx < n_kfs - 1 else prm.boundary_edge_gap_s
        max_sh = min(prm.max_knot_shift_s, prm.max_gap_shift_fraction * min(left_gap, right_gap))
        lo_b = max(-max_sh, r0_s + prm.epoch_edge_margin_s - base_ts[idx])
        hi_b = min(max_sh, r1_s - prm.epoch_edge_margin_s - base_ts[idx])
        if hi_b - lo_b >= prm.min_active_bound_span_s:
            free_indices.append(idx)
            bounds.append((lo_b, hi_b))

    if not free_indices:
        return False

    res = sp_opt.minimize(
        _eval_knot_polish_loss,
        np.zeros(len(free_indices), dtype=np.float64),
        args=(base_ts, qs, free_indices, t_grid, y_norm, t0_grid, dt_grid, prm),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": int(max_iters), "ftol": prm.lbfgs_ftol},
    )
    if not np.all(np.isfinite(res.x)):
        return False

    orig_kfs = copy.deepcopy(ep.keyframes)
    moved = False
    for f_pos, k_idx in enumerate(free_indices):
        new_t_us_f = (base_ts[k_idx] + float(res.x[f_pos])) * 1_000_000.0
        int_us = max(ep.rangeUs[0], min(ep.rangeUs[1], int(math.floor(new_t_us_f + 0.5))))
        sub_off = float(np.clip(new_t_us_f - float(int_us), -0.499, 0.499))
        if any(rad_u > 0 and abs(int_us - at_u) < rad_u for at_u, rad_u in unbeats_us):
            ep.keyframes = orig_kfs
            return False
        if int_us != ep.keyframes[k_idx].atUs or abs(sub_off - ep.keyframes[k_idx].subUsOffset) > 1e-4:
            moved = True
        ep.keyframes[k_idx].atUs = int_us
        ep.keyframes[k_idx].subUsOffset = sub_off

    for i in range(n_kfs - 1):
        ka, kb = ep.keyframes[i], ep.keyframes[i + 1]
        if kb.atUs <= ka.atUs:
            ep.keyframes = orig_kfs
            return False
        p_mean = float(kb.atUs - ka.atUs) / float(max(1, kb.qRef - ka.qRef))
        if not (MIN_UNFOLDED_PERIOD_US <= p_mean <= MAX_UNFOLDED_PERIOD_US):
            ep.keyframes = orig_kfs
            return False
    return moved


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
