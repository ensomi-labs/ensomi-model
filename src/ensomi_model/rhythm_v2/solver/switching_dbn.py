# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Unified 3-Regime (`{BREAK, STEADY, RUBATO}`) Switching Phase-Pointer DBN (`UnifiedSwitchingDBN`).

Pure NumPy 50 Hz Viterbi + 200 Hz Gauss-Newton MAP refinement + strictly `0 ms`-lookahead causal filter:
- Zero `scipy` imports, zero downstream FFT calls, and zero duplicated Bar-SSM constants (`w_ssm = 0`).
- Exact `0 us` hard-lock satisfaction (`FreePin`, `CueSnap`, `Keep`, `UnbeatLock`) and `C5` bounded-scope splicing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ..contracts import PhiEvidence
from ..intent import build_acoustic_comb_context
from ..ir import MAX_UNFOLDED_PERIOD_US, MIN_UNFOLDED_PERIOD_US, ActiveKernelDoors, RhythmGrammarDocument
from ..ir.render import _render_grammar_unchecked
from .dbn_ir import DBNConstraints, DBNOffer, build_ir_document, extract_constraints
from .skeleton_builder import prepare_base_and_free_intervals

_FPS_FRAME, _DIV_BAND, _NEG_INF = 50.0, 0.20, -1e18
_N_TEMPO_GRID, _RUBATO_BAND, _CAUSAL_K_MAX_200 = 72, 6, 16
_SIG_DEFAULT_S, _SIG_MIN_S, _SIG_MAX_S, _DT_200_S = 0.014, 0.008, 0.032, 0.005

# 13 explicit local physical DBN + 200 Hz Gauss-Newton scalar constants (w_ssm = 0)
_W_OBS, _W_AH, _THETA_BEAT = 10.0, 0.35, 0.28
_ALPHA_BRK, _TAU_ACT, _C_BRK_SWITCH = 1.20, 0.50, 6.0
_C_RUB_ENTER, _C_RUB_EXIT, _SIGMA_RUB, _C_TEMPO_JUMP = 2.5, 1.0, 0.08, 12.0
_W_TAP, _SIGMA_TAP_S, _GAMMA_CURV = 6.0, 0.025, 2.0


@dataclass(frozen=True)
class _PhaseGrid:
    rings: np.ndarray
    periods_s: np.ndarray
    k_count: int
    s_ring: int
    starts: np.ndarray
    ends: np.ndarray
    state_k: np.ndarray
    state_m: np.ndarray
    nb_idx: np.ndarray
    pen_band: np.ndarray
    rem_ge9: np.ndarray


def _build_phase_grid(sigma_rub: float = _SIGMA_RUB) -> _PhaseGrid:
    lo_r = int(round(MIN_UNFOLDED_PERIOD_US * 1e-6 * _FPS_FRAME))
    hi_r = int(round(MAX_UNFOLDED_PERIOD_US * 1e-6 * _FPS_FRAME))
    raw_r = np.round(_FPS_FRAME * np.geomspace(MIN_UNFOLDED_PERIOD_US * 1e-6, MAX_UNFOLDED_PERIOD_US * 1e-6, _N_TEMPO_GRID)).astype(np.int32)
    rings = np.unique(np.clip(raw_r, lo_r, hi_r))
    k_cnt = int(rings.shape[0])
    periods_s = rings.astype(np.float64) / _FPS_FRAME
    starts = np.cumsum(np.concatenate(([0], rings[:-1]))).astype(np.int32)
    ends = (starts + rings - 1).astype(np.int32)
    s_ring = int(np.sum(rings))
    state_k = np.repeat(np.arange(k_cnt, dtype=np.int32), rings)
    state_m = np.arange(s_ring, dtype=np.int32) - np.repeat(starts, rings)
    nb_raw = np.arange(k_cnt, dtype=np.int32)[None, :] + np.arange(-_RUBATO_BAND, _RUBATO_BAND + 1, dtype=np.int32)[:, None]
    nb_idx = np.clip(nb_raw, 0, k_cnt - 1)
    log_p = np.log(periods_s)
    raw = np.where((nb_raw >= 0) & (nb_raw < k_cnt), -0.5 * ((log_p[nb_idx] - log_p[None, :]) / max(sigma_rub, 0.001)) ** 2, -1e9)
    rmax = np.max(raw, axis=0, keepdims=True)
    pen_band = (raw - (rmax + np.log(np.sum(np.exp(raw - rmax), axis=0, keepdims=True)))).astype(np.float32)
    rem_ge9 = np.where((ends[state_k] - np.arange(s_ring, dtype=np.int32)) >= int(np.min(rings)))[0].astype(np.int32)
    return _PhaseGrid(rings, periods_s, k_cnt, s_ring, starts, ends, state_k, state_m, nb_idx, pen_band, rem_ge9)


_DEFAULT_GRID: _PhaseGrid = _build_phase_grid()


def _extract_sig_200(phi: PhiEvidence, mask: np.ndarray, n: int) -> np.ndarray:
    raw_sig = phi.sigma_pcenter
    if raw_sig is not None and raw_sig.shape == phi.times_200.shape:
        return np.clip(np.nan_to_num(raw_sig[mask].astype(np.float64), nan=_SIG_DEFAULT_S), _SIG_MIN_S, _SIG_MAX_S)
    return np.full(n, _SIG_DEFAULT_S, dtype=np.float64)


def _compute_front_end_offline(
    phi: PhiEvidence, lo_us: int, hi_us: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute symmetric zero-phase 200 Hz beat evidence and 50 Hz pooled Viterbi front-end."""
    lo_s, hi_s = lo_us * 1e-6, hi_us * 1e-6
    t_50 = lo_s + np.arange(max(2, int(round((hi_s - lo_s) * _FPS_FRAME)) + 1), dtype=np.float64) / _FPS_FRAME
    m = (phi.times_200 >= lo_s - 0.1) & (phi.times_200 <= hi_s + 0.1)
    if int(np.sum(m)) < 4:
        m = np.ones(phi.times_200.shape[0], dtype=bool)
    t200 = phi.times_200[m]
    lam = np.maximum(0.0, phi.pulse_attack[m].astype(np.float64) + _W_AH * phi.accent_heavy[m].astype(np.float64))
    act = phi.pulse_active[m].astype(np.float64)
    sig_k = _extract_sig_200(phi, m, t200.shape[0])

    dt = float(t200[1] - t200[0]) if t200.shape[0] >= 2 else _DT_200_S
    mass = lam.copy()
    inv_2s2 = -0.5 / (sig_k * sig_k)
    k_max = min(_CAUSAL_K_MAX_200, max(2, int(math.ceil(2.5 * float(np.max(sig_k)) / max(dt, 1e-4)))))
    for k in range(1, k_max + 1):
        w = np.exp(((k * dt) ** 2) * inv_2s2)
        mass[k:] += lam[:-k] * w[k:]
        mass[:-k] += lam[k:] * w[:-k]
    s_200 = 1.0 - np.exp(-np.clip(mass * (dt * math.sqrt(2.0)), 0.0, 20.0))
    offs = (-2, -1, 0, 1, 2)
    s_50 = np.maximum.reduce([np.interp(t_50 + (o * 0.004), t200, s_200, left=0.0, right=0.0) for o in offs])
    act_50 = np.clip(np.interp(t_50, t200, act, left=float(act[0]), right=float(act[-1])), 0.0, 1.0)
    return t_50, s_50, act_50, t200, s_200, sig_k


def _causal_zoh_lookup(query_t: np.ndarray, t_src: np.ndarray, y_src: np.ndarray, left_val: float) -> np.ndarray:
    """Zero-lookahead sample-and-hold readout: depends strictly on `t_src <= query_t`."""
    if t_src.size == 0:
        return np.full(query_t.shape, left_val, dtype=np.float64)
    idx = np.searchsorted(t_src, query_t + 1e-12, side="right") - 1
    out = y_src[np.clip(idx, 0, t_src.shape[0] - 1)].astype(np.float64, copy=True)
    out[idx < 0] = left_val
    return out


def _compute_front_end_causal(phi: PhiEvidence, lo_us: int, hi_us: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly `0 ms`-lookahead causal front-end (past-only `K_max=16` kernel + backward `[-16, 0] ms` pool)."""
    lo_s, hi_s = lo_us * 1e-6, hi_us * 1e-6
    n_50 = max(2, int(math.floor(max(0.0, hi_s - lo_s) * _FPS_FRAME + 1e-9)) + 1)
    t_50 = lo_s + np.arange(n_50, dtype=np.float64) / _FPS_FRAME
    m = (phi.times_200 >= lo_s - 0.1) & (phi.times_200 <= hi_s + 1e-9)
    t200 = phi.times_200[m]
    if t200.size == 0:
        z = np.zeros(n_50, dtype=np.float64)
        return t_50, z, z
    lam = np.maximum(0.0, phi.pulse_attack[m].astype(np.float64) + _W_AH * phi.accent_heavy[m].astype(np.float64))
    act = np.clip(phi.pulse_active[m].astype(np.float64), 0.0, 1.0)
    sig_k = _extract_sig_200(phi, m, t200.shape[0])

    mass = lam.copy()
    inv_2s2 = -0.5 / (sig_k * sig_k)
    for k in range(1, min(_CAUSAL_K_MAX_200, max(0, t200.shape[0] - 1)) + 1):
        mass[k:] += 2.0 * lam[:-k] * np.exp(((k * _DT_200_S) ** 2) * inv_2s2)[k:]
    s_200 = 1.0 - np.exp(-np.clip(mass * (_DT_200_S * math.sqrt(2.0)), 0.0, 20.0))
    s_50 = np.maximum.reduce([_causal_zoh_lookup(t_50 + (o * 0.004), t200, s_200, 0.0) for o in (-4, -3, -2, -1, 0)])
    act_50 = np.clip(_causal_zoh_lookup(t_50, t200, act, float(act[0])), 0.0, 1.0)
    return t_50, s_50, act_50


def _prepare_frame_masks(
    t_50: np.ndarray, g: _PhaseGrid, cons: DBNConstraints
) -> tuple[np.ndarray, np.ndarray, set[int], dict[int, np.ndarray], np.ndarray]:
    n_t = int(t_50.shape[0])
    force_brk = np.zeros(n_t, dtype=bool)
    forbid_brk = np.zeros(n_t, dtype=bool)
    forbid_b = np.zeros(n_t, dtype=bool)
    for b0, b1 in cons.break_ranges:
        force_brk |= (t_50 >= b0 * 1e-6) & (t_50 <= b1 * 1e-6)

    half_bin_s = 0.5 / _FPS_FRAME
    for u_us, u_rad in cons.unbeats:
        eff_rad_s = max(0.0, u_rad * 1e-6 - half_bin_s)
        if eff_rad_s > 0.0:
            forbid_b |= np.abs(t_50 - u_us * 1e-6) < eff_rad_s

    pin_frames: set[int] = set()
    for p_us, _pid, _pk in cons.pins_by_us:
        pin_legal = not any(abs(p_us - u_us) < u_rad for u_us, u_rad in cons.unbeats)
        pf = int(np.clip(round((p_us * 1e-6 - float(t_50[0])) * _FPS_FRAME), 0, n_t - 1))
        pin_frames.add(pf)
        if pin_legal:
            forbid_b[pf], force_brk[pf], forbid_brk[pf] = False, False, True

    soft_all = list(cons.soft_taps_us)
    for k0, k1, kb in cons.keep_spans:
        in_k = (t_50 >= k0 * 1e-6) & (t_50 <= k1 * 1e-6)
        if not kb:
            force_brk |= in_k
        else:
            forbid_brk |= in_k
            soft_all.extend(kb)

    tap_bonus: dict[int, np.ndarray] = {}
    if soft_all and _W_TAP > 0.0:
        inv_2s2 = -0.5 / max(_SIGMA_TAP_S * _SIGMA_TAP_S, 1e-6)
        p_st, m_s = g.periods_s[g.state_k], g.state_m.astype(np.float64) / _FPS_FRAME
        for th_us in soft_all:
            th_s = th_us * 1e-6
            idx = int(np.clip(round((th_s - float(t_50[0])) * _FPS_FRAME), 0, n_t - 1))
            if force_brk[idx]:
                continue
            phi_h = ((m_s + (th_s - float(t_50[idx]))) / p_st) % 1.0
            r1 = np.minimum(phi_h, 1.0 - phi_h) * p_st
            r2 = np.abs(phi_h - 0.5) * p_st
            r4 = np.minimum(np.abs(phi_h - 0.25), np.abs(phi_h - 0.75)) * p_st
            r3 = np.minimum(np.abs(phi_h - (1.0 / 3.0)), np.abs(phi_h - (2.0 / 3.0))) * p_st
            b = (_W_TAP * np.maximum(np.maximum(np.exp(r1 * r1 * inv_2s2), 0.5 * np.exp(r2 * r2 * inv_2s2)), np.maximum(0.30 * np.exp(r4 * r4 * inv_2s2), 0.25 * np.exp(r3 * r3 * inv_2s2)))).astype(np.float32)
            tap_bonus[idx] = (tap_bonus[idx] + b) if idx in tap_bonus else b
    return force_brk, forbid_b, pin_frames, tap_bonus, forbid_brk


def _backtrack_viterbi(
    t_50: np.ndarray, g: _PhaseGrid, dp_s: np.ndarray, dp_r: np.ndarray, dp_b: np.float32,
    bt_s: np.ndarray, bt_r: np.ndarray, bt_b_reg: np.ndarray, bt_b_idx: np.ndarray, bt_brk_ent: dict[int, np.ndarray],
) -> tuple[list[float], set[float], list[tuple[int, int]], float, float, float]:
    n_t = int(t_50.shape[0])
    es_i, er_i = int(np.argmax(dp_s)), int(np.argmax(dp_r))
    es_v, er_v = float(dp_s[es_i]), float(dp_r[er_i])
    if float(dp_b) >= es_v and float(dp_b) >= er_v:
        reg, idx, best_sc = 0, 0, float(dp_b)
    elif es_v >= er_v:
        reg, idx, best_sc = 1, es_i, es_v
    else:
        reg, idx, best_sc = 2, er_i, er_v

    beats_s: list[float] = []
    jump_beats_s: set[float] = set()
    brk_mask = np.zeros(n_t, dtype=bool)
    n_rub = n_pul = 0
    k_tr: list[int] = []
    en = g.ends

    for t in range(n_t - 1, -1, -1):
        if reg == 0:
            brk_mask[t] = True
            if t == 0:
                break
            reg, idx = int(bt_b_reg[t]), int(bt_b_idx[t])
            continue
        n_pul += 1
        n_rub += int(reg == 2)
        k, m = int(g.state_k[idx]), int(g.state_m[idx])
        k_tr.append(k)
        if m == 0:
            bt_val = float(t_50[t])
            beats_s.append(bt_val)
            if t > 0 and reg == 1:
                bp_chk = int(bt_s[t, k])
                if bp_chk >= 3 and (bp_chk - 3) != k:
                    jump_beats_s.add(bt_val)
        if t == 0:
            break
        if m >= 1:
            be = bt_brk_ent.get(t)
            reg, idx = (0, 0) if (reg == 1 and be is not None and bool(be[idx])) else (reg, idx - 1)
        elif reg == 1:
            bp_v = int(bt_s[t, k])
            if bp_v == 0:
                reg, idx = 1, int(en[k])
            elif bp_v == 1:
                reg, idx = 2, int(en[k])
            elif bp_v == 2:
                reg, idx = 0, 0
            else:
                reg, idx = 1, int(en[bp_v - 3])
        else:
            bp_v = int(bt_r[t, k])
            reg, idx = (0, 0) if bp_v == -1 else ((1, int(en[-(bp_v + 2)])) if bp_v <= -2 else (2, int(en[bp_v])))

    beats_sorted = sorted(b for b in beats_s if float(t_50[0]) - _DT_200_S <= b <= float(t_50[-1]) + _DT_200_S)
    edges = np.diff(np.concatenate(([0], brk_mask.astype(np.int8), [0])))
    brks_us = [(int(round(float(t_50[a]) * 1e6)), int(round(float(t_50[min(n_t - 1, b)]) * 1e6))) for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0])]
    med_bpm = float(60.0 / float(np.median(g.periods_s[k_tr]))) if k_tr else 0.0
    return beats_sorted, jump_beats_s, brks_us, best_sc, med_bpm, float(n_rub) / float(max(1, n_pul))


def _init_viterbi_frame0(
    g: _PhaseGrid, em_b0: np.float32, em_brk0: np.float32, force_brk0: bool, forbid_b0: bool,
    forbid_brk0: bool, pin_at_0: bool, tap_b0: np.ndarray | None, st_dis: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    neg_inf = np.float32(_NEG_INF)
    st = g.starts
    dp_s = np.zeros(g.s_ring, dtype=np.float32)
    dp_r = np.full(g.s_ring, -_C_RUB_ENTER, dtype=np.float32)
    dp_b = neg_inf if forbid_brk0 else em_brk0
    if forbid_b0:
        dp_s[st], dp_r[st] = neg_inf, neg_inf
    else:
        dp_s[st] += em_b0
        dp_r[st] += em_b0
    if tap_b0 is not None:
        dp_s += tap_b0
        dp_r += tap_b0
    if st_dis is not None:
        dp_s[st_dis], dp_r[st_dis] = neg_inf, neg_inf
    if force_brk0:
        dp_s.fill(neg_inf)
        dp_r.fill(neg_inf)
    elif pin_at_0:
        sv0, rv0 = dp_s[st].copy(), dp_r[st].copy()
        dp_s.fill(neg_inf)
        dp_r.fill(neg_inf)
        dp_s[st], dp_r[st], dp_b = sv0, rv0, neg_inf
    return dp_s, dp_r, dp_b


def _try_viterbi_block9(
    t: int, b_len: int, g: _PhaseGrid, dp_s: np.ndarray, dp_r: np.ndarray, dp_b: float,
    em_b: np.ndarray, embrk_l: list[float], bt_s: np.ndarray, bt_r: np.ndarray, bt_b_reg: list[int], bt_b_idx: list[int],
    wrap_idx: np.ndarray, write_idx: np.ndarray, d_vec: np.ndarray, ar_k2: np.ndarray,
    mx_pad_b: np.ndarray, mx_win_b: np.ndarray, pen_3d: np.ndarray, k_dis: np.ndarray | None,
) -> tuple[bool, float]:
    c_bs, c_re, c_rx, c_tj, neg_inf32 = float(_C_BRK_SWITCH), float(_C_RUB_ENTER), np.float32(_C_RUB_EXIT), np.float32(_C_TEMPO_JUMP), np.float32(_NEG_INF)
    es_blk, er_blk = dp_s[wrap_idx], dp_r[wrap_idx]
    s_ge9, r_ge9 = dp_s[g.rem_ge9], dp_r[g.rem_ge9]
    is9, ir9 = int(s_ge9.argmax()), int(r_ge9.argmax())
    vs9, vr9 = float(s_ge9[is9]), float(r_ge9[ir9])
    m_stay, reg_stay, idx_stay = (vs9, 1, int(g.rem_ge9[is9])) if vs9 >= vr9 else (vr9, 2, int(g.rem_ge9[ir9]))
    jk_b, er_arg = es_blk.argmax(axis=1), er_blk.argmax(axis=1)
    es_max_arr, er_max_arr = es_blk[d_vec, jk_b], er_blk[d_vec, er_arg]
    es_max_r, er_max_r, jk_l, era_l = es_max_arr.tolist(), er_max_arr.tolist(), jk_b.tolist(), er_arg.tolist()
    stay_m, stay_reg, stay_idx = [0.0] * b_len, [0] * b_len, [0] * b_len
    for r in range(b_len - 1, -1, -1):
        if es_max_r[r] > m_stay and es_max_r[r] >= er_max_r[r]:
            m_stay, reg_stay, idx_stay = es_max_r[r], 1, int(wrap_idx[r, jk_l[r]])
        elif er_max_r[r] > m_stay:
            m_stay, reg_stay, idx_stay = er_max_r[r], 2, int(wrap_idx[r, era_l[r]])
        stay_m[r], stay_reg[r], stay_idx[r] = m_stay, reg_stay, idx_stay + r

    ebrk_sub, emb_sub = embrk_l[t : t + b_len], em_b[t : t + b_len]
    pos_brk, neg_brk = sum(x for x in ebrk_sub if x > 0.0), sum(x for x in ebrk_sub if x < 0.0)
    is_brk_dom = (stay_m[0] + float(np.sum(np.maximum(0.0, emb_sub))) - c_bs < dp_b + neg_brk) and (pos_brk == 0.0)
    if not (is_brk_dom or (dp_b + pos_brk <= stay_m[0] - 1.0)):
        return False, dp_b

    jv_b, crs_b = es_max_arr - c_tj, er_blk - c_rx
    m1_b = crs_b > es_blk
    bv_b, bp_b = np.where(m1_b, crs_b, es_blk), m1_b.astype(np.int16)
    jv_col = jv_b[:, None]
    mj = jv_col > bv_b
    bv_b, bp_b = np.where(mj, jv_col, bv_b), np.where(mj, (3 + jk_b)[:, None].astype(np.int16), bp_b)

    fs_b = es_blk - np.float32(c_re)
    use_s_b = fs_b > er_blk
    np.maximum(fs_b, er_blk, out=mx_pad_b[:, _RUBATO_BAND : _RUBATO_BAND + g.k_count])
    cand_b = mx_win_b + pen_3d
    arg_b, ar_b = cand_b.argmax(axis=1), d_vec[:, None]
    rv_b, rk_b = cand_b[ar_b, arg_b, ar_k2], g.nb_idx[arg_b, ar_k2]
    rbp_b = np.where(use_s_b[ar_b, rk_b], -(rk_b + 2), rk_b).astype(np.int16)

    emb_col = emb_sub[:, None]
    ns_blk, nr_blk = bv_b + emb_col, rv_b + emb_col
    if k_dis is not None:
        ns_blk[:, k_dis], nr_blk[:, k_dis] = neg_inf32, neg_inf32
    as_b, ar_b_idx = ns_blk.argmax(axis=1), nr_blk.argmax(axis=1)
    row_ms, row_mr, as_l, ar_l, jv_l, rv_min = ns_blk[d_vec, as_b].tolist(), nr_blk[d_vec, ar_b_idx].tolist(), as_b.tolist(), ar_b_idx.tolist(), jv_b.tolist(), float(rv_b.min())
    dp_b_cur, wrap_m, wrap_reg, wrap_idx0 = dp_b, float(_NEG_INF), 1, 0
    for d in range(b_len):
        cur_m, cur_reg, cur_idx = (stay_m[d], stay_reg[d], stay_idx[d]) if stay_m[d] >= wrap_m else (wrap_m, wrap_reg, wrap_idx0)
        if not is_brk_dom and dp_b_cur > cur_m - 1.0:
            return False, dp_b
        b_in = dp_b_cur - c_bs
        if b_in > jv_l[d]:
            mb = np.float32(b_in) > bv_b[d]
            if bool(mb.any()):
                ns_blk[d, mb], bp_b[d, mb] = np.float32(b_in) + emb_sub[d], 2
        if b_in - c_re > rv_min:
            mrb = np.float32(b_in - c_re) > rv_b[d]
            if bool(mrb.any()):
                nr_blk[d, mrb], rbp_b[d, mrb] = np.float32(b_in - c_re) + emb_sub[d], -1
        if k_dis is not None and (b_in > jv_l[d] or b_in - c_re > rv_min):
            ns_blk[d, k_dis], nr_blk[d, k_dis] = neg_inf32, neg_inf32
        if cur_m - c_bs >= dp_b_cur:
            bt_b_reg[t + d], bt_b_idx[t + d], dp_b_cur = cur_reg, cur_idx, (cur_m - c_bs) + ebrk_sub[d]
        else:
            dp_b_cur += ebrk_sub[d]
        wrap_idx0 += 1
        if row_ms[d] > wrap_m and row_ms[d] >= row_mr[d]:
            wrap_m, wrap_reg, wrap_idx0 = row_ms[d], 1, int(g.starts[as_l[d]]) + 1
        elif row_mr[d] > wrap_m:
            wrap_m, wrap_reg, wrap_idx0 = row_mr[d], 2, int(g.starts[ar_l[d]]) + 1

    bt_s[t : t + b_len], bt_r[t : t + b_len] = bp_b, rbp_b
    dp_s[b_len:], dp_r[b_len:] = dp_s[:-b_len], dp_r[:-b_len]
    dp_s[write_idx], dp_r[write_idx] = ns_blk, nr_blk
    return True, dp_b_cur


def _run_viterbi(
    t_50: np.ndarray, s_50: np.ndarray, act_50: np.ndarray, g: _PhaseGrid,
    masks: tuple[np.ndarray, np.ndarray, set[int], dict[int, np.ndarray], np.ndarray], allowed_k: np.ndarray | None = None,
) -> tuple[list[float], set[float], list[tuple[int, int]], float, float, float]:
    n_t, k_cnt, s_ring = int(t_50.shape[0]), g.k_count, g.s_ring
    force_brk, forbid_b, pin_frames, tap_bonus, forbid_brk = masks
    em_b, em_brk = (_W_OBS * (s_50 - _THETA_BEAT)).astype(np.float32), (_ALPHA_BRK * (_TAU_ACT - act_50)).astype(np.float32)
    st, en, nb_idx, pen_band = g.starts, g.ends, g.nb_idx, g.pen_band
    st_dis = (~allowed_k[g.state_k]) if allowed_k is not None else None
    dp_s, dp_r, dp_b_np = _init_viterbi_frame0(g, em_b[0], em_brk[0], bool(force_brk[0]), bool(forbid_b[0]), bool(forbid_brk[0]), 0 in pin_frames, tap_bonus.get(0), st_dis)
    dp_b = float(dp_b_np)
    ns, nr, ar_k = np.empty(s_ring, dtype=np.float32), np.empty(s_ring, dtype=np.float32), np.arange(k_cnt, dtype=np.int32)
    bt_s, bt_r = np.zeros((n_t, k_cnt), dtype=np.int16), np.zeros((n_t, k_cnt), dtype=np.int16)
    bt_b_reg, bt_b_idx, bt_brk_ent = [0] * n_t, [0] * n_t, {}
    nw_ok = np.ones(s_ring, dtype=np.bool_)
    nw_ok[st] = False
    if st_dis is not None:
        nw_ok &= ~st_dis
    k_dis = (~allowed_k) if (allowed_k is not None and not bool(np.all(allowed_k))) else None
    st_k_dis = st[k_dis] if k_dis is not None else None
    c_bs, c_re, c_rx, c_tj, neg_inf = float(_C_BRK_SWITCH), float(_C_RUB_ENTER), float(_C_RUB_EXIT), float(_C_TEMPO_JUMP), float(_NEG_INF)
    c_re32, c_rx32, neg_inf32 = np.float32(c_re), np.float32(c_rx), np.float32(neg_inf)
    special = force_brk | forbid_b | forbid_brk
    for idx_sp in (*pin_frames, *tap_bonus):
        if 0 <= idx_sp < n_t:
            special[idx_sp] = True
    spec_l, fb_l, fbrk_l, fcb_l = special.tolist(), forbid_b.tolist(), forbid_brk.tolist(), force_brk.tolist()
    emb_l, embrk_l, has_taps, has_pins = em_b.tolist(), em_brk.tolist(), bool(tap_bonus), bool(pin_frames)
    mx_pad = np.full(k_cnt + 2 * _RUBATO_BAND, neg_inf32, dtype=np.float32)
    mx_win, cand_buf = np.lib.stride_tricks.sliding_window_view(mx_pad, k_cnt), np.empty_like(pen_band)
    fs_buf, crs_buf = np.empty(k_cnt, dtype=np.float32), np.empty(k_cnt, dtype=np.float32)
    b_len = int(np.min(g.rings))
    d_vec = np.arange(b_len, dtype=np.int32)
    wrap_idx, write_idx = en[None, :] - d_vec[:, None], st[None, :] + (b_len - 1 - d_vec)[:, None]
    mx_pad_b = np.full((b_len, k_cnt + 2 * _RUBATO_BAND), neg_inf32, dtype=np.float32)
    mx_win_b, pen_3d, ar_k2 = np.lib.stride_tricks.sliding_window_view(mx_pad_b, k_cnt, axis=1), pen_band[None, :, :], ar_k[None, :]
    t = 1
    while t < n_t:
        if t + b_len <= n_t and not any(spec_l[t : t + b_len]):
            ok_b, dp_b = _try_viterbi_block9(
                t, b_len, g, dp_s, dp_r, dp_b, em_b, embrk_l, bt_s, bt_r, bt_b_reg, bt_b_idx,
                wrap_idx, write_idx, d_vec, ar_k2, mx_pad_b, mx_win_b, pen_3d, k_dis,
            )
            if ok_b:
                t += b_len
                continue
        ns[1:], nr[1:] = dp_s[:-1], dp_r[:-1]
        s_max, r_max = float(dp_s.max()), float(dp_r.max())
        b_fs, b_fr = s_max - c_bs, r_max - c_bs
        if b_fs >= dp_b and b_fs >= b_fr:
            nb, bt_b_reg[t], bt_b_idx[t] = b_fs, 1, int(dp_s.argmax())
        elif b_fr >= dp_b:
            nb, bt_b_reg[t], bt_b_idx[t] = b_fr, 2, int(dp_r.argmax())
        else:
            nb = dp_b
        nb = neg_inf if fbrk_l[t] else (nb + embrk_l[t])
        b_in = dp_b - c_bs
        if not fcb_l[t] and b_in > s_max - 35.0:
            m_ent = nw_ok & (np.float32(b_in) > ns)
            if bool(m_ent.any()):
                ns[m_ent], bt_brk_ent[t] = b_in, m_ent
        es, er = dp_s[en], dp_r[en]
        jk = int(es.argmax())
        jv = float(es[jk]) - c_tj
        np.subtract(er, c_rx32, out=crs_buf)
        m1 = crs_buf > es
        bv, bt_s[t] = np.where(m1, crs_buf, es), m1
        b_top, b_code = (b_in, 2) if b_in >= jv else (jv, 3 + jk)
        m_top = np.float32(b_top) > bv
        if bool(m_top.any()):
            bv[m_top], bt_s[t, m_top] = b_top, b_code
        ns[st] = neg_inf32 if fb_l[t] else (bv + np.float32(emb_l[t]))
        np.subtract(es, c_re32, out=fs_buf)
        use_s = fs_buf > er
        np.maximum(fs_buf, er, out=mx_pad[_RUBATO_BAND : _RUBATO_BAND + k_cnt])
        np.add(mx_win, pen_band, out=cand_buf)
        arg = cand_buf.argmax(axis=0)
        rv, rk = cand_buf[arg, ar_k], nb_idx[arg, ar_k]
        rbp, b_rub = np.where(use_s[rk], -(rk + 2), rk).astype(np.int16), np.float32(b_in - c_re)
        mr = b_rub > rv
        if bool(mr.any()):
            rv[mr], rbp[mr] = b_rub, -1
        bt_r[t], nr[st] = rbp, (neg_inf32 if fb_l[t] else (rv + np.float32(emb_l[t])))
        if st_k_dis is not None:
            ns[st_k_dis], nr[st_k_dis] = neg_inf32, neg_inf32
        if has_taps and t in tap_bonus:
            tb = tap_bonus[t]
            ns += tb
            nr += tb
        if fcb_l[t]:
            ns.fill(neg_inf32)
            nr.fill(neg_inf32)
        elif has_pins and t in pin_frames:
            sv, rv_p = ns[st].copy(), nr[st].copy()
            ns.fill(neg_inf32)
            nr.fill(neg_inf32)
            ns[st], nr[st], nb = sv, rv_p, neg_inf
        dp_s, ns, dp_r, nr, dp_b = ns, dp_s, nr, dp_r, nb
        t += 1
    return _backtrack_viterbi(t_50, g, dp_s, dp_r, np.float32(dp_b), bt_s, bt_r, np.asarray(bt_b_reg, dtype=np.int8), np.asarray(bt_b_idx, dtype=np.int32), bt_brk_ent)


def _merge_pinned_and_viterbi_beats(
    beats_s: list[float], cons: DBNConstraints, ext_beats_us: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, dict[int, int], set[int]]:
    kept_set: set[int] = set()
    free_s = list(beats_s)
    for k0, k1, kb in cons.keep_spans:
        free_s = [b for b in free_s if not (k0 * 1e-6 <= b <= k1 * 1e-6)]
        kept_set.update(kb)

    min_p_s = MIN_UNFOLDED_PERIOD_US * 1e-6
    guard_us = set(kept_set) | set(ext_beats_us)
    if guard_us:
        free_s = [b for b in free_s if all(abs(b - g_u * 1e-6) >= min_p_s for g_u in guard_us)]

    pin_us_list = sorted(p_u for p_u, _pid, _pk in cons.pins_by_us)
    claimed = [False] * len(free_s)
    entries: list[tuple[float, int | None]] = [(float(k_u) * 1e-6, int(k_u)) for k_u in sorted(kept_set)]
    for p_u in pin_us_list:
        if p_u in kept_set:
            continue
        p_s, best_j, best_d = p_u * 1e-6, -1, 0.040
        for j, fb in enumerate(free_s):
            if not claimed[j] and abs(fb - p_s) <= best_d:
                best_d, best_j = abs(fb - p_s), j
        if best_j >= 0:
            claimed[best_j] = True
        entries.append((p_s, p_u))

    mandatory_us = kept_set | set(pin_us_list)
    for j, fb in enumerate(free_s):
        if not claimed[j] and all(abs(fb - m_u * 1e-6) >= min_p_s for m_u in mandatory_us):
            entries.append((fb, None))
    entries.sort(key=lambda item: item[0])
    t_arr = np.asarray([e[0] for e in entries], dtype=np.float64)
    pinned = np.asarray([e[1] is not None for e in entries], dtype=bool)
    pin_exact = {idx: int(e[1]) for idx, e in enumerate(entries) if e[1] is not None}
    return t_arr, pinned, pin_exact, kept_set


def _snap_free_beats_to_200hz_peaks(
    t_arr: np.ndarray, pinned: np.ndarray, t200: np.ndarray, s_200: np.ndarray, sig_200: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = int(t_arr.shape[0])
    t_pk, w_obs = t_arr.copy(), np.zeros(n, dtype=np.float64)
    dt = float(t200[1] - t200[0]) if t200.shape[0] >= 2 else _DT_200_S
    min_p_s = MIN_UNFOLDED_PERIOD_US * 1e-6
    for i in range(n):
        if pinned[i]:
            continue
        p_loc = 0.5 if n < 2 else ((t_arr[1] - t_arr[0]) if i == 0 else ((t_arr[-1] - t_arr[-2]) if i == n - 1 else 0.5 * (t_arr[i + 1] - t_arr[i - 1])))
        rad = min(0.030, _W_AH * max(min_p_s, p_loc))
        i0, i1 = int(np.searchsorted(t200, t_arr[i] - rad, side="left")), int(np.searchsorted(t200, t_arr[i] + rad, side="right"))
        if i1 <= i0:
            continue
        ka = i0 + int(np.argmax(s_200[i0:i1]))
        cv = float(s_200[ka])
        if cv >= _SIGMA_RUB:
            tb = float(t200[ka])
            if 0 < ka < t200.shape[0] - 1:
                den = float(s_200[ka - 1]) - 2.0 * cv + float(s_200[ka + 1])
                if den < -1e-9:
                    tb += float(np.clip(0.5 * (float(s_200[ka - 1]) - float(s_200[ka + 1])) / den, -0.5, 0.5)) * dt
            t_pk[i] = tb
            w_obs[i] = cv / (max(_SIG_MIN_S, float(sig_200[ka])) ** 2)
    return t_pk, w_obs


def _refine_beats_200hz(
    beats_s: list[float],
    t200: np.ndarray,
    s_200: np.ndarray,
    sig_200: np.ndarray,
    cons: DBNConstraints,
    ext_beats_us: tuple[int, ...] = (),
) -> list[int]:
    """200 Hz parabolic peak snap + Gauss-Newton curvature refinement honoring `0 us` locks & clearances."""
    t_arr, pinned, pin_exact, kept_set = _merge_pinned_and_viterbi_beats(beats_s, cons, ext_beats_us)
    n = int(t_arr.shape[0])
    if n == 0:
        return []
    lo_s, hi_s = cons.lo_us * 1e-6, cons.hi_us * 1e-6
    t_pk, w_obs = _snap_free_beats_to_200hz_peaks(t_arr, pinned, t200, s_200, sig_200)

    if n >= 3 and _GAMMA_CURV > 0.0 and bool(np.any(~pinned)):
        free, idx_r = ~pinned, np.arange(n - 2)
        for _ in range(6):
            dts = np.maximum(0.05, np.diff(t_arr))
            r = np.log(dts[1:]) - np.log(dts[:-1])
            ia, ib = 1.0 / dts[:-1], 1.0 / dts[1:]
            j_mat = np.zeros((n - 2, n), dtype=np.float64)
            j_mat[idx_r, idx_r], j_mat[idx_r, idx_r + 1], j_mat[idx_r, idx_r + 2] = ia, -(ia + ib), ib
            g_vec = w_obs * (t_arr - t_pk) + _GAMMA_CURV * (j_mat.T @ r)
            h_mat = np.diag(w_obs + 0.001) + _GAMMA_CURV * (j_mat.T @ j_mat)
            try:
                step = np.clip(np.linalg.solve(h_mat[np.ix_(free, free)], -g_vec[free]), -0.020, 0.020)
                t_arr[free] = np.clip(t_arr[free] + step, lo_s, hi_s)
            except np.linalg.LinAlgError:
                break
    else:
        upd = ~pinned & (w_obs > 0.0)
        t_arr[upd] = np.clip(t_pk[upd], lo_s, hi_s)

    guard_us = set(kept_set) | set(ext_beats_us) | {p_u for p_u, _pid, _pk in cons.pins_by_us}
    out_us: list[int] = []
    for i in range(n):
        if i in pin_exact:
            tu = pin_exact[i]
        else:
            tu = max(cons.lo_us, min(cons.hi_us, int(round(t_arr[i] * 1e6))))
            if any(b0 <= tu <= b1 for b0, b1 in cons.break_ranges) or any(k0 <= tu <= k1 for k0, k1, _ in cons.keep_spans):
                continue
            for uu, ur in cons.unbeats:
                if abs(tu - uu) < ur:
                    tu = (uu - ur - 1000) if tu <= uu else (uu + ur + 1000)
            if not (cons.lo_us <= tu <= cons.hi_us) or any(abs(tu - uu) < ur for uu, ur in cons.unbeats):
                continue
            if any(abs(tu - g_u) < MIN_UNFOLDED_PERIOD_US for g_u in guard_us) or (out_us and (tu - out_us[-1]) < MIN_UNFOLDED_PERIOD_US):
                continue
        if not out_us or tu > out_us[-1]:
            out_us.append(tu)
    return out_us


class UnifiedSwitchingDBN:
    """Unified 3-regime Switching Phase-Pointer DBN (offline Top-K + `0 ms`-lookahead causal filter)."""

    def __init__(self, grid: _PhaseGrid | None = None) -> None:
        self.grid = grid or _DEFAULT_GRID

    def solve(
        self,
        base_doc: RhythmGrammarDocument,
        phi: PhiEvidence,
        doors: ActiveKernelDoors | None = None,
        *,
        top_k: int = 3,
    ) -> list[DBNOffer]:
        """Decode Top-K tempo-diverse macro-rhythm trajectories and `<= 3 ms` `M1b_hermite_v1` IR documents."""
        cons = extract_constraints(base_doc, doors, phi)
        prepared_ref, free_ivs = prepare_base_and_free_intervals(base_doc, (cons.lo_us, cons.hi_us), cons.merged_hard_locks)
        ext_beats_us = tuple(b.atUs for b in _render_grammar_unchecked(prepared_ref).beats if b.atUs < cons.lo_us or b.atUs > cons.hi_us)
        comb_by_iv = {iv: build_acoustic_comb_context(phi, iv) for iv in free_ivs}

        t_50, s_50, act_50, t200, s_200, sig_200 = _compute_front_end_offline(phi, cons.lo_us, cons.hi_us)
        masks = _prepare_frame_masks(t_50, self.grid, cons)
        offers: list[DBNOffer] = []
        allowed_k = np.ones(self.grid.k_count, dtype=bool)

        for idx_k in range(max(1, int(top_k))):
            if not bool(np.any(allowed_k)):
                break
            bc, jumps_s, brks, sc, mbpm, rub = _run_viterbi(t_50, s_50, act_50, self.grid, masks, allowed_k)
            bref = _refine_beats_200hz(bc, t200, s_200, sig_200, cons, ext_beats_us)
            ir_doc = build_ir_document(
                base_doc, bref, brks, cons, phi, jump_beats_s=jumps_s, variant_tag=f"dbn{idx_k}",
                prepared_and_ivs=(prepared_ref, free_ivs), comb_by_iv=comb_by_iv,
            )
            in_scope_rendered = [b.atUs for b in _render_grammar_unchecked(ir_doc).beats if cons.lo_us <= b.atUs <= cons.hi_us]
            offers.append(DBNOffer(in_scope_rendered, brks, sc, mbpm, rub, ir_doc))
            if mbpm <= 0.0:
                break
            mp = 60.0 / mbpm
            allowed_k &= (np.abs(self.grid.periods_s - mp) / mp) > _DIV_BAND
        return offers

    def decode_causal(
        self, phi: PhiEvidence, lo_us: int, hi_us: int, *, extra_context: dict[str, Any] | None = None
    ) -> tuple[list[int], np.ndarray]:
        """Strictly `0 ms`-lookahead causal online forward filter (`0` beat & `0.0` `p_tr` prefix-truncation diff)."""
        _ = extra_context
        t_50, s_50, act_50 = _compute_front_end_causal(phi, lo_us, hi_us)
        n_t, s_ring, g = int(t_50.shape[0]), self.grid.s_ring, self.grid
        em_b = (_W_OBS * (s_50 - _THETA_BEAT)).astype(np.float32)
        em_brk = (_ALPHA_BRK * (_TAU_ACT - act_50)).astype(np.float32)

        dp_s = np.zeros(s_ring, dtype=np.float32)
        dp_r = np.full(s_ring, -_C_RUB_ENTER, dtype=np.float32)
        dp_b = np.float32(0.0)
        ns, nr = np.empty(s_ring, dtype=np.float32), np.empty(s_ring, dtype=np.float32)
        c_bs, c_re, c_rx, c_tj = np.float32(_C_BRK_SWITCH), np.float32(_C_RUB_ENTER), np.float32(_C_RUB_EXIT), np.float32(_C_TEMPO_JUMP)

        p_tr = np.zeros(n_t, dtype=np.float64)
        beats_us: list[int] = []
        last_us = -(10**12)
        for t in range(1, n_t):
            ns[1:], nr[1:] = dp_s[:-1], dp_r[:-1]
            nb = max(float(dp_b), float(np.max(dp_s)) - float(c_bs), float(np.max(dp_r)) - float(c_bs)) + float(em_brk[t])
            b_in = dp_b - c_bs
            np.maximum(ns, b_in, out=ns)
            es, er = dp_s[g.ends], dp_r[g.ends]
            ns[g.starts] = np.maximum(np.maximum(es, er - c_rx), max(float(b_in), float(np.max(es)) - float(c_tj))) + em_b[t]
            nr[g.starts] = np.maximum(np.max(np.maximum(er, es - c_re)[g.nb_idx] + g.pen_band, axis=0), b_in - c_re) + em_b[t]
            m_all = np.float32(max(nb, float(np.max(ns)), float(np.max(nr))))
            dp_s, ns, dp_r, nr, dp_b = ns - m_all, dp_s, nr - m_all, dp_r, np.float32(nb) - m_all
            bw = max(float(np.max(dp_s[g.starts])), float(np.max(dp_r[g.starts])))
            p_tr[t] = math.exp(bw)
            if bw >= -1e-4:
                bt_us = int(round(float(t_50[t]) * 1e6))
                if lo_us <= bt_us <= hi_us and (bt_us - last_us) >= MIN_UNFOLDED_PERIOD_US:
                    beats_us.append(bt_us)
                    last_us = bt_us
        return beats_us, p_tr


__all__ = [
    "DBNConstraints",
    "DBNOffer",
    "UnifiedSwitchingDBN",
    "build_ir_document",
    "extract_constraints",
]
