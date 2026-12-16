# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Continuous spline (linear, quad_ramp, monotone Fritsch-Carlson PCHIP) & swing primitives."""

from __future__ import annotations

from fractions import Fraction
import math

from .types import (
    EpochBoundaryBridgeSpan,
    IRValidationError,
    L1BeatKeyframe,
    L1PulseEpoch,
    SwingSpec,
    _floor_half_up,
)

_MAX_SUB_US_OFFSET = math.nextafter(1.0, 0.0) - 0.5


def _sub_offset_to_fraction(sub_us: float) -> Fraction:
    """Recover exact rational sub-us offset when IEEE-754 float64 round-trips losslessly."""
    val = float(sub_us)
    if val == 0.0:
        return Fraction(0, 1)
    cand = Fraction(val).limit_denominator()
    return cand if float(cand) == val else Fraction(val)


def _clamp_sub_us_offset(sub_off: float) -> float:
    if sub_off > _MAX_SUB_US_OFFSET:
        return _MAX_SUB_US_OFFSET
    if sub_off < -0.5:
        return -0.5
    return 0.0 if sub_off == 0.0 else sub_off


def _floor_half_up_fraction(r: Fraction) -> int:
    return (2 * r.numerator + r.denominator) // (2 * r.denominator)


def _swing_warp_int(u_num: int, u_den: int, g: int, r_num: int, r_den: int) -> tuple[int, int]:
    """Exact rational swing warp returning `(num, den)` using pure Python ints (zero Fraction allocs)."""
    gu_num = u_num * g
    cell = min(g - 1, max(0, gu_num // u_den))
    v_num = gu_num - cell * u_den
    if v_num < 0:
        v_num = 0
    elif v_num > u_den:
        v_num = u_den
    phi_d = r_den * u_den
    if 2 * v_num <= u_den:
        phi_n = 2 * r_num * v_num
    else:
        phi_n = r_num * u_den + (r_den - r_num) * (2 * v_num - u_den)
    return (cell * phi_d + phi_n, g * phi_d)


def _exact_linear_eval_int(
    epoch: L1PulseEpoch,
    qn: int,
    qd: int,
) -> int | None:
    """Exact integer microsecond evaluation on linear spans (pure int fast path, zero Fraction allocs)."""
    kfs = epoch.keyframes
    if not kfs:
        return None

    if qn % qd == 0:
        q_int = qn // qd
        for kf in kfs:
            if kf.qRef == q_int:
                if kf.subUsOffset == 0.0:
                    return int(kf.atUs)
                return int(kf.atUs) + _floor_half_up_fraction(_sub_offset_to_fraction(kf.subUsOffset))

    kf_first = kfs[0]
    if qn < kf_first.qRef * qd:
        if epoch.headBridgeSpan is not None and qn >= (kf_first.qRef - 1) * qd:
            return None
        if epoch.headBeatSpanUs is None:
            return None
        if kf_first.subUsOffset == 0.0:
            num = (qn - kf_first.qRef * qd) * int(epoch.headBeatSpanUs)
            return int(kf_first.atUs) + (2 * num + qd) // (2 * qd)
        off = _sub_offset_to_fraction(kf_first.subUsOffset) + (Fraction(qn, qd) - kf_first.qRef) * int(epoch.headBeatSpanUs)
        return int(kf_first.atUs) + _floor_half_up_fraction(off)

    kf_last = kfs[-1]
    if qn > kf_last.qRef * qd:
        if epoch.tailBridgeSpan is not None and qn <= (kf_last.qRef + 1) * qd:
            return None
        if epoch.tailBeatSpanUs is None:
            return None
        anchor_l = int(kf_last.atUs) + int(kf_last.holdUs)
        if kf_last.subUsOffset == 0.0:
            num = (qn - kf_last.qRef * qd) * int(epoch.tailBeatSpanUs)
            return anchor_l + (2 * num + qd) // (2 * qd)
        off = _sub_offset_to_fraction(kf_last.subUsOffset) + (Fraction(qn, qd) - kf_last.qRef) * int(epoch.tailBeatSpanUs)
        return anchor_l + _floor_half_up_fraction(off)

    for idx in range(len(kfs) - 1):
        kf0, kf1 = kfs[idx], kfs[idx + 1]
        if kf0.qRef * qd <= qn <= kf1.qRef * qd:
            if kf0.interpToNext != "linear":
                return None
            anchor = int(kf0.atUs) + int(kf0.holdUs)
            int_dt = int(kf1.atUs) - anchor
            dq_kf = kf1.qRef - kf0.qRef
            if kf0.subUsOffset == 0.0 and kf1.subUsOffset == 0.0:
                num = (qn - kf0.qRef * qd) * int_dt
                den = qd * dq_kf
                return anchor + (2 * num + den) // (2 * den)
            sub0 = _sub_offset_to_fraction(kf0.subUsOffset)
            sub1 = _sub_offset_to_fraction(kf1.subUsOffset)
            alpha = Fraction(qn - kf0.qRef * qd, qd * dq_kf)
            off = sub0 + alpha * (Fraction(int_dt, 1) + (sub1 - sub0))
            return anchor + _floor_half_up_fraction(off)
    return None


def _exact_linear_eval(
    epoch: L1PulseEpoch,
    q_tilde: Fraction,
) -> tuple[int, int, float] | None:
    """Exact rational `(anchor_int, rounded_off, sub_off)` on linear spans (0 ULP `.5 us` tie parity)."""
    kfs = epoch.keyframes
    if not kfs:
        return None

    def _finalize(anchor_int: int, off_rat: Fraction) -> tuple[int, int, float]:
        rounded_off = _floor_half_up_fraction(off_rat)
        return (anchor_int, rounded_off, _clamp_sub_us_offset(float(off_rat - rounded_off)))

    if q_tilde.denominator == 1:
        q_int = q_tilde.numerator
        for kf in kfs:
            if kf.qRef == q_int:
                return _finalize(int(kf.atUs), _sub_offset_to_fraction(kf.subUsOffset))

    if q_tilde < kfs[0].qRef:
        if epoch.headBridgeSpan is not None and q_tilde >= kfs[0].qRef - 1:
            return None
        if epoch.headBeatSpanUs is None:
            return None
        kf0 = kfs[0]
        off = _sub_offset_to_fraction(kf0.subUsOffset) + (q_tilde - kf0.qRef) * int(epoch.headBeatSpanUs)
        return _finalize(int(kf0.atUs), off)

    if q_tilde > kfs[-1].qRef:
        if epoch.tailBridgeSpan is not None and q_tilde <= kfs[-1].qRef + 1:
            return None
        if epoch.tailBeatSpanUs is None:
            return None
        kfl = kfs[-1]
        off = _sub_offset_to_fraction(kfl.subUsOffset) + (q_tilde - kfl.qRef) * int(epoch.tailBeatSpanUs)
        return _finalize(int(kfl.atUs) + int(kfl.holdUs), off)

    for idx in range(len(kfs) - 1):
        kf0, kf1 = kfs[idx], kfs[idx + 1]
        if kf0.qRef <= q_tilde <= kf1.qRef:
            if kf0.interpToNext != "linear":
                return None
            int_dt = int(kf1.atUs) - (int(kf0.atUs) + int(kf0.holdUs))
            sub0 = _sub_offset_to_fraction(kf0.subUsOffset)
            sub1 = _sub_offset_to_fraction(kf1.subUsOffset)
            alpha = (q_tilde - kf0.qRef) / (kf1.qRef - kf0.qRef)
            off = sub0 + alpha * (Fraction(int_dt, 1) + (sub1 - sub0))
            return _finalize(int(kf0.atUs) + int(kf0.holdUs), off)
    return None


def _eval_epoch_int_us(
    epoch: L1PulseEpoch,
    pchip_params: dict[int, tuple[float, float, float, float]],
    qn: int,
    qd: int,
    q_tilde_float: float | None = None,
) -> int | None:
    """Evaluate exact integer microsecond timestamp (pure-int exact rational on linear spans, float64 on curves)."""
    exact_us = _exact_linear_eval_int(epoch, qn, qd)
    if exact_us is not None:
        return exact_us
    qf = (float(qn) / float(qd)) if q_tilde_float is None else q_tilde_float
    ev_res = _eval_epoch_ref_curve(epoch, pchip_params, qf)
    if ev_res is None:
        return None
    return ev_res[0] + _floor_half_up(ev_res[1])


def swing_warp(u: float, swing: SwingSpec | None) -> float:
    """Continuous monotone piecewise-linear swing warp psi_{g, r}(u) in [0, 1] (P2)."""
    if swing is None:
        return float(u)
    g = int(swing.gridDiv)
    r = float(swing.ratio)
    if g < 1:
        raise IRValidationError(f"Invalid swing gridDiv: {g}")
    gu = float(g) * float(u)
    cell = min(g - 1, max(0, int(math.floor(gu + 1e-12))))
    v = max(0.0, min(1.0, gu - float(cell)))
    if v <= 0.5:
        phi = 2.0 * r * v
    else:
        phi = r + 2.0 * (1.0 - r) * (v - 0.5)
    return (float(cell) + phi) / float(g)


def _edge_pchip_slope(h0: float, h1: float, d0: float, d1: float) -> float:
    d = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if d * d0 <= 0.0:
        return 0.0
    if abs(d) > abs(3.0 * d0):
        return 3.0 * d0
    return d


def pchip_slopes(xs: list[float], ys: list[float]) -> list[float]:
    """Fritsch-Carlson monotone cubic Hermite slopes on a local PCHIP run."""
    n = len(xs)
    if n < 2:
        return [0.0] * n
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    delta = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return [delta[0], delta[0]]

    m = [0.0] * n
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0.0:
            m[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

    m[0] = _edge_pchip_slope(h[0], h[1], delta[0], delta[1])
    m[-1] = _edge_pchip_slope(h[-1], h[-2], delta[-1], delta[-2])
    return m


def eval_hermite_offset(alpha: float, dy: float, dq: float, m0: float, m1: float) -> float:
    """Shift-invariant Hermite offset H(alpha) - y0 (exact 0 ULP P8 shift invariance)."""
    a2 = alpha * alpha
    a3 = a2 * alpha
    h01 = -2.0 * a3 + 3.0 * a2
    h10 = a3 - 2.0 * a2 + alpha
    h11 = a3 - a2
    return h01 * dy + h10 * dq * m0 + h11 * dq * m1


def eval_hermite_deriv(alpha: float, dy: float, dq: float, m0: float, m1: float) -> float:
    """Shift-invariant derivative dH/dqRef at normalized alpha = (qRef - q0) / dq."""
    a2 = alpha * alpha
    dh01 = -6.0 * a2 + 6.0 * alpha
    dh10 = 3.0 * a2 - 4.0 * alpha + 1.0
    dh11 = 3.0 * a2 - 2.0 * alpha
    return (dh01 * dy) / dq + dh10 * m0 + dh11 * m1


def exact_hermite_deriv_bounds(dy: float, dq: float, m0: float, m1: float) -> tuple[float, float]:
    """Exact analytical (min, max) of cubic Hermite derivative H'(u) on u in [0, 1]."""
    delta = dy / dq
    vals = [m0, m1]
    a = 3.0 * (m0 + m1 - 2.0 * delta)
    if abs(a) > 1e-12 * max(1.0, abs(delta)):
        u_star = (2.0 * m0 + m1 - 3.0 * delta) / a
        if 0.0 < u_star < 1.0:
            vals.append(eval_hermite_deriv(u_star, dy, dq, m0, m1))
    return min(vals), max(vals)


def _eval_bridge_span(bridge: EpochBoundaryBridgeSpan, alpha: float) -> tuple[float, float]:
    """Evaluate 1-qRef-unit boundary bridge span at normalized alpha in [0, 1]."""
    dy = float(bridge.dyUs)
    if bridge.interp == "linear":
        return alpha * dy, dy
    if bridge.interp == "quad_ramp":
        s = float(bridge.rampSkew)
        f = (1.0 - s) * alpha + s * (alpha * alpha)
        return f * dy, ((1.0 - s) + 2.0 * s * alpha) * dy
    if bridge.interp == "pchip":
        m0 = float(bridge.startSlopeUsPerBeat) if bridge.startSlopeUsPerBeat is not None else dy
        m1 = float(bridge.endSlopeUsPerBeat) if bridge.endSlopeUsPerBeat is not None else dy
        return eval_hermite_offset(alpha, dy, 1.0, m0, m1), eval_hermite_deriv(alpha, dy, 1.0, m0, m1)
    raise IRValidationError(f"Unknown bridge span interp: {bridge.interp!r}")


def _interval_dy_us(kf0: L1BeatKeyframe, kf1: L1BeatKeyframe) -> float:
    """Exact shift-invariant active travel time dy_k = (t1 + sub1) - (t0 + hold0 + sub0)."""
    int_dt = int(kf1.atUs) - (int(kf0.atUs) + int(kf0.holdUs))
    return float(int_dt) + (float(kf1.subUsOffset) - float(kf0.subUsOffset))


def _is_fully_pinned(kf: L1BeatKeyframe) -> bool:
    return kf.pinnedRightSlopeUsPerBeat is not None and kf.pinnedNextLeftSlopeUsPerBeat is not None


def _keep_breaks_pchip_run(
    t_prev: int,
    t_curr: int,
    t_next: int,
    locked_spans: list[tuple[int, int]],
) -> bool:
    on_bnd = any(t_curr == lo or t_curr == hi for lo, hi in locked_spans)
    if on_bnd:
        return True
    mask_prev = tuple(lo <= t_prev <= hi for lo, hi in locked_spans)
    mask_curr = tuple(lo <= t_curr <= hi for lo, hi in locked_spans)
    mask_next = tuple(lo <= t_next <= hi for lo, hi in locked_spans)
    if mask_prev != mask_curr or mask_curr != mask_next:
        return True
    crosses_a = any((t_prev < lo < t_curr) or (t_prev < hi < t_curr) for lo, hi in locked_spans)
    crosses_b = any((t_curr < lo < t_next) or (t_curr < hi < t_next) for lo, hi in locked_spans)
    return crosses_a or crosses_b


def _collect_pchip_run_indices(
    kfs: list[L1BeatKeyframe],
    start_idx: int,
    locked_spans: list[tuple[int, int]],
) -> list[int]:
    n_kf = len(kfs)
    run_indices = [start_idx]
    j = start_idx
    while j < n_kf - 1 and kfs[j].interpToNext == "pchip" and not _is_fully_pinned(kfs[j]):
        run_indices.append(j + 1)
        if j + 1 >= n_kf - 1:
            break
        next_kf = kfs[j + 1]
        if next_kf.holdUs > 0 or _is_fully_pinned(next_kf) or next_kf.interpToNext != "pchip":
            break
        if kfs[j].pinnedNextLeftSlopeUsPerBeat is not None or next_kf.pinnedRightSlopeUsPerBeat is not None:
            break
        if _keep_breaks_pchip_run(kfs[j].atUs, next_kf.atUs, kfs[j + 2].atUs, locked_spans):
            break
        j += 1
    return run_indices


def _compute_epoch_pchip_params(
    kfs: list[L1BeatKeyframe],
    locked_spans: list[tuple[int, int]],
) -> dict[int, tuple[float, float, float, float]]:
    """Compute per-interval (dy_us, dq, m0, m1) for all PCHIP intervals in a PulseEpoch."""
    params: dict[int, tuple[float, float, float, float]] = {}
    n_kf = len(kfs)
    i = 0
    while i < n_kf - 1:
        if kfs[i].interpToNext != "pchip":
            i += 1
            continue
        if _is_fully_pinned(kfs[i]):
            dy = _interval_dy_us(kfs[i], kfs[i + 1])
            dq = float(kfs[i + 1].qRef - kfs[i].qRef)
            params[i] = (
                dy,
                dq,
                float(kfs[i].pinnedRightSlopeUsPerBeat),  # type: ignore[arg-type]
                float(kfs[i].pinnedNextLeftSlopeUsPerBeat),  # type: ignore[arg-type]
            )
            i += 1
            continue

        run_indices = _collect_pchip_run_indices(kfs, i, locked_spans)
        xs = [float(kfs[idx].qRef) for idx in run_indices]
        ys = [0.0]
        for pos in range(len(run_indices) - 1):
            ys.append(ys[-1] + _interval_dy_us(kfs[run_indices[pos]], kfs[run_indices[pos + 1]]))
        slopes = pchip_slopes(xs, ys)

        for pos in range(len(run_indices) - 1):
            kf_idx = run_indices[pos]
            ka, kb = kfs[kf_idx], kfs[kf_idx + 1]
            dy = _interval_dy_us(ka, kb)
            dq = float(kb.qRef - ka.qRef)
            secant = dy / dq
            m0 = (
                float(ka.pinnedRightSlopeUsPerBeat)
                if ka.pinnedRightSlopeUsPerBeat is not None
                else min(max(0.0, slopes[pos]), 3.0 * secant)
            )
            m1 = (
                float(ka.pinnedNextLeftSlopeUsPerBeat)
                if ka.pinnedNextLeftSlopeUsPerBeat is not None
                else min(max(0.0, slopes[pos + 1]), 3.0 * secant)
            )
            params[kf_idx] = (dy, dq, m0, m1)

        i = run_indices[-1]
    return params


def _keyframe_exact_deriv(
    epoch: L1PulseEpoch,
    pchip_params: dict[int, tuple[float, float, float, float]],
    k: int,
) -> float:
    kfs = epoch.keyframes
    n_kf = len(kfs)
    deriv = float(epoch.tailBeatSpanUs or 500_000)
    if k < n_kf - 1:
        kf, kf1 = kfs[k], kfs[k + 1]
        dy = _interval_dy_us(kf, kf1)
        dq = float(kf1.qRef - kf.qRef)
        if kf.interpToNext == "linear":
            return dy / dq
        if kf.interpToNext == "quad_ramp":
            return (1.0 - kf.rampSkew) * (dy / dq)
        if kf.interpToNext == "pchip":
            return pchip_params[k][2]
        return deriv
    if n_kf >= 2:
        k_prev = n_kf - 2
        kfp, kf = kfs[k_prev], kfs[k]
        dy = _interval_dy_us(kfp, kf)
        dq = float(kf.qRef - kfp.qRef)
        if kfp.interpToNext == "linear":
            return dy / dq
        if kfp.interpToNext == "quad_ramp":
            return (1.0 + kfp.rampSkew) * (dy / dq)
        if kfp.interpToNext == "pchip":
            return pchip_params[k_prev][3]
    return deriv


def _eval_interior_interval(
    kf0: L1BeatKeyframe,
    kf1: L1BeatKeyframe,
    pchip_params: dict[int, tuple[float, float, float, float]],
    k: int,
    q_tilde: float,
) -> tuple[int, float, float]:
    qa, qb = float(kf0.qRef), float(kf1.qRef)
    dq = qb - qa
    alpha = (q_tilde - qa) / dq
    dy = _interval_dy_us(kf0, kf1)
    anchor = int(kf0.atUs) + int(kf0.holdUs)
    interp = kf0.interpToNext
    if interp == "linear":
        return (anchor, float(kf0.subUsOffset) + alpha * dy, dy / dq)
    if interp == "quad_ramp":
        s = float(kf0.rampSkew)
        f = (1.0 - s) * alpha + s * (alpha * alpha)
        off = float(kf0.subUsOffset) + f * dy
        deriv = ((1.0 - s) + 2.0 * s * alpha) * (dy / dq)
        return (anchor, off, deriv)
    if interp == "pchip":
        dy_p, dq_p, m0, m1 = pchip_params[k]
        off = float(kf0.subUsOffset) + eval_hermite_offset(alpha, dy_p, dq_p, m0, m1)
        deriv = eval_hermite_deriv(alpha, dy_p, dq_p, m0, m1)
        return (anchor, off, deriv)
    raise IRValidationError(f"Unknown interpToNext: {interp!r}")


def _eval_epoch_ref_curve(
    epoch: L1PulseEpoch,
    pchip_params: dict[int, tuple[float, float, float, float]],
    q_tilde: float,
) -> tuple[int, float, float] | None:
    """Evaluate PulseEpoch continuous reference curve Y_e(q_tilde) as (anchor_int_us, offset_float_us, deriv_us_per_qref)."""
    kfs = epoch.keyframes
    n_kf = len(kfs)
    if n_kf == 0:
        return None
    q0_first = float(kfs[0].qRef)
    q_last = float(kfs[-1].qRef)

    for k, kf in enumerate(kfs):
        if abs(q_tilde - float(kf.qRef)) <= 1e-9:
            return (int(kf.atUs), float(kf.subUsOffset), _keyframe_exact_deriv(epoch, pchip_params, k))

    if q_tilde < q0_first - 1e-9:
        if epoch.headBridgeSpan is not None and q_tilde >= q0_first - 1.0 - 1e-9:
            kf0 = kfs[0]
            alpha = max(0.0, min(1.0, 1.0 + (q_tilde - q0_first)))
            span_off, deriv = _eval_bridge_span(epoch.headBridgeSpan, alpha)
            return (int(kf0.atUs), (float(kf0.subUsOffset) - float(epoch.headBridgeSpan.dyUs)) + span_off, deriv)
        if epoch.headBeatSpanUs is None:
            return None
        kf0 = kfs[0]
        slope = float(epoch.headBeatSpanUs)
        return (int(kf0.atUs), float(kf0.subUsOffset) + (q_tilde - q0_first) * slope, slope)

    if q_tilde > q_last + 1e-9:
        if epoch.tailBridgeSpan is not None and q_tilde <= q_last + 1.0 + 1e-9:
            kfl = kfs[-1]
            alpha = max(0.0, min(1.0, q_tilde - q_last))
            span_off, deriv = _eval_bridge_span(epoch.tailBridgeSpan, alpha)
            anchor = int(kfl.atUs) + int(kfl.holdUs)
            return (anchor, float(kfl.subUsOffset) + span_off, deriv)
        if epoch.tailBeatSpanUs is None:
            return None
        kfl = kfs[-1]
        slope = float(epoch.tailBeatSpanUs)
        anchor = int(kfl.atUs) + int(kfl.holdUs)
        return (anchor, float(kfl.subUsOffset) + (q_tilde - q_last) * slope, slope)

    for k in range(n_kf - 1):
        kf0, kf1 = kfs[k], kfs[k + 1]
        if float(kf0.qRef) <= q_tilde <= float(kf1.qRef):
            return _eval_interior_interval(kf0, kf1, pchip_params, k, q_tilde)

    return None
