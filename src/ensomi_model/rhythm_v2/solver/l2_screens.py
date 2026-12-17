# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Stage-2 Layer-2 editability, out-of-scope micro preservation, and acoustic proposal screens."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math
from typing import Sequence

import numpy as np

from ..contracts import PhiEvidence
from ..ir import GroupingSpec, L1PulseEpoch, L2MicroSpan, Rational, RenderedBeat, RhythmGrammarDocument, SwingSpec

_STRUCTURAL_MOTIFS_BY_METER: dict[int, tuple[tuple[int, list[int]], ...]] = {
    4: ((2, [3, 3, 2]), (4, [3, 3, 2, 3, 3, 2]), (4, [3, 3, 3, 3, 4])),
    5: ((2, [3, 3, 2, 2]), (2, [6, 4])),
    3: ((2, [3, 3]), (4, [3, 3, 3, 3])),
}


@dataclass(frozen=True)
class L2DecoderParams:
    """Caller-configurable continuous swing search bounds for Stage-2 Layer-2 decoding."""

    swing_ratio_min: float = 0.50
    swing_ratio_max: float = 0.70
    swing_search_iters: int = 11


_SWING_SEC_BLEND, _SWING_MIN_CELL_S, _SWING_MIN_DEVIATION = 0.65, 0.14, 0.035
_SWING_GRID2_MIN_PERIOD_S, _MIN_TATUM_S, _STANDARD_TATUM_MIN_S = 0.36, 0.055, 0.075


def _ms_id(epoch_id: str, q_start: Rational, q_end: Rational, tag: str) -> str:
    sig = f"{epoch_id}|{q_start.num}/{q_start.den}|{q_end.num}/{q_end.den}|{tag}"
    return f"ms_{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:12]}"


def is_epoch_l2_editable(doc: RhythmGrammarDocument, ep: L1PulseEpoch) -> bool:
    """Return True iff `ep` is NOT locked on the `"micro"` layer by any valid `L3KeepLock`.

    Unlocked epochs and `"beats"`-only Keep epochs remain L2-editable (preserving `0 us` L1
    beats); `"micro"`-bearing Keep epochs and orphaned lock ids stay L2-frozen.
    """
    valid_keeps = [kl for kl in doc.l3HardLocks.keepLocks if kl.validity == "valid"]
    ep_lo, ep_hi = int(ep.rangeUs[0]), int(ep.rangeUs[1])
    if ep.lockedByKeepSpanId is not None:
        matched = [kl for kl in valid_keeps if kl.id == ep.lockedByKeepSpanId]
        if matched:
            if any("micro" in kl.verifiedLayers for kl in matched):
                return False
        else:
            overlapping = [kl for kl in valid_keeps if int(kl.rangeUs[0]) < ep_hi and int(kl.rangeUs[1]) > ep_lo]
            if not overlapping or any("micro" in kl.verifiedLayers for kl in overlapping):
                return False
    return not any(
        "micro" in kl.verifiedLayers and int(kl.rangeUs[0]) < ep_hi and int(kl.rangeUs[1]) > ep_lo
        for kl in valid_keeps
    )


def _preserve_out_of_scope_micro_spans(spans: Sequence[L2MicroSpan], ep: L1PulseEpoch, scope_us: tuple[int, int]) -> list[L2MicroSpan]:
    """Keep all spans outside `ep`, plus portions of `ep`'s spans strictly outside `scope_us`."""
    lo_us, hi_us = scope_us
    ep_lo, ep_hi = int(ep.rangeUs[0]), int(ep.rangeUs[1])
    kept: list[L2MicroSpan] = []
    for ms in spans:
        if ms.epochId != ep.id:
            kept.append(ms)
            continue
        c_lo, c_hi = ms.clipRangeUs if ms.clipRangeUs is not None else (ep_lo, ep_hi)
        if c_hi < lo_us or c_lo > hi_us:
            kept.append(ms)
            continue
        if c_lo < lo_us:
            left_ms = copy.deepcopy(ms)
            left_ms.id = _ms_id(ep.id, ms.qStart, ms.qEnd, f"oos_l_{c_lo}_{lo_us - 1}_{ms.id}")
            left_ms.clipRangeUs = (c_lo, lo_us - 1)
            kept.append(left_ms)
        if c_hi > hi_us:
            right_ms = copy.deepcopy(ms)
            right_ms.id = _ms_id(ep.id, ms.qStart, ms.qEnd, f"oos_r_{hi_us + 1}_{c_hi}_{ms.id}")
            right_ms.clipRangeUs = (hi_us + 1, c_hi)
            kept.append(right_ms)
    return kept


def _golden_section_swing_search(phi: PhiEvidence, beat_times_s: np.ndarray, grid_div: int, prm: L2DecoderParams) -> tuple[float, float]:
    """Fast < 0.5 ms 1D golden-section search for optimal `SwingSpec.ratio`."""
    if beat_times_s.shape[0] < 3:
        return 0.50, 0.0
    lo_s, hi_s = float(beat_times_s[0]) - 0.05, float(beat_times_s[-1]) + 0.50
    m200 = (phi.times_200 >= lo_s) & (phi.times_200 <= hi_s)
    t200 = phi.times_200[m200]
    if t200.shape[0] < 16:
        return 0.50, 0.0
    env = phi.tatum_fine[m200].astype(np.float64) + _SWING_SEC_BLEND * phi.accent_sec[m200].astype(np.float64)

    t0 = beat_times_s[:-1]
    dts = np.diff(beat_times_s)
    if grid_div == 2:
        cell_starts = np.concatenate([t0, t0 + 0.5 * dts])
        cell_lens = np.concatenate([0.5 * dts, 0.5 * dts])
    else:
        cell_starts, cell_lens = t0, dts

    valid_c = cell_lens >= _SWING_MIN_CELL_S
    cell_starts, cell_lens = cell_starts[valid_c], cell_lens[valid_c]
    if cell_starts.size < 3:
        return 0.50, 0.0

    straight_val = float(np.mean(np.interp(cell_starts + 0.50 * cell_lens, t200, env)))
    phi_g = (math.sqrt(5.0) - 1.0) * 0.5
    a, b = prm.swing_ratio_min, prm.swing_ratio_max
    x1 = b - phi_g * (b - a)
    x2 = a + phi_g * (b - a)
    f1 = float(np.mean(np.interp(cell_starts + x1 * cell_lens, t200, env)))
    f2 = float(np.mean(np.interp(cell_starts + x2 * cell_lens, t200, env)))

    for _ in range(prm.swing_search_iters):
        if f1 < f2:
            a = x1
            x1, f1 = x2, f2
            x2 = a + phi_g * (b - a)
            f2 = float(np.mean(np.interp(cell_starts + x2 * cell_lens, t200, env)))
        else:
            b = x2
            x2, f2 = x1, f1
            x1 = b - phi_g * (b - a)
            f1 = float(np.mean(np.interp(cell_starts + x1 * cell_lens, t200, env)))

    best_r = 0.5 * (a + b)
    best_val = float(np.mean(np.interp(cell_starts + best_r * cell_lens, t200, env)))
    return round(best_r, 3), best_val - straight_val


def _screen_epoch_substrate_candidates(
    base_doc: RhythmGrammarDocument,
    ep: L1PulseEpoch,
    ep_beats: list[RenderedBeat],
    phi: PhiEvidence,
    scope_us: tuple[int, int],
    prm: L2DecoderParams,
) -> list[list[L2MicroSpan]]:
    """Enumerate physiologically feasible L2 substrates & meter-native motifs for `L3Objective` ranking."""
    ordered_beats = sorted(ep_beats, key=lambda x: x.q)
    q_min = ordered_beats[0].q
    q_max = ordered_beats[-1].q + 1
    beat_ts = np.asarray([b.atUs * 1e-6 for b in ordered_beats], dtype=np.float64)
    med_p = float(np.median(np.diff(beat_ts)))
    eff_clip = (max(int(ep.rangeUs[0]), int(scope_us[0])), min(int(ep.rangeUs[1]), int(scope_us[1])))
    if eff_clip[1] < eff_clip[0]:
        return []

    r1, _gain1 = _golden_section_swing_search(phi, beat_ts, 1, prm)
    r2, _gain2 = _golden_section_swing_search(phi, beat_ts, 2, prm)
    swing_g1 = SwingSpec(gridDiv=1, ratio=r1) if abs(r1 - 0.50) >= _SWING_MIN_DEVIATION else None
    swing_g2 = (
        SwingSpec(gridDiv=2, ratio=r2)
        if abs(r2 - 0.50) >= _SWING_MIN_DEVIATION and med_p >= _SWING_GRID2_MIN_PERIOD_S
        else None
    )

    gauge = base_doc.gauge_for(ep.id)
    m_num = int(gauge.meter.numerator) if gauge.meter is not None else 4
    db_mod = int(gauge.downbeatModQ) if gauge.downbeatModQ is not None else (q_min % max(1, m_num))

    def _make_div_span(div_v: int, sw: SwingSpec | None, tag_suffix: str = "") -> L2MicroSpan:
        return L2MicroSpan(
            id=_ms_id(ep.id, Rational(q_min, 1), Rational(q_max, 1), f"d{div_v}{tag_suffix}"),
            epochId=ep.id, qStart=Rational(q_min, 1), qEnd=Rational(q_max, 1), divisions=[div_v], swing=sw, clipRangeUs=eff_clip,
        )

    candidate_spans_sets: list[list[L2MicroSpan]] = []
    for div_d in (4, 2, 3):
        if med_p / float(div_d) < _STANDARD_TATUM_MIN_S:
            continue
        candidate_spans_sets.append([_make_div_span(div_d, None)])
    for div_d in (6, 8):
        if med_p / float(div_d) < _MIN_TATUM_S:
            continue
        candidate_spans_sets.append([_make_div_span(div_d, None)])
    for div_d in (2, 4):
        if med_p / float(div_d) < _STANDARD_TATUM_MIN_S:
            continue
        if swing_g1 is not None:
            candidate_spans_sets.append([_make_div_span(div_d, swing_g1, "_sw1")])
        if div_d == 4 and swing_g2 is not None:
            candidate_spans_sets.append([_make_div_span(div_d, swing_g2, "_sw2")])

    q_mot_start = q_min - ((q_min - db_mod) % max(1, m_num))
    for b_div, steps in _STRUCTURAL_MOTIFS_BY_METER.get(m_num, ()):
        if med_p / float(b_div) < _MIN_TATUM_S:
            continue
        step_tag = "_".join(str(s) for s in steps)
        sw_mot = swing_g1 if b_div == 2 else (swing_g2 or swing_g1 if b_div == 4 else None)
        candidate_spans_sets.append([
            L2MicroSpan(
                id=_ms_id(ep.id, Rational(q_mot_start, 1), Rational(q_max, 1), f"mot_{b_div}_{step_tag}"),
                epochId=ep.id, qStart=Rational(q_mot_start, 1), qEnd=Rational(q_max, 1), divisions=[1],
                swing=None, grouping=GroupingSpec(baseDivision=b_div, steps=list(steps), emitSubdivisions=False), clipRangeUs=eff_clip,
            )
        ])
        if sw_mot is not None:
            candidate_spans_sets.append([
                L2MicroSpan(
                    id=_ms_id(ep.id, Rational(q_mot_start, 1), Rational(q_max, 1), f"mot_{b_div}_{step_tag}_sw"),
                    epochId=ep.id, qStart=Rational(q_mot_start, 1), qEnd=Rational(q_max, 1), divisions=[1],
                    swing=sw_mot, grouping=GroupingSpec(baseDivision=b_div, steps=list(steps), emitSubdivisions=False), clipRangeUs=eff_clip,
                )
            ])

    return candidate_spans_sets
