# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Conditional Post-(L1, L2) Bar-by-Bar Layer-3 Surface Accent Decoder.

Strictly decoupled from `objective/` and `solver/`: conditioned on a locked `(L1, L2)`
metrical grid, decodes per-bar `GroupingSpec` (`steps`, `activeStepMask` including
rested Beat 0, `stepRoles in {heavy, secondary, pickup}`, and `stepWeights`) in `< 15 ms`
from `PhiEvidence.accent_heavy`, `accent_sec`, and `tatum_fine`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib

import numpy as np

from ..contracts import Layer3SurfaceResult, PhiEvidence
from ..ir import (
    GroupingSpec,
    L1BreakSpan,
    L1PulseEpoch,
    L1TimelineElement,
    L2MicroSpan,
    L3HardLocks,
    Rational,
    RenderedBeat,
    RhythmGrammarDocument,
    SwingSpec,
    render_grammar,
    validate_ir,
)


@dataclass(frozen=True)
class SurfaceAccentConfig:
    """Calibrated voicing and step-role classification hyperparameters for Layer-3 surface decoding."""

    heavy_blend: float = 0.50
    secondary_blend: float = 0.42
    fine_blend: float = 0.25
    global_voicing_floor: float = 3.50
    global_voicing_percentile: float = 58.0
    beat_slot_thr_scale: float = 0.82
    offbeat_slot_thr_scale: float = 1.08
    heavy_vs_sec_ratio: float = 0.92
    offbeat_heavy_thr_mult: float = 1.25
    pickup_heavy_vs_sec_max: float = 0.85
    weight_base: float = 0.35
    weight_scale: float = 1.15
    weight_min: float = 0.25
    weight_max: float = 1.60
    rest_step_weight: float = 0.20
    default_div4_min_period_s: float = 0.36


def _sliding_max_1d(arr: np.ndarray, size: int) -> np.ndarray:
    n = arr.shape[0]
    if n == 0 or size <= 1:
        return arr.copy()
    w = min(n, max(1, int(size) | 1))
    pad = w // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.max(np.lib.stride_tricks.sliding_window_view(padded, w), axis=-1)[:n]


def _bar_span_id(epoch_id: str, q_start: int, q_end: int) -> str:
    digest = hashlib.sha256(f"l3bar|{epoch_id}|{q_start}|{q_end}".encode("utf-8")).hexdigest()[:12]
    return f"ms_l3_{digest}"


def _infer_epoch_tatum_and_swing(
    doc: RhythmGrammarDocument,
    epoch_id: str,
    med_period_s: float,
    cfg: SurfaceAccentConfig,
) -> tuple[int, SwingSpec | None, list[L2MicroSpan]]:
    """Determine active Layer-2 `baseDivision` and `SwingSpec`, preserving tuplets and fast rolls."""
    base_div: int | None = None
    swing: SwingSpec | None = None
    retained_overlays: list[L2MicroSpan] = []

    for ms in doc.l2MicroSpans:
        if ms.epochId != epoch_id:
            continue
        if ms.swing is not None and swing is None:
            swing = copy.copy(ms.swing)
        is_fast_roll = (ms.grouping is None or ms.grouping.emitSubdivisions) and any(d >= 6 for d in ms.divisions)
        if ms.spanTuplets or is_fast_roll:
            retained_overlays.append(copy.deepcopy(ms))
            continue
        if ms.grouping is not None and base_div is None:
            base_div = int(ms.grouping.baseDivision)
        elif base_div is None:
            coarse = [d for d in ms.divisions if d in (2, 3, 4)]
            if coarse:
                base_div = max(coarse)

    if base_div is None:
        base_div = 4 if med_period_s >= cfg.default_div4_min_period_s else 2
    return base_div, swing, retained_overlays


def _compute_bar_slot_times_s(
    bar_beats: list[RenderedBeat],
    next_beat_s: float,
    base_div: int,
    swing: SwingSpec | None,
) -> np.ndarray:
    """Compute exact timestamp (seconds) of each `1 / base_div` tatum slot across one bar."""
    m_num = len(bar_beats)
    slots: list[float] = []
    sw_r = float(swing.ratio) if (swing is not None and abs(float(swing.ratio) - 0.50) > 1e-3) else 0.50
    sw_gd = int(swing.gridDiv) if swing is not None else 1

    for b_idx in range(m_num):
        t0 = bar_beats[b_idx].atUs * 1e-6
        t1 = (bar_beats[b_idx + 1].atUs * 1e-6) if (b_idx + 1 < m_num) else next_beat_s
        dt = max(0.05, t1 - t0)
        for sub in range(base_div):
            u = float(sub) / float(base_div)
            if abs(sw_r - 0.50) > 1e-3:
                if sw_gd == 1:
                    u = (2.0 * sw_r * u) if u <= 0.5 else (sw_r + 2.0 * (1.0 - sw_r) * (u - 0.5))
                elif sw_gd == 2 and base_div == 4:
                    cell = 0.0 if u < 0.5 else 0.5
                    u_loc = (u - cell) * 2.0
                    u_sw = (2.0 * sw_r * u_loc) if u_loc <= 0.5 else (sw_r + 2.0 * (1.0 - sw_r) * (u_loc - 0.5))
                    u = cell + 0.5 * u_sw
            slots.append(t0 + u * dt)
    return np.asarray(slots, dtype=np.float64)


def _decode_single_bar_grouping(
    heavy_vals: np.ndarray,
    sec_vals: np.ndarray,
    fine_vals: np.ndarray,
    base_div: int,
    thr_voice: float,
    cfg: SurfaceAccentConfig,
) -> tuple[GroupingSpec, str, float]:
    """Decode `(GroupingSpec, pattern_id, bar_log_posterior)` for a single bar's tatum slots."""
    n_slots = heavy_vals.shape[0]
    comb = cfg.heavy_blend * heavy_vals + cfg.secondary_blend * sec_vals + cfg.fine_blend * fine_vals

    is_beat_slot = (np.arange(n_slots) % max(1, base_div)) == 0
    slot_thr = np.where(is_beat_slot, cfg.beat_slot_thr_scale * thr_voice, cfg.offbeat_slot_thr_scale * thr_voice)
    voiced = comb >= slot_thr

    if not bool(np.any(voiced)):
        grp_rest = GroupingSpec(
            baseDivision=base_div,
            steps=[n_slots],
            emitSubdivisions=False,
            activeStepMask=[False],
            stepRoles=["secondary"],
            stepWeights=[cfg.weight_min],
        )
        return grp_rest, f"d{base_div}_rest_{n_slots}", -0.2

    active_positions = [0] + [idx for idx in range(1, n_slots) if bool(voiced[idx])]
    steps: list[int] = []
    mask: list[bool] = []
    roles: list[str] = []
    weights: list[float] = []
    log_post = 0.0

    scale_w = max(float(np.max(comb)), thr_voice + 1e-4)
    for k_idx, pos in enumerate(active_positions):
        nxt_pos = active_positions[k_idx + 1] if (k_idx + 1 < len(active_positions)) else n_slots
        steps.append(int(nxt_pos - pos))
        is_act = bool(voiced[0]) if pos == 0 else True
        mask.append(is_act)

        h_v, s_v, c_v = float(heavy_vals[pos]), float(sec_vals[pos]), float(comb[pos])
        log_post += (c_v - float(slot_thr[pos])) if is_act else (float(slot_thr[0]) - c_v)

        on_beat = (pos % max(1, base_div)) == 0
        pre_beat = ((pos + 1) % max(1, base_div)) == 0
        if h_v >= cfg.heavy_vs_sec_ratio * s_v and (on_beat or h_v >= cfg.offbeat_heavy_thr_mult * thr_voice):
            roles.append("heavy")
        elif not on_beat and pre_beat and h_v < cfg.pickup_heavy_vs_sec_max * s_v:
            roles.append("pickup")
        else:
            roles.append("secondary")

        w_norm = (
            float(np.clip(cfg.weight_base + cfg.weight_scale * (c_v / scale_w), cfg.weight_min, cfg.weight_max))
            if is_act
            else cfg.rest_step_weight
        )
        weights.append(round(w_norm, 3))

    use_mask = mask if not all(mask) else None
    steps_sig = "-".join(str(s) for s in steps)
    m0_tag = "r0_" if not mask[0] else ""
    pat_id = f"d{base_div}_{m0_tag}{steps_sig}"
    return (
        GroupingSpec(
            baseDivision=base_div,
            steps=steps,
            emitSubdivisions=False,
            activeStepMask=use_mask,
            stepRoles=roles,
            stepWeights=weights,
        ),
        pat_id,
        float(log_post),
    )


def _build_scope_only_view(
    doc: RhythmGrammarDocument,
    unlocked_eps: list[L1PulseEpoch],
    spans: list[L2MicroSpan],
) -> RhythmGrammarDocument:
    """Build a lightweight scope-only IR document covering `unlocked_eps` with gap `L1BreakSpan`s (`< 0.3 ms`)."""
    eps_sorted = sorted(unlocked_eps, key=lambda e: e.rangeUs)
    tl: list[L1TimelineElement] = []
    cur = 0
    for ep in eps_sorted:
        r0, r1 = ep.rangeUs
        if r0 > cur:
            tl.append(L1BreakSpan(id=f"sbrk_{cur}_{r0}", rangeUs=(cur, r0)))
        tl.append(copy.copy(ep))
        cur = r1
    if cur < int(doc.durationUs):
        tl.append(L1BreakSpan(id=f"sbrk_{cur}_{doc.durationUs}", rangeUs=(cur, int(doc.durationUs))))
    eids = {ep.id for ep in eps_sorted}
    return RhythmGrammarDocument(
        durationUs=doc.durationUs,
        sampleRateHz=doc.sampleRateHz,
        l0Gauges={k: doc.l0Gauges[k] for k in eids if k in doc.l0Gauges},
        l1Timeline=tl,
        l2MicroSpans=spans,
        l3HardLocks=L3HardLocks(),
    )


@dataclass(frozen=True)
class SurfaceAccentDecoder:
    """Fast `< 15 ms` conditional post-L1/L2 bar-by-bar accent decoder implementing `Layer3SurfaceDecoder`."""

    config: SurfaceAccentConfig = field(default_factory=SurfaceAccentConfig)

    def decode_surface(
        self,
        doc: RhythmGrammarDocument,
        phi: PhiEvidence,
        *,
        scope_us: tuple[int, int] | None = None,
    ) -> Layer3SurfaceResult:
        """Transcribe bar-by-bar surface accents without altering Layer 1 macro-tempo or Layer 2 tatum."""
        if scope_us is None:
            lo_us = max(0, int(round(phi.start_s * 1_000_000.0)))
            hi_us = min(int(doc.durationUs), int(round((phi.start_s + phi.duration_s) * 1_000_000.0)))
        else:
            lo_us = max(0, int(scope_us[0]))
            hi_us = min(int(doc.durationUs), int(scope_us[1]))

        eff_scope = (lo_us, hi_us)
        if hi_us <= lo_us or phi.times_200.shape[0] < 8:
            return Layer3SurfaceResult(scope_us=eff_scope, document=copy.copy(doc), decoded_bar_count=0)

        unlocked_eps = [
            el
            for el in doc.l1Timeline
            if isinstance(el, L1PulseEpoch) and el.lockedByKeepSpanId is None and el.rangeUs[1] > lo_us and el.rangeUs[0] < hi_us
        ]
        if not unlocked_eps:
            return Layer3SurfaceResult(scope_us=eff_scope, document=copy.copy(doc), decoded_bar_count=0)

        cfg = self.config
        i0 = int(np.searchsorted(phi.times_200, lo_us * 1e-6 - 0.10, side="left"))
        i1 = int(np.searchsorted(phi.times_200, hi_us * 1e-6 + 0.20, side="right"))
        t200 = phi.times_200[i0:i1]
        if t200.shape[0] < 8:
            return Layer3SurfaceResult(scope_us=eff_scope, document=copy.copy(doc), decoded_bar_count=0)

        h_env = _sliding_max_1d(phi.accent_heavy[i0:i1].astype(np.float64), 5)
        s_env = _sliding_max_1d(phi.accent_sec[i0:i1].astype(np.float64), 5)
        f_env = _sliding_max_1d(phi.tatum_fine[i0:i1].astype(np.float64), 3)
        comb_all = cfg.heavy_blend * h_env + cfg.secondary_blend * s_env + cfg.fine_blend * f_env
        thr_global = max(cfg.global_voicing_floor, float(np.percentile(comb_all, cfg.global_voicing_percentile)))

        rend_scope = render_grammar(_build_scope_only_view(doc, unlocked_eps, []))
        beats_by_ep: dict[str, list[RenderedBeat]] = {}
        for b in rend_scope.beats:
            if lo_us - 50_000 <= b.atUs <= hi_us + 50_000:
                beats_by_ep.setdefault(b.epochId, []).append(b)

        unlocked_ep_ids = {el.id for el in unlocked_eps}
        untouched_spans: list[L2MicroSpan] = [ms for ms in doc.l2MicroSpans if ms.epochId not in unlocked_ep_ids]
        emitted_spans: list[L2MicroSpan] = []

        decoded_bars = 0
        total_ll = 0.0
        pattern_ids: list[str] = []

        for el in unlocked_eps:
            ep_beats = sorted(beats_by_ep.get(el.id, []), key=lambda x: x.q)
            if len(ep_beats) < 2:
                continue

            med_p_s = float(np.median(np.diff([b.atUs * 1e-6 for b in ep_beats])))
            base_div, swing, overlays = _infer_epoch_tatum_and_swing(doc, el.id, med_p_s, cfg)
            emitted_spans.extend(overlays)

            gauge = doc.gauge_for(el.id)
            m_num = int(gauge.meter.numerator) if gauge.meter is not None else 4

            for idx in range(0, len(ep_beats), m_num):
                bar_b = ep_beats[idx : idx + m_num]
                if len(bar_b) < m_num or bar_b[0].atUs < lo_us - 10_000 or bar_b[-1].atUs > hi_us + 10_000:
                    continue
                next_s = (ep_beats[idx + m_num].atUs * 1e-6) if (idx + m_num < len(ep_beats)) else (bar_b[-1].atUs * 1e-6 + med_p_s)
                slot_ts = _compute_bar_slot_times_s(bar_b, next_s, base_div, swing)

                grp, pat_id, bar_ll = _decode_single_bar_grouping(
                    np.interp(slot_ts, t200, h_env),
                    np.interp(slot_ts, t200, s_env),
                    np.interp(slot_ts, t200, f_env),
                    base_div,
                    thr_global,
                    cfg,
                )
                q0 = bar_b[0].q
                emitted_spans.append(
                    L2MicroSpan(
                        id=_bar_span_id(el.id, q0, q0 + m_num),
                        epochId=el.id,
                        qStart=Rational(q0, 1),
                        qEnd=Rational(q0 + m_num, 1),
                        divisions=[1],
                        swing=copy.copy(swing) if swing is not None else None,
                        grouping=grp,
                        clipRangeUs=eff_scope,
                    )
                )
                decoded_bars += 1
                total_ll += bar_ll
                pattern_ids.append(pat_id)

        if validate_ir(_build_scope_only_view(doc, unlocked_eps, emitted_spans)):
            return Layer3SurfaceResult(scope_us=eff_scope, document=copy.copy(doc), decoded_bar_count=0)

        out_doc = copy.copy(doc)
        out_doc.l2MicroSpans = untouched_spans + emitted_spans
        return Layer3SurfaceResult(
            scope_us=eff_scope,
            document=out_doc,
            decoded_bar_count=decoded_bars,
            log_posterior=float(total_ll),
            bar_pattern_ids=tuple(pattern_ids),
        )
