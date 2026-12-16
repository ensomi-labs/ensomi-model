# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Compositional Solver v2 Pipeline (`CompositionalSolverV2`).

Orchestrates the three-stage exact metrical solver:
- Stage 0: Stateless HITL intent compilation (`IntentCompiler`) & optional `RepeatGraph` matches.
- Stage 1: Bidirectional `(T_bar, T_tatum) <-> L1` lattice & Semi-Markov Change-Point DP.
- Stage 2: Conditional Layer-2 structural decoder & joint `L1 (+) L2` beam reranking.
- Stage 3: Sparse control-knot & continuous swing polish preserving `0 us` lock invariants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Sequence

import numpy as np

from ..contracts import (
    ClockHypothesis,
    L3ScoreBreakdown,
    Layer12Proposal,
    PhiEvidence,
    RepeatMatch,
    SolverV2Config,
)
from ..intent import IntentCompiler, RepeatGraph, SongRepeatGraph, StatelessIntentCompiler
from ..ir import (
    ActiveKernelDoors,
    L1PulseEpoch,
    RhythmGrammarDocument,
    validate_ir,
)
from ..ir.render import _render_grammar_unchecked
from ..objective import L3Objective, L3PhysObjective
from .changepoint_dp import propose_l1_skeletons
from .l2_decoder import decode_and_rerank_l2
from .polish import polish_proposal_document


def _compute_proposal_signature_and_label(
    doc: RhythmGrammarDocument,
    scope_us: tuple[int, int],
    primary_clock: ClockHypothesis | None,
) -> tuple[str, str, str, ClockHypothesis | None]:
    """Compute L2-aware `sig_key`, macro-only `macro_sig`, readable label, and inferred clock."""
    lo_us, hi_us = scope_us
    rend = _render_grammar_unchecked(doc)
    beats_in = [b for b in rend.beats if lo_us <= b.atUs <= hi_us]

    if not beats_in:
        return "break_only", "break_only", "Break / Beatless Span", None

    by_ep: dict[str, list[int]] = {}
    for b in beats_in:
        by_ep.setdefault(b.epochId, []).append(b.atUs)

    dominant_eid = max(by_ep.keys(), key=lambda k: len(by_ep[k]))
    dom_ts = sorted(by_ep[dominant_eid])
    gauge = doc.gauge_for(dominant_eid)
    m_num = int(gauge.meter.numerator) if gauge.meter is not None else 4
    m_den = int(gauge.meter.denominator) if gauge.meter is not None else 4

    if len(dom_ts) >= 2:
        ps = np.diff(np.asarray(dom_ts, dtype=np.float64))
        med_p_us = int(round(float(np.median(ps))))
        bpm_med = 60_000_000.0 / float(max(1, med_p_us))
        is_ramp = (float(np.max(ps)) / max(float(np.min(ps)), 1.0)) >= 1.20
    else:
        med_p_us = int(primary_clock.period_us) if primary_clock is not None else 500_000
        bpm_med = 60_000_000.0 / float(max(1, med_p_us))
        is_ramp = False

    # Bucket BPM to ~2.5% log-tempo bins so near-identical jittered twins deduplicate while distinct modes survive
    bpm_bucket = int(round(math.log(max(bpm_med, 10.0)) / 0.025))

    ep_divs: set[int] = set()
    ep_groupings: set[str] = set()
    swing_buckets: set[str] = set()
    tuplet_tags: set[str] = set()
    for ms in doc.l2MicroSpans:
        if ms.epochId not in by_ep:
            continue
        if ms.clipRangeUs is not None and (ms.clipRangeUs[1] < lo_us or ms.clipRangeUs[0] > hi_us):
            continue
        if ms.grouping is not None:
            ep_groupings.add(f"{int(ms.grouping.baseDivision)}:{'+'.join(str(int(s)) for s in ms.grouping.steps)}")
        else:
            ep_divs.update(int(d) for d in ms.divisions if int(d) > 1)
        if ms.swing is not None and abs(float(ms.swing.ratio) - 0.50) > 1e-3:
            swing_buckets.add(f"{int(ms.swing.gridDiv)}@{int(round(float(ms.swing.ratio) * 100.0))}")
        for tup in ms.spanTuplets:
            sb = tup.spanBeats
            sb_str = f"{sb.num}/{sb.den}" if hasattr(sb, "num") else str(sb)
            tuplet_tags.add(f"{sb_str}:{int(tup.count)}")

    topo_tag = "ramp" if is_ramp else "steady"
    macro_sig = f"b{bpm_bucket}_m{m_num}x{m_den}_{topo_tag}"
    l2_sig_parts: list[str] = []
    if ep_divs:
        l2_sig_parts.append(f"d{'_'.join(str(d) for d in sorted(ep_divs))}")
    if ep_groupings:
        l2_sig_parts.append(f"g{'_'.join(sorted(ep_groupings))}")
    if swing_buckets:
        l2_sig_parts.append(f"sw{'_'.join(sorted(swing_buckets))}")
    if tuplet_tags:
        l2_sig_parts.append(f"tp{'_'.join(sorted(tuplet_tags))}")
    l2_sig = "_".join(l2_sig_parts) if l2_sig_parts else "l1only"
    sig_key = f"{macro_sig}__{l2_sig}"

    l2_parts: list[str] = []
    if ep_divs:
        l2_parts.append(f"div={sorted(ep_divs)}")
    if ep_groupings:
        l2_parts.append(f"grp={','.join(sorted(ep_groupings))}")
    if swing_buckets:
        l2_parts.append("swing")
    if tuplet_tags:
        l2_parts.append("tuplet")
    l2_suffix = f" ({', '.join(l2_parts)})" if l2_parts else ""
    label = f"{bpm_med:.1f} BPM {m_num}/{m_den}{l2_suffix}" if not is_ramp else f"Var {bpm_med:.1f} BPM {m_num}/{m_den}{l2_suffix}"

    inferred_clock = primary_clock
    if inferred_clock is None or abs(inferred_clock.period_us - med_p_us) / float(max(1, med_p_us)) > 0.04:
        p_s = float(med_p_us) * 1e-6
        anc = dom_ts[0]
        inferred_clock = ClockHypothesis(
            period_us=med_p_us,
            phase01=float((((anc * 1e-6) % p_s) / p_s) % 1.0),
            anchor_us=anc,
            meter_numerator=m_num,
            meter_denominator=m_den,
            source="decoded_epoch",
        )
    return sig_key, macro_sig, label, inferred_clock


def _collect_repeat_matches_if_kept(
    doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    repeat_graph: RepeatGraph,
    config: SolverV2Config,
) -> tuple[RepeatMatch, ...]:
    """Run song-wide repeat matching when `doc` carries a `>= 4`-bar verified `Keep` span."""
    valid_keeps = [kl for kl in doc.l3HardLocks.keepLocks if kl.validity == "valid"]
    if not valid_keeps:
        return ()
    # Pick the longest verified Keep span covering at least ~3.5 seconds
    longest = max(valid_keeps, key=lambda k: k.rangeUs[1] - k.rangeUs[0])
    if (longest.rangeUs[1] - longest.rangeUs[0]) < 3_500_000:
        return ()
    return repeat_graph.find_matches(
        doc,
        phi,
        longest.rangeUs,
        min_similarity=config.repeat_match_threshold,
    )


@dataclass(frozen=True)
class CompositionalSolverV2:
    """Three-stage exact compositional solver implementing `CompositionalSolver`."""

    config: SolverV2Config = field(default_factory=SolverV2Config)
    tabu_signatures: frozenset[str] = field(default_factory=frozenset)

    def solve(
        self,
        doc: RhythmGrammarDocument,
        phi: PhiEvidence,
        *,
        doors: ActiveKernelDoors | None = None,
        objective: L3Objective | None = None,
        intent_compiler: IntentCompiler | None = None,
        repeat_graph: RepeatGraph | None = None,
        tabu_signatures: Sequence[str] = (),
    ) -> tuple[Layer12Proposal, ...]:
        """Produce top-K structurally diverse, lock-satisfying Layer 1 + Layer 2 proposals."""
        obj = objective or L3PhysObjective()
        compiler = intent_compiler or StatelessIntentCompiler(config=self.config)
        rep_graph = repeat_graph or SongRepeatGraph()

        default_scope = (
            max(0, int(round(phi.start_s * 1_000_000.0))),
            min(int(doc.durationUs), int(round((phi.start_s + phi.duration_s) * 1_000_000.0))),
        )
        active_doors = doors if doors is not None else ActiveKernelDoors(scopeUs=default_scope)
        compiled = compiler.compile(doc, phi, active_doors)
        scope_us = compiled.effective_scope_us

        # Stage 1: Bidirectional lattice + Semi-Markov Change-Point DP
        skeletons = propose_l1_skeletons(doc, phi, compiled, active_doors, self.config)

        # Stage 2: Conditional Layer-2 structural decoding + strict L3Objective joint reranking
        reranked = decode_and_rerank_l2(
            skeletons,
            phi,
            obj,
            scope_us,
            soft_hits_us=compiled.soft_rhythmic_hits_us,
            config=self.config,
        )

        # Select Top-K structurally diverse non-Tabu readings (Pass 1: macro-first; Pass 2: L2-diverse fill)
        banned = self.tabu_signatures | frozenset(str(s) for s in tabu_signatures)
        dedup_valid: list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str, str, str, str]] = []
        seen_sigs: set[str] = set()

        for cand_doc, cand_sc, cand_clk, tag in reranked:
            sig_key, macro_sig, label, eff_clk = _compute_proposal_signature_and_label(cand_doc, scope_us, cand_clk)
            if sig_key in banned or macro_sig in banned or sig_key in seen_sigs:
                continue
            if validate_ir(cand_doc):
                continue
            seen_sigs.add(sig_key)
            dedup_valid.append((cand_doc, cand_sc, eff_clk, tag, sig_key, macro_sig, label))

        selected_raw: list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str, str, str]] = []
        chosen_indices: set[int] = set()
        seen_macros: set[str] = set()
        for idx_v, (c_doc, c_sc, e_clk, c_tag, sk, m_sig, lb) in enumerate(dedup_valid):
            if len(selected_raw) >= self.config.top_k_offers:
                break
            if m_sig in seen_macros:
                continue
            seen_macros.add(m_sig)
            chosen_indices.add(idx_v)
            selected_raw.append((c_doc, c_sc, e_clk, c_tag, sk, lb))

        if len(selected_raw) < self.config.top_k_offers:
            for idx_v, (c_doc, c_sc, e_clk, c_tag, sk, _m_sig, lb) in enumerate(dedup_valid):
                if len(selected_raw) >= self.config.top_k_offers:
                    break
                if idx_v in chosen_indices:
                    continue
                chosen_indices.add(idx_v)
                selected_raw.append((c_doc, c_sc, e_clk, c_tag, sk, lb))

        # If every candidate was Tabu-filtered, retain the single lowest-energy valid candidate to guarantee 0 empty-offer deadlocks
        if not selected_raw and reranked:
            c_doc, c_sc, c_clk, c_tag = reranked[0]
            if not validate_ir(c_doc):
                sk, _ms, lb, ec = _compute_proposal_signature_and_label(c_doc, scope_us, c_clk)
                selected_raw.append((c_doc, c_sc, ec, c_tag, sk, lb))

        # Stage 3: Sparse control-knot & continuous swing polish + final strict L3Objective sort
        rep_matches = _collect_repeat_matches_if_kept(doc, phi, rep_graph, self.config)
        polished_proposals: list[Layer12Proposal] = []

        for idx_p, (cand_doc, cand_sc, eff_clk, tag, _old_sig, _old_lbl) in enumerate(selected_raw):
            pol_doc, pol_score = polish_proposal_document(
                cand_doc,
                phi,
                obj,
                scope_us,
                soft_hits_us=compiled.soft_rhythmic_hits_us,
                initial_score=cand_sc,
                config=self.config,
            )
            sig_key, _macro_sig, label, final_clk = _compute_proposal_signature_and_label(pol_doc, scope_us, eff_clk)
            pid_hash = hashlib.sha256(f"{scope_us[0]}|{scope_us[1]}|{sig_key}|{tag}|{idx_p}".encode("utf-8")).hexdigest()[:10]
            polished_proposals.append(
                Layer12Proposal(
                    proposal_id=f"prop_{pid_hash}",
                    label=label,
                    scope_us=scope_us,
                    document=pol_doc,
                    score=pol_score,
                    primary_clock=final_clk,
                    repeat_matches=rep_matches if idx_p == 0 else (),
                    signature_key=sig_key,
                )
            )

        polished_proposals.sort(key=lambda p: p.score.total_nats)
        return tuple(polished_proposals)
