# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Compositional Solver v2 Pipeline (`CompositionalSolverV2`).

Orchestrates the three-stage hybrid compositional metrical solver:
- Stage 0: Stateless HITL intent compilation (`IntentCompiler`) & optional `RepeatGraph` matches.
- Stage 1: Union L1 pool (`Continuous Clock Lattice + Change-Point DP U Split-Compressed Switching DBN`).
- Stage 2: Conditional Layer-2 structural decoder (`L3PhysObjective`) + `DecoupledL1EBM` macro ranking.
- Stage 3: Sparse control-knot & continuous swing polish preserving `0 us` lock invariants.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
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
from ..ir import ActiveKernelDoors, RhythmGrammarDocument, validate_ir
from ..ir.render import _render_grammar_unchecked
from ..objective import DecoupledL1EBM, L3Objective, L3PhysObjective
from .changepoint_dp import propose_l1_skeletons
from .l2_decoder import _eval_obj, decode_and_rerank_l2
from .polish import polish_proposal_document

_REPEAT_MATCH_THRESHOLD, _BPM_LOG_BUCKET_STEP, _RAMP_PERIOD_RATIO_MIN, _CLOCK_INFER_REL_TOL = 0.66, 0.025, 1.05, 0.04
_MIN_REPEAT_SEED_US: int = 3_500_000


def _compute_proposal_signature_and_label(
    doc: RhythmGrammarDocument, scope_us: tuple[int, int], primary_clock: ClockHypothesis | None
) -> tuple[str, str, str, ClockHypothesis | None]:
    """Compute L2-aware `sig_key`, macro-only `macro_sig`, readable label, and inferred clock."""
    lo_us, hi_us = scope_us
    beats_in = [b for b in _render_grammar_unchecked(doc).beats if lo_us <= b.atUs <= hi_us]
    if not beats_in:
        return "break_only", "break_only", "Break / Beatless Span", None

    by_ep: dict[str, list[int]] = {}
    for b in beats_in:
        by_ep.setdefault(b.epochId, []).append(b.atUs)
    dominant_eid = max(by_ep, key=lambda k: len(by_ep[k]))
    dom_ts = sorted(by_ep[dominant_eid])
    gauge = doc.gauge_for(dominant_eid)
    m_num = int(gauge.meter.numerator) if gauge.meter is not None else 4
    m_den = int(gauge.meter.denominator) if gauge.meter is not None else 4

    if len(dom_ts) >= 2:
        ps = np.diff(np.asarray(dom_ts, dtype=np.float64))
        med_p_us = int(round(float(np.median(ps))))
        is_ramp = (float(np.max(ps)) / max(float(np.min(ps)), 1.0)) >= _RAMP_PERIOD_RATIO_MIN
    else:
        med_p_us = int(primary_clock.period_us) if primary_clock is not None else 500_000
        is_ramp = False
    bpm_med = 60_000_000.0 / float(max(1, med_p_us))
    bpm_bucket = int(round(math.log(max(bpm_med, 10.0)) / _BPM_LOG_BUCKET_STEP))

    ep_divs: set[int] = set()
    ep_groupings: set[str] = set()
    swing_buckets: set[str] = set()
    tuplet_tags: set[str] = set()
    for ms in doc.l2MicroSpans:
        if ms.epochId not in by_ep or (ms.clipRangeUs is not None and (ms.clipRangeUs[1] < lo_us or ms.clipRangeUs[0] > hi_us)):
            continue
        if ms.grouping is not None:
            ep_groupings.add(f"{int(ms.grouping.baseDivision)}:{'+'.join(str(int(s)) for s in ms.grouping.steps)}")
        else:
            ep_divs.update(int(d) for d in ms.divisions if int(d) > 1)
        if ms.swing is not None and abs(float(ms.swing.ratio) - 0.5) > 0.001:
            swing_buckets.add(f"{int(ms.swing.gridDiv)}@{int(round(float(ms.swing.ratio) * 100.0))}")
        for tup in ms.spanTuplets:
            sb = tup.spanBeats
            tuplet_tags.add(f"{f'{sb.num}/{sb.den}' if hasattr(sb, 'num') else str(sb)}:{int(tup.count)}")

    macro_sig = f"b{bpm_bucket}_m{m_num}x{m_den}_{'ramp' if is_ramp else 'steady'}"
    l2_sig_parts = [
        *( [f"d{'_'.join(str(d) for d in sorted(ep_divs))}"] if ep_divs else [] ),
        *( [f"g{'_'.join(sorted(ep_groupings))}"] if ep_groupings else [] ),
        *( [f"sw{'_'.join(sorted(swing_buckets))}"] if swing_buckets else [] ),
        *( [f"tp{'_'.join(sorted(tuplet_tags))}"] if tuplet_tags else [] ),
    ]
    sig_key = f"{macro_sig}__{'_'.join(l2_sig_parts) if l2_sig_parts else 'l1only'}"

    l2_parts = [
        *( [f"div={sorted(ep_divs)}"] if ep_divs else [] ),
        *( [f"grp={','.join(sorted(ep_groupings))}"] if ep_groupings else [] ),
        *( ["swing"] if swing_buckets else [] ),
        *( ["tuplet"] if tuplet_tags else [] ),
    ]
    l2_suffix = f" ({', '.join(l2_parts)})" if l2_parts else ""
    label = f"{'Var ' if is_ramp else ''}{bpm_med:.1f} BPM {m_num}/{m_den}{l2_suffix}"

    inferred_clock = primary_clock
    if inferred_clock is None or abs(inferred_clock.period_us - med_p_us) / float(max(1, med_p_us)) > _CLOCK_INFER_REL_TOL:
        p_s, anc = float(med_p_us) * 1e-6, dom_ts[0]
        inferred_clock = ClockHypothesis(
            period_us=med_p_us,
            phase01=float((((anc * 1e-6) % p_s) / p_s) % 1.0),
            anchor_us=anc,
            meter_numerator=m_num,
            meter_denominator=m_den,
            source="decoded_epoch",
        )
    return sig_key, macro_sig, label, inferred_clock


def _collect_repeat_matches_if_kept(doc: RhythmGrammarDocument, phi: PhiEvidence, repeat_graph: RepeatGraph) -> tuple[RepeatMatch, ...]:
    valid_keeps = [kl for kl in doc.l3HardLocks.keepLocks if kl.validity == "valid"]
    if not valid_keeps:
        return ()
    longest = max(valid_keeps, key=lambda k: k.rangeUs[1] - k.rangeUs[0])
    if (longest.rangeUs[1] - longest.rangeUs[0]) < _MIN_REPEAT_SEED_US:
        return ()
    return repeat_graph.find_matches(doc, phi, longest.rangeUs, min_similarity=_REPEAT_MATCH_THRESHOLD)


def _preselect_l1_skeletons(
    skeletons: list[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]],
    phi: PhiEvidence,
    scope_us: tuple[int, int],
    soft_hits_us: Sequence[int],
    macro_ebm: DecoupledL1EBM | None,
    micro_obj: L3Objective,
    banned: frozenset[str],
    top_k_offers: int,
) -> list[tuple[RhythmGrammarDocument, ClockHypothesis | None, str]]:
    cap = max(1, top_k_offers) + len(banned)
    if len(skeletons) <= cap:
        return skeletons
    scored: list[tuple[float, int, str, tuple[RhythmGrammarDocument, ClockHypothesis | None, str]]] = []
    for idx, item in enumerate(skeletons):
        sc = (
            macro_ebm.evaluate_macro(item[0], phi, scope_us=scope_us, soft_hits_us=soft_hits_us).total_nats
            if macro_ebm is not None
            else _eval_obj(micro_obj, item[0], phi, scope_us, soft_hits_us).total_nats
        )
        _, m_sig, _, _ = _compute_proposal_signature_and_label(item[0], scope_us, item[1])
        if m_sig not in banned:
            scored.append((sc, idx, m_sig, item))
    if len(scored) <= cap:
        return [x[3] for x in scored] or skeletons[:cap]
    scored.sort(key=lambda x: (x[0], x[1]))
    picked, seen_m = [], set()
    for i, (_sc, _idx, m_sig, _it) in enumerate(scored):
        if m_sig not in seen_m and len(picked) < cap:
            seen_m.add(m_sig)
            picked.append(i)
    for i in range(len(scored)):
        if len(picked) < cap and i not in picked:
            picked.append(i)
    return [scored[i][3] for i in picked]


def _select_diverse_candidates(
    reranked: list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str]],
    phi: PhiEvidence,
    scope_us: tuple[int, int],
    soft_hits_us: Sequence[int],
    macro_ebm: DecoupledL1EBM | None,
    banned: frozenset[str],
    top_k_offers: int,
) -> list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, ClockHypothesis | None, str, str, str]]:
    dedup_valid: list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, L3ScoreBreakdown, ClockHypothesis | None, str, str, str, str]] = []
    seen_sigs: set[str] = set()
    for cand_doc, micro_sc, cand_clk, tag in reranked:
        sig_key, macro_sig, label, eff_clk = _compute_proposal_signature_and_label(cand_doc, scope_us, cand_clk)
        if sig_key in banned or macro_sig in banned or sig_key in seen_sigs or validate_ir(cand_doc):
            continue
        seen_sigs.add(sig_key)
        rank_sc = macro_ebm.evaluate_decoupled(cand_doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us) if macro_ebm is not None else micro_sc
        dedup_valid.append((cand_doc, micro_sc, rank_sc, eff_clk, tag, sig_key, macro_sig, label))

    dedup_valid.sort(key=lambda item: item[2].total_nats)
    selected: list[tuple[RhythmGrammarDocument, L3ScoreBreakdown, L3ScoreBreakdown, ClockHypothesis | None, str, str, str]] = []
    chosen: set[int] = set()
    seen_macros: set[str] = set()
    for idx_v, (c_doc, m_sc, r_sc, e_clk, c_tag, sk, m_sig, lb) in enumerate(dedup_valid):
        if len(selected) >= top_k_offers:
            break
        if m_sig not in seen_macros:
            seen_macros.add(m_sig)
            chosen.add(idx_v)
            selected.append((c_doc, m_sc, r_sc, e_clk, c_tag, sk, lb))

    if len(selected) < top_k_offers:
        for idx_v, (c_doc, m_sc, r_sc, e_clk, c_tag, sk, _m_sig, lb) in enumerate(dedup_valid):
            if len(selected) >= top_k_offers:
                break
            if idx_v not in chosen:
                chosen.add(idx_v)
                selected.append((c_doc, m_sc, r_sc, e_clk, c_tag, sk, lb))

    if not selected and reranked:
        c_doc, m_sc, c_clk, c_tag = reranked[0]
        if not validate_ir(c_doc):
            sk, _ms, lb, ec = _compute_proposal_signature_and_label(c_doc, scope_us, c_clk)
            r_sc = macro_ebm.evaluate_decoupled(c_doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us) if macro_ebm is not None else m_sc
            selected.append((c_doc, m_sc, r_sc, ec, c_tag, sk, lb))
    return selected


@dataclass(frozen=True)
class CompositionalSolverV2:
    """Three-stage hybrid compositional solver implementing `CompositionalSolver`."""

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
        micro_obj: L3Objective = objective or L3PhysObjective()
        macro_ebm = DecoupledL1EBM() if (objective is None or isinstance(objective, L3PhysObjective)) else None
        compiler = intent_compiler or StatelessIntentCompiler(config=self.config)
        rep_graph = repeat_graph or SongRepeatGraph()

        default_scope = (
            max(0, int(round(phi.start_s * 1e6))),
            min(int(doc.durationUs), int(round((phi.start_s + phi.duration_s) * 1e6))),
        )
        active_doors = doors if doors is not None else ActiveKernelDoors(scopeUs=default_scope)
        compiled = compiler.compile(doc, phi, active_doors)
        scope_us = compiled.effective_scope_us

        banned = self.tabu_signatures | frozenset(str(s) for s in tabu_signatures)
        skeletons = _preselect_l1_skeletons(
            propose_l1_skeletons(doc, phi, compiled, active_doors, self.config),
            phi, scope_us, compiled.soft_rhythmic_hits_us, macro_ebm, micro_obj, banned, self.config.top_k_offers,
        )
        reranked = decode_and_rerank_l2(skeletons, phi, micro_obj, scope_us, soft_hits_us=compiled.soft_rhythmic_hits_us, config=self.config)
        selected_raw = _select_diverse_candidates(
            reranked, phi, scope_us, compiled.soft_rhythmic_hits_us, macro_ebm, banned, self.config.top_k_offers
        )

        rep_matches = _collect_repeat_matches_if_kept(doc, phi, rep_graph)
        active_sigs = {row[5] for row in selected_raw}
        polished_proposals: list[Layer12Proposal] = []
        for idx_p, (cand_doc, cand_micro_sc, cand_rank_sc, eff_clk, tag, old_sig, old_lbl) in enumerate(selected_raw):
            final_doc, final_score, sig_key, label, final_clk = cand_doc, cand_rank_sc, old_sig, old_lbl, eff_clk
            if idx_p == 0:
                pol_doc, pol_micro_sc = polish_proposal_document(
                    cand_doc, phi, micro_obj, scope_us,
                    soft_hits_us=compiled.soft_rhythmic_hits_us, initial_score=cand_micro_sc, config=self.config,
                )
                if pol_doc is not cand_doc:
                    pol_score = (
                        macro_ebm.evaluate_decoupled(pol_doc, phi, scope_us=scope_us, soft_hits_us=compiled.soft_rhythmic_hits_us)
                        if macro_ebm is not None else pol_micro_sc
                    )
                    pol_sig, pol_msig, pol_lbl, pol_clk = _compute_proposal_signature_and_label(pol_doc, scope_us, eff_clk)
                    if (
                        pol_score.total_nats <= cand_rank_sc.total_nats
                        and pol_sig not in banned and pol_msig not in banned
                        and (pol_sig == old_sig or pol_sig not in active_sigs)
                    ):
                        active_sigs.discard(old_sig)
                        active_sigs.add(pol_sig)
                        final_doc, final_score, sig_key, label, final_clk = pol_doc, pol_score, pol_sig, pol_lbl, pol_clk
            pid_hash = hashlib.sha256(f"{scope_us[0]}|{scope_us[1]}|{sig_key}|{tag}|{idx_p}".encode("utf-8")).hexdigest()[:10]
            polished_proposals.append(
                Layer12Proposal(
                    proposal_id=f"prop_{pid_hash}", label=label, scope_us=scope_us, document=final_doc,
                    score=final_score, primary_clock=final_clk, repeat_matches=(), signature_key=sig_key,
                )
            )

        polished_proposals.sort(key=lambda p: p.score.total_nats)
        if rep_matches and polished_proposals:
            polished_proposals[0] = replace(polished_proposals[0], repeat_matches=rep_matches)
        return tuple(polished_proposals)
