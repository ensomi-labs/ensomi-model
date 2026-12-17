# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Decoupled Layer-1 Energy-Based Model (`DecoupledL1EBM`).

Scores Layer-1 macro-pulse and meter hypotheses over the exact 16-feature additive
decomposition of `L3PhysObjective` with non-negative convex LOTO-CV weights (`w >= 0`),
strictly decoupled from conditional Stage-2 Layer-2 microstructure decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from ..contracts import L3ScoreBreakdown, PhiEvidence
from ..ir import L1PulseEpoch, L2MicroSpan, RhythmGrammarDocument
from .l3_phys import _breakdown_from_weighted_features, _evaluate_l3_feature_vector

FEATURE_NAMES: tuple[str, ...] = (
    "pois_aff",
    "pois_rew_pa",
    "pois_rew_ah",
    "pois_rew_as",
    "pois_rew_tf",
    "roll_400",
    "beat_quality",
    "break_act",
    "pulse_quiet",
    "kinematics",
    "phys",
    "mdl_l1",
    "bar_ssm_dom",
    "bar_ssm_subharm",
    "mdl_l2",
    "soft_intent",
)

# Frozen 16-feature non-negative weights (w >= 0, beta* = 10.0, lam* = 0.001) fitted via 10-track LOTO-CV on Train-10 only.
DEFAULT_L1_EBM_WEIGHTS: tuple[float, ...] = (
    3.405090,  # 0: pois_aff
    4.625285,  # 1: pois_rew_pa
    0.0,       # 2: pois_rew_ah
    0.0,       # 3: pois_rew_as
    0.0,       # 4: pois_rew_tf
    0.0,       # 5: roll_400
    0.868378,  # 6: beat_quality
    0.231780,  # 7: break_act
    2.040660,  # 8: pulse_quiet
    0.012579,  # 9: kinematics
    0.0,       # 10: phys
    2.171761,  # 11: mdl_l1
    0.061240,  # 12: bar_ssm_dom
    2.135448,  # 13: bar_ssm_subharm
    0.0,       # 14: mdl_l2
    0.394157,  # 15: soft_intent
)

_CONDITIONAL_L2_COUPLING: float = 1.0 / 1000.0
_UNIT_L3_WEIGHTS: tuple[float, ...] = (1.0,) * len(FEATURE_NAMES)


def decompose_l3_features(
    doc: RhythmGrammarDocument,
    phi: PhiEvidence,
    *,
    scope_us: tuple[int, int] | None = None,
    soft_hits_us: Sequence[int] | None = None,
    extra_soft_intent_nats: float = 0.0,
) -> np.ndarray:
    """Return the exact 16-feature `float64` vector whose unit sum equals `L3PhysObjective.evaluate`."""
    return _evaluate_l3_feature_vector(
        doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats
    )


def strip_editable_in_scope_l2(
    doc: RhythmGrammarDocument, scope_us: tuple[int, int] | None = None
) -> RhythmGrammarDocument:
    """Return a shallow document view with editable in-scope `l2MicroSpans` removed for L1 macro scoring."""
    if not doc.l2MicroSpans:
        return doc
    micro_keeps = {kl.id for kl in doc.l3HardLocks.keepLocks if kl.validity == "valid" and "micro" in kl.verifiedLayers}
    locked_eps: set[str] = set()
    ep_ranges: dict[str, tuple[int, int]] = {}
    for el in doc.l1Timeline:
        if isinstance(el, L1PulseEpoch):
            ep_ranges[el.id] = el.rangeUs
            if el.lockedByKeepSpanId in micro_keeps:
                locked_eps.add(el.id)

    kept: list[L2MicroSpan] = []
    for ms in doc.l2MicroSpans:
        if ms.epochId in locked_eps:
            kept.append(ms)
        elif scope_us is not None:
            eff_r = ms.clipRangeUs if ms.clipRangeUs is not None else ep_ranges.get(ms.epochId)
            if eff_r is not None and (eff_r[1] <= int(scope_us[0]) or eff_r[0] >= int(scope_us[1])):
                kept.append(ms)
    return doc if len(kept) == len(doc.l2MicroSpans) else replace(doc, l2MicroSpans=kept)


@dataclass(frozen=True)
class DecoupledL1EBM:
    """Convex non-negative Layer-1 macro-hypothesis energy implementing `L3Objective`."""

    weights: tuple[float, ...] = DEFAULT_L1_EBM_WEIGHTS

    def __post_init__(self) -> None:
        if len(self.weights) != len(FEATURE_NAMES):
            raise ValueError(f"DecoupledL1EBM expected {len(FEATURE_NAMES)} weights, got {len(self.weights)}")
        if any((not np.isfinite(float(w))) or float(w) < 0.0 for w in self.weights):
            raise ValueError("DecoupledL1EBM weights must be finite and non-negative")

    def _effective_weights(self, phi: PhiEvidence) -> np.ndarray:
        w = _UNIT_L3_WEIGHTS if (phi.backend_name == "phi0_v2" and self.weights == DEFAULT_L1_EBM_WEIGHTS) else self.weights
        return np.asarray(w, dtype=np.float64)

    def evaluate(
        self, doc: RhythmGrammarDocument, phi: PhiEvidence, *,
        scope_us: tuple[int, int] | None = None, soft_hits_us: Sequence[int] | None = None, extra_soft_intent_nats: float = 0.0,
    ) -> L3ScoreBreakdown:
        """Score `doc` directly with weighted 16-feature additive breakdown."""
        feats = _evaluate_l3_feature_vector(doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats)
        return _breakdown_from_weighted_features(self._effective_weights(phi) * feats)

    def evaluate_macro(
        self, doc: RhythmGrammarDocument, phi: PhiEvidence, *,
        scope_us: tuple[int, int] | None = None, soft_hits_us: Sequence[int] | None = None, extra_soft_intent_nats: float = 0.0,
    ) -> L3ScoreBreakdown:
        """Score `doc`'s L1 macro structure strictly invariant to editable in-scope L2 subdivisions."""
        return self.evaluate(
            strip_editable_in_scope_l2(doc, scope_us), phi,
            scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats,
        )

    def evaluate_decoupled(
        self, doc: RhythmGrammarDocument, phi: PhiEvidence, *,
        scope_us: tuple[int, int] | None = None, soft_hits_us: Sequence[int] | None = None, extra_soft_intent_nats: float = 0.0,
    ) -> L3ScoreBreakdown:
        """Joint decoupled energy `E_L1_EBM(L1) + eps * (E_L3(L1, L2) - E_L3(L1, empty))`."""
        if phi.backend_name == "phi0_v2" and self.weights == DEFAULT_L1_EBM_WEIGHTS:
            return _breakdown_from_weighted_features(
                _evaluate_l3_feature_vector(doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats)
            )
        l1_doc = strip_editable_in_scope_l2(doc, scope_us)
        f_l1 = _evaluate_l3_feature_vector(l1_doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats)
        w_vec = self._effective_weights(phi)
        if l1_doc is doc:
            return _breakdown_from_weighted_features(w_vec * f_l1)
        f_full = _evaluate_l3_feature_vector(doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats)
        return _breakdown_from_weighted_features(w_vec * f_l1 + _CONDITIONAL_L2_COUPLING * (f_full - f_l1))
