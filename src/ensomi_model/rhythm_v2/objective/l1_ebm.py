# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Decoupled Layer-1 Energy-Based Model (`DecoupledL1EBM`).

Scores Layer-1 macro-pulse and meter hypotheses over the exact 16-feature additive
decomposition of `L3PhysObjective` with non-negative convex LOTO-CV weights (`w >= 0`),
strictly decoupled from conditional Stage-2 Layer-2 microstructure decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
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

_POIS_PA_WEIGHT: float = 3.656400

# Frozen 2-stage orthogonal Train-10 LOTO-CV weights (Stage-1 active b*=20,l*=1e-2; Stage-2 regime l_brk*=0.1).
DEFAULT_L1_EBM_WEIGHTS: tuple[float, ...] = (
    _POIS_PA_WEIGHT,  # 0: pois_aff (4-channel unit-ratio Poisson rate compensator, w_aff = w_pa)
    _POIS_PA_WEIGHT,  # 1: pois_rew_pa
    0.0,       # 2: pois_rew_ah
    0.0,       # 3: pois_rew_as
    0.0,       # 4: pois_rew_tf
    0.0,       # 5: roll_400
    2.557659,  # 6: beat_quality
    1.802768,  # 7: break_act
    1.564425,  # 8: pulse_quiet
    0.0,       # 9: kinematics
    0.0,       # 10: phys
    1.147160,  # 11: mdl_l1
    3.202852,  # 12: bar_ssm_dom
    1.346772,  # 13: bar_ssm_subharm
    0.0,       # 14: mdl_l2
    1.069474,  # 15: soft_intent
)

_CONDITIONAL_L2_COUPLING: float = 1.0 / 1000.0
_UNIT_L3_WEIGHTS: tuple[float, ...] = (1.0,) * len(FEATURE_NAMES)


def decompose_l3_features(
    doc: RhythmGrammarDocument, phi: PhiEvidence, *,
    scope_us: tuple[int, int] | None = None, soft_hits_us: Sequence[int] | None = None, extra_soft_intent_nats: float = 0.0,
) -> np.ndarray:
    """Return the exact 16-feature `float64` vector whose unit sum equals `L3PhysObjective.evaluate`."""
    return _evaluate_l3_feature_vector(doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats)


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


@dataclass(frozen=True, init=False)
class DecoupledL1EBM:
    """Convex non-negative Layer-1 macro-hypothesis energy implementing `L3Objective`."""

    weights: tuple[float, ...]
    _explicit_weights: bool = field(init=False, repr=False)

    def __init__(self, weights: Sequence[float] | None = None) -> None:
        explicit = weights is not None
        w_tup = tuple(float(w) for w in weights) if weights is not None else DEFAULT_L1_EBM_WEIGHTS
        if len(w_tup) != len(FEATURE_NAMES):
            raise ValueError(f"DecoupledL1EBM expected {len(FEATURE_NAMES)} weights, got {len(w_tup)}")
        if any((not np.isfinite(w)) or w < 0.0 for w in w_tup):
            raise ValueError("DecoupledL1EBM weights must be finite and non-negative")
        object.__setattr__(self, "weights", w_tup)
        object.__setattr__(self, "_explicit_weights", explicit)

    def _use_phi0_unit_weights(self, phi: PhiEvidence) -> bool:
        return phi.backend_name == "phi0_v2" and not self._explicit_weights

    def _effective_weights(self, phi: PhiEvidence) -> np.ndarray:
        return np.asarray(_UNIT_L3_WEIGHTS if self._use_phi0_unit_weights(phi) else self.weights, dtype=np.float64)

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
        return self.evaluate(strip_editable_in_scope_l2(doc, scope_us), phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats)

    def evaluate_decoupled(
        self, doc: RhythmGrammarDocument, phi: PhiEvidence, *,
        scope_us: tuple[int, int] | None = None, soft_hits_us: Sequence[int] | None = None, extra_soft_intent_nats: float = 0.0,
    ) -> L3ScoreBreakdown:
        """Joint decoupled energy `E_L1_EBM(L1) + eps * (E_L3(L1, L2) - E_L3(L1, empty))`."""
        if self._use_phi0_unit_weights(phi):
            return _breakdown_from_weighted_features(_evaluate_l3_feature_vector(doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats))
        l1_doc = strip_editable_in_scope_l2(doc, scope_us)
        f_l1 = _evaluate_l3_feature_vector(l1_doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats)
        w_vec = self._effective_weights(phi)
        if l1_doc is doc:
            return _breakdown_from_weighted_features(w_vec * f_l1)
        f_full = _evaluate_l3_feature_vector(doc, phi, scope_us=scope_us, soft_hits_us=soft_hits_us, extra_soft_intent_nats=extra_soft_intent_nats)
        return _breakdown_from_weighted_features(w_vec * f_l1 + _CONDITIONAL_L2_COUPLING * (f_full - f_l1))
