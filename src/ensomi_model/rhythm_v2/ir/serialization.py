# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""L3 locks, RhythmGrammarDocument wire serialization, ActiveKernelDoors, rendered DTOs, and P8 shift."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from typing import Any

from .types import (
    DEFAULT_SAMPLE_RATE,
    RHYTHM_GRAMMAR_IR_VERSION,
    IRValidationError,
    L0EpochGauge,
    L1BreakSpan,
    L1PulseEpoch,
    L1StandaloneBeat,
    L1TimelineElement,
    L2MicroSpan,
    Rational,
    _timeline_elem_from_dict,
)


@dataclass
class L3KeepLock:
    id: str
    rangeUs: tuple[int, int]
    stage: str = "harness_verified"
    verifiedLayers: tuple[str, ...] = ("beats",)
    uncertaintyUs: int = 0
    validity: str = "valid"
    leftBoundarySlopeUsPerBeat: float | None = None
    rightBoundarySlopeUsPerBeat: float | None = None
    expectedBeatTimesUs: tuple[int, ...] | None = None
    expectedMicroTimesUs: tuple[tuple[int, str], ...] | None = None

    def __post_init__(self) -> None:
        self.rangeUs = (int(self.rangeUs[0]), int(self.rangeUs[1]))
        self.verifiedLayers = tuple(str(x) for x in self.verifiedLayers)
        if self.expectedBeatTimesUs is not None:
            self.expectedBeatTimesUs = tuple(int(x) for x in self.expectedBeatTimesUs)
        if self.expectedMicroTimesUs is not None:
            self.expectedMicroTimesUs = tuple((int(t), str(k)) for t, k in self.expectedMicroTimesUs)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": str(self.id),
            "rangeUs": [int(self.rangeUs[0]), int(self.rangeUs[1])],
            "stage": str(self.stage),
            "verifiedLayers": list(self.verifiedLayers),
            "uncertaintyUs": int(self.uncertaintyUs),
            "validity": str(self.validity),
        }
        if self.leftBoundarySlopeUsPerBeat is not None:
            out["leftBoundarySlopeUsPerBeat"] = float(self.leftBoundarySlopeUsPerBeat)
        if self.rightBoundarySlopeUsPerBeat is not None:
            out["rightBoundarySlopeUsPerBeat"] = float(self.rightBoundarySlopeUsPerBeat)
        if self.expectedBeatTimesUs is not None:
            out["expectedBeatTimesUs"] = list(self.expectedBeatTimesUs)
        if self.expectedMicroTimesUs is not None:
            out["expectedMicroTimesUs"] = [[int(t), str(k)] for t, k in self.expectedMicroTimesUs]
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | L3KeepLock) -> L3KeepLock:
        if isinstance(d, L3KeepLock):
            return copy.deepcopy(d)
        r = d["rangeUs"]
        eb = d.get("expectedBeatTimesUs")
        em = d.get("expectedMicroTimesUs")
        return cls(
            id=str(d["id"]),
            rangeUs=(int(r[0]), int(r[1])),
            stage=str(d.get("stage", "harness_verified")),
            verifiedLayers=tuple(d.get("verifiedLayers", ("beats",))),
            uncertaintyUs=int(d.get("uncertaintyUs", 0)),
            validity=str(d.get("validity", "valid")),
            leftBoundarySlopeUsPerBeat=(
                float(d["leftBoundarySlopeUsPerBeat"]) if d.get("leftBoundarySlopeUsPerBeat") is not None else None
            ),
            rightBoundarySlopeUsPerBeat=(
                float(d["rightBoundarySlopeUsPerBeat"]) if d.get("rightBoundarySlopeUsPerBeat") is not None else None
            ),
            expectedBeatTimesUs=tuple(int(x) for x in eb) if eb is not None else None,
            expectedMicroTimesUs=tuple((int(t), str(k)) for t, k in em) if em is not None else None,
        )


@dataclass
class FreePinLock:
    beatId: str
    atUs: int

    def to_dict(self) -> dict[str, Any]:
        return {"beatId": str(self.beatId), "atUs": int(self.atUs)}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | FreePinLock) -> FreePinLock:
        if isinstance(d, FreePinLock):
            return copy.deepcopy(d)
        return cls(beatId=str(d["beatId"]), atUs=int(d["atUs"]))


@dataclass
class CueSnapLock:
    beatId: str
    atUs: int
    role: str = "transient"
    soundId: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"beatId": str(self.beatId), "atUs": int(self.atUs), "role": str(self.role)}
        if self.soundId is not None:
            out["soundId"] = str(self.soundId)
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | CueSnapLock) -> CueSnapLock:
        if isinstance(d, CueSnapLock):
            return copy.deepcopy(d)
        return cls(
            beatId=str(d["beatId"]),
            atUs=int(d["atUs"]),
            role=str(d.get("role", "transient")),
            soundId=str(d["soundId"]) if d.get("soundId") is not None else None,
        )


@dataclass
class UnbeatLock:
    unbeatId: str
    atUs: int
    hardRadiusUs: int = 35_000

    def to_dict(self) -> dict[str, Any]:
        return {"unbeatId": str(self.unbeatId), "atUs": int(self.atUs), "hardRadiusUs": int(self.hardRadiusUs)}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | UnbeatLock) -> UnbeatLock:
        if isinstance(d, UnbeatLock):
            return copy.deepcopy(d)
        return cls(
            unbeatId=str(d.get("unbeatId", f"ub_{d['atUs']}")),
            atUs=int(d["atUs"]),
            hardRadiusUs=int(d.get("hardRadiusUs", 35_000)),
        )


@dataclass
class L3HardLocks:
    keepLocks: list[L3KeepLock] = field(default_factory=list)
    freePins: list[FreePinLock] = field(default_factory=list)
    cueSnaps: list[CueSnapLock] = field(default_factory=list)
    unbeatLocks: list[UnbeatLock] = field(default_factory=list)
    clampedBoundariesUs: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "keepLocks": [k.to_dict() for k in self.keepLocks],
            "freePins": [p.to_dict() for p in self.freePins],
            "cueSnaps": [c.to_dict() for c in self.cueSnaps],
            "unbeatLocks": [u.to_dict() for u in self.unbeatLocks],
        }
        if self.clampedBoundariesUs:
            out["clampedBoundariesUs"] = [int(x) for x in self.clampedBoundariesUs]
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | L3HardLocks | None) -> L3HardLocks:
        if d is None:
            return cls()
        if isinstance(d, L3HardLocks):
            return copy.deepcopy(d)
        return cls(
            keepLocks=[L3KeepLock.from_dict(k) for k in d.get("keepLocks", [])],
            freePins=[FreePinLock.from_dict(p) for p in d.get("freePins", [])],
            cueSnaps=[CueSnapLock.from_dict(c) for c in d.get("cueSnaps", [])],
            unbeatLocks=[UnbeatLock.from_dict(u) for u in d.get("unbeatLocks", [])],
            clampedBoundariesUs=[int(x) for x in d.get("clampedBoundariesUs", [])],
        )


@dataclass
class L3ObservationBeatMask:
    epochId: str
    q: int
    pAnchored: float
    dominantChannel: str = "transient_sharp"

    @property
    def realization(self) -> str:
        return "anchored" if float(self.pAnchored) >= 0.5 else "virtual"

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochId": str(self.epochId),
            "q": int(self.q),
            "pAnchored": float(self.pAnchored),
            "dominantChannel": str(self.dominantChannel),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | L3ObservationBeatMask) -> L3ObservationBeatMask:
        if isinstance(d, L3ObservationBeatMask):
            return copy.deepcopy(d)
        return cls(
            epochId=str(d["epochId"]),
            q=int(d["q"]),
            pAnchored=float(d["pAnchored"]),
            dominantChannel=str(d.get("dominantChannel", "transient_sharp")),
        )


@dataclass
class AltReadingSummary:
    label: str
    scopeUs: tuple[int, int]
    energyDelta: float
    signatureKey: str
    patch: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": str(self.label),
            "scopeUs": [int(self.scopeUs[0]), int(self.scopeUs[1])],
            "energyDelta": float(self.energyDelta),
            "signatureKey": str(self.signatureKey),
            "patch": copy.deepcopy(self.patch),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | AltReadingSummary) -> AltReadingSummary:
        if isinstance(d, AltReadingSummary):
            return copy.deepcopy(d)
        sc = d["scopeUs"]
        return cls(
            label=str(d["label"]),
            scopeUs=(int(sc[0]), int(sc[1])),
            energyDelta=float(d["energyDelta"]),
            signatureKey=str(d["signatureKey"]),
            patch=copy.deepcopy(d.get("patch", {})),
        )


@dataclass
class RhythmGrammarDocument:
    durationUs: int
    sampleRateHz: int = DEFAULT_SAMPLE_RATE
    l0Gauges: dict[str, L0EpochGauge] = field(default_factory=dict)
    l1Timeline: list[L1TimelineElement] = field(default_factory=list)
    l2MicroSpans: list[L2MicroSpan] = field(default_factory=list)
    l3HardLocks: L3HardLocks = field(default_factory=L3HardLocks)
    l3ObservationMasks: list[L3ObservationBeatMask] = field(default_factory=list)
    altReadings: list[AltReadingSummary] = field(default_factory=list)
    version: str = RHYTHM_GRAMMAR_IR_VERSION

    def gauge_for(self, epoch_id: str) -> L0EpochGauge:
        if epoch_id in self.l0Gauges:
            return self.l0Gauges[epoch_id]
        return L0EpochGauge(epochId=epoch_id)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": str(self.version),
            "durationUs": int(self.durationUs),
            "sampleRateHz": int(self.sampleRateHz),
            "l0Gauges": {k: v.to_dict() for k, v in self.l0Gauges.items()},
            "l1Timeline": [el.to_dict() for el in self.l1Timeline],
            "l2MicroSpans": [ms.to_dict() for ms in self.l2MicroSpans],
            "l3HardLocks": self.l3HardLocks.to_dict(),
        }
        if self.l3ObservationMasks:
            out["l3ObservationMasks"] = [m.to_dict() for m in self.l3ObservationMasks]
        if self.altReadings:
            out["altReadings"] = [a.to_dict() for a in self.altReadings]
        return out

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | RhythmGrammarDocument) -> RhythmGrammarDocument:
        if isinstance(d, RhythmGrammarDocument):
            return copy.deepcopy(d)
        if not isinstance(d, dict):
            raise IRValidationError("RhythmGrammarDocument root must be a dict")
        gauges_raw = d.get("l0Gauges", {})
        gauges = {str(k): L0EpochGauge.from_dict(v) for k, v in gauges_raw.items()}
        return cls(
            version=str(d.get("version", "")),
            durationUs=int(d["durationUs"]),
            sampleRateHz=int(d.get("sampleRateHz", DEFAULT_SAMPLE_RATE)),
            l0Gauges=gauges,
            l1Timeline=[_timeline_elem_from_dict(el) for el in d.get("l1Timeline", [])],
            l2MicroSpans=[L2MicroSpan.from_dict(ms) for ms in d.get("l2MicroSpans", [])],
            l3HardLocks=L3HardLocks.from_dict(d.get("l3HardLocks")),
            l3ObservationMasks=[L3ObservationBeatMask.from_dict(m) for m in d.get("l3ObservationMasks", [])],
            altReadings=[AltReadingSummary.from_dict(a) for a in d.get("altReadings", [])],
        )

    @classmethod
    def from_json(cls, raw: str) -> RhythmGrammarDocument:
        return cls.from_dict(json.loads(raw))


@dataclass
class ActiveKernelDoors:
    """Canonical HITL door projection (monotone Revision/EntityId counters stripped before numerical work)."""

    scopeUs: tuple[int, int]
    coarseBeats: list[dict[str, Any]] = field(default_factory=list)
    freePins: list[dict[str, Any]] = field(default_factory=list)
    cueSnaps: list[dict[str, Any]] = field(default_factory=list)
    unbeats: list[dict[str, Any]] = field(default_factory=list)
    clampedBoundaries: list[dict[str, Any]] = field(default_factory=list)
    keepLocks: list[L3KeepLock] = field(default_factory=list)
    breakRanges: list[tuple[int, int]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scopeUs": [int(self.scopeUs[0]), int(self.scopeUs[1])],
            "coarseBeats": [dict(x) for x in self.coarseBeats],
            "freePins": [dict(x) for x in self.freePins],
            "cueSnaps": [dict(x) for x in self.cueSnaps],
            "unbeats": [dict(x) for x in self.unbeats],
            "clampedBoundaries": [dict(x) for x in self.clampedBoundaries],
            "keepLocks": [k.to_dict() for k in self.keepLocks],
            "breakRanges": [[int(b0), int(b1)] for b0, b1 in self.breakRanges],
        }

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any] | ActiveKernelDoors | None,
        default_scope_us: tuple[int, int] = (0, 0),
    ) -> ActiveKernelDoors:
        if d is None:
            return cls(scopeUs=default_scope_us)
        if isinstance(d, ActiveKernelDoors):
            return copy.deepcopy(d)
        sc = d.get("scopeUs", default_scope_us)
        raw_breaks: list[tuple[int, int]] = []
        for br in d.get("breakRanges", []) or []:
            if isinstance(br, dict) and "startUs" in br and "endUs" in br:
                b0, b1 = int(br["startUs"]), int(br["endUs"])
            elif isinstance(br, (list, tuple)) and len(br) == 2:
                b0, b1 = int(br[0]), int(br[1])
            else:
                continue
            if b1 > b0:
                raw_breaks.append((b0, b1))
        raw_breaks.sort()
        return cls(
            scopeUs=(int(sc[0]), int(sc[1])),
            coarseBeats=[dict(x) for x in d.get("coarseBeats", [])],
            freePins=[dict(x) for x in d.get("freePins", [])],
            cueSnaps=[dict(x) for x in d.get("cueSnaps", [])],
            unbeats=[dict(x) for x in d.get("unbeats", [])],
            clampedBoundaries=[dict(x) for x in d.get("clampedBoundaries", [])],
            keepLocks=[L3KeepLock.from_dict(k) for k in d.get("keepLocks", [])],
            breakRanges=raw_breaks,
        )


@dataclass
class RenderedBeat:
    epochId: str
    q: int
    atUs: int
    sample: int
    holdUs: int
    downbeat: bool | None
    realization: str
    pAnchored: float
    dominantChannel: str
    kind: str
    isStandalone: bool = False
    pinnedBeatId: str | None = None
    lockKind: str = "none"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "epochId": self.epochId,
            "q": int(self.q),
            "atUs": int(self.atUs),
            "sample": int(self.sample),
            "holdUs": int(self.holdUs),
            "downbeat": self.downbeat,
            "realization": self.realization,
            "pAnchored": float(self.pAnchored),
            "dominantChannel": self.dominantChannel,
            "kind": self.kind,
            "isStandalone": bool(self.isStandalone),
        }
        if self.pinnedBeatId is not None:
            out["pinnedBeatId"] = self.pinnedBeatId
        if self.lockKind != "none":
            out["lockKind"] = self.lockKind
        return out


@dataclass
class RenderedMicroEvent:
    microSpanId: str
    epochId: str
    q: float
    qRational: Rational
    atUs: int
    sample: int
    kind: str
    division: int | None = None
    groupStep: int | None = None
    role: str | None = None
    accentWeight: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "microSpanId": self.microSpanId,
            "epochId": self.epochId,
            "q": float(self.q),
            "qRational": self.qRational.to_dict(),
            "atUs": int(self.atUs),
            "sample": int(self.sample),
            "kind": self.kind,
        }
        if self.division is not None:
            out["division"] = int(self.division)
        if self.groupStep is not None:
            out["groupStep"] = int(self.groupStep)
        if self.role is not None:
            out["role"] = str(self.role)
        if self.accentWeight is not None:
            out["accentWeight"] = float(self.accentWeight)
        return out


@dataclass
class RenderedGrammar:
    version: str
    durationUs: int
    sampleRateHz: int
    beats: list[RenderedBeat]
    microEvents: list[RenderedMicroEvent]
    breakRangesUs: list[tuple[int, int]]
    epochSummaries: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "durationUs": int(self.durationUs),
            "sampleRateHz": int(self.sampleRateHz),
            "beats": [b.to_dict() for b in self.beats],
            "microEvents": [m.to_dict() for m in self.microEvents],
            "breakRangesUs": [[int(a), int(b)] for a, b in self.breakRangesUs],
            "epochSummaries": self.epochSummaries,
        }


@dataclass
class SmoothRenderedGrammar:
    """Float64 seconds rendering used by the L3 objective and differentiable curve polish."""

    beats_s: Any
    beat_holds_s: Any
    beat_has_hold: list[bool]
    beat_epoch_ids: list[str]
    beat_qs: list[int]
    beat_is_standalone: list[bool]
    beat_non_head_in_grouping: list[bool]
    effective_periods_s: Any
    period_midpoints_s: Any
    period_epoch_breaks: list[int]
    micro_events_s: Any
    micro_roles: list[str]
    break_ranges_s: list[tuple[float, float]]
    quad_rhos: Any
    pchip_slope_log_ratios: Any
    swing_ratios: Any
    micro_override_rel_deltas: list[float]
    micro_weights: Any = None


def shift_ir(
    doc_or_dict: RhythmGrammarDocument | dict[str, Any],
    delta_us: int,
) -> RhythmGrammarDocument | dict[str, Any]:
    """Apply uniform integer global shift T_delta (P8 invariance helper; preserves subUsOffset & pinned slopes)."""
    is_raw_dict = isinstance(doc_or_dict, dict)
    doc = RhythmGrammarDocument.from_dict(doc_or_dict)
    d = int(delta_us)

    doc.durationUs = max(1, int(doc.durationUs) + d)
    for el in doc.l1Timeline:
        if isinstance(el, L1PulseEpoch):
            el.rangeUs = (el.rangeUs[0] + d, el.rangeUs[1] + d)
            for kf in el.keyframes:
                kf.atUs = int(kf.atUs) + d
        elif isinstance(el, L1BreakSpan):
            el.rangeUs = (el.rangeUs[0] + d, el.rangeUs[1] + d)
        elif isinstance(el, L1StandaloneBeat):
            el.atUs = int(el.atUs) + d

    for ms in doc.l2MicroSpans:
        if ms.clipRangeUs is not None:
            ms.clipRangeUs = (ms.clipRangeUs[0] + d, ms.clipRangeUs[1] + d)

    for kl in doc.l3HardLocks.keepLocks:
        kl.rangeUs = (kl.rangeUs[0] + d, kl.rangeUs[1] + d)
        if kl.expectedBeatTimesUs is not None:
            kl.expectedBeatTimesUs = tuple(t + d for t in kl.expectedBeatTimesUs)
        if kl.expectedMicroTimesUs is not None:
            kl.expectedMicroTimesUs = tuple((t + d, k) for t, k in kl.expectedMicroTimesUs)

    for fp in doc.l3HardLocks.freePins:
        fp.atUs = int(fp.atUs) + d
    for cs in doc.l3HardLocks.cueSnaps:
        cs.atUs = int(cs.atUs) + d
    for ub in doc.l3HardLocks.unbeatLocks:
        ub.atUs = int(ub.atUs) + d
    doc.l3HardLocks.clampedBoundariesUs = [t + d for t in doc.l3HardLocks.clampedBoundariesUs]
    for ar in doc.altReadings:
        ar.scopeUs = (ar.scopeUs[0] + d, ar.scopeUs[1] + d)

    return doc.to_dict() if is_raw_dict else doc
