# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Rhythm-Grammar IR v1 core constants, Rational coordinates, and L0-L2 schema dataclasses."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import math
import re
from typing import Any, Literal, Union

import numpy as np

RHYTHM_GRAMMAR_IR_VERSION = "rhythm-grammar-ir.v1"
DEFAULT_SAMPLE_RATE = 44100

# Unfolded physiological beat period support [180, 2600] ms ([333.3, 23.1] BPM)
MIN_UNFOLDED_PERIOD_US = 180_000
MAX_UNFOLDED_PERIOD_US = 2_600_000

VALID_REGIMES = {"auto", "free"}
VALID_INTERPS = {"linear", "quad_ramp", "pchip"}
VALID_JUNCTIONS = {"song_start", "continuous", "fermata", "phase_reset", "post_break"}
VALID_LOCK_KINDS = {"none", "free_pin", "cue_snap", "keep_boundary", "keep_interior"}
VALID_STAGES = {"harness_verified", "human_accepted"}
VALID_VERIFIED_LAYERS = {"beats", "micro"}
VALID_VALIDITIES = {"valid", "shifted", "contested"}
VALID_STEP_ROLES = {"heavy", "secondary", "pickup"}
_ROLE_PRIORITY: dict[str | None, int] = {"heavy": 3, "secondary": 2, "pickup": 1, None: 0}


class IRValidationError(ValueError):
    """Raised when a RhythmGrammarDocument violates schema or P1-P8 / G10 invariants."""


def _normalize_label_field(val: Any, field_name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise IRValidationError(f"{field_name} must be a string or null, got {val!r}")
    s = val.strip()
    return s if s else ""


def _is_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float, np.number)) and not isinstance(v, bool) and math.isfinite(float(v))


def _floor_half_up(x: float) -> int:
    """Exact shift-invariant rounding floor(x + 0.5) (avoids round-half-to-even parity flips on P8 shifts)."""
    return int(math.floor(float(x) + 0.5))


def us_to_sample(t_us: int | float, sr: int = DEFAULT_SAMPLE_RATE) -> int:
    """Single-round integer microsecond -> sample index conversion (P6/P8)."""
    return _floor_half_up(float(t_us) * float(sr) / 1_000_000.0)


_SPLIT_SUFFIX_RE = re.compile(r"(?:_(?:pre|post|kp|L|R|brk|u|s|sm\d+))?_[0-9a-f]{8,12}$")


def _bounded_split_id(orig_id: str, role: str, lo: int, hi: int, salt: str = "") -> str:
    """Deterministic, counter-free (C4-pure) coordinate-hash ID strictly <= 32 chars."""
    stem = _SPLIT_SUFFIX_RE.sub("", str(orig_id))
    for marker in ("_post_keep_", "_pre_keep_", "_keep_", "_post_", "_pre_"):
        idx = stem.find(marker)
        if idx > 0:
            stem = stem[:idx]
    role_clean = re.sub(r"[^a-zA-Z0-9]", "", str(role))[:4] or "s"
    max_stem = max(1, 32 - len(role_clean) - 12)
    stem_clean = re.sub(r"[^a-zA-Z0-9_]", "", stem)[:max_stem] or "el"
    digest = hashlib.sha256(f"{orig_id}|{role_clean}|{int(lo)}|{int(hi)}|{salt}".encode("utf-8")).hexdigest()[:10]
    return f"{stem_clean}_{role_clean}_{digest}"


def _bounded_micro_id(
    epoch_id: str,
    ms_id: str,
    q_start: Rational,
    q_end: Rational,
    divs: list[int],
    salt: str = "",
) -> str:
    """Deterministic, counter-free (C4-pure) micro-span ID strictly <= 32 chars."""
    sig = f"{epoch_id}|{ms_id}|{q_start.num}/{q_start.den}|{q_end.num}/{q_end.den}|{tuple(divs)}|{salt}"
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
    return f"ms_{digest}"


@dataclass(frozen=True)
class Rational:
    """Normalized rational num/den with den >= 1."""

    num: int
    den: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.num, Rational) or isinstance(self.den, Rational):
            rn = self.num if isinstance(self.num, Rational) else Rational(int(self.num), 1)
            rd = self.den if isinstance(self.den, Rational) else Rational(int(self.den), 1)
            if rd.num == 0:
                raise IRValidationError("Rational denominator must be non-zero")
            n = int(rn.num * rd.den)
            d = int(rn.den * rd.num)
        else:
            if not _is_int(self.num) or not _is_int(self.den):
                raise IRValidationError(f"Rational requires integer num/den, got ({self.num!r}, {self.den!r})")
            n = int(self.num)
            d = int(self.den)
        if d == 0:
            raise IRValidationError("Rational denominator must be non-zero")
        if d < 0:
            n = -n
            d = -d
        g = math.gcd(abs(n), d)
        object.__setattr__(self, "num", n // g)
        object.__setattr__(self, "den", d // g)

    def to_float(self) -> float:
        return float(self.num) / float(self.den)

    def is_integer(self) -> bool:
        return self.den == 1

    def __int__(self) -> int:
        return int(self.num // self.den)

    def __add__(self, other: Rational | int) -> Rational:
        o = Rational.coerce(other)
        return Rational(self.num * o.den + o.num * self.den, self.den * o.den)

    def __sub__(self, other: Rational | int) -> Rational:
        o = Rational.coerce(other)
        return Rational(self.num * o.den - o.num * self.den, self.den * o.den)

    def __mul__(self, other: Rational | int) -> Rational:
        o = Rational.coerce(other)
        return Rational(self.num * o.num, self.den * o.den)

    def __rmul__(self, other: Rational | int) -> Rational:
        return self.__mul__(other)

    def __truediv__(self, other: Rational | int) -> Rational:
        o = Rational.coerce(other)
        if o.num == 0:
            raise ZeroDivisionError("Division by zero Rational")
        return Rational(self.num * o.den, self.den * o.num)

    def __lt__(self, other: Rational | int | float) -> bool:
        if isinstance(other, float):
            return self.to_float() < other
        o = Rational.coerce(other)
        return self.num * o.den < o.num * self.den

    def __le__(self, other: Rational | int | float) -> bool:
        if isinstance(other, float):
            return self.to_float() <= other
        o = Rational.coerce(other)
        return self.num * o.den <= o.num * self.den

    def __gt__(self, other: Rational | int | float) -> bool:
        if isinstance(other, float):
            return self.to_float() > other
        o = Rational.coerce(other)
        return self.num * o.den > o.num * self.den

    def __ge__(self, other: Rational | int | float) -> bool:
        if isinstance(other, float):
            return self.to_float() >= other
        o = Rational.coerce(other)
        return self.num * o.den >= o.num * self.den

    def to_dict(self) -> dict[str, int]:
        return {"num": self.num, "den": self.den}

    @classmethod
    def coerce(cls, val: Any) -> Rational:
        if isinstance(val, Rational):
            return val
        if _is_int(val):
            return cls(int(val), 1)
        if isinstance(val, Fraction):
            return cls(int(val.numerator), int(val.denominator))
        if isinstance(val, float) and math.isfinite(val):
            fr = Fraction(val).limit_denominator(4096)
            return cls(int(fr.numerator), int(fr.denominator))
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return cls(int(val[0]), int(val[1]))
        if isinstance(val, dict) and "num" in val and "den" in val:
            return cls(int(val["num"]), int(val["den"]))
        if isinstance(val, str) and "/" in val:
            p, q = val.split("/", 1)
            return cls(int(p.strip()), int(q.strip()))
        if isinstance(val, str):
            return cls(int(val.strip()), 1)
        raise IRValidationError(f"Cannot coerce {val!r} to Rational")


@dataclass(frozen=True)
class MeterSpec:
    numerator: int
    denominator: int

    def to_dict(self) -> dict[str, int]:
        return {"numerator": int(self.numerator), "denominator": int(self.denominator)}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | MeterSpec | None) -> MeterSpec | None:
        if d is None or isinstance(d, MeterSpec):
            return d
        return cls(numerator=int(d["numerator"]), denominator=int(d["denominator"]))


@dataclass
class L0EpochGauge:
    epochId: str
    scaleNum: int = 1
    scaleDen: int = 1
    phaseOffset: Rational = field(default_factory=lambda: Rational(0, 1))
    meter: MeterSpec | None = None
    downbeatModQ: int | None = None

    def __post_init__(self) -> None:
        self.phaseOffset = Rational.coerce(self.phaseOffset)
        self.meter = MeterSpec.from_dict(self.meter)

    @property
    def scale_ratio(self) -> Rational:
        return Rational(int(self.scaleNum), int(self.scaleDen))

    @property
    def scale_float(self) -> float:
        return float(self.scaleNum) / float(self.scaleDen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochId": self.epochId,
            "scaleNum": int(self.scaleNum),
            "scaleDen": int(self.scaleDen),
            "phaseOffset": self.phaseOffset.to_dict(),
            "meter": self.meter.to_dict() if self.meter is not None else None,
            "downbeatModQ": int(self.downbeatModQ) if self.downbeatModQ is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | L0EpochGauge) -> L0EpochGauge:
        if isinstance(d, L0EpochGauge):
            return copy.deepcopy(d)
        return cls(
            epochId=str(d["epochId"]),
            scaleNum=int(d.get("scaleNum", 1)),
            scaleDen=int(d.get("scaleDen", 1)),
            phaseOffset=Rational.coerce(d.get("phaseOffset", {"num": 0, "den": 1})),
            meter=MeterSpec.from_dict(d.get("meter")),
            downbeatModQ=int(d["downbeatModQ"]) if d.get("downbeatModQ") is not None else None,
        )


@dataclass
class L1BeatKeyframe:
    qRef: int
    atUs: int
    holdUs: int = 0
    interpToNext: str = "linear"
    rampSkew: float = 0.0
    subUsOffset: float = 0.0
    pinnedRightSlopeUsPerBeat: float | None = None
    pinnedNextLeftSlopeUsPerBeat: float | None = None
    pinnedBeatId: str | None = None
    lockKind: str = "none"
    downbeat: bool | None = None
    _invalid_delta_us: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "qRef": int(self.qRef),
            "atUs": int(self.atUs),
            "holdUs": int(self.holdUs),
            "interpToNext": str(self.interpToNext),
            "rampSkew": float(self.rampSkew),
        }
        if abs(float(self.subUsOffset)) > 0.0:
            out["subUsOffset"] = float(self.subUsOffset)
        if self.pinnedRightSlopeUsPerBeat is not None:
            out["pinnedRightSlopeUsPerBeat"] = float(self.pinnedRightSlopeUsPerBeat)
        if self.pinnedNextLeftSlopeUsPerBeat is not None:
            out["pinnedNextLeftSlopeUsPerBeat"] = float(self.pinnedNextLeftSlopeUsPerBeat)
        if self.pinnedBeatId is not None:
            out["pinnedBeatId"] = str(self.pinnedBeatId)
        if self.lockKind != "none":
            out["lockKind"] = str(self.lockKind)
        if self.downbeat is not None:
            out["downbeat"] = bool(self.downbeat)
        if self._invalid_delta_us is not None:
            out["deltaUs"] = self._invalid_delta_us
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | L1BeatKeyframe) -> L1BeatKeyframe:
        if isinstance(d, L1BeatKeyframe):
            return copy.deepcopy(d)
        q_val = d["qRef"] if "qRef" in d else d["q"]
        right_slope = d.get("pinnedRightSlopeUsPerBeat")
        if right_slope is None:
            right_slope = d.get("pinnedStartSlope")
        left_slope = d.get("pinnedNextLeftSlopeUsPerBeat")
        if left_slope is None:
            left_slope = d.get("pinnedEndSlope")
        return cls(
            qRef=int(q_val),
            atUs=int(d["atUs"]),
            holdUs=int(d.get("holdUs", 0)),
            interpToNext=str(d.get("interpToNext", "linear")),
            rampSkew=float(d.get("rampSkew", 0.0)),
            subUsOffset=float(d.get("subUsOffset", 0.0)),
            pinnedRightSlopeUsPerBeat=float(right_slope) if right_slope is not None else None,
            pinnedNextLeftSlopeUsPerBeat=float(left_slope) if left_slope is not None else None,
            pinnedBeatId=str(d["pinnedBeatId"]) if d.get("pinnedBeatId") is not None else None,
            lockKind=str(d.get("lockKind", "none")),
            downbeat=d.get("downbeat"),
            _invalid_delta_us=d.get("deltaUs"),
        )


@dataclass
class EpochBoundaryBridgeSpan:
    """Optional 1-qRef-unit boundary spline preserving curved mid-beat subdivisions across splits."""

    dyUs: float
    interp: str = "linear"
    rampSkew: float = 0.0
    startSlopeUsPerBeat: float | None = None
    endSlopeUsPerBeat: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "dyUs": float(self.dyUs),
            "interp": str(self.interp),
        }
        if abs(float(self.rampSkew)) > 0.0:
            out["rampSkew"] = float(self.rampSkew)
        if self.startSlopeUsPerBeat is not None:
            out["startSlopeUsPerBeat"] = float(self.startSlopeUsPerBeat)
        if self.endSlopeUsPerBeat is not None:
            out["endSlopeUsPerBeat"] = float(self.endSlopeUsPerBeat)
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | EpochBoundaryBridgeSpan | None) -> EpochBoundaryBridgeSpan | None:
        if d is None:
            return None
        if isinstance(d, EpochBoundaryBridgeSpan):
            return copy.deepcopy(d)
        if not isinstance(d, dict):
            raise IRValidationError(f"EpochBoundaryBridgeSpan must be dict or null, got {d!r}")
        s0 = d.get("startSlopeUsPerBeat")
        s1 = d.get("endSlopeUsPerBeat")
        return cls(
            dyUs=float(d["dyUs"]),
            interp=str(d.get("interp", "linear")),
            rampSkew=float(d.get("rampSkew", 0.0)),
            startSlopeUsPerBeat=float(s0) if s0 is not None else None,
            endSlopeUsPerBeat=float(s1) if s1 is not None else None,
        )


@dataclass
class L1PulseEpoch:
    id: str
    rangeUs: tuple[int, int]
    keyframes: list[L1BeatKeyframe]
    regime: str = "auto"
    junctionFromPrev: str = "song_start"
    tailBeatSpanUs: int | None = None
    headBeatSpanUs: int | None = None
    headBridgeSpan: EpochBoundaryBridgeSpan | None = None
    tailBridgeSpan: EpochBoundaryBridgeSpan | None = None
    lockedByKeepSpanId: str | None = None
    label: str | None = None
    kind: Literal["pulse_epoch"] = "pulse_epoch"
    _invalid_beat_overrides: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.rangeUs = (int(self.rangeUs[0]), int(self.rangeUs[1]))
        self.keyframes = [L1BeatKeyframe.from_dict(kf) for kf in self.keyframes]
        self.headBridgeSpan = EpochBoundaryBridgeSpan.from_dict(self.headBridgeSpan)
        self.tailBridgeSpan = EpochBoundaryBridgeSpan.from_dict(self.tailBridgeSpan)
        self.label = _normalize_label_field(self.label, f"pulse_epoch '{self.id}'.label")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": "pulse_epoch",
            "id": str(self.id),
            "rangeUs": [int(self.rangeUs[0]), int(self.rangeUs[1])],
            "regime": str(self.regime),
            "junctionFromPrev": str(self.junctionFromPrev),
            "keyframes": [kf.to_dict() for kf in self.keyframes],
            "tailBeatSpanUs": int(self.tailBeatSpanUs) if self.tailBeatSpanUs is not None else None,
        }
        if self.headBeatSpanUs is not None:
            out["headBeatSpanUs"] = int(self.headBeatSpanUs)
        if self.headBridgeSpan is not None:
            out["headBridgeSpan"] = self.headBridgeSpan.to_dict()
        if self.tailBridgeSpan is not None:
            out["tailBridgeSpan"] = self.tailBridgeSpan.to_dict()
        if self.lockedByKeepSpanId is not None:
            out["lockedByKeepSpanId"] = str(self.lockedByKeepSpanId)
        if self.label is not None:
            out["label"] = str(self.label)
        if self._invalid_beat_overrides is not None:
            out["beatOverrides"] = self._invalid_beat_overrides
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | L1PulseEpoch) -> L1PulseEpoch:
        if isinstance(d, L1PulseEpoch):
            return copy.deepcopy(d)
        r = d["rangeUs"]
        return cls(
            id=str(d["id"]),
            rangeUs=(int(r[0]), int(r[1])),
            regime=str(d.get("regime", "auto")),
            junctionFromPrev=str(d.get("junctionFromPrev", "song_start")),
            keyframes=[L1BeatKeyframe.from_dict(k) for k in d.get("keyframes", [])],
            tailBeatSpanUs=int(d["tailBeatSpanUs"]) if d.get("tailBeatSpanUs") is not None else None,
            headBeatSpanUs=int(d["headBeatSpanUs"]) if d.get("headBeatSpanUs") is not None else None,
            headBridgeSpan=EpochBoundaryBridgeSpan.from_dict(d.get("headBridgeSpan")),
            tailBridgeSpan=EpochBoundaryBridgeSpan.from_dict(d.get("tailBridgeSpan")),
            lockedByKeepSpanId=str(d["lockedByKeepSpanId"]) if d.get("lockedByKeepSpanId") is not None else None,
            label=_normalize_label_field(d.get("label"), f"pulse_epoch '{d.get('id')}'.label"),
            _invalid_beat_overrides=d.get("beatOverrides"),
        )


@dataclass
class L1BreakSpan:
    id: str
    rangeUs: tuple[int, int]
    lockedByKeepSpanId: str | None = None
    label: str | None = None
    kind: Literal["break_span"] = "break_span"

    def __post_init__(self) -> None:
        self.rangeUs = (int(self.rangeUs[0]), int(self.rangeUs[1]))
        self.label = _normalize_label_field(self.label, f"break_span '{self.id}'.label")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": "break_span",
            "id": str(self.id),
            "rangeUs": [int(self.rangeUs[0]), int(self.rangeUs[1])],
        }
        if self.lockedByKeepSpanId is not None:
            out["lockedByKeepSpanId"] = str(self.lockedByKeepSpanId)
        if self.label is not None:
            out["label"] = str(self.label)
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | L1BreakSpan) -> L1BreakSpan:
        if isinstance(d, L1BreakSpan):
            return copy.deepcopy(d)
        r = d["rangeUs"]
        return cls(
            id=str(d["id"]),
            rangeUs=(int(r[0]), int(r[1])),
            lockedByKeepSpanId=str(d["lockedByKeepSpanId"]) if d.get("lockedByKeepSpanId") is not None else None,
            label=_normalize_label_field(d.get("label"), f"break_span '{d.get('id')}'.label"),
        )


@dataclass
class L1StandaloneBeat:
    id: str
    atUs: int
    holdUs: int = 0
    downbeat: bool | None = None
    pinnedBeatId: str | None = None
    lockKind: str = "none"
    lockedByKeepSpanId: str | None = None
    kind: Literal["standalone_beat"] = "standalone_beat"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": "standalone_beat",
            "id": str(self.id),
            "atUs": int(self.atUs),
            "holdUs": int(self.holdUs),
            "downbeat": self.downbeat,
        }
        if self.pinnedBeatId is not None:
            out["pinnedBeatId"] = str(self.pinnedBeatId)
        if self.lockKind != "none":
            out["lockKind"] = str(self.lockKind)
        if self.lockedByKeepSpanId is not None:
            out["lockedByKeepSpanId"] = str(self.lockedByKeepSpanId)
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | L1StandaloneBeat) -> L1StandaloneBeat:
        if isinstance(d, L1StandaloneBeat):
            return copy.deepcopy(d)
        return cls(
            id=str(d["id"]),
            atUs=int(d["atUs"]),
            holdUs=int(d.get("holdUs", 0)),
            downbeat=d.get("downbeat"),
            pinnedBeatId=str(d["pinnedBeatId"]) if d.get("pinnedBeatId") is not None else None,
            lockKind=str(d.get("lockKind", "none")),
            lockedByKeepSpanId=str(d["lockedByKeepSpanId"]) if d.get("lockedByKeepSpanId") is not None else None,
        )


L1TimelineElement = Union[L1PulseEpoch, L1BreakSpan, L1StandaloneBeat]


def _timeline_elem_from_dict(d: dict[str, Any] | L1TimelineElement) -> L1TimelineElement:
    if isinstance(d, (L1PulseEpoch, L1BreakSpan, L1StandaloneBeat)):
        return copy.deepcopy(d)
    kind = d.get("kind")
    if kind == "pulse_epoch":
        return L1PulseEpoch.from_dict(d)
    if kind == "break_span":
        return L1BreakSpan.from_dict(d)
    if kind == "standalone_beat":
        return L1StandaloneBeat.from_dict(d)
    raise IRValidationError(f"Unknown L1TimelineElement kind: {kind!r}")


@dataclass
class SwingSpec:
    gridDiv: int = 1
    ratio: float = 0.50

    def to_dict(self) -> dict[str, Any]:
        return {"gridDiv": int(self.gridDiv), "ratio": float(self.ratio)}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | SwingSpec | None) -> SwingSpec | None:
        if d is None:
            return None
        if isinstance(d, SwingSpec):
            return copy.deepcopy(d)
        if "gridDiv" in d:
            gd = int(d["gridDiv"])
        elif d.get("grid") == "1/2":
            gd = 1
        elif d.get("grid") == "1/4":
            gd = 2
        else:
            gd = int(d.get("grid", 0))
        return cls(gridDiv=gd, ratio=float(d["ratio"]))


@dataclass
class GroupingSpec:
    baseDivision: int
    steps: list[int]
    emitSubdivisions: bool = False
    activeStepMask: list[bool] | None = None
    stepRoles: list[str] | None = None
    stepWeights: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "baseDivision": int(self.baseDivision),
            "steps": [int(s) for s in self.steps],
            "emitSubdivisions": bool(self.emitSubdivisions),
        }
        if self.activeStepMask is not None:
            out["activeStepMask"] = [bool(b) for b in self.activeStepMask]
        if self.stepRoles is not None:
            out["stepRoles"] = [str(r) for r in self.stepRoles]
        if self.stepWeights is not None:
            out["stepWeights"] = [float(w) for w in self.stepWeights]
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | GroupingSpec | None) -> GroupingSpec | None:
        if d is None:
            return None
        if isinstance(d, GroupingSpec):
            return copy.deepcopy(d)
        mask = d.get("activeStepMask")
        roles_raw = d.get("stepRoles")
        weights_raw = d.get("stepWeights")
        if roles_raw is not None and not isinstance(roles_raw, (list, tuple)):
            raise IRValidationError(f"GroupingSpec.stepRoles must be a list or null, got {roles_raw!r}")
        if weights_raw is not None and not isinstance(weights_raw, (list, tuple)):
            raise IRValidationError(f"GroupingSpec.stepWeights must be a list or null, got {weights_raw!r}")
        roles: list[str] | None = None
        if roles_raw is not None:
            roles = []
            for r in roles_raw:
                if not isinstance(r, str):
                    raise IRValidationError(f"GroupingSpec.stepRoles elements must be strings, got {r!r}")
                roles.append(r)
        weights: list[float] | None = None
        if weights_raw is not None:
            weights = []
            for w in weights_raw:
                if isinstance(w, bool) or not isinstance(w, (int, float, np.number)):
                    raise IRValidationError(f"GroupingSpec.stepWeights elements must be numbers, got {w!r}")
                weights.append(float(w))
        return cls(
            baseDivision=int(d.get("baseDivision", d.get("cellDiv", 2))),
            steps=[int(s) for s in d.get("steps", d.get("pattern", []))],
            emitSubdivisions=bool(d.get("emitSubdivisions", not d.get("suppressBackgroundSub", True))),
            activeStepMask=[bool(b) for b in mask] if mask is not None else None,
            stepRoles=roles,
            stepWeights=weights,
        )


def _coerce_span_beats(val: Any) -> int | Rational:
    if _is_int(val):
        return int(val)
    if isinstance(val, Rational):
        return int(val.num) if val.den == 1 else val
    if isinstance(val, dict) and "num" in val and "den" in val:
        r = Rational(int(val["num"]), int(val["den"]))
        return int(r.num) if r.den == 1 else r
    if isinstance(val, (list, tuple)) and len(val) == 2:
        r = Rational(int(val[0]), int(val[1]))
        return int(r.num) if r.den == 1 else r
    if isinstance(val, Fraction):
        r = Rational(int(val.numerator), int(val.denominator))
        return int(r.num) if r.den == 1 else r
    raise IRValidationError(f"SpanTupletSpec.spanBeats must be int or Rational, got {val!r}")


def _format_tuplet_kind(count: int, span_beats: int | Rational) -> str:
    sr = span_beats if isinstance(span_beats, Rational) else Rational(int(span_beats), 1)
    if sr.den == 1:
        return f"tuplet_{int(count)}_{sr.num}"
    return f"tuplet_{int(count)}_{sr.num}_{sr.den}"


@dataclass
class SpanTupletSpec:
    """Cross-beat or sub-beat tuplet placing `count` equal divisions across `spanBeats` beats."""

    spanBeats: int | Rational
    count: int

    def __post_init__(self) -> None:
        self.spanBeats = _coerce_span_beats(self.spanBeats)
        if not _is_int(self.count):
            raise IRValidationError(f"SpanTupletSpec.count must be int, got {self.count!r}")
        self.count = int(self.count)

    @property
    def span_beats_rational(self) -> Rational:
        return self.spanBeats if isinstance(self.spanBeats, Rational) else Rational(int(self.spanBeats), 1)

    def to_dict(self) -> dict[str, Any]:
        sb = self.spanBeats.to_dict() if isinstance(self.spanBeats, Rational) else int(self.spanBeats)
        return {"spanBeats": sb, "count": int(self.count)}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | SpanTupletSpec) -> SpanTupletSpec:
        if isinstance(d, SpanTupletSpec):
            return copy.deepcopy(d)
        return cls(spanBeats=_coerce_span_beats(d["spanBeats"]), count=int(d["count"]))


@dataclass
class MicroOverride:
    qOffset: Rational
    deltaUs: int

    def __post_init__(self) -> None:
        self.qOffset = Rational.coerce(self.qOffset)
        self.deltaUs = int(self.deltaUs)

    def to_dict(self) -> dict[str, Any]:
        return {"qOffset": self.qOffset.to_dict(), "deltaUs": int(self.deltaUs)}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | MicroOverride) -> MicroOverride:
        if isinstance(d, MicroOverride):
            return copy.deepcopy(d)
        return cls(qOffset=Rational.coerce(d["qOffset"]), deltaUs=int(d["deltaUs"]))


@dataclass
class L2MicroSpan:
    id: str
    epochId: str
    qStart: Rational
    qEnd: Rational
    divisions: list[int] = field(default_factory=lambda: [1])
    swing: SwingSpec | None = None
    grouping: GroupingSpec | None = None
    spanTuplets: list[SpanTupletSpec] = field(default_factory=list)
    microOverrides: list[MicroOverride] = field(default_factory=list)
    clipRangeUs: tuple[int, int] | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        self.qStart = Rational.coerce(self.qStart)
        self.qEnd = Rational.coerce(self.qEnd)
        self.divisions = [int(d) for d in self.divisions]
        self.swing = SwingSpec.from_dict(self.swing)
        self.grouping = GroupingSpec.from_dict(self.grouping)
        self.spanTuplets = [SpanTupletSpec.from_dict(t) for t in self.spanTuplets]
        self.microOverrides = [MicroOverride.from_dict(o) for o in self.microOverrides]
        if self.clipRangeUs is not None:
            self.clipRangeUs = (int(self.clipRangeUs[0]), int(self.clipRangeUs[1]))
        self.label = _normalize_label_field(self.label, f"l2MicroSpan '{self.id}'.label")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": str(self.id),
            "epochId": str(self.epochId),
            "qStart": self.qStart.to_dict(),
            "qEnd": self.qEnd.to_dict(),
            "divisions": [int(d) for d in self.divisions],
            "swing": self.swing.to_dict() if self.swing is not None else None,
            "grouping": self.grouping.to_dict() if self.grouping is not None else None,
            "spanTuplets": [t.to_dict() for t in self.spanTuplets],
            "microOverrides": [o.to_dict() for o in self.microOverrides],
        }
        if self.clipRangeUs is not None:
            out["clipRangeUs"] = [int(self.clipRangeUs[0]), int(self.clipRangeUs[1])]
        if self.label is not None:
            out["label"] = str(self.label)
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any] | L2MicroSpan) -> L2MicroSpan:
        if isinstance(d, L2MicroSpan):
            return copy.deepcopy(d)
        cr = d.get("clipRangeUs")
        return cls(
            id=str(d["id"]),
            epochId=str(d["epochId"]),
            qStart=Rational.coerce(d["qStart"]),
            qEnd=Rational.coerce(d["qEnd"]),
            divisions=[int(x) for x in d.get("divisions", [1])],
            swing=SwingSpec.from_dict(d.get("swing")),
            grouping=GroupingSpec.from_dict(d.get("grouping")),
            spanTuplets=[SpanTupletSpec.from_dict(t) for t in d.get("spanTuplets", [])],
            microOverrides=[MicroOverride.from_dict(o) for o in d.get("microOverrides", [])],
            clipRangeUs=(int(cr[0]), int(cr[1])) if cr is not None else None,
            label=_normalize_label_field(d.get("label"), f"l2MicroSpan '{d.get('id')}'.label"),
        )
