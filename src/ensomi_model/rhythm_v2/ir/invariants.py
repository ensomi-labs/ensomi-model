# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""G10 absolute invariant verifier (0 us Keep, FreePin, CueSnap, Unbeat, and P8 global shift invariance)."""

from __future__ import annotations

from typing import Any

from .serialization import (
    CueSnapLock,
    FreePinLock,
    L3HardLocks,
    RenderedGrammar,
    RhythmGrammarDocument,
    shift_ir,
)
from .validate import _validate_ir_with_render


def _check_keep_lock_invariants(
    b_doc: RhythmGrammarDocument,
    b_rend: RenderedGrammar,
    a_rend: RenderedGrammar,
    violations: list[dict[str, Any]],
) -> None:
    for idx, kl in enumerate(b_doc.l3HardLocks.keepLocks):
        if kl.validity != "valid":
            continue
        lo, hi = kl.rangeUs
        layers = set(kl.verifiedLayers)

        if "beats" in layers:
            b_beats = [(b.atUs, b.downbeat) for b in b_rend.beats if lo <= b.atUs <= hi]
            a_beats = [(b.atUs, b.downbeat) for b in a_rend.beats if lo <= b.atUs <= hi]
            if b_beats != a_beats:
                max_diff = (
                    max((abs(x[0] - y[0]) for x, y in zip(b_beats, a_beats)), default=0)
                    if len(b_beats) == len(a_beats)
                    else -1
                )
                violations.append(
                    {
                        "kind": "keep_beats_violation",
                        "keepId": kl.id,
                        "spanIndex": idx,
                        "rangeUs": [lo, hi],
                        "beforeCount": len(b_beats),
                        "afterCount": len(a_beats),
                        "maxDiffUs": max_diff,
                    }
                )

        if "micro" in layers:
            b_micro = [(m.atUs, m.kind) for m in b_rend.microEvents if lo <= m.atUs <= hi]
            a_micro = [(m.atUs, m.kind) for m in a_rend.microEvents if lo <= m.atUs <= hi]
            if b_micro != a_micro:
                max_mdiff = (
                    max((abs(x[0] - y[0]) for x, y in zip(b_micro, a_micro)), default=0)
                    if len(b_micro) == len(a_micro)
                    else -1
                )
                violations.append(
                    {
                        "kind": "keep_micro_violation",
                        "keepId": kl.id,
                        "spanIndex": idx,
                        "rangeUs": [lo, hi],
                        "beforeCount": len(b_micro),
                        "afterCount": len(a_micro),
                        "maxDiffUs": max_mdiff,
                    }
                )


def _check_point_and_unbeat_invariants(
    b_doc: RhythmGrammarDocument,
    a_doc: RhythmGrammarDocument,
    a_rend: RenderedGrammar,
    t_locks: L3HardLocks | None,
    violations: list[dict[str, Any]],
) -> None:
    a_by_pin = {b.pinnedBeatId: b.atUs for b in a_rend.beats if b.pinnedBeatId is not None}
    a_beat_times = {b.atUs for b in a_rend.beats}

    req_fps: dict[str, FreePinLock] = {fp.beatId: fp for fp in b_doc.l3HardLocks.freePins}
    for fp in a_doc.l3HardLocks.freePins:
        req_fps[fp.beatId] = fp
    if t_locks is not None:
        req_fps = {fp.beatId: fp for fp in t_locks.freePins}

    for fp in req_fps.values():
        got_t = a_by_pin.get(fp.beatId)
        if got_t is None:
            if fp.atUs not in a_beat_times:
                violations.append({"kind": "free_pin_missing", "beatId": fp.beatId, "expectedAtUs": fp.atUs})
        elif got_t != fp.atUs:
            violations.append(
                {
                    "kind": "free_pin_drift",
                    "beatId": fp.beatId,
                    "expectedAtUs": fp.atUs,
                    "gotAtUs": got_t,
                    "diffUs": abs(got_t - fp.atUs),
                }
            )

    req_css: dict[str, CueSnapLock] = {cs.beatId: cs for cs in b_doc.l3HardLocks.cueSnaps}
    for cs in a_doc.l3HardLocks.cueSnaps:
        req_css[cs.beatId] = cs
    if t_locks is not None:
        req_css = {cs.beatId: cs for cs in t_locks.cueSnaps}

    for cs in req_css.values():
        got_t = a_by_pin.get(cs.beatId)
        if got_t is None:
            if cs.atUs not in a_beat_times:
                violations.append({"kind": "cue_snap_missing", "beatId": cs.beatId, "expectedAtUs": cs.atUs})
        elif got_t != cs.atUs:
            violations.append(
                {
                    "kind": "cue_snap_drift",
                    "beatId": cs.beatId,
                    "expectedAtUs": cs.atUs,
                    "gotAtUs": got_t,
                    "diffUs": abs(got_t - cs.atUs),
                }
            )

    if t_locks is not None:
        for ub in t_locks.unbeatLocks:
            if ub.hardRadiusUs > 0:
                for b in a_rend.beats:
                    if abs(b.atUs - ub.atUs) < ub.hardRadiusUs:
                        violations.append(
                            {
                                "kind": "unbeat_lock_violation",
                                "unbeatId": ub.unbeatId,
                                "atUs": ub.atUs,
                                "beatAtUs": b.atUs,
                            }
                        )


def _check_p8_shift_invariants(
    a_doc: RhythmGrammarDocument,
    a_rend: RenderedGrammar,
    delta_us: int,
    violations: list[dict[str, Any]],
) -> None:
    d = int(delta_us)
    shifted_doc = shift_ir(a_doc, d)
    assert isinstance(shifted_doc, RhythmGrammarDocument)
    s_errs, s_rend = _validate_ir_with_render(shifted_doc, ignore_point_locks=False)
    if s_errs or s_rend is None:
        violations.append({"kind": "p8_shift_validate_ir", "deltaUs": d, "errors": s_errs})
        return

    if len(s_rend.beats) != len(a_rend.beats):
        violations.append(
            {
                "kind": "p8_shift_beat_count_mismatch",
                "beforeCount": len(a_rend.beats),
                "shiftedCount": len(s_rend.beats),
            }
        )
    else:
        max_b_shift_err = max(
            (abs((sb.atUs - ab.atUs) - d) for ab, sb in zip(a_rend.beats, s_rend.beats)),
            default=0,
        )
        if max_b_shift_err != 0:
            violations.append({"kind": "p8_shift_beat_drift", "maxErrUs": max_b_shift_err})

    if len(s_rend.microEvents) != len(a_rend.microEvents):
        violations.append(
            {
                "kind": "p8_shift_micro_count_mismatch",
                "beforeCount": len(a_rend.microEvents),
                "shiftedCount": len(s_rend.microEvents),
            }
        )
    else:
        max_m_shift_err = max(
            (abs((sm.atUs - am.atUs) - d) for am, sm in zip(a_rend.microEvents, s_rend.microEvents)),
            default=0,
        )
        if max_m_shift_err != 0:
            violations.append({"kind": "p8_shift_micro_drift", "maxErrUs": max_m_shift_err})


def check_invariants(
    before_doc: RhythmGrammarDocument | dict[str, Any],
    after_doc: RhythmGrammarDocument | dict[str, Any],
    *,
    check_shift_us: int | None = 17_321,
    target_locks: L3HardLocks | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """G10 absolute verifier: 0 us Keep (beats & micro), 0 us FreePin/CueSnap, Unbeat, monotonicity, and 0 us P8 shift."""
    violations: list[dict[str, Any]] = []

    b_doc = before_doc if isinstance(before_doc, RhythmGrammarDocument) else RhythmGrammarDocument.from_dict(before_doc)
    a_doc = after_doc if isinstance(after_doc, RhythmGrammarDocument) else RhythmGrammarDocument.from_dict(after_doc)

    b_errs, b_rend = _validate_ir_with_render(b_doc, ignore_point_locks=True)
    if b_errs or b_rend is None:
        violations.append({"kind": "before_validate_ir", "errors": b_errs})
        return {"ok": False, "violations": violations}

    a_errs, a_rend = _validate_ir_with_render(a_doc, ignore_point_locks=False)
    if a_errs or a_rend is None:
        violations.append({"kind": "after_validate_ir", "errors": a_errs})
        return {"ok": False, "violations": violations}

    t_locks = (
        target_locks
        if isinstance(target_locks, L3HardLocks)
        else (L3HardLocks.from_dict(target_locks) if target_locks is not None else None)
    )

    _check_keep_lock_invariants(b_doc, b_rend, a_rend, violations)
    _check_point_and_unbeat_invariants(b_doc, a_doc, a_rend, t_locks, violations)
    if check_shift_us is not None:
        _check_p8_shift_invariants(a_doc, a_rend, int(check_shift_us), violations)

    return {"ok": len(violations) == 0, "violations": violations}
