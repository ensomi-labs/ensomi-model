# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Blind Gate 4 evaluation harness comparing N1 Phi_theta vs sealed M0.4.2 Phi_0 & BeatThis.

Evaluates strictly blind (NEVER used in training or checkpoint selection) on:
1. The 4 held-out full-track Neon GTs (`contracts.GT_HOLDOUT_TRACK_IDS`).
2. Fold-disjoint real weak-transient SMC clips (when present locally).
3. An unseen synthetic Disperser / drumless / fast-roll / adversarial-distractor stress suite.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from types import ModuleType
from typing import Any

import numpy as np
from scipy.stats import rankdata

from ..contracts import GT_HOLDOUT_TRACK_IDS
from .base import (
    TARGET_PULSE_SIGMA_FRAMES_200,
    TARGET_ROLL_SIGMA_FRAMES_400,
    TARGET_TATUM_SIGMA_FRAMES_200,
    NeuralPhiConfig,
    gaussian_peak_to_hz_gain,
)
from .eval_contract import build_holdout_eval_contract
from .extractor import NeuralPhiExtractorV1
from .features import FPS_200, FPS_400, TARGET_SR, load_audio_segment
from .synth_generator import SYNTH_REGIMES, generate_synthetic_clip

_G_PULSE_HZ = gaussian_peak_to_hz_gain(TARGET_PULSE_SIGMA_FRAMES_200, FPS_200)
_G_TATUM_HZ = gaussian_peak_to_hz_gain(TARGET_TATUM_SIGMA_FRAMES_200, FPS_200)
_G_ROLL_HZ = gaussian_peak_to_hz_gain(TARGET_ROLL_SIGMA_FRAMES_400, FPS_400)

DEFAULT_GT_BATCH_DIR = Path("/Users/l/ensomi/ensomi-model/artifacts/rhythm-gt-batch-20261214")
DEFAULT_SMC_DIR = Path("/Users/l/ensomi/ensomi-model/ref-proj/smc/canonical/SMC_MIREX")
DEFAULT_M042_PHI0_PATH = Path(
    "/Users/l/ensomi/ensomi-model/artifacts/grammar-space-m042-20261214/grounding_phi0.py"
)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


def average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact step-wise PR-AUC (Average Precision) in pure NumPy."""
    yt = (np.asarray(y_true) > 0.5).astype(np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt))
    if n_pos == 0 or n_pos == len(yt):
        return float("nan")
    order = np.argsort(-ys, kind="mergesort")
    yt_s = yt[order]
    tp = np.cumsum(yt_s)
    ranks = np.arange(1, len(yt_s) + 1, dtype=np.float64)
    precision = tp / ranks
    return float(np.sum(precision[yt_s == 1]) / float(n_pos))


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC via Mann-Whitney U rank statistic."""
    yt = (np.asarray(y_true) > 0.5).astype(np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt))
    n_neg = len(yt) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(ys)
    sum_pos = float(np.sum(ranks[yt == 1]))
    return float((sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg))


def pick_peaks_1d(
    curve: np.ndarray,
    fps: float,
    *,
    threshold: float,
    min_dist_s: float,
) -> np.ndarray:
    """Extract local-maximum event timestamps (s) above threshold with refractory spacing."""
    arr = np.asarray(curve, dtype=np.float64)
    if len(arr) < 3:
        return np.zeros(0, dtype=np.float64)
    is_peak = (arr[1:-1] >= arr[:-2]) & (arr[1:-1] > arr[2:]) & (arr[1:-1] >= threshold)
    cand_idx = np.nonzero(is_peak)[0] + 1
    if len(cand_idx) == 0:
        return np.zeros(0, dtype=np.float64)

    min_frames = max(1, int(round(min_dist_s * fps)))
    # Greedy peak selection by descending score
    order = cand_idx[np.argsort(-arr[cand_idx])]
    kept: list[int] = []
    occupied = np.zeros(len(arr), dtype=np.bool_)
    for idx in order:
        if occupied[idx]:
            continue
        kept.append(int(idx))
        lo = max(0, int(idx) - min_frames)
        hi = min(len(arr), int(idx) + min_frames + 1)
        occupied[lo:hi] = True
    kept.sort()
    return np.asarray(kept, dtype=np.float64) / float(fps)


def match_events_f1(
    pred_s: np.ndarray,
    gt_s: np.ndarray,
    tol_s: float,
) -> dict[str, float]:
    """Compute exact 1-to-1 greedy matched Precision, Recall, F1, and median abs error (ms)."""
    n_pred = len(pred_s)
    n_gt = len(gt_s)
    if n_gt == 0:
        return {"f1": float("nan"), "precision": 0.0, "recall": float("nan"), "med_err_ms": float("nan")}
    if n_pred == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "med_err_ms": float("nan")}

    p_arr = np.sort(np.asarray(pred_s, dtype=np.float64))
    g_arr = np.sort(np.asarray(gt_s, dtype=np.float64))
    used_p = np.zeros(n_pred, dtype=np.bool_)
    matched_errs: list[float] = []

    for g in g_arr:
        idx = int(np.searchsorted(p_arr, g))
        best_j = -1
        best_d = tol_s + 1e-9
        for j in (idx - 1, idx, idx + 1):
            if 0 <= j < n_pred and not used_p[j]:
                d = abs(float(p_arr[j]) - float(g))
                if d <= tol_s and d < best_d:
                    best_d = d
                    best_j = j
        if best_j >= 0:
            used_p[best_j] = True
            matched_errs.append(best_d * 1000.0)

    tp = len(matched_errs)
    prec = tp / float(n_pred)
    rec = tp / float(n_gt)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    med_ms = float(np.median(matched_errs)) if matched_errs else float("nan")
    return {"f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4), "med_err_ms": round(med_ms, 2)}


def evaluate_event_curve(
    curve: np.ndarray,
    fps: float,
    gt_events_s: np.ndarray,
    *,
    tol_s: float = 0.025,
    frame_tol_s: float = 0.015,
    min_dist_s: float = 0.08,
    fixed_tau: float = 0.35,
) -> dict[str, float]:
    """Evaluate continuous onset/beat density curve via frame PR-AUC, fixed-tau F1, and best-tau F1."""
    length = len(curve)
    labels = np.zeros(length, dtype=np.float32)
    rad = max(1, int(round(frame_tol_s * fps)))
    for t_s in gt_events_s:
        k = int(round(float(t_s) * fps))
        if 0 <= k < length:
            labels[max(0, k - rad) : min(length, k + rad + 1)] = 1.0

    pr_auc = average_precision_np(labels, curve)
    fixed_peaks = pick_peaks_1d(curve, fps, threshold=fixed_tau, min_dist_s=min_dist_s)
    fixed_m = match_events_f1(fixed_peaks, gt_events_s, tol_s)

    # Fair threshold-calibrated Best-F1 across 13 evenly spaced candidate thresholds
    c_max = float(np.max(curve)) if length > 0 else 1.0
    c_min = float(np.min(curve)) if length > 0 else 0.0
    best_m = fixed_m
    if c_max > c_min + 1e-6:
        taus = np.linspace(c_min + 0.08 * (c_max - c_min), c_min + 0.85 * (c_max - c_min), 13)
        for tau in taus:
            pks = pick_peaks_1d(curve, fps, threshold=float(tau), min_dist_s=min_dist_s)
            cand = match_events_f1(pks, gt_events_s, tol_s)
            if not math.isnan(cand["f1"]) and (math.isnan(best_m["f1"]) or cand["f1"] > best_m["f1"]):
                best_m = cand

    return {
        "pr_auc": round(pr_auc, 4) if not math.isnan(pr_auc) else float("nan"),
        "f1_fixed": fixed_m["f1"],
        "f1_best": best_m["f1"],
        "recall_best": best_m["recall"],
        "med_err_ms": best_m["med_err_ms"],
    }


def _load_baseline_module_readonly(file_path: Path) -> ModuleType | None:
    """Dynamically load sealed M0.4.2 baseline module read-only without writing .pyc bytecode."""
    if not file_path.is_file():
        return None
    prev = sys.dont_write_bytecode
    parent_str = str(file_path.parent)
    added_path = parent_str not in sys.path
    sys.dont_write_bytecode = True
    if added_path:
        sys.path.insert(0, parent_str)
    try:
        spec = importlib.util.spec_from_file_location("m042_readonly_baseline_phi0", file_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m042_readonly_baseline_phi0"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added_path and parent_str in sys.path:
            sys.path.remove(parent_str)
        sys.dont_write_bytecode = prev


def _extract_m042_curves(
    m042_mod: ModuleType | None,
    stereo: np.ndarray,
    sr: int,
    *,
    enable_beat_this: bool,
) -> dict[str, np.ndarray] | None:
    if m042_mod is None:
        return None
    cfg = m042_mod.Phi0Config(enable_beat_this=enable_beat_this)
    ev = m042_mod.extract_phi0(stereo, cfg, sr=sr, bt_device="cpu")
    phi0_pulse = (
        0.35 * ev.trans_low
        + 0.30 * ev.trans_mid
        + 0.15 * ev.trans_high
        + 0.10 * ev.harm_chroma_flux
        + 0.10 * ev.bass_contour
    ).astype(np.float32)
    phi0_tatum = (
        0.35 * ev.trans_mid + 0.35 * ev.trans_high + 0.15 * ev.trans_low + 0.15 * ev.harm_chroma_flux
    ).astype(np.float32)
    phi0_active = (ev.activity_rms * (0.35 + 0.65 * ev.g_loc)).astype(np.float32)
    out: dict[str, np.ndarray] = {
        "phi0_pulse": phi0_pulse,
        "phi0_tatum": phi0_tatum,
        "phi0_active": phi0_active,
        "phi0_roll_200": ev.trans_high.astype(np.float32),
    }
    if enable_beat_this and float(np.max(np.abs(ev.bt_beat_logit))) > 1e-6:
        out["beat_this_pulse"] = _sigmoid_np(ev.bt_beat_logit)
    return out


def _parse_gt_events(rendered: dict[str, Any]) -> dict[str, Any]:
    anchored = np.asarray(
        [float(b["atUs"]) * 1e-6 for b in rendered.get("beats", []) if str(b.get("realization", "anchored")) != "virtual"],
        dtype=np.float64,
    )
    micro_sorted = sorted(rendered.get("microEvents", []), key=lambda m: int(m["atUs"]))
    tatum_all = np.asarray([float(m["atUs"]) * 1e-6 for m in micro_sorted], dtype=np.float64)
    tuplets = np.asarray(
        [float(m["atUs"]) * 1e-6 for m in micro_sorted if str(m.get("kind", "")).startswith("tuplet_")],
        dtype=np.float64,
    )
    rolls: list[float] = []
    for i, m in enumerate(micro_sorted):
        if str(m.get("kind", "")).startswith("sub_1_"):
            at_s = float(m["atUs"]) * 1e-6
            prev_dt = (at_s - float(micro_sorted[i - 1]["atUs"]) * 1e-6) if i > 0 else 1.0
            next_dt = (float(micro_sorted[i + 1]["atUs"]) * 1e-6 - at_s) if i + 1 < len(micro_sorted) else 1.0
            if min(prev_dt, next_dt) < 0.055:
                rolls.append(at_s)
    return {
        "anchored_beats": anchored,
        "tatum_all": tatum_all,
        "tuplets": tuplets,
        "rolls": np.asarray(rolls, dtype=np.float64),
        "breaks_us": rendered.get("breakRangesUs", []),
        "epoch_summaries": rendered.get("epochSummaries", []),
    }


def _evaluate_roll_and_confetti(
    roll_curve: np.ndarray,
    fps: float,
    gt_rolls_s: np.ndarray,
    *,
    fp_threshold: float = 0.50,
) -> dict[str, float]:
    n = len(roll_curve)
    pos_mask = np.zeros(n, dtype=np.bool_)
    rad = max(1, int(round(0.030 * fps)))
    for tr in gt_rolls_s:
        k = int(round(float(tr) * fps))
        if 0 <= k < n:
            pos_mask[max(0, k - rad) : min(n, k + rad + 1)] = True
    non_roll = ~pos_mask
    fp_rate = float(np.mean(roll_curve[non_roll] >= fp_threshold)) if bool(np.any(non_roll)) else 0.0
    pr_auc = average_precision_np(pos_mask.astype(np.float32), roll_curve) if len(gt_rolls_s) > 0 else float("nan")
    return {
        "roll_pr_auc": round(pr_auc, 4) if not math.isnan(pr_auc) else float("nan"),
        "confetti_fp_rate": round(fp_rate, 5),
    }


def _evaluate_per_epoch_beats(
    epoch_summaries: list[dict[str, Any]],
    anchored_beats: np.ndarray,
    n1_pulse: np.ndarray,
    phi0_pulse: np.ndarray | None,
) -> list[dict[str, Any]]:
    per_epoch: list[dict[str, Any]] = []
    for ep in epoch_summaries:
        if ep.get("kind") != "pulse_epoch" or "rangeUs" not in ep:
            continue
        lo_s, hi_s = float(ep["rangeUs"][0]) * 1e-6, float(ep["rangeUs"][1]) * 1e-6
        ep_beats = anchored_beats[(anchored_beats >= lo_s) & (anchored_beats <= hi_s)] - lo_s
        if len(ep_beats) < 6:
            continue
        i0, i1 = int(round(lo_s * FPS_200)), min(len(n1_pulse), int(round(hi_s * FPS_200)))
        if i1 - i0 < 40:
            continue
        ep_n1 = evaluate_event_curve(n1_pulse[i0:i1], FPS_200, ep_beats, tol_s=0.025, min_dist_s=0.08)
        ep_p0 = (
            evaluate_event_curve(phi0_pulse[i0 : min(len(phi0_pulse), i1)], FPS_200, ep_beats, tol_s=0.025, min_dist_s=0.08)
            if phi0_pulse is not None
            else None
        )
        per_epoch.append(
            {
                "epoch_id": str(ep.get("id", "")),
                "range_s": [round(lo_s, 2), round(hi_s, 2)],
                "beat_count": int(len(ep_beats)),
                "n1_pr_auc": ep_n1["pr_auc"],
                "n1_f1_best": ep_n1["f1_best"],
                "phi0_pr_auc": ep_p0["pr_auc"] if ep_p0 is not None else float("nan"),
                "phi0_f1_best": ep_p0["f1_best"] if ep_p0 is not None else float("nan"),
            }
        )
    return per_epoch


def evaluate_single_holdout_track(
    track_id: str,
    extractor: NeuralPhiExtractorV1,
    m042_mod: ModuleType | None,
    *,
    gt_batch_dir: Path,
    enable_beat_this: bool,
) -> dict[str, Any]:
    """Run strictly blind full-track Gate 4 comparison on one held-out GT track."""
    track_dir = gt_batch_dir / track_id
    prov = json.loads((track_dir / "provenance.json").read_text(encoding="utf-8"))
    audio_path = Path(prov["track"]["sourcePath"])
    rendered = json.loads((track_dir / "rendered_gt.json").read_text(encoding="utf-8"))
    gt = _parse_gt_events(rendered)

    stereo, sr = load_audio_segment(audio_path, target_sr=TARGET_SR)
    t0 = time.perf_counter()
    phi = extractor.extract(stereo, sr, start_s=0.0)
    n1_ms = (time.perf_counter() - t0) * 1000.0
    base = _extract_m042_curves(m042_mod, stereo, sr, enable_beat_this=enable_beat_this)

    n1_pulse_prob = phi.pulse_attack / np.float32(_G_PULSE_HZ)
    n1_tatum_prob = phi.tatum_fine / np.float32(_G_TATUM_HZ)
    n1_roll_prob = phi.hf_roll_density / np.float32(_G_ROLL_HZ)

    n1_beat = evaluate_event_curve(n1_pulse_prob, FPS_200, gt["anchored_beats"], tol_s=0.025, min_dist_s=0.08)
    phi0_beat = evaluate_event_curve(base["phi0_pulse"], FPS_200, gt["anchored_beats"], tol_s=0.025, min_dist_s=0.08) if base else None
    bt_beat = (
        evaluate_event_curve(base["beat_this_pulse"], FPS_200, gt["anchored_beats"], tol_s=0.025, min_dist_s=0.08)
        if (base and "beat_this_pulse" in base)
        else None
    )

    active_gt = np.ones(len(phi.times_200), dtype=np.float32)
    for b_lo, b_hi in gt["breaks_us"]:
        active_gt[(phi.times_200 >= float(b_lo) * 1e-6) & (phi.times_200 <= float(b_hi) * 1e-6)] = 0.0
    n1_active_auc = roc_auc_np(active_gt, phi.pulse_active)
    phi0_active_auc = (
        roc_auc_np(active_gt[: len(base["phi0_active"])], base["phi0_active"][: len(active_gt)]) if base else float("nan")
    )

    n1_tatum = evaluate_event_curve(n1_tatum_prob, FPS_200, gt["tatum_all"], tol_s=0.020, min_dist_s=0.025)
    phi0_tatum = evaluate_event_curve(base["phi0_tatum"], FPS_200, gt["tatum_all"], tol_s=0.020, min_dist_s=0.025) if base else None
    tuplet_report: dict[str, Any] | None = None
    if len(gt["tuplets"]) > 0:
        n1_tup = match_events_f1(pick_peaks_1d(n1_tatum_prob, FPS_200, threshold=0.25, min_dist_s=0.025), gt["tuplets"], tol_s=0.020)
        p0_tup = (
            match_events_f1(pick_peaks_1d(base["phi0_tatum"], FPS_200, threshold=0.25, min_dist_s=0.025), gt["tuplets"], tol_s=0.020)
            if base
            else None
        )
        tuplet_report = {
            "count": int(len(gt["tuplets"])),
            "n1_recall_20ms": n1_tup["recall"],
            "phi0_recall_20ms": p0_tup["recall"] if p0_tup is not None else float("nan"),
        }

    n1_roll = _evaluate_roll_and_confetti(0.5 * (n1_roll_prob + phi.hf_retrig_wav), FPS_400, gt["rolls"], fp_threshold=0.45)
    phi0_roll = _evaluate_roll_and_confetti(base["phi0_roll_200"], FPS_200, gt["rolls"], fp_threshold=0.45) if base else None
    per_epoch = _evaluate_per_epoch_beats(
        gt["epoch_summaries"], gt["anchored_beats"], n1_pulse_prob, base["phi0_pulse"] if base else None
    )

    return {
        "track_id": track_id,
        "duration_s": round(phi.duration_s, 2),
        "n1_inference_ms": round(n1_ms, 2),
        "anchored_beat_count": int(len(gt["anchored_beats"])),
        "beat_n1": n1_beat,
        "beat_phi0": phi0_beat,
        "beat_beatthis": bt_beat,
        "pulse_active_auc_n1": round(n1_active_auc, 4) if not math.isnan(n1_active_auc) else None,
        "pulse_active_auc_phi0": round(phi0_active_auc, 4) if not math.isnan(phi0_active_auc) else None,
        "tatum_n1": n1_tatum,
        "tatum_phi0": phi0_tatum,
        "tuplet_recall": tuplet_report,
        "fast_roll_n1": n1_roll,
        "fast_roll_phi0": phi0_roll,
        "per_epoch_beats": per_epoch,
    }


def evaluate_smc_corpus(
    extractor: NeuralPhiExtractorV1,
    m042_mod: ModuleType | None,
    *,
    smc_dir: Path = DEFAULT_SMC_DIR,
    max_clips: int = 55,
    enable_beat_this: bool = False,
) -> dict[str, Any] | None:
    """Evaluate fold-disjoint real weak-transient SMC clips when present locally."""
    audio_dir = smc_dir / "SMC_MIREX_Audio"
    ann_dir = smc_dir / "SMC_MIREX_Annotations_05_08_2014"
    if not audio_dir.is_dir() or not ann_dir.is_dir():
        return None

    wavs = sorted(audio_dir.glob("SMC_*.wav"))
    if not wavs:
        return None
    step = max(1, len(wavs) // max(1, max_clips))
    selected = wavs[::step][:max_clips]

    n1_prs, n1_f1s, p0_prs, p0_f1s, bt_prs, bt_f1s = [], [], [], [], [], []
    for wav_path in selected:
        stem = wav_path.stem
        anns = sorted(ann_dir.glob(f"{stem}_*.txt"))
        if not anns:
            continue
        gt_beats = np.asarray(
            [float(ln.strip()) for ln in anns[0].read_text(encoding="utf-8").splitlines() if ln.strip()],
            dtype=np.float64,
        )
        if len(gt_beats) < 4:
            continue
        stereo, sr = load_audio_segment(wav_path, target_sr=TARGET_SR)
        phi = extractor.extract(stereo, sr, start_s=0.0)
        m_n1 = evaluate_event_curve(phi.pulse_attack / np.float32(_G_PULSE_HZ), FPS_200, gt_beats, tol_s=0.070, frame_tol_s=0.020, min_dist_s=0.18)
        n1_prs.append(m_n1["pr_auc"])
        n1_f1s.append(m_n1["f1_best"])

        base = _extract_m042_curves(m042_mod, stereo, sr, enable_beat_this=enable_beat_this)
        if base is not None:
            m_p0 = evaluate_event_curve(base["phi0_pulse"], FPS_200, gt_beats, tol_s=0.070, frame_tol_s=0.020, min_dist_s=0.18)
            p0_prs.append(m_p0["pr_auc"])
            p0_f1s.append(m_p0["f1_best"])
            if "beat_this_pulse" in base:
                m_bt = evaluate_event_curve(base["beat_this_pulse"], FPS_200, gt_beats, tol_s=0.070, frame_tol_s=0.020, min_dist_s=0.18)
                bt_prs.append(m_bt["pr_auc"])
                bt_f1s.append(m_bt["f1_best"])

    return {
        "clip_count": len(n1_prs),
        "n1_mean_pr_auc": round(float(np.nanmean(n1_prs)), 4) if n1_prs else None,
        "n1_mean_f1_70ms": round(float(np.nanmean(n1_f1s)), 4) if n1_f1s else None,
        "phi0_mean_pr_auc": round(float(np.nanmean(p0_prs)), 4) if p0_prs else None,
        "phi0_mean_f1_70ms": round(float(np.nanmean(p0_f1s)), 4) if p0_f1s else None,
        "beatthis_mean_pr_auc": round(float(np.nanmean(bt_prs)), 4) if bt_prs else None,
        "beatthis_mean_f1_70ms": round(float(np.nanmean(bt_f1s)), 4) if bt_f1s else None,
    }


def _eval_one_synth_clip(
    regime: str,
    clip: Any,
    phi: Any,
    base: dict[str, np.ndarray] | None,
    acc: dict[str, list[float]],
) -> None:
    n1_roll_stream = 0.5 * (phi.hf_roll_density / np.float32(_G_ROLL_HZ) + phi.hf_retrig_wav)
    if regime == "disperser_electronic":
        acc["disperser_n1_pr"].append(average_precision_np(clip.pulse_attack, phi.pulse_attack[: len(clip.pulse_attack)]))
        if base is not None:
            acc["disperser_p0_pr"].append(
                average_precision_np(clip.pulse_attack[: len(base["phi0_pulse"])], base["phi0_pulse"][: len(clip.pulse_attack)])
            )
    elif regime in ("drumless_strings_pads", "drumless_flute_guitar"):
        acc["drumless_n1_pr"].append(average_precision_np(clip.pulse_attack, phi.pulse_attack[: len(clip.pulse_attack)]))
        if base is not None:
            acc["drumless_p0_pr"].append(
                average_precision_np(clip.pulse_attack[: len(base["phi0_pulse"])], base["phi0_pulse"][: len(clip.pulse_attack)])
            )
    elif regime == "fast_rolls_vs_distractors":
        pr_r = average_precision_np(clip.roll_prob_400, n1_roll_stream[: len(clip.roll_prob_400)])
        if not math.isnan(pr_r):
            acc["roll_n1_pr"].append(pr_r)
        if base is not None:
            gt_200 = clip.roll_prob_400[::2]
            pr_p0 = average_precision_np(gt_200[: len(base["phi0_roll_200"])], base["phi0_roll_200"][: len(gt_200)])
            if not math.isnan(pr_p0):
                acc["roll_p0_pr"].append(pr_p0)
    elif regime == "break_and_formant_negatives":
        acc["neg_fp_n1"].append(float(np.mean(n1_roll_stream >= 0.45)))
        acc["neg_active_n1"].append(float(np.mean(phi.pulse_active)))
        if base is not None:
            acc["neg_fp_p0"].append(float(np.mean(base["phi0_roll_200"] >= 0.45)))
            acc["neg_active_p0"].append(float(np.mean(base["phi0_active"])))
    elif regime == "spoken_and_ambient_breaks":
        brk = clip.pulse_active < 0.1
        if bool(np.any(brk)):
            pa_brk = phi.pulse_active[: len(brk)][brk]
            acc["spoken_brk_act_n1"].append(float(np.mean(pa_brk)))
            acc["spoken_brk_fpr_n1"].append(float(np.mean(pa_brk >= 0.52)))
            if base is not None:
                p0_brk = base["phi0_active"][: len(brk)][brk[: len(base["phi0_active"])]]
                if p0_brk.size > 0:
                    acc["spoken_brk_act_p0"].append(float(np.mean(p0_brk)))
    elif regime == "weak_transient_orchestral_and_foley":
        acc["orch_n1_pr"].append(average_precision_np(clip.pulse_attack, phi.pulse_attack[: len(clip.pulse_attack)]))
        act = clip.pulse_active > 0.5
        if bool(np.any(act)):
            acc["orch_act_n1"].append(float(np.mean(phi.pulse_active[: len(act)][act])))
        if base is not None:
            acc["orch_p0_pr"].append(
                average_precision_np(clip.pulse_attack[: len(base["phi0_pulse"])], base["phi0_pulse"][: len(clip.pulse_attack)])
            )
    elif regime == "quiet_foreground_soft_sweeps":
        acc["soft_sweep_n1_pr"].append(average_precision_np(clip.pulse_attack, phi.pulse_attack[: len(clip.pulse_attack)]))
        if base is not None:
            acc["soft_sweep_p0_pr"].append(
                average_precision_np(clip.pulse_attack[: len(base["phi0_pulse"])], base["phi0_pulse"][: len(clip.pulse_attack)])
            )
    elif regime == "pure_lowband_pitch_glides":
        acc["low_glide_n1_pr"].append(average_precision_np(clip.tatum_fine, phi.tatum_fine[: len(clip.tatum_fine)]))
        if base is not None:
            acc["low_glide_p0_pr"].append(
                average_precision_np(clip.tatum_fine[: len(base["phi0_tatum"])], base["phi0_tatum"][: len(clip.tatum_fine)])
            )
    elif regime == "granular_shimmer_ambient_breaks":
        brk = clip.pulse_active < 0.1
        if bool(np.any(brk)):
            pa_brk = phi.pulse_active[: len(brk)][brk]
            acc["shimmer_brk_act_n1"].append(float(np.mean(pa_brk)))
            acc["shimmer_brk_fpr_n1"].append(float(np.mean(pa_brk >= 0.52)))


def evaluate_unseen_synthetic_suite(
    extractor: NeuralPhiExtractorV1,
    m042_mod: ModuleType | None,
    *,
    seed_base: int = 999001,
    clips_per_regime: int = 4,
) -> dict[str, Any]:
    """Evaluate unseen synthetic Disperser, drumless, fast-roll, speech-break, and orchestral/foley clips."""
    acc: dict[str, list[float]] = {
        "disperser_n1_pr": [],
        "disperser_p0_pr": [],
        "drumless_n1_pr": [],
        "drumless_p0_pr": [],
        "roll_n1_pr": [],
        "roll_p0_pr": [],
        "neg_fp_n1": [],
        "neg_fp_p0": [],
        "neg_active_n1": [],
        "neg_active_p0": [],
        "spoken_brk_act_n1": [],
        "spoken_brk_fpr_n1": [],
        "spoken_brk_act_p0": [],
        "orch_n1_pr": [],
        "orch_p0_pr": [],
        "orch_act_n1": [],
        "soft_sweep_n1_pr": [],
        "soft_sweep_p0_pr": [],
        "low_glide_n1_pr": [],
        "low_glide_p0_pr": [],
        "shimmer_brk_act_n1": [],
        "shimmer_brk_fpr_n1": [],
    }
    for r_i, regime in enumerate(SYNTH_REGIMES):
        for k in range(clips_per_regime):
            clip = generate_synthetic_clip(seed_base + r_i * 100 + k, regime=regime, duration_s=8.0)
            phi = extractor.extract(clip.audio_stereo, clip.sr, start_s=0.0)
            base = _extract_m042_curves(m042_mod, clip.audio_stereo, clip.sr, enable_beat_this=False)
            _eval_one_synth_clip(regime, clip, phi, base, acc)

    return {
        "disperser_beat_pr_auc_n1": round(float(np.nanmean(acc["disperser_n1_pr"])), 4) if acc["disperser_n1_pr"] else None,
        "disperser_beat_pr_auc_phi0": round(float(np.nanmean(acc["disperser_p0_pr"])), 4) if acc["disperser_p0_pr"] else None,
        "drumless_beat_pr_auc_n1": round(float(np.nanmean(acc["drumless_n1_pr"])), 4) if acc["drumless_n1_pr"] else None,
        "drumless_beat_pr_auc_phi0": round(float(np.nanmean(acc["drumless_p0_pr"])), 4) if acc["drumless_p0_pr"] else None,
        "fast_roll_pr_auc_n1": round(float(np.nanmean(acc["roll_n1_pr"])), 4) if acc["roll_n1_pr"] else None,
        "fast_roll_pr_auc_phi0": round(float(np.nanmean(acc["roll_p0_pr"])), 4) if acc["roll_p0_pr"] else None,
        "adversarial_break_roll_fp_n1": round(float(np.mean(acc["neg_fp_n1"])), 5) if acc["neg_fp_n1"] else None,
        "adversarial_break_roll_fp_phi0": round(float(np.mean(acc["neg_fp_p0"])), 5) if acc["neg_fp_p0"] else None,
        "adversarial_break_mean_pulse_active_n1": round(float(np.mean(acc["neg_active_n1"])), 4) if acc["neg_active_n1"] else None,
        "adversarial_break_mean_pulse_active_phi0": round(float(np.mean(acc["neg_active_p0"])), 4) if acc["neg_active_p0"] else None,
        "spoken_ambient_break_mean_pulse_active_n1": round(float(np.mean(acc["spoken_brk_act_n1"])), 4) if acc["spoken_brk_act_n1"] else None,
        "spoken_ambient_break_fpr_052_n1": round(float(np.mean(acc["spoken_brk_fpr_n1"])), 4) if acc["spoken_brk_fpr_n1"] else None,
        "spoken_ambient_break_mean_pulse_active_phi0": round(float(np.mean(acc["spoken_brk_act_p0"])), 4) if acc["spoken_brk_act_p0"] else None,
        "weak_transient_orch_foley_pr_auc_n1": round(float(np.nanmean(acc["orch_n1_pr"])), 4) if acc["orch_n1_pr"] else None,
        "weak_transient_orch_foley_pr_auc_phi0": round(float(np.nanmean(acc["orch_p0_pr"])), 4) if acc["orch_p0_pr"] else None,
        "weak_transient_orch_foley_pulse_active_n1": round(float(np.mean(acc["orch_act_n1"])), 4) if acc["orch_act_n1"] else None,
        "quiet_soft_sweep_pr_auc_n1": round(float(np.nanmean(acc["soft_sweep_n1_pr"])), 4) if acc["soft_sweep_n1_pr"] else None,
        "quiet_soft_sweep_pr_auc_phi0": round(float(np.nanmean(acc["soft_sweep_p0_pr"])), 4) if acc["soft_sweep_p0_pr"] else None,
        "pure_lowband_glide_pr_auc_n1": round(float(np.nanmean(acc["low_glide_n1_pr"])), 4) if acc["low_glide_n1_pr"] else None,
        "pure_lowband_glide_pr_auc_phi0": round(float(np.nanmean(acc["low_glide_p0_pr"])), 4) if acc["low_glide_p0_pr"] else None,
        "shimmer_ambient_break_mean_pulse_active_n1": round(float(np.mean(acc["shimmer_brk_act_n1"])), 4) if acc["shimmer_brk_act_n1"] else None,
        "shimmer_ambient_break_fpr_052_n1": round(float(np.mean(acc["shimmer_brk_fpr_n1"])), 4) if acc["shimmer_brk_fpr_n1"] else None,
    }


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def run_blind_gate4_evaluation(
    model_path: str | Path,
    *,
    out_json: str | Path | None = None,
    gt_batch_dir: Path = DEFAULT_GT_BATCH_DIR,
    smc_dir: Path = DEFAULT_SMC_DIR,
    m042_phi0_path: Path = DEFAULT_M042_PHI0_PATH,
    enable_beat_this: bool = True,
    smc_max_clips: int = 55,
    onnx_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete blind Gate 4 benchmark across 4 holdouts, SMC, and synthetic stress suite."""
    extractor = NeuralPhiExtractorV1(NeuralPhiConfig(model_path=str(model_path), device="cpu"))
    m042_mod = _load_baseline_module_readonly(m042_phi0_path)

    holdout_results: dict[str, Any] = {}
    for tid in sorted(GT_HOLDOUT_TRACK_IDS):
        if (gt_batch_dir / tid / "rendered_gt.json").is_file():
            holdout_results[tid] = evaluate_single_holdout_track(
                tid,
                extractor,
                m042_mod,
                gt_batch_dir=gt_batch_dir,
                enable_beat_this=enable_beat_this,
            )

    smc_res = evaluate_smc_corpus(
        extractor,
        m042_mod,
        smc_dir=smc_dir,
        max_clips=smc_max_clips,
        enable_beat_this=enable_beat_this,
    )
    synth_res = evaluate_unseen_synthetic_suite(extractor, m042_mod)

    report = _sanitize_json(
        {
            "schema": "ensomi.rhythm_v2.phase_b_gate4_report.v1",
            "model_path": str(model_path),
            "holdout_track_ids": sorted(GT_HOLDOUT_TRACK_IDS),
            "eval_contract": build_holdout_eval_contract(holdout_results),
            "onnx_benchmark": onnx_report,
            "holdout_tracks": holdout_results,
            "smc_weak_transient": smc_res,
            "synthetic_stress_suite": synth_res,
        }
    )
    if out_json is not None:
        dest = Path(out_json)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run blind Gate 4 evaluation for N1 Phi_theta.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--onnx-report-json", type=str, default=None)
    parser.add_argument("--smc-max-clips", type=int, default=55)
    parser.add_argument("--no-beat-this", action="store_true")
    args = parser.parse_args(argv)

    onnx_rep = json.loads(Path(args.onnx_report_json).read_text(encoding="utf-8")) if args.onnx_report_json else None
    rep = run_blind_gate4_evaluation(
        args.model,
        out_json=args.out_json,
        enable_beat_this=not args.no_beat_this,
        smc_max_clips=args.smc_max_clips,
        onnx_report=onnx_rep,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
