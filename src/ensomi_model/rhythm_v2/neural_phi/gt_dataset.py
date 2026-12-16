# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Train-split Neon GT dataset loader for N1 Phi_theta training.

Discovers training tracks uniformly from two standard on-disk layouts — batch GT
directories (`provenance.json` + `rendered_gt.json`) and `.ensomi-tempo/sessions/`
exports (`meta.json` with `seedRendered` matched by audio SHA-256) — while strictly
enforcing `contracts.assert_not_holdout`, `verify_neural_train_split`, and holdout
audio SHA-256 exclusion on every loaded track.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import GT_HOLDOUT_TRACK_IDS, GT_TRAIN_TRACK_IDS, assert_not_holdout
from .base import (
    TARGET_ACCENT_SIGMA_FRAMES_200,
    TARGET_PULSE_SIGMA_FRAMES_200,
    TARGET_ROLL_SIGMA_FRAMES_400,
    TARGET_TATUM_SIGMA_FRAMES_200,
    verify_neural_train_split,
)
from .features import FEAT_DIM_200, FPS_50, FPS_200, FPS_400, TARGET_SR, extract_multirate_features, load_audio_segment
from .synth_dsp import apply_disperser_stereo, hpss_harmonic_residual
from .synth_generator import splat_gaussian_events

DEFAULT_GT_BATCH_DIR = Path("/Users/l/ensomi/ensomi-model/artifacts/rhythm-gt-batch-20261214")
DEFAULT_SESSION_ROOTS: tuple[Path, ...] = (Path("/Users/l/Downloads/hard-songs"),)
AUDIO_EXTS: frozenset[str] = frozenset({".mp3", ".ogg", ".wav", ".flac"})

# Canonical 10-track non-holdout neural training GT split (base 7 + verified acoustic/jazz/rubato GTs).
NEURAL_TRAIN_GT_TRACK_IDS: frozenset[str] = GT_TRAIN_TRACK_IDS | frozenset(
    {
        "c04_the_seasons",
        "c08_dry_hands",
        "c18_someone_in_the_crowd",
    }
)


@dataclass(frozen=True)
class GTTrackSource:
    """Uniform descriptor for one verified train-split GT track."""

    track_id: str
    audio_path: Path
    rendered_json_path: Path
    rendered_key: str | None = None


@dataclass(frozen=True)
class CachedGTTrack:
    """Pre-extracted multi-rate features and exact full-track targets for one train-split GT."""

    track_id: str
    duration_s: float
    feat_200: np.ndarray  # (92, T200) float32
    feat_400: np.ndarray  # (24, T400) float32
    pulse_attack: np.ndarray  # (T200,) float32
    pulse_attack_mask: np.ndarray  # (T200,) float32
    accent_heavy: np.ndarray  # (T200,) float32
    accent_sec: np.ndarray  # (T200,) float32
    tatum_fine: np.ndarray  # (T200,) float32
    pulse_active: np.ndarray  # (T200,) float32
    sigma_pcenter: np.ndarray  # (T200,) float32
    hf_roll_density: np.ndarray  # (T400,) float32
    roll_prob_400: np.ndarray  # (T400,) float32
    bar_novelty_50: np.ndarray  # (T50,) float32
    bar_phase_50: np.ndarray  # (T50,) float32
    bar_index_50: np.ndarray  # (T50,) int64
    bar_mask_50: np.ndarray  # (T50,) float32
    variant: str = "clean"
    disp_lag_s: np.ndarray | None = None  # (T200,) float32
    disp_mask: np.ndarray | None = None  # (T200,) float32


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1 << 18)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def _collect_holdout_audio_shas(gt_batch_dir: Path) -> set[str]:
    """Read holdout audio SHA-256 digests solely to exclude any duplicate session audio."""
    shas: set[str] = set()
    for holdout_id in sorted(GT_HOLDOUT_TRACK_IDS):
        prov = gt_batch_dir / holdout_id / "provenance.json"
        if not prov.is_file():
            continue
        meta = json.loads(prov.read_text(encoding="utf-8"))
        digest = str(meta.get("track", {}).get("audioSha256", "")).strip().lower()
        if digest:
            shas.add(digest)
    return shas


def _index_audio_by_sha(root: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    if not root.is_dir():
        return mapping
    for item in sorted(root.iterdir()):
        if item.is_file() and item.suffix.lower() in AUDIO_EXTS:
            mapping[_sha256_file(item)] = item
    return mapping


def discover_train_gt_sources(
    *,
    track_ids: tuple[str, ...] | None = None,
    gt_batch_dir: Path = DEFAULT_GT_BATCH_DIR,
    session_roots: tuple[Path, ...] = DEFAULT_SESSION_ROOTS,
) -> list[GTTrackSource]:
    """Uniformly discover verified non-holdout GT tracks from batch and session directories."""
    requested = tuple(sorted(NEURAL_TRAIN_GT_TRACK_IDS)) if track_ids is None else tuple(track_ids)
    assert_not_holdout(requested)
    verify_neural_train_split(requested)

    holdout_shas = _collect_holdout_audio_shas(gt_batch_dir)
    seen_shas: set[str] = set()
    sources: list[GTTrackSource] = []

    # 1. Batch GT layout: <gt_batch_dir>/<track_id>/{provenance.json, rendered_gt.json}
    for tid in requested:
        track_dir = gt_batch_dir / tid
        prov_path = track_dir / "provenance.json"
        rend_path = track_dir / "rendered_gt.json"
        if not prov_path.is_file() or not rend_path.is_file():
            continue
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        track = prov.get("track", {})
        sha = str(track.get("audioSha256", "")).strip().lower()
        if sha and sha in holdout_shas:
            raise ValueError(f"Holdout audio SHA-256 collision detected for track '{tid}'")
        audio_path = Path(str(track.get("sourcePath", "")))
        if not audio_path.is_file():
            continue
        if sha:
            seen_shas.add(sha)
        sources.append(GTTrackSource(track_id=tid, audio_path=audio_path, rendered_json_path=rend_path))

    # 2. Uniform tempo session layout: <root>/.ensomi-tempo/sessions/*/meta.json
    if track_ids is None or len(sources) < len(requested):
        for root in session_roots:
            sessions_dir = root / ".ensomi-tempo" / "sessions"
            if not sessions_dir.is_dir():
                continue
            audio_by_sha = _index_audio_by_sha(root)
            for meta_path in sorted(sessions_dir.glob("*/meta.json")):
                payload = json.loads(meta_path.read_text(encoding="utf-8"))
                if "seedRendered" not in payload or not payload.get("seedDoc", {}).get("l2MicroSpans"):
                    continue
                sha = str(payload.get("audioSha256", "")).strip().lower()
                if not sha or sha in holdout_shas or sha in seen_shas:
                    continue
                song_id = str(payload.get("songId", meta_path.parent.name)).strip().lower()
                if any(h in song_id for h in GT_HOLDOUT_TRACK_IDS):
                    continue
                audio_path = audio_by_sha.get(sha)
                if audio_path is None:
                    continue
                seen_shas.add(sha)
                sources.append(
                    GTTrackSource(
                        track_id=song_id,
                        audio_path=audio_path,
                        rendered_json_path=meta_path,
                        rendered_key="seedRendered",
                    )
                )
    return sources


def _collect_gt_event_lists(rendered: dict[str, Any]) -> dict[str, list[Any]]:
    anchored_beats: list[float] = []
    virtual_beats: list[float] = []
    heavy_times: list[float] = []
    sec_times: list[float] = []
    tatum_times: list[float] = []
    downbeats: list[float] = []
    low_body_times: list[float] = []

    for b in rendered.get("beats", []):
        at_s = float(b["atUs"]) * 1e-6
        if str(b.get("realization", "anchored")) == "virtual":
            virtual_beats.append(at_s)
        else:
            anchored_beats.append(at_s)
            tatum_times.append(at_s)
            if bool(b.get("downbeat", False)):
                heavy_times.append(at_s)
            else:
                sec_times.append(at_s)
        if bool(b.get("downbeat", False)):
            downbeats.append(at_s)
        if str(b.get("dominantChannel", "")) == "low_body":
            low_body_times.append(at_s)

    micro_sorted = sorted(rendered.get("microEvents", []), key=lambda m: int(m["atUs"]))
    roll_times: list[float] = []
    roll_spans: list[tuple[float, float]] = []
    for idx, m in enumerate(micro_sorted):
        at_s = float(m["atUs"]) * 1e-6
        tatum_times.append(at_s)
        role = str(m.get("role", ""))
        if role == "heavy":
            heavy_times.append(at_s)
        elif role in ("secondary", "pickup"):
            sec_times.append(at_s)
        if str(m.get("kind", "")).startswith("sub_1_"):
            prev_dt = (at_s - float(micro_sorted[idx - 1]["atUs"]) * 1e-6) if idx > 0 else 1.0
            next_dt = (float(micro_sorted[idx + 1]["atUs"]) * 1e-6 - at_s) if idx + 1 < len(micro_sorted) else 1.0
            if min(prev_dt, next_dt) < 0.055:
                roll_times.append(at_s)
                roll_spans.append((max(0.0, at_s - 0.025), at_s + 0.025))

    return {
        "anchored_beats": anchored_beats,
        "virtual_beats": virtual_beats,
        "heavy_times": heavy_times,
        "sec_times": sec_times,
        "tatum_times": tatum_times,
        "downbeats": downbeats,
        "low_body_times": low_body_times,
        "roll_times": roll_times,
        "roll_spans": roll_spans,
    }


def _extract_gt_targets_from_rendered(
    rendered: dict[str, Any],
    t200: int,
    t400: int,
    t50: int,
) -> dict[str, np.ndarray]:
    """Convert rendered GT beats, microEvents, and breakRangesUs into aligned multi-rate arrays."""
    times_200 = np.arange(t200, dtype=np.float64) / FPS_200
    times_50 = np.arange(t50, dtype=np.float64) / FPS_50
    ev = _collect_gt_event_lists(rendered)

    pulse_active = np.ones(t200, dtype=np.float32)
    for b_lo, b_hi in rendered.get("breakRangesUs", []):
        pulse_active[(times_200 >= float(b_lo) * 1e-6) & (times_200 <= float(b_hi) * 1e-6)] = 0.0

    pulse_attack = splat_gaussian_events(
        np.asarray(ev["anchored_beats"], dtype=np.float64),
        FPS_200,
        t200,
        sigma_frames=TARGET_PULSE_SIGMA_FRAMES_200,
    )
    pulse_mask = np.ones(t200, dtype=np.float32)
    for vt in ev["virtual_beats"]:
        k = int(round(vt * FPS_200))
        pulse_mask[max(0, k - 3) : min(t200, k + 4)] = 0.0

    sigma_pcenter = np.where(pulse_active > 0.5, 0.011, 0.032).astype(np.float32)
    for lt in ev["low_body_times"]:
        k = int(round(lt * FPS_200))
        sigma_pcenter[max(0, k - 6) : min(t200, k + 7)] = 0.020

    hf_roll = splat_gaussian_events(
        np.asarray(ev["roll_times"], dtype=np.float64),
        FPS_400,
        t400,
        sigma_frames=TARGET_ROLL_SIGMA_FRAMES_400,
    )
    roll_prob = np.zeros(t400, dtype=np.float32)
    for r_lo, r_hi in ev["roll_spans"]:
        roll_prob[max(0, int(math.floor(r_lo * FPS_400))) : min(t400, int(math.ceil(r_hi * FPS_400)))] = 1.0
    roll_prob = np.maximum(roll_prob, hf_roll)

    seam_times = [float(s["rangeUs"][0]) * 1e-6 for s in rendered.get("epochSummaries", []) if "rangeUs" in s]
    bar_nov = splat_gaussian_events(np.asarray(ev["downbeats"] + seam_times, dtype=np.float64), FPS_50, t50, sigma_frames=0.9)
    bar_phase = np.zeros(t50, dtype=np.float32)
    bar_index = np.full(t50, -1, dtype=np.int64)
    bar_mask = np.zeros(t50, dtype=np.float32)
    db_sorted = sorted(set(ev["downbeats"]))
    for b_idx in range(len(db_sorted) - 1):
        t0, t1 = db_sorted[b_idx], db_sorted[b_idx + 1]
        if 0.35 <= (t1 - t0) <= 6.5:
            in_bar = (times_50 >= t0) & (times_50 < t1)
            bar_phase[in_bar] = ((times_50[in_bar] - t0) / (t1 - t0)).astype(np.float32)
            bar_index[in_bar] = b_idx
            bar_mask[in_bar] = 1.0

    return {
        "pulse_attack": pulse_attack,
        "pulse_attack_mask": pulse_mask,
        "accent_heavy": splat_gaussian_events(
            np.asarray(ev["heavy_times"], dtype=np.float64),
            FPS_200,
            t200,
            sigma_frames=TARGET_ACCENT_SIGMA_FRAMES_200,
        ),
        "accent_sec": splat_gaussian_events(
            np.asarray(ev["sec_times"], dtype=np.float64),
            FPS_200,
            t200,
            sigma_frames=TARGET_ACCENT_SIGMA_FRAMES_200,
        ),
        "tatum_fine": splat_gaussian_events(
            np.asarray(ev["tatum_times"], dtype=np.float64),
            FPS_200,
            t200,
            sigma_frames=TARGET_TATUM_SIGMA_FRAMES_200,
        ),
        "pulse_active": pulse_active,
        "sigma_pcenter": sigma_pcenter,
        "hf_roll_density": hf_roll,
        "roll_prob_400": roll_prob,
        "bar_novelty_50": bar_nov,
        "bar_phase_50": bar_phase,
        "bar_index_50": bar_index,
        "bar_mask_50": bar_mask,
    }


def load_train_gt_tracks(
    *,
    track_ids: tuple[str, ...] | None = None,
    gt_batch_dir: Path = DEFAULT_GT_BATCH_DIR,
    session_roots: tuple[Path, ...] = DEFAULT_SESSION_ROOTS,
    cache_dir: Path | None = None,
) -> list[CachedGTTrack]:
    """Load and cache all verified train-split Neon GTs (blind holdout tracks strictly forbidden)."""
    sources = discover_train_gt_sources(
        track_ids=track_ids,
        gt_batch_dir=gt_batch_dir,
        session_roots=session_roots,
    )
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    tracks: list[CachedGTTrack] = []
    for src in sources:
        assert_not_holdout(src.track_id)
        safe_key = src.track_id.replace("/", "_")
        cache_file = (cache_dir / f"gt_train_{safe_key}.npz") if cache_dir is not None else None
        if cache_file is not None and cache_file.is_file():
            z = np.load(cache_file)
            tracks.append(
                CachedGTTrack(
                    track_id=src.track_id,
                    duration_s=float(z["duration_s"]),
                    feat_200=z["feat_200"],
                    feat_400=z["feat_400"],
                    pulse_attack=z["pulse_attack"],
                    pulse_attack_mask=z["pulse_attack_mask"],
                    accent_heavy=z["accent_heavy"],
                    accent_sec=z["accent_sec"],
                    tatum_fine=z["tatum_fine"],
                    pulse_active=z["pulse_active"],
                    sigma_pcenter=z["sigma_pcenter"],
                    hf_roll_density=z["hf_roll_density"],
                    roll_prob_400=z["roll_prob_400"],
                    bar_novelty_50=z["bar_novelty_50"],
                    bar_phase_50=z["bar_phase_50"],
                    bar_index_50=z["bar_index_50"],
                    bar_mask_50=z["bar_mask_50"],
                )
            )
            continue

        raw_json = json.loads(src.rendered_json_path.read_text(encoding="utf-8"))
        rendered = raw_json[src.rendered_key] if src.rendered_key is not None else raw_json
        stereo, sr = load_audio_segment(src.audio_path, target_sr=TARGET_SR)
        feats = extract_multirate_features(stereo, sr, include_alignment_caches=False)
        tgts = _extract_gt_targets_from_rendered(
            rendered,
            feats.feat_200.shape[1],
            feats.feat_400.shape[1],
            len(feats.times_50),
        )
        item = CachedGTTrack(
            track_id=src.track_id,
            duration_s=feats.duration_s,
            feat_200=feats.feat_200,
            feat_400=feats.feat_400,
            **tgts,
        )
        if cache_file is not None:
            np.savez(
                cache_file,
                duration_s=np.float64(item.duration_s),
                feat_200=item.feat_200,
                feat_400=item.feat_400,
                **tgts,
            )
        tracks.append(item)
    return tracks


_FEAT_INT8_SCALE = 6.0 / 127.0


def _quantize_feat_int8(feat: np.ndarray) -> np.ndarray:
    q = np.rint(np.clip(feat, -6.0, 6.0) / _FEAT_INT8_SCALE)
    return np.clip(q, -127, 127).astype(np.int8)


def _dequantize_feat_int8(q: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) * np.float32(_FEAT_INT8_SCALE)).astype(np.float32)


def pack_train_gt_features(
    out_npz: Path,
    *,
    track_ids: tuple[str, ...] | None = None,
    gt_batch_dir: Path = DEFAULT_GT_BATCH_DIR,
    session_roots: tuple[Path, ...] = DEFAULT_SESSION_ROOTS,
    variants: tuple[str, ...] = ("clean", "hpss", "disperser"),
    seed: int = 2026,
) -> dict[str, Any]:
    """Pre-extract compact derived 200/400/50 Hz features + labels for train-split GTs (zero raw audio)."""
    sources = discover_train_gt_sources(
        track_ids=track_ids,
        gt_batch_dir=gt_batch_dir,
        session_roots=session_roots,
    )
    rng = np.random.default_rng(seed)
    arrays: dict[str, Any] = {}
    manifest_tracks: list[dict[str, Any]] = []

    for idx_t, src in enumerate(sources):
        assert_not_holdout(src.track_id)
        verify_neural_train_split(src.track_id)
        raw_json = json.loads(src.rendered_json_path.read_text(encoding="utf-8"))
        rendered = raw_json[src.rendered_key] if src.rendered_key is not None else raw_json
        stereo, sr = load_audio_segment(src.audio_path, target_sr=TARGET_SR)

        base_feats = extract_multirate_features(stereo, sr, include_alignment_caches=False)
        t200 = base_feats.feat_200.shape[1]
        t400 = base_feats.feat_400.shape[1]
        t50 = len(base_feats.times_50)
        tgts = _extract_gt_targets_from_rendered(rendered, t200, t400, t50)

        prefix = f"t{idx_t}"
        for k, arr in tgts.items():
            arrays[f"{prefix}_{k}"] = arr

        variant_records: list[dict[str, Any]] = []
        for v_name in variants:
            disp_lag = 0.0
            if v_name == "clean":
                v_feats = base_feats
            elif v_name == "hpss":
                harm_stereo = hpss_harmonic_residual(stereo, sr, rng, soft_reverb=(idx_t % 2 == 1))
                v_feats = extract_multirate_features(harm_stereo, sr, include_alignment_caches=False)
            elif v_name == "hpss_soft":
                harm_stereo = hpss_harmonic_residual(stereo, sr, rng, soft_reverb=True)
                v_feats = extract_multirate_features(harm_stereo, sr, include_alignment_caches=False)
            elif v_name == "disperser":
                disp_stereo, disp_lag = apply_disperser_stereo(stereo, sr, rng, min_lag_ms=25.0, max_lag_ms=105.0)
                v_feats = extract_multirate_features(disp_stereo, sr, include_alignment_caches=False)
            else:
                raise ValueError(f"Unknown GT pack variant: {v_name!r}")

            arrays[f"{prefix}_v_{v_name}_f200"] = _quantize_feat_int8(v_feats.feat_200[:, :t200])
            arrays[f"{prefix}_v_{v_name}_f400"] = _quantize_feat_int8(v_feats.feat_400[:, :t400])
            variant_records.append({"name": v_name, "disp_lag_s": round(float(disp_lag), 6)})

        manifest_tracks.append(
            {
                "prefix": prefix,
                "track_id": src.track_id,
                "duration_s": round(float(base_feats.duration_s), 4),
                "variants": variant_records,
            }
        )

    manifest = {
        "schema": "ensomi.rhythm_v2.gt_train_feature_pack.v3",
        "feature_version": "v2",
        "feat_dim_200": FEAT_DIM_200,
        "quantized_int8": True,
        "tracks": manifest_tracks,
    }
    arrays["manifest_json"] = np.array(json.dumps(manifest))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    return {
        "out_npz": str(out_npz),
        "size_bytes": int(out_npz.stat().st_size),
        "track_count": len(manifest_tracks),
        "variant_count": sum(len(t["variants"]) for t in manifest_tracks),
        "track_ids": [t["track_id"] for t in manifest_tracks],
    }


def load_packed_train_gt_bundle(pack_path: Path) -> list[CachedGTTrack]:
    """Load derived 200/400/50 Hz train-split GT bundle with strict blind-holdout verification."""
    z = np.load(pack_path, allow_pickle=False)
    manifest = json.loads(str(z["manifest_json"].item()))
    tracks: list[CachedGTTrack] = []
    for rec in manifest["tracks"]:
        tid = str(rec["track_id"])
        assert_not_holdout(tid)
        verify_neural_train_split(tid)
        p = str(rec["prefix"])
        pulse_active = z[f"{p}_pulse_active"].astype(np.float32)
        base_sigma = z[f"{p}_sigma_pcenter"].astype(np.float32)
        for vrec in rec["variants"]:
            v_name = str(vrec["name"])
            disp_val = float(vrec.get("disp_lag_s", 0.0))
            f200 = _dequantize_feat_int8(z[f"{p}_v_{v_name}_f200"])
            f400 = _dequantize_feat_int8(z[f"{p}_v_{v_name}_f400"])
            sigma = (
                np.clip(base_sigma + 0.010, 0.008, 0.042).astype(np.float32)
                if v_name.startswith("hpss")
                else base_sigma.copy()
            )
            # Supervise disp_lag_s ONLY on synthetic Disperser augmentations (NEVER zero-poison real clean tracks!)
            disp_arr = (pulse_active * np.float32(disp_val)).astype(np.float32)
            disp_m = pulse_active.copy() if v_name == "disperser" else np.zeros_like(pulse_active)
            tracks.append(
                CachedGTTrack(
                    track_id=tid,
                    duration_s=float(rec["duration_s"]),
                    feat_200=f200,
                    feat_400=f400,
                    pulse_attack=z[f"{p}_pulse_attack"].astype(np.float32),
                    pulse_attack_mask=z[f"{p}_pulse_attack_mask"].astype(np.float32),
                    accent_heavy=z[f"{p}_accent_heavy"].astype(np.float32),
                    accent_sec=z[f"{p}_accent_sec"].astype(np.float32),
                    tatum_fine=z[f"{p}_tatum_fine"].astype(np.float32),
                    pulse_active=pulse_active,
                    sigma_pcenter=sigma,
                    hf_roll_density=z[f"{p}_hf_roll_density"].astype(np.float32),
                    roll_prob_400=z[f"{p}_roll_prob_400"].astype(np.float32),
                    bar_novelty_50=z[f"{p}_bar_novelty_50"].astype(np.float32),
                    bar_phase_50=z[f"{p}_bar_phase_50"].astype(np.float32),
                    bar_index_50=z[f"{p}_bar_index_50"].astype(np.int64),
                    bar_mask_50=z[f"{p}_bar_mask_50"].astype(np.float32),
                    variant=v_name,
                    disp_lag_s=disp_arr,
                    disp_mask=disp_m,
                )
            )
    return tracks


def _pad_or_resample_1d(arr: np.ndarray, lo: int, src_len: int, out_len: int, fill: float = 0.0) -> np.ndarray:
    seg = arr[lo : lo + src_len]
    if len(seg) < src_len:
        padded = np.full(src_len, fill, dtype=arr.dtype)
        padded[: len(seg)] = seg
        seg = padded
    if src_len == out_len:
        return seg.copy()
    if np.issubdtype(arr.dtype, np.integer):
        idx = np.rint(np.linspace(0, max(0, src_len - 1), out_len)).astype(np.int64)
        return seg[idx].astype(arr.dtype, copy=True)
    x_old = np.linspace(0.0, 1.0, src_len, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, out_len, dtype=np.float64)
    return np.interp(x_new, x_old, seg.astype(np.float64)).astype(arr.dtype)


def _pad_or_resample_2d(arr: np.ndarray, lo: int, src_len: int, out_len: int) -> np.ndarray:
    seg = arr[:, lo : lo + src_len]
    if seg.shape[1] < src_len:
        padded = np.zeros((arr.shape[0], src_len), dtype=arr.dtype)
        padded[:, : seg.shape[1]] = seg
        seg = padded
    if src_len == out_len:
        return seg.copy()
    pos = np.linspace(0.0, float(max(0, src_len - 1)), out_len, dtype=np.float32)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(src_len - 1, i0 + 1)
    w = (pos - i0)[None, :]
    return (seg[:, i0] * (1.0 - w) + seg[:, i1] * w).astype(arr.dtype)


def slice_gt_chunk(
    track: CachedGTTrack,
    start_50: int,
    chunk_s: float = 8.0,
    *,
    tempo_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """Slice an exact (or tempo-stretched) aligned chunk from a CachedGTTrack on 50 Hz boundaries."""
    t50_len = int(round(chunk_s * FPS_50))
    t200_len = t50_len * 4
    t400_len = t200_len * 2

    scale = float(np.clip(tempo_scale, 0.70, 1.35))
    src50_len = t50_len if abs(scale - 1.0) < 1e-3 else max(40, int(round(t50_len / scale)))
    src200_len = src50_len * 4
    src400_len = src200_len * 2

    max_s50 = max(0, track.bar_novelty_50.shape[0] - src50_len)
    s50 = max(0, min(start_50, max_s50))
    s200 = s50 * 4
    s400 = s200 * 2

    stretched = src50_len != t50_len
    if track.disp_lag_s is not None and track.disp_mask is not None and not stretched:
        disp_lag = _pad_or_resample_1d(track.disp_lag_s, s200, src200_len, t200_len)
        disp_mask = _pad_or_resample_1d(track.disp_mask, s200, src200_len, t200_len)
    else:
        disp_lag = np.zeros(t200_len, dtype=np.float32)
        disp_mask = np.zeros(t200_len, dtype=np.float32)

    roll_mask = (
        np.ones(t400_len, dtype=np.float32)
        if abs(scale - 1.0) <= 0.08
        else np.zeros(t400_len, dtype=np.float32)
    )
    pulse_act_chunk = _pad_or_resample_1d(track.pulse_active, s200, src200_len, t200_len)
    return {
        "feat_200": _pad_or_resample_2d(track.feat_200, s200, src200_len, t200_len),
        "feat_400": _pad_or_resample_2d(track.feat_400, s400, src400_len, t400_len),
        "pulse_attack": _pad_or_resample_1d(track.pulse_attack, s200, src200_len, t200_len),
        "pulse_attack_mask": _pad_or_resample_1d(track.pulse_attack_mask, s200, src200_len, t200_len, fill=0.0),
        "accent_heavy": _pad_or_resample_1d(track.accent_heavy, s200, src200_len, t200_len),
        "accent_sec": _pad_or_resample_1d(track.accent_sec, s200, src200_len, t200_len),
        "accent_mask": np.ones(t200_len, dtype=np.float32),
        "tatum_fine": _pad_or_resample_1d(track.tatum_fine, s200, src200_len, t200_len),
        "tatum_mask": np.ones(t200_len, dtype=np.float32),
        "pulse_active": pulse_act_chunk,
        "pulse_active_mask": np.ones(t200_len, dtype=np.float32),
        "non_musical_break_mask": (pulse_act_chunk < 0.1).astype(np.float32),
        "sigma_pcenter": _pad_or_resample_1d(track.sigma_pcenter, s200, src200_len, t200_len, fill=0.015),
        "sigma_mask": np.ones(t200_len, dtype=np.float32),
        "disp_lag_s": disp_lag,
        "disp_mask": disp_mask,
        "hf_roll_density": _pad_or_resample_1d(track.hf_roll_density, s400, src400_len, t400_len),
        "roll_prob_400": _pad_or_resample_1d(track.roll_prob_400, s400, src400_len, t400_len),
        "roll_mask": roll_mask,
        "bar_novelty_50": _pad_or_resample_1d(track.bar_novelty_50, s50, src50_len, t50_len),
        "bar_phase_50": _pad_or_resample_1d(track.bar_phase_50, s50, src50_len, t50_len),
        "bar_index_50": _pad_or_resample_1d(track.bar_index_50, s50, src50_len, t50_len, fill=-1),
        "bar_mask_50": _pad_or_resample_1d(track.bar_mask_50, s50, src50_len, t50_len, fill=0.0),
        "is_chart": np.float32(0.0),
    }


def sample_gt_chunk_start_50(
    track: CachedGTTrack,
    src50_len: int,
    rng: np.random.Generator,
    *,
    break_boundary_prob: float = 0.35,
    soft_attack_prob: float = 0.25,
) -> int:
    """Sample a 50 Hz start index balancing break boundaries, soft-attack spans, and uniform coverage."""
    n50 = int(track.bar_novelty_50.shape[0])
    max_s50 = max(0, n50 - src50_len)
    if max_s50 <= 0:
        return 0

    act_50 = track.pulse_active[::4][:n50]
    sig_50 = track.sigma_pcenter[::4][:n50]
    u = float(rng.random())

    if u < break_boundary_prob:
        brk_idx = np.flatnonzero(act_50 < 0.5)
        if brk_idx.size > 0:
            seams = np.flatnonzero(np.abs(np.diff((act_50 >= 0.5).astype(np.int8))) > 0) + 1
            if seams.size > 0 and rng.random() < 0.68:
                anchor = int(seams[int(rng.integers(0, seams.size))])
                offset = int(rng.uniform(0.20, 0.80) * src50_len)
            else:
                anchor = int(brk_idx[int(rng.integers(0, brk_idx.size))])
                offset = int(rng.uniform(0.15, 0.85) * src50_len)
            return int(max(0, min(max_s50, anchor - offset)))
    elif u < break_boundary_prob + soft_attack_prob:
        soft_idx = np.flatnonzero((act_50 >= 0.5) & (sig_50 >= 0.018))
        if soft_idx.size > 0:
            anchor = int(soft_idx[int(rng.integers(0, soft_idx.size))])
            offset = int(rng.uniform(0.15, 0.85) * src50_len)
            return int(max(0, min(max_s50, anchor - offset)))

    return int(rng.integers(0, max_s50 + 1))


def sample_gt_batch_items(
    gt_tracks: list[CachedGTTrack],
    n_gt: int,
    chunk_s: float,
    rng: np.random.Generator,
    augment_fn: Any,
) -> tuple[list[dict[str, np.ndarray]], list[tuple[int, int, np.ndarray, np.ndarray]]]:
    """Sample `n_gt` GT chunks, pairing Disperser variants with their exact matched clean twins for delta loss."""
    items: list[dict[str, np.ndarray]] = []
    pairs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    if n_gt <= 0 or not gt_tracks:
        return items, pairs

    t50_len = int(round(chunk_s * FPS_50))
    clean_by_id = {t.track_id: t for t in gt_tracks if t.variant == "clean"}
    non_disp = [t for t in gt_tracks if t.variant != "disperser"]

    while len(items) < n_gt:
        rem = n_gt - len(items)
        pool = gt_tracks if rem >= 2 else (non_disp if non_disp else gt_tracks)
        tr = pool[int(rng.integers(0, len(pool)))]
        if tr.variant == "disperser" and rem >= 2 and tr.track_id in clean_by_id:
            s50 = sample_gt_chunk_start_50(tr, t50_len, rng)
            clean_raw = slice_gt_chunk(clean_by_id[tr.track_id], s50, chunk_s=chunk_s, tempo_scale=1.0)
            wet_raw = slice_gt_chunk(tr, s50, chunk_s=chunk_s, tempo_scale=1.0)
            delta_s = wet_raw["disp_lag_s"].copy()
            pair_mask = wet_raw["disp_mask"].copy()
            # Supervise paired real Disperser strictly via delta loss (zero unpaired real-domain positive bias)
            wet_raw["disp_mask"] = np.zeros_like(wet_raw["disp_mask"])
            aug_seed = int(rng.integers(0, 2**31 - 1))
            idx_c = len(items)
            items.append(augment_fn(clean_raw, np.random.default_rng(aug_seed)))
            items.append(augment_fn(wet_raw, np.random.default_rng(aug_seed)))
            pairs.append((idx_c + 1, idx_c, delta_s, pair_mask))
            continue

        tempo_scale = float(rng.uniform(0.72, 1.28)) if (tr.variant != "disperser" and rng.random() < 0.50) else 1.0
        src50_len = max(40, int(round(t50_len / tempo_scale)))
        s50 = sample_gt_chunk_start_50(tr, src50_len, rng)
        raw = slice_gt_chunk(tr, s50, chunk_s=chunk_s, tempo_scale=tempo_scale)
        items.append(augment_fn(raw, rng))
    return items, pairs
