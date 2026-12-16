# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Ranked osu! chart corpus loader with strict holdout exclusion and zero inferred downbeats.

Streams note-head onsets, chord/hitsound prominence peaks, and active-vs-break spans from
`dataset/0/` (4K mania) and `dataset/std-taiko/` (std/taiko) while strictly excluding all
`hard-holdout-v1` recordings and any recording matching `contracts.GT_HOLDOUT_TRACK_IDS`.
Supervision is consumed via exact global-song-offset delta_song marginalization (LogSumExp).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import soundfile as sf

from ..contracts import GT_HOLDOUT_TRACK_IDS, assert_not_holdout
from .base import verify_neural_train_split
from .features import FPS_50, FPS_200, TARGET_SR, extract_multirate_features, load_audio_segment
from .synth_dsp import apply_disperser_stereo, hpss_harmonic_residual
from .synth_generator import splat_gaussian_events

DEFAULT_CHART_ROOTS: tuple[Path, ...] = (
    Path("/Users/l/ensomi/ensomi-model/dataset/0"),
    Path("/Users/l/ensomi/ensomi-model/dataset/std-taiko"),
)
DEFAULT_HARD_HOLDOUT_PATH = Path(
    "/Users/l/ensomi/ensomi-model/artifacts/n1-eval/hard-holdout-v1/membership.json"
)
DEFAULT_EXTRA_EXCLUSION_FILES: tuple[Path, ...] = (
    Path("/Users/l/ensomi/ensomi-model/artifacts/bulk/music-dedup-20261015/holdout-matches.json"),
    Path("/Users/l/ensomi/ensomi-model/artifacts/n1-night-20261018/inputs/holdout-matches.json"),
    Path("/Users/l/ensomi/ensomi-model/artifacts/n1-night-20261018/inputs/groups.json"),
    Path("/Users/l/ensomi/ensomi-model/artifacts/n1-inventory-20261015/holdout_check.json"),
    Path("/Users/l/ensomi/ensomi-model/artifacts/timing-20261009/opt/holdout/holdout.csv"),
    Path("/Users/l/ensomi/ensomi-model/artifacts/timing-20261009/opt/holdout/holdout_sha256.txt"),
)
SEALED_EXTRA_SET_IDS: frozenset[str] = frozenset({"40233"})
DEFAULT_GT_BATCH_DIR = Path("/Users/l/ensomi/ensomi-model/artifacts/rhythm-gt-batch-20261214")
AUDIO_EXTS: frozenset[str] = frozenset({".mp3", ".ogg", ".wav", ".flac"})
SET_ID_RE = re.compile(r"(\d{5,10})")


@dataclass(frozen=True)
class HoldoutExclusionIndex:
    """Set of forbidden beatmapset IDs and audio SHA-256 hashes excluded from chart training."""

    excluded_set_ids: frozenset[str]
    excluded_audio_sha256: frozenset[str]


@dataclass(frozen=True)
class ChartSetEntry:
    """Indexed beatmapset ready for streaming chunk extraction."""

    set_id: str
    corpus: str
    audio_path: Path
    osu_paths: tuple[Path, ...]


def _ingest_extra_exclusion_file(path: Path, bad_ids: set[str], bad_shas: set[str]) -> None:
    if not path.is_file():
        return
    if path.suffix.lower() == ".txt":
        for line in path.read_text(encoding="utf-8").splitlines():
            digest = line.strip().lower()
            if len(digest) == 64:
                bad_shas.add(digest)
        return
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                sha = str(row.get("audio_sha256", "")).strip().lower()
                if sha:
                    bad_shas.add(sha)
                rel = str(row.get("audio_rel", ""))
                for m in SET_ID_RE.findall(rel):
                    bad_ids.add(m)
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        for grp in data:
            mems = grp.get("members", []) if isinstance(grp, dict) else []
            if any(bool(m.get("holdout")) for m in mems) or "holdout-matches" in path.name:
                for m in mems:
                    if m.get("set_id"):
                        bad_ids.add(str(m["set_id"]).strip())
                    if m.get("sha256"):
                        bad_shas.add(str(m["sha256"]).strip().lower())
    elif isinstance(data, dict):
        for sid in data.get("all_new_hold_set_ids", []):
            bad_ids.add(str(sid).strip())
        for sid in data.get("excluded_set_ids", []):
            bad_ids.add(str(sid).strip())
        for sha in data.get("excluded_audio_sha256", []):
            bad_shas.add(str(sha).strip().lower())


def build_holdout_exclusion_index(
    *,
    hard_holdout_path: Path = DEFAULT_HARD_HOLDOUT_PATH,
    gt_batch_dir: Path = DEFAULT_GT_BATCH_DIR,
    extra_exclusion_files: tuple[Path, ...] = DEFAULT_EXTRA_EXCLUSION_FILES,
    sealed_set_dirs: tuple[Path, ...] = (Path("/Users/l/ensomi/ensomi-model/dataset/std-taiko/40233"),),
) -> HoldoutExclusionIndex:
    """Collect forbidden beatmapset IDs and audio SHA-256 hashes from all sealed/holdout manifests."""
    bad_ids: set[str] = set(SEALED_EXTRA_SET_IDS)
    bad_shas: set[str] = set()

    if hard_holdout_path.is_file():
        data = json.loads(hard_holdout_path.read_text(encoding="utf-8"))
        for member in data.get("members", []):
            for s in member.get("sets", []):
                if s.get("set_id"):
                    bad_ids.add(str(s["set_id"]).strip())
                if s.get("audio_sha256"):
                    bad_shas.add(str(s["audio_sha256"]).strip().lower())

    for extra_path in extra_exclusion_files:
        _ingest_extra_exclusion_file(extra_path, bad_ids, bad_shas)

    for sdir in sealed_set_dirs:
        if sdir.is_dir():
            bad_ids.add(sdir.name.strip())
            for f in sdir.iterdir():
                if f.is_file() and f.suffix.lower() in AUDIO_EXTS:
                    bad_shas.add(_file_sha256(f))

    # Dynamically extract SHA-256 and numeric beatmapset IDs from GT_HOLDOUT_TRACK_IDS metadata only
    for holdout_tid in sorted(GT_HOLDOUT_TRACK_IDS):
        prov_path = gt_batch_dir / holdout_tid / "provenance.json"
        if not prov_path.is_file():
            continue
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        track = prov.get("track", {})
        sha = str(track.get("audioSha256", "")).strip().lower()
        if sha:
            bad_shas.add(sha)
        src_path = str(track.get("sourcePath", ""))
        for m in SET_ID_RE.findall(Path(src_path).name):
            bad_ids.add(m)
        net_id = str(track.get("neteaseId", ""))
        for m in SET_ID_RE.findall(net_id):
            bad_ids.add(m)

    return HoldoutExclusionIndex(
        excluded_set_ids=frozenset(bad_ids),
        excluded_audio_sha256=frozenset(bad_shas),
    )


def save_holdout_exclusion_index(index: HoldoutExclusionIndex, out_path: Path) -> None:
    """Serialize a HoldoutExclusionIndex to JSON for portable Colab enforcement."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "ensomi.rhythm_v2.holdout_exclusion_index.v1",
        "excluded_set_ids": sorted(index.excluded_set_ids),
        "excluded_audio_sha256": sorted(index.excluded_audio_sha256),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_holdout_exclusion_index(path: Path) -> HoldoutExclusionIndex:
    """Load a serialized HoldoutExclusionIndex JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return HoldoutExclusionIndex(
        excluded_set_ids=frozenset(str(x).strip() for x in payload.get("excluded_set_ids", [])) | SEALED_EXTRA_SET_IDS,
        excluded_audio_sha256=frozenset(str(x).strip().lower() for x in payload.get("excluded_audio_sha256", [])),
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 18)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _find_audio_in_set_dir(set_dir: Path) -> Path | None:
    preferred = set_dir / "audio.mp3"
    if preferred.is_file():
        return preferred
    candidates = [p for p in sorted(set_dir.iterdir()) if p.is_file() and p.suffix.lower() in AUDIO_EXTS]
    if not candidates:
        return None
    # Pick largest audio file (avoiding tiny hitsound .wav files)
    return max(candidates, key=lambda p: p.stat().st_size)


def scan_clean_chart_corpus(
    roots: tuple[Path, ...] = DEFAULT_CHART_ROOTS,
    *,
    exclusions: HoldoutExclusionIndex | None = None,
    max_sets: int | None = None,
    seed: int = 42,
) -> list[ChartSetEntry]:
    """Scan beatmapset directories while strictly excluding holdout set IDs."""
    excl = exclusions if exclusions is not None else build_holdout_exclusion_index()
    entries: list[ChartSetEntry] = []

    for root in roots:
        if not root.is_dir():
            continue
        corpus_name = root.name
        for set_dir in sorted(root.iterdir()):
            if not set_dir.is_dir():
                continue
            set_id = set_dir.name.strip()
            if set_id in excl.excluded_set_ids:
                continue
            assert_not_holdout(set_id)
            verify_neural_train_split(set_id)
            audio = _find_audio_in_set_dir(set_dir)
            if audio is None:
                continue
            osu_files = tuple(sorted(set_dir.glob("*.osu")))
            if not osu_files:
                continue
            entries.append(ChartSetEntry(set_id=set_id, corpus=corpus_name, audio_path=audio, osu_paths=osu_files))

    if max_sets is not None and len(entries) > max_sets:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(entries), size=max_sets, replace=False)
        entries = [entries[int(i)] for i in sorted(chosen)]
    return entries


def parse_osu_note_heads(osu_paths: tuple[Path, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Parse strictly HitObject note-head times (s) and heavy chord/hitsound peak times (s).

    NEVER parses TimingPoints for downbeats or BPM folding.
    """
    counts_by_ms: dict[int, int] = {}
    hitsound_heavy_ms: set[int] = set()

    # Select up to 2 densest charts per beatmapset to capture complete tatum note-heads cleanly
    ordered = sorted(osu_paths, key=lambda p: p.stat().st_size, reverse=True)[:2]
    for path in ordered:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        in_hits = False
        per_chart_ms: dict[int, int] = {}
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("["):
                in_hits = line == "[HitObjects]"
                continue
            if not in_hits:
                continue
            parts = line.split(",")
            if len(parts) < 5:
                continue
            try:
                t_ms = int(float(parts[2]))
                hs = int(parts[4])
            except ValueError:
                continue
            if t_ms < 0:
                continue
            # Bucket to nearest 5 ms (zero-bias rounding) to merge tiny rounding noise across difficulties
            bucket = int(round(t_ms / 5.0)) * 5
            per_chart_ms[bucket] = per_chart_ms.get(bucket, 0) + 1
            if (hs & 14) != 0:  # whistle / finish / clap accent hitsound
                hitsound_heavy_ms.add(bucket)
        for b_ms, cnt in per_chart_ms.items():
            counts_by_ms[b_ms] = max(counts_by_ms.get(b_ms, 0), cnt)

    if not counts_by_ms:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    all_ms = sorted(counts_by_ms.keys())
    note_s = np.asarray(all_ms, dtype=np.float64) * 1e-3
    heavy_ms = [m for m in all_ms if counts_by_ms[m] >= 2 or m in hitsound_heavy_ms]
    heavy_s = np.asarray(heavy_ms, dtype=np.float64) * 1e-3
    return note_s, heavy_s


def _fit_2d_feat(arr: np.ndarray, length: int, dtype: Any) -> np.ndarray:
    if arr.shape[1] >= length:
        return arr[:, :length].astype(dtype, copy=True)
    out = np.zeros((arr.shape[0], length), dtype=dtype)
    out[:, : arr.shape[1]] = arr.astype(dtype, copy=False)
    return out


def _build_chart_sample_dict(
    stereo: np.ndarray,
    sr: int,
    local_notes: np.ndarray,
    local_heavy: np.ndarray,
    chunk_s: float,
    rng: np.random.Generator,
    *,
    hpss_prob: float,
    disperser_prob: float,
    feat_dtype: Any,
    force_mode: str | None = None,
    pair_id: int = -1,
    pair_role: int = 0,
) -> tuple[str, dict[str, np.ndarray]]:
    aug_mode = "clean"
    disp_lag_val = 0.0
    if force_mode is not None:
        aug_mode = force_mode
    else:
        u = float(rng.random())
        if u < hpss_prob:
            aug_mode = "hpss"
        elif u < hpss_prob + disperser_prob:
            aug_mode = "disperser"

    if aug_mode == "hpss":
        stereo = hpss_harmonic_residual(stereo, sr, rng, soft_reverb=None)
    elif aug_mode == "disperser":
        stereo, disp_lag_val = apply_disperser_stereo(stereo, sr, rng, min_lag_ms=20.0, max_lag_ms=110.0)

    feats = extract_multirate_features(stereo, sr, start_s=0.0, include_alignment_caches=False)
    t50_len = int(round(chunk_s * FPS_50))
    t200_len = t50_len * 4
    t400_len = t200_len * 2

    sig_tatum = 0.85 if aug_mode == "hpss" else 0.70
    sig_heavy = 0.90 if aug_mode == "hpss" else 0.74
    tatum = splat_gaussian_events(local_notes, FPS_200, t200_len, sigma_frames=sig_tatum)
    heavy = splat_gaussian_events(local_heavy, FPS_200, t200_len, sigma_frames=sig_heavy)
    heavy_mask = np.ones(t200_len, dtype=np.float32) if len(local_heavy) >= 2 else np.zeros(t200_len, dtype=np.float32)

    times_200 = np.arange(t200_len, dtype=np.float64) / FPS_200
    pulse_active = np.zeros(t200_len, dtype=np.float32)
    pulse_active_mask = np.zeros(t200_len, dtype=np.float32)
    for i in range(len(local_notes) - 1):
        a, b = float(local_notes[i]), float(local_notes[i + 1])
        gap = b - a
        # Only mark actively charted spans (gap <= 1.8 s); NEVER label unverified osu! gaps as breaks
        if gap <= 1.8:
            in_span = (times_200 >= a) & (times_200 <= b)
            pulse_active[in_span] = 1.0
            pulse_active_mask[in_span] = 1.0

    # Supervise disp_lag_s ONLY when synthetic Disperser augmentation is applied (fix clean-chart poisoning!)
    disp_mask = (pulse_active * pulse_active_mask) if aug_mode == "disperser" else np.zeros(t200_len, dtype=np.float32)
    disp_lag = (pulse_active * np.float32(disp_lag_val)).astype(np.float32)

    sample = {
        "feat_200": _fit_2d_feat(feats.feat_200, t200_len, feat_dtype),
        "feat_400": _fit_2d_feat(feats.feat_400, t400_len, feat_dtype),
        "pulse_attack": np.zeros(t200_len, dtype=np.float32),
        "pulse_attack_mask": np.zeros(t200_len, dtype=np.float32),
        "accent_heavy": heavy,
        "accent_sec": np.zeros(t200_len, dtype=np.float32),
        "accent_mask": heavy_mask,
        "tatum_fine": tatum,
        "tatum_mask": np.ones(t200_len, dtype=np.float32),
        "pulse_active": pulse_active,
        "pulse_active_mask": pulse_active_mask,
        "non_musical_break_mask": np.zeros(t200_len, dtype=np.float32),
        "sigma_pcenter": np.full(t200_len, 0.024 if aug_mode == "hpss" else 0.014, dtype=np.float32),
        "sigma_mask": np.zeros(t200_len, dtype=np.float32),
        "disp_lag_s": disp_lag,
        "disp_mask": disp_mask,
        "hf_roll_density": np.zeros(t400_len, dtype=np.float32),
        "roll_prob_400": np.zeros(t400_len, dtype=np.float32),
        "roll_mask": np.zeros(t400_len, dtype=np.float32),
        "bar_novelty_50": np.zeros(t50_len, dtype=np.float32),
        "bar_phase_50": np.zeros(t50_len, dtype=np.float32),
        "bar_index_50": np.full(t50_len, -1, dtype=np.int64),
        "bar_mask_50": np.zeros(t50_len, dtype=np.float32),
        "is_chart": np.float32(1.0),
        "disp_pair_id": np.int64(pair_id),
        "disp_pair_role": np.int64(pair_role),
    }
    return aug_mode, sample


def extract_chart_chunk(
    entry: ChartSetEntry,
    rng: np.random.Generator,
    *,
    exclusions: HoldoutExclusionIndex,
    chunk_s: float = 8.0,
    hpss_prob: float = 0.35,
    disperser_prob: float = 0.20,
    feat_dtype: Any = np.float32,
) -> dict[str, np.ndarray] | None:
    """Decode one verified non-holdout chart chunk with optional HPSS/Disperser augmentation."""
    res = _extract_chart_chunk_with_mode(
        entry,
        rng,
        exclusions=exclusions,
        chunk_s=chunk_s,
        hpss_prob=hpss_prob,
        disperser_prob=disperser_prob,
        feat_dtype=feat_dtype,
        pair_id=-1,
    )
    return None if not res else res[-1][1]


def _extract_chart_chunk_with_mode(
    entry: ChartSetEntry,
    rng: np.random.Generator,
    *,
    exclusions: HoldoutExclusionIndex,
    chunk_s: float,
    hpss_prob: float,
    disperser_prob: float,
    feat_dtype: Any,
    pair_id: int = -1,
) -> list[tuple[str, dict[str, np.ndarray]]] | None:
    if entry.set_id in exclusions.excluded_set_ids:
        return None
    assert_not_holdout(entry.set_id)
    if exclusions.excluded_audio_sha256:
        if _file_sha256(entry.audio_path) in exclusions.excluded_audio_sha256:
            return None

    note_s, heavy_s = parse_osu_note_heads(entry.osu_paths)
    if len(note_s) < 20:
        return None

    try:
        dur_s = float(sf.info(str(entry.audio_path)).duration)
    except Exception:
        return None
    if dur_s < chunk_s + 2.0:
        return None

    lo_bound = max(0.5, float(note_s[0]) - 0.5)
    hi_bound = min(dur_s - chunk_s - 0.5, float(note_s[-1]) - chunk_s * 0.5)
    start_s = max(0.0, min(dur_s - chunk_s, float(note_s[0]))) if hi_bound <= lo_bound else float(rng.uniform(lo_bound, hi_bound))

    try:
        stereo, sr = load_audio_segment(entry.audio_path, target_sr=TARGET_SR, start_s=start_s, duration_s=chunk_s)
    except Exception:
        return None
    if stereo.shape[0] < int(chunk_s * TARGET_SR * 0.85):
        return None

    local_notes = note_s[(note_s >= start_s - 0.05) & (note_s <= start_s + chunk_s + 0.05)] - start_s
    local_heavy = heavy_s[(heavy_s >= start_s - 0.05) & (heavy_s <= start_s + chunk_s + 0.05)] - start_s
    if len(local_notes) < 4:
        return None

    u = float(rng.random())
    if u < hpss_prob:
        return [
            _build_chart_sample_dict(
                stereo, sr, local_notes, local_heavy, chunk_s, rng,
                hpss_prob=0.0, disperser_prob=0.0, feat_dtype=feat_dtype, force_mode="hpss",
            )
        ]
    if u < hpss_prob + disperser_prob and pair_id >= 0:
        # Emit matched (clean, disperser) twin from the exact same audio chunk for pairwise delta supervision
        clean_res = _build_chart_sample_dict(
            stereo, sr, local_notes, local_heavy, chunk_s, rng,
            hpss_prob=0.0, disperser_prob=0.0, feat_dtype=feat_dtype,
            force_mode="clean", pair_id=pair_id, pair_role=1,
        )
        wet_res = _build_chart_sample_dict(
            stereo, sr, local_notes, local_heavy, chunk_s, rng,
            hpss_prob=0.0, disperser_prob=0.0, feat_dtype=feat_dtype,
            force_mode="disperser", pair_id=pair_id, pair_role=2,
        )
        return [clean_res, wet_res]
    mode = "disperser" if u < hpss_prob + disperser_prob else "clean"
    return [
        _build_chart_sample_dict(
            stereo, sr, local_notes, local_heavy, chunk_s, rng,
            hpss_prob=0.0, disperser_prob=0.0, feat_dtype=feat_dtype, force_mode=mode,
        )
    ]


def _chart_worker_task(
    task: tuple[ChartSetEntry, int, HoldoutExclusionIndex, float, float, float, bool],
) -> tuple[str, list[tuple[str, dict[str, np.ndarray]]]] | None:
    entry, seed_i, exclusions, chunk_s, hpss_prob, disperser_prob, use_fp16 = task
    rng = np.random.default_rng(seed_i)
    res = _extract_chart_chunk_with_mode(
        entry,
        rng,
        exclusions=exclusions,
        chunk_s=chunk_s,
        hpss_prob=hpss_prob,
        disperser_prob=disperser_prob,
        feat_dtype=np.float16 if use_fp16 else np.float32,
        pair_id=int(seed_i),
    )
    if not res:
        return None
    return entry.corpus, res


def _extract_chart_tasks(
    entries: list[ChartSetEntry],
    target_chunks: int,
    *,
    exclusions: HoldoutExclusionIndex,
    chunk_s: float,
    hpss_prob: float,
    disperser_prob: float,
    use_fp16: bool,
    seed: int,
    workers: int,
) -> tuple[list[dict[str, np.ndarray]], dict[str, int]]:
    if target_chunks <= 0 or not entries:
        return [], {"clean": 0, "hpss": 0, "disperser": 0}
    rng = np.random.default_rng(seed)
    # Oversample task queue slightly (1.25x) to absorb short/unreadable audio files cleanly
    n_needed = int(target_chunks * 1.25) + 32
    expanded: list[ChartSetEntry] = []
    while len(expanded) < n_needed:
        perm = rng.permutation(len(entries))
        expanded.extend(entries[int(i)] for i in perm)
    expanded = expanded[:n_needed]

    tasks = [
        (ent, seed * 100000 + i, exclusions, chunk_s, hpss_prob, disperser_prob, use_fp16)
        for i, ent in enumerate(expanded)
    ]
    chunks: list[dict[str, np.ndarray]] = []
    stats: dict[str, int] = {"clean": 0, "hpss": 0, "disperser": 0, "disperser_pairs": 0}

    def _consume(item: tuple[str, list[tuple[str, dict[str, np.ndarray]]]] | None) -> bool:
        if item is None:
            return False
        corpus, built = item
        if len(built) == 2:
            stats["disperser_pairs"] += 1
        for mode, sample in built:
            chunks.append(sample)
            stats[mode] = stats.get(mode, 0) + 1
            stats[f"corpus_{corpus}"] = stats.get(f"corpus_{corpus}", 0) + 1
        return len(chunks) >= target_chunks

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for item in ex.map(_chart_worker_task, tasks, chunksize=8):
                if _consume(item):
                    break
    else:
        for task in tasks:
            if _consume(_chart_worker_task(task)):
                break
    return chunks, stats


def prepare_chart_train_val_pools(
    *,
    num_train_chunks: int,
    num_val_chunks: int = 200,
    chunk_s: float = 8.0,
    roots: tuple[Path, ...] = DEFAULT_CHART_ROOTS,
    exclusions: HoldoutExclusionIndex | None = None,
    hpss_prob: float = 0.35,
    disperser_prob: float = 0.20,
    use_fp16: bool = True,
    workers: int = 1,
    seed: int = 2026,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]], dict[str, Any]]:
    """Build strictly set-disjoint train & val pools from verified non-holdout osu! corpora."""
    excl = exclusions if exclusions is not None else build_holdout_exclusion_index()
    all_entries = scan_clean_chart_corpus(roots=roots, exclusions=excl, max_sets=None, seed=seed)
    rng = np.random.default_rng(seed)

    # Balance corpora (0 vs std-taiko) evenly when both exist
    by_corpus: dict[str, list[ChartSetEntry]] = {}
    for ent in all_entries:
        by_corpus.setdefault(ent.corpus, []).append(ent)
    for k in by_corpus:
        perm = rng.permutation(len(by_corpus[k]))
        by_corpus[k] = [by_corpus[k][int(i)] for i in perm]

    interleaved: list[ChartSetEntry] = []
    max_len = max((len(v) for v in by_corpus.values()), default=0)
    keys = sorted(by_corpus.keys())
    for i in range(max_len):
        for k in keys:
            if i < len(by_corpus[k]):
                interleaved.append(by_corpus[k][i])

    val_set_count = min(max(0, int(num_val_chunks * 1.4)), len(interleaved) // 6) if num_val_chunks > 0 else 0
    val_entries = interleaved[:val_set_count]
    train_entries = interleaved[val_set_count:]

    train_chunks, train_stats = _extract_chart_tasks(
        train_entries,
        num_train_chunks,
        exclusions=excl,
        chunk_s=chunk_s,
        hpss_prob=hpss_prob,
        disperser_prob=disperser_prob,
        use_fp16=use_fp16,
        seed=seed + 101,
        workers=workers,
    )
    val_chunks, val_stats = _extract_chart_tasks(
        val_entries,
        num_val_chunks,
        exclusions=excl,
        chunk_s=chunk_s,
        hpss_prob=hpss_prob,
        disperser_prob=disperser_prob,
        use_fp16=use_fp16,
        seed=seed + 202,
        workers=workers,
    )
    summary = {
        "scanned_clean_sets": len(all_entries),
        "train_sets_available": len(train_entries),
        "val_sets_available": len(val_entries),
        "excluded_set_ids_count": len(excl.excluded_set_ids),
        "excluded_sha256_count": len(excl.excluded_audio_sha256),
        "train_chunks": len(train_chunks),
        "val_chunks": len(val_chunks),
        "train_stats": train_stats,
        "val_stats": val_stats,
    }
    return train_chunks, val_chunks, summary


def prepare_chart_chunk_cache(
    cache_path: Path,
    *,
    num_chunks: int = 400,
    chunk_s: float = 8.0,
    roots: tuple[Path, ...] = DEFAULT_CHART_ROOTS,
    hard_holdout_path: Path = DEFAULT_HARD_HOLDOUT_PATH,
    gt_batch_dir: Path = DEFAULT_GT_BATCH_DIR,
    hpss_prob: float = 0.35,
    disperser_prob: float = 0.20,
    workers: int = 1,
    seed: int = 2026,
) -> list[dict[str, np.ndarray]]:
    """Pre-extract and cache verified non-holdout chart chunks to disk for fast GPU epochs."""
    if cache_path.is_file():
        z = np.load(cache_path)
        count = int(z["count"])
        if count >= min(num_chunks, 16):
            chunks: list[dict[str, np.ndarray]] = []
            for i in range(count):
                chunks.append({k: z[k][i] for k in z.files if k != "count"})
            return chunks

    exclusions = build_holdout_exclusion_index(hard_holdout_path=hard_holdout_path, gt_batch_dir=gt_batch_dir)
    entries = scan_clean_chart_corpus(roots=roots, exclusions=exclusions, max_sets=num_chunks * 3, seed=seed)
    chunks, _ = _extract_chart_tasks(
        entries,
        num_chunks,
        exclusions=exclusions,
        chunk_s=chunk_s,
        hpss_prob=hpss_prob,
        disperser_prob=disperser_prob,
        use_fp16=False,
        seed=seed,
        workers=workers,
    )
    if chunks:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        stacked = {k: np.stack([c[k] for c in chunks], axis=0) for k in chunks[0]}
        stacked["count"] = np.int64(len(chunks))
        np.savez(cache_path, **stacked)
    return chunks


_CHART_PAIR_META_KEYS: frozenset[str] = frozenset({"disp_pair_id", "disp_pair_role"})


def sample_chart_batch_items(
    chart_pool: list[dict[str, np.ndarray]],
    n_chart: int,
    rng: np.random.Generator,
    augment_fn: Any,
) -> tuple[list[dict[str, np.ndarray]], list[tuple[int, int, np.ndarray, np.ndarray]]]:
    """Sample `n_chart` chart chunks, pairing Disperser chunks with their matched clean twins for delta loss."""
    items: list[dict[str, np.ndarray]] = []
    pairs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    if n_chart <= 0 or not chart_pool:
        return items, pairs

    clean_by_pid = {
        int(c["disp_pair_id"]): c
        for c in chart_pool
        if int(c.get("disp_pair_id", -1)) >= 0 and int(c.get("disp_pair_role", 0)) == 1
    }
    non_disp = [c for c in chart_pool if int(c.get("disp_pair_role", 0)) != 2]

    def _strip(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: v for k, v in d.items() if k not in _CHART_PAIR_META_KEYS}

    while len(items) < n_chart:
        rem = n_chart - len(items)
        pool = chart_pool if rem >= 2 else (non_disp if non_disp else chart_pool)
        raw = pool[int(rng.integers(0, len(pool)))]
        role = int(raw.get("disp_pair_role", 0))
        pid = int(raw.get("disp_pair_id", -1))
        if role == 2 and rem >= 2 and pid in clean_by_pid:
            clean_s = _strip(clean_by_pid[pid])
            wet_s = _strip(raw)
            delta_s = wet_s["disp_lag_s"].copy()
            pair_mask = wet_s["disp_mask"].copy()
            # Paired real chart Disperser uses pairwise delta loss (zero unpaired positive real bias)
            wet_s["disp_mask"] = np.zeros_like(wet_s["disp_mask"])
            aug_seed = int(rng.integers(0, 2**31 - 1))
            idx_c = len(items)
            items.append(augment_fn(clean_s, np.random.default_rng(aug_seed)))
            items.append(augment_fn(wet_s, np.random.default_rng(aug_seed)))
            pairs.append((idx_c + 1, idx_c, delta_s, pair_mask))
            continue
        items.append(augment_fn(_strip(raw), rng))
    return items, pairs
