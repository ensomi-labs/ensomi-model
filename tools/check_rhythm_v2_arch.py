#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Tier-1 deterministic AST architecture & anti-Goodhart hard-wall linter for rhythm_v2.

Enforces strictly structural / agent-drift boundaries (zero external dependencies):
1. Module Import DAG & DSP/Layer-3/artifacts isolation across src/ensomi_model/rhythm_v2/.
2. Bloat & complexity circuit breakers (<= 800 LOC/file, <= 120 LOC/func, <= 28 branches/func).
3. SPDX Apache-2.0 + Copyright 2026 Ensomi Labs headers on rhythm_v2/ and tools/.
4. Full-package blind holdout literal isolation ([holdout-leak]).
5. Package & per-layer LOC ratchet ([loc-ratchet]).
6. Zero-exemption config-field & non-synth magic-float ratchets ([knob-ratchet], [magic-float-ratchet]).
7. Single-use config-laundering detector ([config-laundering], [stale-legacy-debt]).
8. Dead PhiEvidence contract-head reachability gate ([dead-contract-head]).
9. Deterministic downstream FFT/STFT ban outside grounding/ and neural_phi/ ([downstream-fft]).
10. Game-chart proxy ban outside neural_phi/chart_dataset.py pretraining seam ([game-chart-proxy]).
11. Machine-readable GT provenance schema & gate integrity check ([gt-provenance-integrity]).
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass
import fnmatch
import json
from pathlib import Path
import re
import sys
from typing import Any

MAX_FILE_LINES = 800
MAX_FUNC_LINES = 120
MAX_FUNC_BRANCHES = 28
SINGLE_USE_CONFIG_MIN_DEFAULTS = 6

# Explicit reviewed allowlists — MUST remain empty by default (no inline # noqa escapes).
FILE_LINE_ALLOWLIST: dict[str, int] = {}
FUNC_LINE_ALLOWLIST: dict[str, int] = {}
FUNC_BRANCH_ALLOWLIST: dict[str, int] = {}

SPDX_LINE_1 = "# SPDX-License-Identifier: Apache-2.0"
SPDX_LINE_2 = "# Copyright 2026 Ensomi Labs"

STDLIB_MODULES: frozenset[str] = frozenset(sys.stdlib_module_names) | {"__future__"}

DSP_AND_ML_PACKAGES: frozenset[str] = frozenset(
    {
        "scipy",
        "librosa",
        "soundfile",
        "torchaudio",
        "beat_this",
        "nnAudio",
        "onnxruntime",
        "torch",
    }
)

BANNED_LEGACY_TOKENS: tuple[str, ...] = (
    "artifacts",
    "grammar_space_m04",
    "grammar-space-m04",
    "rhythm_grammar_ir",
    "grounding_phi0",
    "l3_ebm",
    "outer_solver",
    "intent_and_tabu",
    "inner_optimizer",
)

KNOWN_LAYERS: frozenset[str] = frozenset(
    {
        "__init__",
        "contracts",
        "ir",
        "grounding",
        "neural_phi",
        "objective",
        "intent",
        "solver",
        "surface",
    }
)

ALLOWED_INTERNAL_IMPORTS: dict[str, frozenset[str]] = {
    "__init__": frozenset({"contracts", "ir", "grounding", "neural_phi", "objective", "intent", "solver", "surface"}),
    "contracts": frozenset(),
    "ir": frozenset({"contracts", "ir"}),
    "grounding": frozenset({"contracts", "ir", "grounding"}),
    "neural_phi": frozenset({"contracts", "ir", "neural_phi"}),
    "objective": frozenset({"contracts", "ir", "objective"}),
    "intent": frozenset({"contracts", "ir", "intent"}),
    "solver": frozenset({"contracts", "ir", "objective", "intent", "solver"}),
    "surface": frozenset({"contracts", "ir", "surface"}),
}

ALLOWED_EXTERNAL_IMPORTS: dict[str, frozenset[str]] = {
    "__init__": frozenset(),
    "contracts": frozenset({"numpy"}),
    "ir": frozenset({"numpy"}),
    "grounding": frozenset({"numpy"}) | DSP_AND_ML_PACKAGES,
    "neural_phi": frozenset({"numpy"}) | DSP_AND_ML_PACKAGES,
    "objective": frozenset({"numpy"}),
    "intent": frozenset({"numpy"}),
    "solver": frozenset({"numpy"}),
    "surface": frozenset({"numpy"}),
}

HOLDOUT_LITERAL_RE = re.compile(
    r"(?<![a-z0-9])(b01|b02|botanica_returning|take_rishu|1701849|2042835|1975141971)(?![a-z0-9])",
    re.IGNORECASE,
)

ALLOWED_CHART_PRETRAIN_SEAM = "neural_phi/chart_dataset.py"
ALLOWED_CHART_SEAM_IMPORTERS: frozenset[str] = frozenset(
    {"neural_phi/chart_dataset.py", "neural_phi/train.py"}
)
GAME_CHART_PROXY_RE = re.compile(
    r"(?:\.osu(?:z)?\b|\bosu!\s*(?:taiko|mania|std|standard)?"
    r"|\bosu[-_](?:taiko|mania|std|standard|paths?|files?|notes?|hits?|charts?)\b"
    r"|\bstd[-_]taiko\b|\b(?:taiko|mania)[-_](?:chart|hits?|notes?|objects?)\b"
    r"|\bparse_osu\w*|\bHitObjects\b|\bTimingPoints\b)",
    re.IGNORECASE,
)

REQUIRED_GT_PROVENANCE_FIELDS: tuple[str, ...] = (
    "ir_version",
    "author_type",
    "author_model",
    "listen_skill_version",
    "verification_status",
    "human_audit_ref",
    "source_audio_sha256",
    "notes",
)
REQUIRED_GT_PROVENANCE_EXPORTS: tuple[str, ...] = (
    "GTProvenance",
    "require_accepted_gt",
    "validate_gt_provenance",
)

BRANCH_AST_TYPES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.Match)

TRIVIAL_FLOATS: frozenset[float] = frozenset({0.0, 1.0, -1.0, 2.0, 0.5, 1e-6, 1e6, 1000.0})
FFT_BANNED_CALLS: frozenset[str] = frozenset(
    {
        "fft",
        "ifft",
        "rfft",
        "irfft",
        "fft2",
        "ifft2",
        "rfft2",
        "irfft2",
        "fftn",
        "ifftn",
        "rfftn",
        "irfftn",
        "hfft",
        "ihfft",
        "stft",
        "istft",
    }
)
FFT_ALLOWED_LAYERS: frozenset[str] = frozenset({"grounding", "neural_phi"})
SUPERVISED_NEURAL_FILES: tuple[str, ...] = (
    "neural_phi/losses.py",
    "neural_phi/gt_dataset.py",
    "neural_phi/chart_dataset.py",
    "neural_phi/train.py",
)
CONSUMER_LAYERS: frozenset[str] = frozenset({"objective", "intent", "solver", "surface"})


@dataclass(frozen=True)
class ArchViolation:
    path: str
    line: int
    rule: str
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


@dataclass(frozen=True)
class _ParsedModule:
    file_path: Path
    rel_path: str
    rel_to_pkg_posix: str
    layer: str | None
    lines: list[str]
    tree: ast.AST


def check_spdx_header(file_path: Path, rel_path: str, lines: list[str]) -> list[ArchViolation]:
    head = [ln.strip() for ln in lines[:5]]
    if SPDX_LINE_1 in head and SPDX_LINE_2 in head:
        return []
    return [
        ArchViolation(
            path=rel_path,
            line=1,
            rule="spdx-header",
            message=f"Missing required Apache-2.0 header ({SPDX_LINE_1!r} + {SPDX_LINE_2!r}) in {file_path.name}",
        )
    ]


def check_bloat_and_complexity(rel_path: str, lines: list[str], tree: ast.AST) -> list[ArchViolation]:
    violations: list[ArchViolation] = []
    line_limit = FILE_LINE_ALLOWLIST.get(rel_path, MAX_FILE_LINES)
    if len(lines) > line_limit:
        violations.append(
            ArchViolation(
                path=rel_path,
                line=len(lines),
                rule="max-file-lines",
                message=f"File has {len(lines)} lines (limit {line_limit})",
            )
        )

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
            func_lines = end_ln - node.lineno + 1
            key = f"{rel_path}:{node.name}"
            f_limit = FUNC_LINE_ALLOWLIST.get(key, MAX_FUNC_LINES)
            if func_lines > f_limit:
                violations.append(
                    ArchViolation(
                        path=rel_path,
                        line=node.lineno,
                        rule="max-func-lines",
                        message=f"Function '{node.name}' has {func_lines} lines (limit {f_limit})",
                    )
                )
            branches = sum(1 for sub in ast.walk(node) if isinstance(sub, BRANCH_AST_TYPES))
            b_limit = FUNC_BRANCH_ALLOWLIST.get(key, MAX_FUNC_BRANCHES)
            if branches > b_limit:
                violations.append(
                    ArchViolation(
                        path=rel_path,
                        line=node.lineno,
                        rule="max-func-branches",
                        message=f"Function '{node.name}' has {branches} branch nodes (limit {b_limit})",
                    )
                )
    return violations


def _determine_layer(rel_to_pkg: Path) -> str | None:
    parts = rel_to_pkg.parts
    if len(parts) == 1:
        stem = rel_to_pkg.stem
        return stem if stem in KNOWN_LAYERS else None
    top = parts[0]
    return top if top in KNOWN_LAYERS else None


def _resolve_import_targets(node: ast.Import | ast.ImportFrom, module_parts: list[str], is_pkg_init: bool) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if node.level == 0:
        base = node.module or ""
        return [f"{base}.{alias.name}".strip(".") for alias in node.names] if base else [a.name for a in node.names]

    anchor = list(module_parts) if is_pkg_init else list(module_parts[:-1])
    up = node.level - 1
    if up > len(anchor):
        return ["<invalid-relative-import>"]
    prefix_parts = anchor[: len(anchor) - up]
    if node.module:
        prefix_parts.extend(node.module.split("."))
    return [
        ".".join(prefix_parts) if alias.name == "*" else ".".join([*prefix_parts, alias.name])
        for alias in node.names
    ]


def _check_single_import_target(
    target: str,
    lineno: int,
    layer: str,
    rel_to_pkg_posix: str,
    rel_path: str,
    pkg_prefix: str,
) -> ArchViolation | None:
    for banned in BANNED_LEGACY_TOKENS:
        if banned in target:
            return ArchViolation(
                path=rel_path,
                line=lineno,
                rule="no-legacy-artifacts-import",
                message=f"Forbidden legacy/artifacts import '{target}'",
            )
    if target == "<invalid-relative-import>":
        return ArchViolation(
            path=rel_path,
            line=lineno,
            rule="import-dag",
            message="Relative import escapes rhythm_v2 package boundary",
        )
    if target == pkg_prefix or target.startswith(f"{pkg_prefix}."):
        rem = target[len(pkg_prefix) :].lstrip(".")
        target_layer = rem.split(".", 1)[0] if rem else "__init__"
        if target_layer not in ALLOWED_INTERNAL_IMPORTS[layer]:
            return ArchViolation(
                path=rel_path,
                line=lineno,
                rule="import-dag",
                message=f"Layer '{layer}' may not import internal layer '{target_layer}' ('{target}')",
            )
        return None
    top_pkg = target.split(".", 1)[0]
    if top_pkg in STDLIB_MODULES:
        return None
    if rel_to_pkg_posix == "solver/polish.py":
        if top_pkg == "torch" or target == "scipy.optimize" or target.startswith("scipy.optimize."):
            return None
    if top_pkg in ALLOWED_EXTERNAL_IMPORTS[layer]:
        return None
    return ArchViolation(
        path=rel_path,
        line=lineno,
        rule="import-dag",
        message=f"Layer '{layer}' ({rel_to_pkg_posix}) may not import external module '{target}'",
    )


def check_imports_dag(
    file_path: Path,
    pkg_dir: Path,
    rel_path: str,
    tree: ast.AST,
    pkg_prefix: str = "ensomi_model.rhythm_v2",
) -> list[ArchViolation]:
    rel_to_pkg = file_path.relative_to(pkg_dir)
    rel_posix = rel_to_pkg.as_posix()
    layer = _determine_layer(rel_to_pkg)
    if layer is None:
        return [
            ArchViolation(
                path=rel_path,
                line=1,
                rule="unknown-layer",
                message=f"Module '{rel_posix}' is outside governed rhythm_v2 layers {sorted(KNOWN_LAYERS)}",
            )
        ]

    is_pkg_init = file_path.name == "__init__.py"
    parts_no_ext = list(rel_to_pkg.with_suffix("").parts)
    if is_pkg_init:
        parts_no_ext = parts_no_ext[:-1]
    module_parts = [*pkg_prefix.split("."), *parts_no_ext]

    violations: list[ArchViolation] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for target in _resolve_import_targets(node, module_parts, is_pkg_init):
                v = _check_single_import_target(target, node.lineno, layer, rel_posix, rel_path, pkg_prefix)
                if v is not None:
                    violations.append(v)
    return violations


def _canonical_holdout_constant_ids(tree: ast.AST) -> set[int]:
    """Collect AST node ids of string literals inside contracts.GT_HOLDOUT_TRACK_IDS only."""
    exempt: set[int] = set()
    if not isinstance(tree, ast.Module):
        return exempt
    for stmt in tree.body:
        is_target = False
        value_node: ast.AST | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            is_target = stmt.target.id == "GT_HOLDOUT_TRACK_IDS"
            value_node = stmt.value
        elif isinstance(stmt, ast.Assign):
            is_target = any(isinstance(t, ast.Name) and t.id == "GT_HOLDOUT_TRACK_IDS" for t in stmt.targets)
            value_node = stmt.value
        if is_target and value_node is not None:
            for sub in ast.walk(value_node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    exempt.add(id(sub))
    return exempt


def check_holdout_isolation(file_path: Path, pkg_dir: Path, rel_path: str, tree: ast.AST) -> list[ArchViolation]:
    """Full-package holdout literal isolation outside *eval*/*holdout* modules (exempting contracts.GT_HOLDOUT_TRACK_IDS)."""
    rel_to_pkg = file_path.relative_to(pkg_dir)
    stem_lower = file_path.stem.lower()
    if fnmatch.fnmatch(stem_lower, "*eval*") or fnmatch.fnmatch(stem_lower, "*holdout*"):
        return []
    exempt_ids = _canonical_holdout_constant_ids(tree) if rel_to_pkg.as_posix() == "contracts.py" else set()

    violations: list[ArchViolation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in exempt_ids:
            match = HOLDOUT_LITERAL_RE.search(node.value)
            if match is not None:
                violations.append(
                    ArchViolation(
                        path=rel_path,
                        line=node.lineno,
                        rule="holdout-leak",
                        message=(
                            f"Forbidden holdout track literal {match.group(1)!r} outside *eval*/*holdout* modules "
                            "(use contracts.GT_HOLDOUT_TRACK_IDS in *eval*/*holdout* modules only)"
                        ),
                    )
                )
    return violations


def _module_docstring_id(tree: ast.AST) -> int | None:
    if isinstance(tree, ast.Module) and tree.body:
        first = tree.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            return id(first.value)
    return None


def check_game_chart_isolation(file_path: Path, pkg_dir: Path, rel_path: str, tree: ast.AST) -> list[ArchViolation]:
    """Ban .osu / osu!taiko / osu!mania game-chart proxies outside neural_phi/chart_dataset.py."""
    rel_posix = file_path.relative_to(pkg_dir).as_posix()
    is_pkg_init = file_path.name == "__init__.py"
    parts_no_ext = list(file_path.relative_to(pkg_dir).with_suffix("").parts)
    if is_pkg_init:
        parts_no_ext = parts_no_ext[:-1]
    module_parts = ["ensomi_model", "rhythm_v2", *parts_no_ext]

    violations: list[ArchViolation] = []
    if rel_posix not in ALLOWED_CHART_SEAM_IMPORTERS:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for target in _resolve_import_targets(node, module_parts, is_pkg_init):
                    if "chart_dataset" in target.split("."):
                        violations.append(
                            ArchViolation(
                                path=rel_path,
                                line=node.lineno,
                                rule="game-chart-proxy",
                                message=(
                                    f"Forbidden chart_dataset import '{target}' outside "
                                    f"{sorted(ALLOWED_CHART_SEAM_IMPORTERS)}"
                                ),
                            )
                        )

    if rel_posix == ALLOWED_CHART_PRETRAIN_SEAM:
        return violations

    exempt_doc_id = _module_docstring_id(tree) if rel_posix in ALLOWED_CHART_SEAM_IMPORTERS else None
    for node in ast.walk(tree):
        candidates: list[tuple[str, int]] = []
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) != exempt_doc_id:
            candidates.append((node.value, node.lineno))
        elif isinstance(node, ast.Name):
            candidates.append((node.id, node.lineno))
        elif isinstance(node, ast.Attribute):
            candidates.append((node.attr, node.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            candidates.append((node.name, node.lineno))
        elif isinstance(node, ast.arg):
            candidates.append((node.arg, node.lineno))

        for text, lineno in candidates:
            match = GAME_CHART_PROXY_RE.search(text)
            if match is not None:
                violations.append(
                    ArchViolation(
                        path=rel_path,
                        line=lineno,
                        rule="game-chart-proxy",
                        message=(
                            f"Forbidden game-chart proxy reference {match.group(0)!r} in '{rel_posix}' "
                            f"(allowed only in legacy pretraining seam '{ALLOWED_CHART_PRETRAIN_SEAM}')"
                        ),
                    )
                )
    return violations


def _is_frozen_dataclass(cls_node: ast.ClassDef) -> bool:
    for dec in cls_node.decorator_list:
        if isinstance(dec, ast.Call) and _is_dataclass_decorator(dec.func):
            for kw in dec.keywords:
                if kw.arg == "frozen" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    return True
    return False


def _check_gt_provenance_integrity(
    modules: list[_ParsedModule],
    pkg_dir: Path,
    base_root: Path,
    *,
    require_module_present: bool = True,
) -> list[ArchViolation]:
    """Verify ir/provenance.py schema fields, acceptance gate defaults, and ir/__init__.py exports."""
    by_posix = {m.rel_to_pkg_posix: m for m in modules}
    prov_expected = pkg_dir / "ir" / "provenance.py"
    prov_rel = prov_expected.relative_to(base_root).as_posix() if prov_expected.is_relative_to(base_root) else str(prov_expected)
    prov_mod = by_posix.get("ir/provenance.py")
    if prov_mod is None:
        if not require_module_present and "ir/types.py" not in by_posix:
            return []
        return [
            ArchViolation(
                path=prov_rel,
                line=1,
                rule="gt-provenance-integrity",
                message="Missing required GT provenance schema module 'ir/provenance.py'",
            )
        ]

    violations: list[ArchViolation] = []
    gt_cls: ast.ClassDef | None = None
    top_funcs: dict[str, ast.FunctionDef] = {}
    if isinstance(prov_mod.tree, ast.Module):
        for stmt in prov_mod.tree.body:
            if isinstance(stmt, ast.ClassDef) and stmt.name == "GTProvenance":
                gt_cls = stmt
            elif isinstance(stmt, ast.FunctionDef):
                top_funcs[stmt.name] = stmt

    if gt_cls is None:
        violations.append(
            ArchViolation(
                path=prov_mod.rel_path,
                line=1,
                rule="gt-provenance-integrity",
                message="ir/provenance.py must define class 'GTProvenance'",
            )
        )
    else:
        if not _is_frozen_dataclass(gt_cls):
            violations.append(
                ArchViolation(
                    path=prov_mod.rel_path,
                    line=gt_cls.lineno,
                    rule="gt-provenance-integrity",
                    message="GTProvenance must be decorated with @dataclass(frozen=True)",
                )
            )
        cls_fields: set[str] = set()
        cls_methods: set[str] = set()
        for stmt in gt_cls.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                cls_fields.add(stmt.target.id)
            elif isinstance(stmt, ast.FunctionDef):
                cls_methods.add(stmt.name)
        missing_fields = [f for f in REQUIRED_GT_PROVENANCE_FIELDS if f not in cls_fields]
        if missing_fields:
            violations.append(
                ArchViolation(
                    path=prov_mod.rel_path,
                    line=gt_cls.lineno,
                    rule="gt-provenance-integrity",
                    message=f"GTProvenance missing required schema field(s): {', '.join(missing_fields)}",
                )
            )
        for req_method in ("to_dict", "from_dict"):
            if req_method not in cls_methods:
                violations.append(
                    ArchViolation(
                        path=prov_mod.rel_path,
                        line=gt_cls.lineno,
                        rule="gt-provenance-integrity",
                        message=f"GTProvenance missing required method '{req_method}'",
                    )
                )

    if "validate_gt_provenance" not in top_funcs:
        violations.append(
            ArchViolation(
                path=prov_mod.rel_path,
                line=1,
                rule="gt-provenance-integrity",
                message="ir/provenance.py must define 'validate_gt_provenance(prov)'",
            )
        )

    gate_fn = top_funcs.get("require_accepted_gt")
    if gate_fn is None:
        violations.append(
            ArchViolation(
                path=prov_mod.rel_path,
                line=1,
                rule="gt-provenance-integrity",
                message="ir/provenance.py must define 'require_accepted_gt(prov, *, allow_unverified=False)'",
            )
        )
    else:
        kw_defaults = dict(zip([a.arg for a in gate_fn.args.kwonlyargs], gate_fn.args.kw_defaults))
        allow_def = kw_defaults.get("allow_unverified")
        if not (isinstance(allow_def, ast.Constant) and allow_def.value is False):
            violations.append(
                ArchViolation(
                    path=prov_mod.rel_path,
                    line=gate_fn.lineno,
                    rule="gt-provenance-integrity",
                    message="require_accepted_gt must define keyword-only 'allow_unverified: bool = False'",
                )
            )

    ir_init = by_posix.get("ir/__init__.py")
    if ir_init is not None and isinstance(ir_init.tree, ast.Module):
        imported_names: set[str] = set()
        for stmt in ir_init.tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "provenance":
                imported_names.update(alias.asname or alias.name for alias in stmt.names)
        missing_exports = [name for name in REQUIRED_GT_PROVENANCE_EXPORTS if name not in imported_names]
        if missing_exports:
            violations.append(
                ArchViolation(
                    path=ir_init.rel_path,
                    line=1,
                    rule="gt-provenance-integrity",
                    message=f"ir/__init__.py must re-export {', '.join(missing_exports)} from .provenance",
                )
            )

    return violations


def _is_dataclass_decorator(dec: ast.AST) -> bool:
    if isinstance(dec, ast.Name):
        return dec.id == "dataclass"
    if isinstance(dec, ast.Attribute):
        return dec.attr == "dataclass"
    if isinstance(dec, ast.Call):
        return _is_dataclass_decorator(dec.func)
    return False


def _is_numeric_default(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_numeric_default(node.operand)
    if isinstance(node, ast.Call):
        fn = node.func
        is_dc_field = (isinstance(fn, ast.Name) and fn.id == "field") or (
            isinstance(fn, ast.Attribute) and fn.attr == "field"
        )
        if is_dc_field:
            for kw in node.keywords:
                if kw.arg == "default":
                    return _is_numeric_default(kw.value)
    return False


def _count_magic_floats(tree: ast.AST) -> int:
    negated: set[int] = set()
    count = 0
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, float)
        ):
            negated.add(id(node.operand))
            if -float(node.operand.value) not in TRIVIAL_FLOATS:
                count += 1
        elif isinstance(node, ast.Constant) and isinstance(node.value, float) and id(node) not in negated:
            if float(node.value) not in TRIVIAL_FLOATS:
                count += 1
    return count


def _collect_dataclass_configs(modules: list[_ParsedModule]) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for mod in modules:
        for node in ast.walk(mod.tree):
            if not (isinstance(node, ast.ClassDef) and any(_is_dataclass_decorator(d) for d in node.decorator_list)):
                continue
            num_fields: list[str] = []
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and _is_numeric_default(stmt.value):
                    num_fields.append(stmt.target.id)
                elif isinstance(stmt, ast.Assign) and _is_numeric_default(stmt.value):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            num_fields.append(target.id)
            if num_fields:
                configs.append(
                    {
                        "name": node.name,
                        "path": mod.rel_path,
                        "rel_to_pkg": mod.rel_to_pkg_posix,
                        "layer": mod.layer,
                        "line": node.lineno,
                        "numeric_defaults": len(num_fields),
                    }
                )
    return configs


def _annotation_mentions_class(ann: ast.AST | None, cls_name: str) -> bool:
    if ann is None:
        return False
    for sub in ast.walk(ann):
        if isinstance(sub, ast.Name) and sub.id == cls_name:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr == cls_name:
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and cls_name in sub.value:
            return True
    return False


def _is_ctor_of(node: ast.AST | None, cls_name: str) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if isinstance(fn, ast.Name) and fn.id == cls_name:
        return True
    if isinstance(fn, ast.Attribute) and fn.attr == cls_name:
        return True
    return (
        isinstance(fn, ast.Attribute)
        and fn.attr == "from_dict"
        and isinstance(fn.value, ast.Name)
        and fn.value.id == cls_name
    )


def _collect_typed_vars(tree: ast.AST, cls_name: str) -> tuple[set[str], set[str], set[str], bool]:
    """Return (var_names_of_cls, attr_names_of_cls, dataclasses_module_aliases, module_refs_cls)."""
    var_names: set[str] = set()
    attr_names: set[str] = set()
    dc_aliases: set[str] = {"dataclasses"}
    refs_cls = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "dataclasses":
                    dc_aliases.add(alias.asname or "dataclasses")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == cls_name:
                    refs_cls = True
        elif isinstance(node, ast.Name) and node.id == cls_name:
            refs_cls = True
        elif isinstance(node, ast.Attribute) and node.attr == cls_name:
            refs_cls = True
        elif isinstance(node, ast.arg) and _annotation_mentions_class(node.annotation, cls_name):
            var_names.add(node.arg)
        elif isinstance(node, ast.AnnAssign) and _annotation_mentions_class(node.annotation, cls_name):
            if isinstance(node.target, ast.Name):
                var_names.add(node.target.id)
            elif isinstance(node.target, ast.Attribute):
                attr_names.add(node.target.attr)
        elif isinstance(node, ast.Assign) and _is_ctor_of(node.value, cls_name):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    var_names.add(target.id)
                elif isinstance(target, ast.Attribute):
                    attr_names.add(target.attr)
    return var_names, attr_names, dc_aliases, refs_cls


def _count_production_overrides(cls_name: str, defining_rel_posix: str, modules: list[_ParsedModule]) -> int:
    overrides = 0
    for mod in modules:
        if mod.rel_to_pkg_posix == defining_rel_posix:
            continue
        var_names, attr_names, dc_aliases, refs_cls = _collect_typed_vars(mod.tree, cls_name)
        for node in ast.walk(mod.tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == cls_name and (node.args or node.keywords):
                overrides += 1
            elif isinstance(fn, ast.Attribute) and fn.attr == cls_name and (node.args or node.keywords):
                overrides += 1
            elif (
                isinstance(fn, ast.Attribute)
                and fn.attr == "from_dict"
                and isinstance(fn.value, ast.Name)
                and fn.value.id == cls_name
                and (node.args or node.keywords)
            ):
                overrides += 1
            elif (
                len(node.args) == 1
                and bool(node.keywords)
                and (
                    (isinstance(fn, ast.Name) and fn.id == "replace")
                    or (
                        isinstance(fn, ast.Attribute)
                        and fn.attr == "replace"
                        and isinstance(fn.value, ast.Name)
                        and fn.value.id in dc_aliases
                    )
                )
            ):
                target = node.args[0]
                if (
                    _is_ctor_of(target, cls_name)
                    or (isinstance(target, ast.Name) and target.id in var_names)
                    or (isinstance(target, ast.Attribute) and target.attr in attr_names)
                    or (refs_cls and not var_names and not attr_names)
                ):
                    overrides += 1
    return overrides


def _find_dead_contract_heads(modules: list[_ParsedModule]) -> tuple[str, dict[str, int], list[str]]:
    by_posix = {m.rel_to_pkg_posix: m for m in modules}
    contracts = by_posix.get("contracts.py")
    if contracts is None:
        return "contracts.py", {}, []

    phi_fields: dict[str, int] = {}
    for node in ast.walk(contracts.tree):
        if isinstance(node, ast.ClassDef) and node.name == "PhiEvidence":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    ann = ast.unparse(stmt.annotation)
                    if "ndarray" in ann or "Tensor" in ann:
                        phi_fields[stmt.target.id] = stmt.lineno
    if not phi_fields:
        return contracts.rel_path, {}, []

    supervised: set[str] = set()
    for rel_sup in SUPERVISED_NEURAL_FILES:
        mod = by_posix.get(rel_sup)
        if mod is None:
            continue
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Attribute) and node.attr in phi_fields:
                supervised.add(node.attr)
            elif isinstance(node, ast.Name) and node.id in phi_fields:
                supervised.add(node.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in phi_fields:
                supervised.add(node.value)

    consumed: set[str] = set()
    for mod in modules:
        if mod.layer not in CONSUMER_LAYERS:
            continue
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Attribute) and node.attr in phi_fields:
                consumed.add(node.attr)

    return contracts.rel_path, phi_fields, sorted(supervised - consumed)


def _is_fft_module_name(mod_name: str) -> bool:
    parts = mod_name.split(".")
    return "fft" in parts and parts[0] in {"numpy", "scipy", "torch"}


def _find_downstream_fft_calls(modules: list[_ParsedModule]) -> dict[str, list[tuple[str, int, str]]]:
    found: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for mod in modules:
        if mod.layer in FFT_ALLOWED_LAYERS:
            continue
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_fft_module_name(alias.name):
                        found[mod.rel_to_pkg_posix].append((mod.rel_path, node.lineno, f"import:{alias.name}"))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if _is_fft_module_name(node.module):
                    found[mod.rel_to_pkg_posix].append((mod.rel_path, node.lineno, f"import:{node.module}"))
                elif node.module in {"numpy", "scipy", "torch"}:
                    for alias in node.names:
                        if alias.name == "fft":
                            found[mod.rel_to_pkg_posix].append(
                                (mod.rel_path, node.lineno, f"import:{node.module}.fft")
                            )
            elif isinstance(node, ast.Call):
                fn = node.func
                call_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if call_name in FFT_BANNED_CALLS:
                    found[mod.rel_to_pkg_posix].append((mod.rel_path, node.lineno, call_name))
    return dict(found)


def _resolve_budget_path(pkg_dir: Path, tools_dir: Path | None, budget_path: Path | None) -> Path | None:
    if budget_path is not None:
        return budget_path.resolve()
    if tools_dir is not None:
        cand = tools_dir.resolve() / "arch_budget.json"
        if cand.is_file():
            return cand
    if len(pkg_dir.parents) >= 3:
        cand = pkg_dir.parents[2] / "tools" / "arch_budget.json"
        if cand.is_file():
            return cand
    return None


def _compute_metrics(modules: list[_ParsedModule]) -> dict[str, Any]:
    layer_loc: dict[str, int] = {layer: 0 for layer in sorted(KNOWN_LAYERS)}
    layer_cfg: dict[str, int] = {layer: 0 for layer in sorted(KNOWN_LAYERS)}
    non_synth_magic_floats = 0
    for mod in modules:
        if mod.layer is not None:
            layer_loc[mod.layer] = layer_loc.get(mod.layer, 0) + len(mod.lines)
        if not (mod.layer == "neural_phi" and mod.file_path.name.startswith("synth_")):
            non_synth_magic_floats += _count_magic_floats(mod.tree)

    configs = _collect_dataclass_configs(modules)
    single_use: list[dict[str, Any]] = []
    for cfg in configs:
        if cfg["layer"] is not None:
            layer_cfg[cfg["layer"]] = layer_cfg.get(cfg["layer"], 0) + cfg["numeric_defaults"]
        if cfg["numeric_defaults"] >= SINGLE_USE_CONFIG_MIN_DEFAULTS:
            overrides = _count_production_overrides(cfg["name"], cfg["rel_to_pkg"], modules)
            if overrides == 0:
                single_use.append({**cfg, "production_overrides": 0})

    contracts_rel, phi_fields, dead_heads = _find_dead_contract_heads(modules)
    downstream_fft = _find_downstream_fft_calls(modules)
    return {
        "total_src_loc": sum(layer_loc.values()),
        "layer_loc": layer_loc,
        "total_config_fields": sum(layer_cfg.values()),
        "layer_config_fields": layer_cfg,
        "non_synth_magic_floats": non_synth_magic_floats,
        "configs": sorted(configs, key=lambda c: (-c["numeric_defaults"], c["name"])),
        "single_use_configs": sorted(single_use, key=lambda c: c["name"]),
        "contracts_rel": contracts_rel,
        "phi_fields": phi_fields,
        "dead_contract_heads": dead_heads,
        "downstream_fft": downstream_fft,
    }


def _check_budget_and_anti_goodhart(
    metrics: dict[str, Any],
    budget: dict[str, Any] | None,
    budget_rel: str,
    *,
    no_legacy_debt: bool,
) -> list[ArchViolation]:
    violations: list[ArchViolation] = []
    debt = {} if (no_legacy_debt or budget is None) else dict(budget.get("known_legacy_debt") or {})

    if budget is not None:
        max_loc = int(budget["max_package_src_loc"])
        if metrics["total_src_loc"] > max_loc:
            violations.append(
                ArchViolation(
                    path=budget_rel,
                    line=1,
                    rule="loc-ratchet",
                    message=f"Package LOC {metrics['total_src_loc']} exceeds ratchet limit {max_loc}",
                )
            )
        layer_max_loc = budget.get("layer_max_loc") or {}
        for layer, loc in sorted(metrics["layer_loc"].items()):
            limit = int(layer_max_loc.get(layer, 0))
            if loc > limit:
                violations.append(
                    ArchViolation(
                        path=budget_rel,
                        line=1,
                        rule="loc-ratchet",
                        message=f"Layer '{layer}' LOC {loc} exceeds ratchet limit {limit}",
                    )
                )

        max_cfg = int(budget["max_config_fields_total"])
        if metrics["total_config_fields"] > max_cfg:
            violations.append(
                ArchViolation(
                    path=budget_rel,
                    line=1,
                    rule="knob-ratchet",
                    message=(
                        f"Total dataclass numeric config fields {metrics['total_config_fields']} "
                        f"exceeds ratchet limit {max_cfg}"
                    ),
                )
            )
        layer_max_cfg = budget.get("layer_max_config_fields") or {}
        for layer, cnt in sorted(metrics["layer_config_fields"].items()):
            limit = int(layer_max_cfg.get(layer, 0))
            if cnt > limit:
                violations.append(
                    ArchViolation(
                        path=budget_rel,
                        line=1,
                        rule="knob-ratchet",
                        message=f"Layer '{layer}' dataclass numeric config fields {cnt} exceeds ratchet limit {limit}",
                    )
                )

        max_floats = int(budget["max_non_synth_magic_floats"])
        if metrics["non_synth_magic_floats"] > max_floats:
            violations.append(
                ArchViolation(
                    path=budget_rel,
                    line=1,
                    rule="magic-float-ratchet",
                    message=(
                        f"Non-synth magic float literals {metrics['non_synth_magic_floats']} "
                        f"exceeds ratchet limit {max_floats}"
                    ),
                )
            )

    # Single-use config-laundering check (always active, even without arch_budget.json).
    debt_configs = set(debt.get("single_use_configs") or [])
    detected_names = {cfg["name"] for cfg in metrics["single_use_configs"]}
    for cfg in metrics["single_use_configs"]:
        if cfg["name"] not in debt_configs:
            violations.append(
                ArchViolation(
                    path=cfg["path"],
                    line=cfg["line"],
                    rule="config-laundering",
                    message=(
                        f"Dataclass '{cfg['name']}' has {cfg['numeric_defaults']} numeric defaults "
                        "and 0 production overrides outside its defining file"
                    ),
                )
            )
    if not no_legacy_debt and budget is not None:
        for listed in sorted(debt_configs - detected_names):
            violations.append(
                ArchViolation(
                    path=budget_rel,
                    line=1,
                    rule="stale-legacy-debt",
                    message=f"Legacy single_use_configs entry {listed!r} no longer triggers; remove it from arch_budget.json",
                )
            )

    # Dead contract-head reachability gate (always active).
    debt_heads = set(debt.get("dead_contract_heads") or [])
    detected_heads = set(metrics["dead_contract_heads"])
    for head in metrics["dead_contract_heads"]:
        if head not in debt_heads:
            violations.append(
                ArchViolation(
                    path=metrics["contracts_rel"],
                    line=metrics["phi_fields"].get(head, 1),
                    rule="dead-contract-head",
                    message=(
                        f"Supervised PhiEvidence field '{head}' has 0 downstream attribute accesses "
                        f"in {sorted(CONSUMER_LAYERS)}"
                    ),
                )
            )
    if not no_legacy_debt and budget is not None:
        for listed in sorted(debt_heads - detected_heads):
            violations.append(
                ArchViolation(
                    path=budget_rel,
                    line=1,
                    rule="stale-legacy-debt",
                    message=f"Legacy dead_contract_heads entry {listed!r} no longer triggers; remove it from arch_budget.json",
                )
            )

    # Deterministic downstream FFT/STFT ban (always active).
    debt_fft = {k: int(v) for k, v in (debt.get("downstream_fft_calls") or {}).items()}
    found_fft: dict[str, list[tuple[str, int, str]]] = metrics["downstream_fft"]
    for rel_posix, calls in sorted(found_fft.items()):
        allowed = debt_fft.get(rel_posix, 0)
        if len(calls) > allowed:
            offending = calls if allowed == 0 else calls[allowed:]
            for rel_path, lineno, call_name in offending:
                violations.append(
                    ArchViolation(
                        path=rel_path,
                        line=lineno,
                        rule="downstream-fft",
                        message=(
                            f"Forbidden downstream '{call_name}' call in '{rel_posix}' "
                            "(FFT/STFT allowed only in grounding/ and neural_phi/)"
                        ),
                    )
                )
    if not no_legacy_debt and budget is not None:
        for rel_posix, allowed in sorted(debt_fft.items()):
            actual = len(found_fft.get(rel_posix, []))
            if allowed <= 0 or actual < allowed:
                violations.append(
                    ArchViolation(
                        path=budget_rel,
                        line=1,
                        rule="stale-legacy-debt",
                        message=(
                            f"Legacy downstream_fft_calls[{rel_posix!r}] allows {allowed} calls, "
                            f"but only {actual} remain; ratchet it down in arch_budget.json"
                        ),
                    )
                )

    return violations


def analyze_rhythm_v2_tree(
    pkg_dir: Path,
    tools_dir: Path | None = None,
    repo_root: Path | None = None,
    budget_path: Path | None = None,
    *,
    no_legacy_debt: bool = False,
) -> tuple[list[ArchViolation], dict[str, Any]]:
    """Run all Tier-1 structural & anti-Goodhart checks and return (violations, metrics)."""
    pkg_dir = pkg_dir.resolve()
    base_root = repo_root.resolve() if repo_root is not None else pkg_dir.parent
    violations: list[ArchViolation] = []

    if not pkg_dir.is_dir():
        return [ArchViolation(path=str(pkg_dir), line=1, rule="missing-pkg", message="rhythm_v2 directory not found")], {}

    modules: list[_ParsedModule] = []
    for py_file in sorted(pkg_dir.rglob("*.py")):
        rel_path = py_file.relative_to(base_root).as_posix() if py_file.is_relative_to(base_root) else str(py_file)
        raw = py_file.read_text(encoding="utf-8")
        lines = raw.splitlines()
        violations.extend(check_spdx_header(py_file, rel_path, lines))
        try:
            tree = ast.parse(raw, filename=rel_path)
        except SyntaxError as exc:
            violations.append(ArchViolation(path=rel_path, line=exc.lineno or 1, rule="syntax-error", message=str(exc)))
            continue
        violations.extend(check_bloat_and_complexity(rel_path, lines, tree))
        violations.extend(check_imports_dag(py_file, pkg_dir, rel_path, tree))
        violations.extend(check_holdout_isolation(py_file, pkg_dir, rel_path, tree))
        violations.extend(check_game_chart_isolation(py_file, pkg_dir, rel_path, tree))
        rel_to_pkg = py_file.relative_to(pkg_dir)
        modules.append(
            _ParsedModule(
                file_path=py_file,
                rel_path=rel_path,
                rel_to_pkg_posix=rel_to_pkg.as_posix(),
                layer=_determine_layer(rel_to_pkg),
                lines=lines,
                tree=tree,
            )
        )

    if tools_dir is not None and tools_dir.resolve().is_dir():
        t_dir = tools_dir.resolve()
        for py_file in sorted(t_dir.rglob("*.py")):
            rel_path = py_file.relative_to(base_root).as_posix() if py_file.is_relative_to(base_root) else str(py_file)
            lines = py_file.read_text(encoding="utf-8").splitlines()
            violations.extend(check_spdx_header(py_file, rel_path, lines))

    metrics = _compute_metrics(modules)
    resolved_budget = _resolve_budget_path(pkg_dir, tools_dir, budget_path)
    violations.extend(
        _check_gt_provenance_integrity(
            modules,
            pkg_dir,
            base_root,
            require_module_present=(resolved_budget is not None),
        )
    )
    budget = json.loads(resolved_budget.read_text(encoding="utf-8")) if resolved_budget is not None else None
    budget_rel = (
        resolved_budget.relative_to(base_root).as_posix()
        if (resolved_budget is not None and resolved_budget.is_relative_to(base_root))
        else str(resolved_budget or "tools/arch_budget.json")
    )
    violations.extend(_check_budget_and_anti_goodhart(metrics, budget, budget_rel, no_legacy_debt=no_legacy_debt))
    return violations, metrics


def lint_rhythm_v2_tree(
    pkg_dir: Path,
    tools_dir: Path | None = None,
    repo_root: Path | None = None,
    budget_path: Path | None = None,
    *,
    no_legacy_debt: bool = False,
) -> list[ArchViolation]:
    """Run all Tier-1 structural & anti-Goodhart checks on `pkg_dir` (and SPDX checks on `tools_dir`)."""
    violations, _ = analyze_rhythm_v2_tree(
        pkg_dir=pkg_dir,
        tools_dir=tools_dir,
        repo_root=repo_root,
        budget_path=budget_path,
        no_legacy_debt=no_legacy_debt,
    )
    return violations


def main(argv: list[str] | None = None) -> int:
    default_repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Tier-1 AST structural & anti-Goodhart checker for rhythm_v2.")
    parser.add_argument("--repo-root", type=Path, default=default_repo, help="Repository root directory.")
    parser.add_argument("--pkg-dir", type=Path, default=None, help="Override path to src/ensomi_model/rhythm_v2.")
    parser.add_argument("--tools-dir", type=Path, default=None, help="Override path to tools/ directory for SPDX checks.")
    parser.add_argument("--budget", type=Path, default=None, help="Override path to tools/arch_budget.json.")
    parser.add_argument(
        "--no-legacy-debt",
        action="store_true",
        help="Ignore known_legacy_debt allowlists in arch_budget.json and fail on all legacy debt.",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print compact JSON architectural metrics summary to stdout (for Tier-3 audit digests).",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    pkg_dir = (args.pkg_dir or (repo_root / "src" / "ensomi_model" / "rhythm_v2")).resolve()
    tools_dir = (args.tools_dir if args.tools_dir is not None else (repo_root / "tools")).resolve()

    violations, metrics = analyze_rhythm_v2_tree(
        pkg_dir=pkg_dir,
        tools_dir=tools_dir,
        repo_root=repo_root,
        budget_path=args.budget,
        no_legacy_debt=args.no_legacy_debt,
    )
    if args.json_summary:
        summary = {
            "total_src_loc": metrics.get("total_src_loc", 0),
            "layer_loc": metrics.get("layer_loc", {}),
            "total_config_fields": metrics.get("total_config_fields", 0),
            "layer_config_fields": metrics.get("layer_config_fields", {}),
            "non_synth_magic_floats": metrics.get("non_synth_magic_floats", 0),
            "top_configs": [
                {"name": c["name"], "rel_to_pkg": c["rel_to_pkg"], "numeric_defaults": c["numeric_defaults"]}
                for c in metrics.get("configs", [])[:15]
            ],
            "single_use_configs": [c["name"] for c in metrics.get("single_use_configs", [])],
            "dead_contract_heads": metrics.get("dead_contract_heads", []),
            "downstream_fft_calls": {k: len(v) for k, v in sorted((metrics.get("downstream_fft") or {}).items())},
            "violation_count": len(violations),
        }
        print(json.dumps(summary, indent=2))
        return 1 if violations else 0

    if violations:
        for v in violations:
            print(v.format(), file=sys.stderr)
        print(f"FAILED: {len(violations)} Tier-1 rhythm_v2 architecture violation(s).", file=sys.stderr)
        return 1

    py_count = len(list(pkg_dir.rglob("*.py")))
    print(f"OK: Tier-1 rhythm_v2 architecture checks passed ({py_count} package modules verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
