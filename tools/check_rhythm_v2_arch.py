#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Tier-1 deterministic AST architecture & structural hard-wall linter for rhythm_v2.

Enforces strictly structural / agent-drift boundaries (zero external dependencies):
1. Module Import DAG & DSP/Layer-3/artifacts isolation across src/ensomi_model/rhythm_v2/.
2. Bloat & complexity circuit breakers (<= 800 LOC/file, <= 120 LOC/func, <= 28 branches/func).
3. SPDX Apache-2.0 + Copyright 2026 Ensomi Labs headers on rhythm_v2/ and tools/.
4. Blind 4-track holdout literal isolation inside src/ensomi_model/rhythm_v2/neural_phi/.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import fnmatch
from pathlib import Path
import re
import sys

MAX_FILE_LINES = 800
MAX_FUNC_LINES = 120
MAX_FUNC_BRANCHES = 28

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

BRANCH_AST_TYPES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.Match)


@dataclass(frozen=True)
class ArchViolation:
    path: str
    line: int
    rule: str
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


def check_spdx_header(file_path: Path, rel_path: str, lines: list[str]) -> list[ArchViolation]:
    head = [ln.strip() for ln in lines[:5]]
    has_spdx = SPDX_LINE_1 in head
    has_copy = SPDX_LINE_2 in head
    if has_spdx and has_copy:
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
    targets: list[str] = []
    for alias in node.names:
        if alias.name == "*":
            targets.append(".".join(prefix_parts))
        else:
            targets.append(".".join([*prefix_parts, alias.name]))
    return targets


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
        allowed_int = ALLOWED_INTERNAL_IMPORTS[layer]
        if target_layer not in allowed_int:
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


def check_holdout_isolation(file_path: Path, pkg_dir: Path, rel_path: str, tree: ast.AST) -> list[ArchViolation]:
    rel_to_pkg = file_path.relative_to(pkg_dir)
    if not rel_to_pkg.parts or rel_to_pkg.parts[0] != "neural_phi":
        return []
    stem_lower = file_path.stem.lower()
    if fnmatch.fnmatch(stem_lower, "*eval*") or fnmatch.fnmatch(stem_lower, "*holdout*"):
        return []

    violations: list[ArchViolation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            match = HOLDOUT_LITERAL_RE.search(node.value)
            if match is not None:
                violations.append(
                    ArchViolation(
                        path=rel_path,
                        line=node.lineno,
                        rule="holdout-isolation",
                        message=(
                            f"Forbidden holdout track literal {match.group(1)!r} inside neural_phi/ "
                            "(use contracts.GT_HOLDOUT_TRACK_IDS in *eval*/*holdout* modules only)"
                        ),
                    )
                )
    return violations


def lint_rhythm_v2_tree(
    pkg_dir: Path,
    tools_dir: Path | None = None,
    repo_root: Path | None = None,
) -> list[ArchViolation]:
    """Run all Tier-1 structural checks on `pkg_dir` (and SPDX checks on `tools_dir`)."""
    pkg_dir = pkg_dir.resolve()
    base_root = repo_root.resolve() if repo_root is not None else pkg_dir.parent
    violations: list[ArchViolation] = []

    if not pkg_dir.is_dir():
        return [ArchViolation(path=str(pkg_dir), line=1, rule="missing-pkg", message="rhythm_v2 directory not found")]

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

    if tools_dir is not None and tools_dir.resolve().is_dir():
        t_dir = tools_dir.resolve()
        for py_file in sorted(t_dir.rglob("*.py")):
            rel_path = py_file.relative_to(base_root).as_posix() if py_file.is_relative_to(base_root) else str(py_file)
            lines = py_file.read_text(encoding="utf-8").splitlines()
            violations.extend(check_spdx_header(py_file, rel_path, lines))

    return violations


def main(argv: list[str] | None = None) -> int:
    default_repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Tier-1 AST structural architecture checker for rhythm_v2.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--pkg-dir",
        type=Path,
        default=None,
        help="Override path to src/ensomi_model/rhythm_v2.",
    )
    parser.add_argument(
        "--tools-dir",
        type=Path,
        default=None,
        help="Override path to tools/ directory for SPDX checks.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    pkg_dir = (args.pkg_dir or (repo_root / "src" / "ensomi_model" / "rhythm_v2")).resolve()
    tools_dir = (args.tools_dir if args.tools_dir is not None else (repo_root / "tools")).resolve()

    violations = lint_rhythm_v2_tree(pkg_dir=pkg_dir, tools_dir=tools_dir, repo_root=repo_root)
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
