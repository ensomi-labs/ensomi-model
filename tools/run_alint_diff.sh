#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

FLAG_ARGS=()
HAS_POSITIONAL=0
PASSTHROUGH_IMMEDIATELY=0

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    -h|--help|-v|--version|--dirty|--cache-only|setup|config|integrations|plugin|output|stats|lsp)
      PASSTHROUGH_IMMEDIATELY=1
      FLAG_ARGS+=("$1")
      shift
      ;;
    --)
      shift
      if [[ "$#" -gt 0 ]]; then
        HAS_POSITIONAL=1
        FLAG_ARGS+=("--" "$@")
        break
      fi
      ;;
    --no-cache|--progress|--no-stats)
      FLAG_ARGS+=("$1")
      shift
      ;;
    -c|--config|--cache-location|--format|--model|-l|--lang|--rule|--rule-concurrency|--timeout-ms)
      if [[ "$#" -lt 2 ]]; then
        PASSTHROUGH_IMMEDIATELY=1
        FLAG_ARGS+=("$1")
        shift
      else
        FLAG_ARGS+=("$1" "$2")
        shift 2
      fi
      ;;
    --config=*|--cache-location=*|--format=*|--model=*|--lang=*|--rule=*|--rule-concurrency=*|--timeout-ms=*)
      FLAG_ARGS+=("$1")
      shift
      ;;
    -*)
      # Forward unknown flags directly so `alint` rejects them instead of silently skipping.
      PASSTHROUGH_IMMEDIATELY=1
      FLAG_ARGS+=("$1")
      shift
      ;;
    *)
      HAS_POSITIONAL=1
      FLAG_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$PASSTHROUGH_IMMEDIATELY" -eq 1 ]] || [[ "$HAS_POSITIONAL" -eq 1 ]]; then
  exec pnpm exec alint "${FLAG_ARGS[@]}"
fi

if [[ -n "${ALINT_BASE_REF:-}" ]]; then
  BASE_REF="$ALINT_BASE_REF"
else
  BASE_REF="$(python3 -c 'import json, pathlib; p = pathlib.Path("tools/arch_budget.json"); d = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}; v = str(d.get("baseline_commit") or "").strip(); print(v or "main")')"
fi

if ! git rev-parse --verify --quiet "${BASE_REF}^{commit}" >/dev/null; then
  echo "ERROR: Invalid or unfetched ALINT_BASE_REF '${BASE_REF}' (cannot resolve '${BASE_REF}^{commit}')." >&2
  exit 1
fi

DISCOVERED_TMP="$(mktemp)"
trap 'rm -f "$DISCOVERED_TMP"' EXIT

# Foreground NUL-delimited discovery with explicit failure propagation (never hides git/index errors).
python3 - "$BASE_REF" "$DISCOVERED_TMP" <<'PY'
import pathlib
import subprocess
import sys

base_ref = sys.argv[1]
out_path = pathlib.Path(sys.argv[2])

cmds = [
    ["git", "-c", "core.quotePath=false", "diff", "--name-only", "--diff-filter=ACMRT", "-z", f"{base_ref}...HEAD", "--", "src/ensomi_model/rhythm_v2"],
    ["git", "-c", "core.quotePath=false", "diff", "--name-only", "--diff-filter=ACMRT", "--cached", "-z", "--", "src/ensomi_model/rhythm_v2"],
    ["git", "-c", "core.quotePath=false", "diff", "--name-only", "--diff-filter=ACMRT", "-z", "--", "src/ensomi_model/rhythm_v2"],
    ["git", "-c", "core.quotePath=false", "ls-files", "--others", "--exclude-standard", "-z", "--", "src/ensomi_model/rhythm_v2"],
]

found: set[str] = set()
for cmd in cmds:
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        print(f"ERROR: {' '.join(cmd)} failed: {err or res.returncode}", file=sys.stderr)
        sys.exit(res.returncode or 1)
    for raw in res.stdout.split(b"\x00"):
        if not raw:
            continue
        rel = raw.decode("utf-8", errors="surrogateescape")
        if rel.startswith("src/ensomi_model/rhythm_v2/") and rel.endswith(".py") and pathlib.Path(rel).is_file():
            found.add(rel)

with out_path.open("wb") as fh:
    for item in sorted(found):
        fh.write(item.encode("utf-8", errors="surrogateescape") + b"\x00")
PY

CHANGED_FILES=()
while IFS= read -r -d '' rel_path; do
  [[ -z "$rel_path" ]] && continue
  CHANGED_FILES+=("$rel_path")
done < "$DISCOVERED_TMP"
rm -f "$DISCOVERED_TMP"

if [[ "${#CHANGED_FILES[@]}" -eq 0 ]]; then
  echo "No changed/untracked Python files under src/ensomi_model/rhythm_v2/ (vs ${BASE_REF}); skipping Tier-3 alint."
  exit 0
fi

echo "Running Tier-3 alint v2 on ${#CHANGED_FILES[@]} changed/untracked file(s)..."
if [[ "${#FLAG_ARGS[@]}" -gt 0 ]]; then
  exec pnpm exec alint "${FLAG_ARGS[@]}" "${CHANGED_FILES[@]}"
else
  exec pnpm exec alint "${CHANGED_FILES[@]}"
fi
