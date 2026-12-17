#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ "$#" -gt 0 ]]; then
  exec pnpm exec alint "$@"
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

CHANGED_FILES=()
while IFS= read -r rel_path; do
  [[ -z "$rel_path" ]] && continue
  if [[ "$rel_path" == src/ensomi_model/rhythm_v2/*.py ]] && [[ -f "$rel_path" ]]; then
    CHANGED_FILES+=("$rel_path")
  fi
done < <(
  {
    git -c core.quotePath=false diff --name-only --diff-filter=ACMR "${BASE_REF}...HEAD" -- src/ensomi_model/rhythm_v2
    git -c core.quotePath=false diff --name-only --diff-filter=ACMR --cached -- src/ensomi_model/rhythm_v2
    git -c core.quotePath=false diff --name-only --diff-filter=ACMR -- src/ensomi_model/rhythm_v2
    git -c core.quotePath=false ls-files --others --exclude-standard -- src/ensomi_model/rhythm_v2
  } | sort -u
)

if [[ "${#CHANGED_FILES[@]}" -eq 0 ]]; then
  echo "No changed/untracked Python files under src/ensomi_model/rhythm_v2/ (vs ${BASE_REF}); skipping Tier-3 alint."
  exit 0
fi

echo "Running Tier-3 alint v2 on ${#CHANGED_FILES[@]} changed/untracked file(s)..."
exec pnpm exec alint "${CHANGED_FILES[@]}"
