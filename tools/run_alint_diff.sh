#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ "$#" -gt 0 ]]; then
  exec pnpm exec alint "$@"
fi

BASE_REF="${ALINT_BASE_REF:-main}"
CHANGED_FILES=()
while IFS= read -r rel_path; do
  [[ -z "$rel_path" ]] && continue
  if [[ "$rel_path" == src/ensomi_model/rhythm_v2/*.py ]] && [[ -f "$rel_path" ]]; then
    CHANGED_FILES+=("$rel_path")
  fi
done < <(git diff --name-only --diff-filter=ACMR "${BASE_REF}...HEAD")

if [[ "${#CHANGED_FILES[@]}" -eq 0 ]]; then
  echo "No changed Python files under src/ensomi_model/rhythm_v2/ in ${BASE_REF}...HEAD; skipping Tier-3 alint."
  exit 0
fi

echo "Running Tier-3 alint (agy ACP gemini-4-neon high) on ${#CHANGED_FILES[@]} changed file(s)..."
exec pnpm exec alint "${CHANGED_FILES[@]}"
