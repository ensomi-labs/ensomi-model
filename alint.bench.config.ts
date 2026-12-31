// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ensomi Labs

/**
 * Opt-in targeted 3-rule `alint` v2 semantic guardrails for research scripts
 * and bench adapters outside `src/ensomi_model/rhythm_v2/` (including
 * `artifacts/**` and sibling worktrees passed on the CLI).
 *
 * Pair with deterministic gates (`~/ensomi/bin/check-research-budget`,
 * `python3 tools/check_pre_audition_receipt.py`) and fresh tool-equipped
 * cross-provider reviews.
 *
 * Usage:
 *   pnpm alint:bench --no-cache <path/to/script.py> [...]
 */

import { defineConfig } from '@alint-js/cli'
import languagesPlugin from '@alint-js/languages'

import { researchPlugin, rhythmV2Plugin } from './alint.config.ts'

export default defineConfig([
  {
    name: 'rhythm-v2/bench-semantic-guardrails',
    basePath: '/',
    files: ['**/*.py'],
    ignores: ['**/__pycache__/**', '**/node_modules/**', '**/.git/**'],
    language: 'python',
    plugins: {
      languages: languagesPlugin,
      'rhythm-v2': rhythmV2Plugin,
      research: researchPlugin,
    },
    rules: {
      'rhythm-v2/no-architecture-or-objective-cheat': 'error',
      'research/no-eval-goodhart-or-occupancy-blind-gate': 'error',
      'research/no-proxy-leakage-or-degenerate-comparator': 'error',
    },
  },
])
