// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ensomi Labs

/**
 * Tier-3 `alint` v2 semantic guardrails for research-bench adapters and scripts
 * outside `src/ensomi_model/rhythm_v2/` (including `artifacts/**` and sibling
 * worktrees passed on the CLI).
 *
 * Usage:
 *   pnpm alint:bench --no-cache <path/to/adapter.py> [...]
 */

import { defineConfig } from '@alint-js/cli'
import languagesPlugin from '@alint-js/languages'

import { rhythmV2Plugin } from './alint.config.ts'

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
    },
    rules: {
      'rhythm-v2/no-benchmark-overfit': 'error',
      'rhythm-v2/no-downstream-score-override': 'error',
      'rhythm-v2/no-layer-boundary-leak': 'error',
      'rhythm-v2/raw-music-and-gt-provenance': 'error',
      'rhythm-v2/no-nominal-instrument-taxonomy': 'error',
      'rhythm-v2/no-silent-seam-or-dead-fallback': 'error',
    },
  },
])
