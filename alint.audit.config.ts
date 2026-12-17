// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ensomi Labs

/**
 * Tier-3 `alint` v2 project-level architectural patch-rot audit (`onTargetProject`).
 *
 * Run explicitly via `pnpm run alint:audit` (or `alint -c alint.audit.config.ts --no-cache src/ensomi_model/rhythm_v2`).
 * Builds a compact programmatic digest from Tier-1 AST metrics, `tools/arch_budget.json`,
 * and live `git diff --stat` / changed files — with ZERO `*Config` / `*Params` exemptions.
 */

import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'

import { defineConfig } from '@alint-js/cli'
import { definePlugin, defineRule, type ProjectTarget, type RuleContext } from '@alint-js/core'
import {
  formatOutputLanguageInstruction,
  generateStructured,
} from '@alint-js/core/structured-output'
import languagesPlugin from '@alint-js/languages'
import { array, description, number, object, optional, picklist, pipe, string } from 'valibot'

const TARGET_MODEL_ID = 'gemini-4-neon'
const AUDIT_SCHEMA_VERSION = 2

const auditFindingSchema = pipe(
  object({
    confidence: optional(
      pipe(
        picklist(['high', 'medium']),
        description('Confidence level. Report only high- or medium-confidence architectural rot findings.'),
      ),
    ),
    filePath: optional(
      pipe(string(), description('Repository-relative file path most responsible for the architectural rot.')),
    ),
    line: optional(pipe(number(), description('1-based line number if known (defaults to 1).'))),
    message: pipe(
      string(),
      description(
        'Concise architectural-rot diagnostic describing the concrete structural regression. Never emit compliance statements.',
      ),
    ),
    suggestion: optional(
      pipe(string(), description('Concrete structural simplification or refactoring direction.')),
    ),
  }),
  description('Single actionable project-level architectural patch-rot finding.'),
)

const auditResponseSchema = pipe(
  object({
    findings: pipe(
      array(auditFindingSchema),
      description(
        'Project-level patch-rot regressions introduced in the current diff or active footprint. Return [] if none.',
      ),
    ),
  }),
  description('Structured project-level architectural audit findings.'),
)

const COMPLIANCE_NOISE_RE =
  /\b(?:no\s+(?:\w+\s+){0,4}(?:violations?|issues?|problems?|regressions?)|nothing\s+to\s+report|fully\s+compliant|looks?\s+good|lgtm)\b/iu

function safeExec(cmd: string, args: readonly string[], cwd: string): string {
  try {
    return execFileSync(cmd, args, { cwd, encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 }).trim()
  } catch (err) {
    const out = (err as { stdout?: string | Buffer }).stdout
    if (typeof out === 'string' && out.trim()) {
      return out.trim()
    }
    return ''
  }
}

function buildProjectAuditDigest(root: string, target: ProjectTarget): string {
  const archSummaryRaw = safeExec(
    'python3',
    ['tools/check_rhythm_v2_arch.py', '--repo-root', root, '--json-summary'],
    root,
  )
  let archSummary: Record<string, unknown> = {}
  try {
    archSummary = archSummaryRaw ? (JSON.parse(archSummaryRaw) as Record<string, unknown>) : {}
  } catch {
    archSummary = { raw: archSummaryRaw.slice(0, 1500) }
  }

  const budgetFile = path.join(root, 'tools', 'arch_budget.json')
  let budget: Record<string, unknown> = {}
  if (existsSync(budgetFile)) {
    try {
      budget = JSON.parse(readFileSync(budgetFile, 'utf8')) as Record<string, unknown>
    } catch {
      budget = {}
    }
  }

  const baseRef =
    process.env.ALINT_BASE_REF ||
    (typeof budget.baseline_commit === 'string' && budget.baseline_commit.trim().length > 0
      ? budget.baseline_commit.trim()
      : 'main')
  const committedStat = safeExec('git', ['diff', '--stat', `${baseRef}...HEAD`, '--', 'src/ensomi_model/rhythm_v2'], root)
  const workingStat = safeExec('git', ['diff', '--stat', '--', 'src/ensomi_model/rhythm_v2'], root)
  const changedFiles = Array.from(
    new Set(
      [
        safeExec('git', ['diff', '--name-only', `${baseRef}...HEAD`, '--', 'src/ensomi_model/rhythm_v2'], root),
        safeExec('git', ['diff', '--name-only', '--', 'src/ensomi_model/rhythm_v2'], root),
        safeExec('git', ['diff', '--cached', '--name-only', '--', 'src/ensomi_model/rhythm_v2'], root),
        safeExec('git', ['ls-files', '--others', '--exclude-standard', '--', 'src/ensomi_model/rhythm_v2'], root),
      ]
        .join('\n')
        .split('\n')
        .map((s) => s.trim())
        .filter(Boolean),
    ),
  ).sort()

  const digest = {
    indexed_file_count: target.files.length,
    clean_targets: {
      target_clean_src_loc: budget.target_clean_src_loc ?? null,
      target_clean_config_fields: budget.target_clean_config_fields ?? null,
    },
    current_metrics: {
      total_src_loc: archSummary.total_src_loc ?? null,
      layer_loc: archSummary.layer_loc ?? {},
      total_config_fields: archSummary.total_config_fields ?? null,
      layer_config_fields: archSummary.layer_config_fields ?? {},
      non_synth_magic_floats: archSummary.non_synth_magic_floats ?? null,
    },
    top_config_dataclasses: archSummary.top_configs ?? [],
    known_legacy_debt: budget.known_legacy_debt ?? {},
    changed_files_in_scope: changedFiles,
    git_diff_stat_committed: committedStat || '(none)',
    git_diff_stat_working_tree: workingStat || '(none)',
  }
  return JSON.stringify(digest, null, 2)
}

const AUDIT_SYSTEM_PROMPT = [
  'You are a strict project-level architectural-rot auditor.',
  'Review the compact programmatic project digest in the user message and immediately call `reportFindings`.',
  'Do NOT invoke shell commands, filesystem tools, or external editors.',
  '',
  'Rule (rhythm-v2/project-patch-rot):',
  'Invariant: Architectural changes must converge toward simpler, unified abstractions rather than accumulating procedural patch chains, config-laundered magic knobs, or duplicated mechanisms.',
  '',
  'CRITICAL: There is ZERO exemption for `*Config` or `*Params` dataclasses. Moving unexplained magic floats into a single-use parameter dataclass is knob proliferation / config laundering, NOT clean modularity.',
  '',
  'Flag as a VIOLATION when the changed files or active diff introduce:',
  '- New single-use parameter/config dataclasses or expanded knob counts beyond `known_legacy_debt`.',
  '- Stacked procedural repair chains (`Fix #N`, `M0.x`, `P0-P3`, ad-hoc rescue passes) or bespoke 2-segment splitters duplicating a unified DP/solver.',
  '- New dead/unconsumed contract outputs or unplanned LOC growth moving away from `clean_targets`.',
  '',
  'Treat as COMPLIANT (return `findings: []`) when:',
  '- Existing debt is strictly frozen inside `known_legacy_debt` without growth, and the diff in `changed_files_in_scope` adds only small, single-responsibility guard/contract code or reduces legacy debt.',
].join('\n')

const projectPatchRotRule = defineRule({
  cache: false,
  cacheKey: {
    model: TARGET_MODEL_ID,
    ruleId: 'rhythm-v2/project-patch-rot',
    schemaVersion: AUDIT_SCHEMA_VERSION,
    systemPrompt: AUDIT_SYSTEM_PROMPT,
  },
  create(ctx: RuleContext) {
    return {
      async onTargetProject(target: ProjectTarget) {
        const model = await ctx.model(TARGET_MODEL_ID)
        const digest = buildProjectAuditDigest(ctx.cwd, target)
        const { findings } = await generateStructured({
          model,
          operation: 'rhythm-v2-project-patch-rot',
          schema: auditResponseSchema,
          signal: ctx.signal,
          logger: ctx.logger,
          metering: ctx.metering,
          toolName: 'reportFindings',
          createMessages: (retryFeedback) => [
            { role: 'system', content: AUDIT_SYSTEM_PROMPT },
            ...(retryFeedback ? [{ role: 'user' as const, content: retryFeedback }] : []),
            {
              role: 'user',
              content: [
                formatOutputLanguageInstruction(ctx.outputLanguage),
                'Programmatic project architecture digest (JSON):',
                '```json',
                digest,
                '```',
              ]
                .filter(Boolean)
                .join('\n\n'),
            },
          ],
        })

        for (const finding of findings) {
          if (COMPLIANCE_NOISE_RE.test(finding.message)) {
            continue
          }
          const targetPath = finding.filePath
            ? path.isAbsolute(finding.filePath)
              ? finding.filePath
              : path.join(ctx.cwd, finding.filePath)
            : target.root
          const line = Math.max(1, Math.trunc(finding.line ?? 1) || 1)
          ctx.report({
            filePath: targetPath,
            loc: { start: { line, column: 0 } },
            message: finding.message,
            ...(finding.confidence || finding.suggestion
              ? {
                  evidence: {
                    ...(finding.confidence ? { confidence: finding.confidence } : {}),
                    ...(finding.suggestion ? { suggestion: finding.suggestion } : {}),
                  },
                }
              : {}),
          })
        }
      },
    }
  },
})

export const rhythmV2AuditPlugin = definePlugin({
  rules: {
    'project-patch-rot': projectPatchRotRule,
  },
})

export default defineConfig([
  {
    name: 'rhythm-v2/audit-global-ignores',
    ignores: ['.alint/**'],
  },
  {
    name: 'rhythm-v2/audit-languages',
    files: ['src/ensomi_model/rhythm_v2/**/*.py'],
    language: 'python',
    plugins: {
      languages: languagesPlugin,
    },
  },
  {
    name: 'rhythm-v2/project-patch-rot-audit',
    plugins: {
      'rhythm-v2': rhythmV2AuditPlugin,
    },
    rules: {
      'rhythm-v2/project-patch-rot': 'error',
    },
  },
])
