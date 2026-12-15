// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ensomi Labs

/**
 * Tier-3 `alint` semantic architectural-drift guardrails for `rhythm_v2`.
 *
 * Backed by `agy` ACP (`gemini-4-neon`, `thought_level: high` configured in `.alint/config.toml`
 * via `@alint-js/model-adapter-acp`). Focuses strictly on preventing LLM agent architectural rot
 * during Phase A & Phase B development — never duplicating Quint formal invariants or pytest
 * behavioral parity checks.
 */

import { defineConfig } from '@alint-js/cli'
import { definePlugin, defineRule, type FileTarget, type RuleContext } from '@alint-js/core'
import {
  formatOutputLanguageInstruction,
  formatSourceWithLineNumbers,
  generateStructured,
} from '@alint-js/core/structured-output'
import languagesPlugin from '@alint-js/languages'
import { array, description, number, object, optional, picklist, pipe, string } from 'valibot'

const TARGET_MODEL_ID = 'gemini-4-neon'
const RULE_SCHEMA_VERSION = 1

const findingItemSchema = pipe(
  object({
    confidence: optional(
      pipe(
        picklist(['high', 'medium']),
        description('Confidence level. Report only high- or medium-confidence architectural drift violations.'),
      ),
    ),
    line: pipe(
      number(),
      description('1-based line number from the left column of the numbered source block.'),
    ),
    message: pipe(
      string(),
      description(
        'Concise architectural-drift diagnostic describing the exact violation to remove or refactor. Never emit compliance statements.',
      ),
    ),
    suggestion: optional(
      pipe(string(), description('Concrete architectural remediation direction.')),
    ),
  }),
  description('Single actionable semantic architecture violation in the reviewed Python module.'),
)

const findingResponseSchema = pipe(
  object({
    findings: pipe(
      array(findingItemSchema),
      description(
        'All violations of this rule in the target file. Return an empty array [] when the file is compliant.',
      ),
    ),
  }),
  description('Structured architectural-drift review findings.'),
)

const COMPLIANCE_NOISE_RE =
  /\b(?:no\s+(?:\w+\s+){0,4}(?:violations?|issues?|problems?)|nothing\s+to\s+report|fully\s+compliant|looks?\s+good|lgtm)\b/iu

interface SemanticRuleSpec {
  id: string
  instruction: string
}

function createSemanticDriftRule(spec: SemanticRuleSpec) {
  const systemPrompt = [
    'You are a strict architectural-drift reviewer for Ensomi Solver v2 (`ensomi_model.rhythm_v2`).',
    'The complete numbered Python file is provided in the user message.',
    'Do NOT invoke shell commands, filesystem tools, or external editors; review ONLY the provided source text and immediately call the `reportFindings` tool.',
    'Report ONLY clear, concrete violations of the specific rule below. Return `findings: []` if there are no violations.',
    'Do NOT check general style, formatting, type hints, Quint state-machine laws, or unit-test logic.',
    '',
    `Rule (${spec.id}):`,
    spec.instruction,
  ].join('\n')

  return defineRule({
    cache: true,
    cacheKey: {
      model: TARGET_MODEL_ID,
      ruleId: spec.id,
      schemaVersion: RULE_SCHEMA_VERSION,
      systemPrompt,
    },
    languages: ['python'],
    create(ctx: RuleContext) {
      return {
        async onTargetFile(target: FileTarget) {
          const model = await ctx.model(TARGET_MODEL_ID)
          const file = await ctx.src.readFile(target.file)
          const { findings } = await generateStructured({
            model,
            operation: `rhythm-v2-${spec.id}`,
            schema: findingResponseSchema,
            signal: ctx.signal,
            logger: ctx.logger,
            metering: ctx.metering,
            toolName: 'reportFindings',
            createMessages: (retryFeedback) => [
              {
                role: 'system',
                content: systemPrompt,
              },
              ...(retryFeedback ? [{ role: 'user' as const, content: retryFeedback }] : []),
              {
                role: 'user',
                content: [
                  formatOutputLanguageInstruction(ctx.outputLanguage),
                  `Target Python module path: ${target.file.path}`,
                  `Numbered source:\n\n${formatSourceWithLineNumbers(file.text)}`,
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
            const clampedLine = Math.max(1, Math.min(file.lines.length, Math.trunc(finding.line) || 1))
            ctx.report({
              filePath: target.file.path,
              loc: { start: { line: clampedLine, column: 0 } },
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
}

const rhythmV2Plugin = definePlugin({
  rules: {
    'no-benchmark-hacks': createSemanticDriftRule({
      id: 'rhythm-v2/no-benchmark-hacks',
      instruction: [
        'Reject clip-, song-, slice-, or benchmark-specific branches and special-case heuristic guards.',
        'Examples of violations: `if 3 in divs and 4 in divs` gating bar proposals, narrow BPM/duration window checks tailored to one benchmark slice (e.g. `if 152 < bpm < 155`), or per-track threshold forks.',
        'Legitimate code that MUST NOT be flagged: canonical holdout/train split constants (`GT_HOLDOUT_TRACK_IDS`, `GT_TRAIN_TRACK_IDS`, `assert_not_holdout`) in `contracts.py` or `neural_phi/`, general unfolded physiological bounds (`[180_000, 2_600_000]` us), and general mathematical priors.',
      ].join(' '),
    }),

    'no-downstream-dsp-reinvention': createSemanticDriftRule({
      id: 'rhythm-v2/no-downstream-dsp-reinvention',
      instruction: [
        'Reject manual NumPy/Python audio DSP re-implemented outside `src/ensomi_model/rhythm_v2/grounding/` and `src/ensomi_model/rhythm_v2/neural_phi/`.',
        'Examples of violations in `contracts.py`, `ir/`, `objective/`, `intent/`, `solver/`, or `surface/`: manual STFT/rfft spectrograms on audio waveforms, spectral flux onset extractors, HPSS, audio filterbanks, or ad-hoc acoustic carrier mixing.',
        'Legitimate code that MUST NOT be flagged: DSP inside `grounding/` or `neural_phi/`; spline/Hermite/PCHIP curve math in `ir/`; evaluating generative log-likelihoods, bar-SSM cosine similarity on `PhiEvidence.sim_embed_50`, wrapped-phase comb likelihoods over tap times or `PhiEvidence` streams, and sub-ms lag cross-correlation on `PhiEvidence.sub_wav_44k` / `env_2khz` inside `intent/`.',
      ].join(' '),
    }),

    'no-objective-inversion-workarounds': createSemanticDriftRule({
      id: 'rhythm-v2/no-objective-inversion-workarounds',
      instruction: [
        'Reject post-hoc clamps, ad-hoc score overrides, heuristic candidate vetoes, or rescue ladders inserted in `solver/` (or `intent/`) to suppress or override hypotheses that `objective/` (`L3Objective`) scored lower (better) in nats.',
        'Examples of violations: rejecting an octave/sub-harmonic candidate in `solver/` via hardcoded BPM/CV heuristic rules after `L3Objective` preferred it, or adding ad-hoc nat bonuses/penalties inside `solver/` outside `objective/`.',
        'Legitimate code that MUST NOT be flagged: exact hard-lock feasibility filtering (`Keep`, `FreePin`, `CueSnap`, `Unbeat`, `clampedBoundaries`), Tabu signature filtering of explicitly rejected offers, and beam-diversity deduplication across distinct `(BPM, meter, topology)` readings.',
      ].join(' '),
    }),

    'no-layer3-metrical-leakage': createSemanticDriftRule({
      id: 'rhythm-v2/no-layer3-metrical-leakage',
      instruction: [
        'Reject Layer-3 bar-by-bar surface accent transcription (`GroupingSpec.stepRoles`, `stepWeights`, or per-bar varying surface `GroupingSpec` dictionary/MDL terms) leaking into Layer 1/2 metrical scoring (`objective/`), Stage 1/2 metrical search (`solver/`), or L1-only hard-lock compilation (`intent/`).',
        'Also reject compiling default soft human taps (`RhythmicHit` / `observe`) unconditionally into L1-only `CueSnapLock`s.',
        'Legitimate code that MUST NOT be flagged: `ir/` modules (`types.py`, `serialization.py`, `validate.py`, `render.py`, `locks.py`, `canonicalize.py`, `invariants.py`) defining, validating, locking, and rendering `GroupingSpec` (`stepRoles`, `stepWeights`, `activeStepMask`) and `CueSnapLock`; `surface/` decoding bar-by-bar Layer 3 accents conditioned on locked Layer 1+2; and Layer 2 recurring epoch-level structural groove motifs.',
      ].join(' '),
    }),

    'no-monolith-patch-rot': createSemanticDriftRule({
      id: 'rhythm-v2/no-monolith-patch-rot',
      instruction: [
        'Reject stacked procedural `Repair` / `M0.x` / `P0-P3` / `Fix #N` patch chains, unexplained magic-float threshold sprawl, or bespoke 2-segment / 2-epoch special-case splitters and break carvers that duplicate unified Stage-1 Change-Point DP.',
        'Legitimate code that MUST NOT be flagged: clean modular decomposition in `ir/` (e.g. exact Keep-span partition helpers in `ir/locks.py` and `ir/canonicalize.py` preserving 0-us Keep and P8 shift invariants), well-named configuration fields in `SolverV2Config`, and clean single-responsibility algorithms.',
      ].join(' '),
    }),
  },
})

export default defineConfig([
  {
    name: 'rhythm-v2/semantic-drift-guardrails',
    files: ['src/ensomi_model/rhythm_v2/**/*.py'],
    language: 'python',
    plugins: {
      languages: languagesPlugin,
      'rhythm-v2': rhythmV2Plugin,
    },
    rules: {
      'rhythm-v2/no-benchmark-hacks': 'error',
      'rhythm-v2/no-downstream-dsp-reinvention': 'error',
      'rhythm-v2/no-objective-inversion-workarounds': 'error',
      'rhythm-v2/no-layer3-metrical-leakage': 'error',
      'rhythm-v2/no-monolith-patch-rot': 'error',
    },
  },
])
