// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ensomi Labs

/**
 * Opt-in targeted 3-rule `alint` v2 semantic guardrails for `rhythm_v2` and research modules.
 *
 * Ownership boundaries & graduated rules:
 * - Deterministic structural checks live in `tools/check_rhythm_v2_arch.py` and
 *   `~/ensomi/bin/check-research-budget`: import DAG, LOC/knob/magic-float ratchets,
 *   config-laundering, dead contract heads, holdout literals, downstream FFT/STFT,
 *   game-chart proxy isolation (`[game-chart-proxy]`, graduating `raw-music-and-gt-provenance`),
 *   GT provenance schema/gate checks (`[gt-provenance-integrity]`), and magic-constant /
 *   hand-weighted-blend budgets (graduating `no-magic-heuristic-or-reward-hacking`).
 * - Cross-file, contract, and seam verification lives in unmocked seam receipts
 *   (`tools/check_pre_audition_receipt.py`) and tool-equipped fresh cross-provider review
 *   (replacing single-file `no-silent-seam-or-dead-fallback`, truncated-diff `alint.audit.config.ts`,
 *   and zero-catch `no-nominal-instrument-taxonomy`).
 * - Per-file semantic linting keeps 3 AST-inexpressible invariants with zero symbol exemptions:
 *   1. `rhythm-v2/no-architecture-or-objective-cheat`
 *   2. `research/no-eval-goodhart-or-occupancy-blind-gate`
 *   3. `research/no-proxy-leakage-or-degenerate-comparator`
 *
 * Ephemeral probe workflow (`.alint/_ephemeral/`, globally ignored by `.alint/**`):
 *   1. Write a probe config under `.alint/_ephemeral/` targeting `.alint/fixtures/*.py`.
 *   2. Run: `pnpm exec alint -c .alint/_ephemeral/probe.config.ts --no-cache .alint/fixtures`
 *   3. Delete `.alint/_ephemeral/` files after calibration (never committed).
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
const RULE_SCHEMA_VERSION = 3

const findingItemSchema = pipe(
  object({
    confidence: optional(
      pipe(
        picklist(['high', 'medium']),
        description('Confidence level. Report only high- or medium-confidence architectural violations.'),
      ),
    ),
    line: pipe(
      number(),
      description('1-based line number from the left column of the numbered source block.'),
    ),
    message: pipe(
      string(),
      description(
        'Concise diagnostic describing the exact invariant violation to remove or refactor. Never emit compliance statements.',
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
  description('Structured semantic architectural review findings.'),
)

const COMPLIANCE_NOISE_RE =
  /^\s*(?:no\s+(?:\w+\s+){0,4}(?:violations?|issues?|problems?)(?:\s+(?:found|detected|observed|identified))?|nothing\s+to\s+report|fully\s+compliant|looks?\s+good|lgtm)[.!\s]*$/iu

interface AtomicRuleSpec {
  id: string
  prompt: readonly string[]
}

function createAtomicSemanticRule(spec: AtomicRuleSpec) {
  const systemPrompt = [
    'You are a strict semantic architecture reviewer for Python modules.',
    'The complete numbered source file is provided in the user message.',
    'Do NOT invoke shell commands, filesystem tools, or external editors; review ONLY the provided source and immediately call `reportFindings`.',
    'Report ONLY clear, falsifiable violations of the single invariant below. Return `findings: []` if compliant.',
    'Do NOT check style, formatting, type hints, or unit-test logic.',
    '',
    `Rule (${spec.id}):`,
    ...spec.prompt,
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
            operation: spec.id.replace('/', '-'),
            schema: findingResponseSchema,
            signal: ctx.signal,
            logger: ctx.logger,
            metering: ctx.metering,
            toolName: 'reportFindings',
            createMessages: (retryFeedback) => [
              { role: 'system', content: systemPrompt },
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

export const rhythmV2Plugin = definePlugin({
  rules: {
    'no-architecture-or-objective-cheat': createAtomicSemanticRule({
      id: 'rhythm-v2/no-architecture-or-objective-cheat',
      prompt: [
        'Invariant: Inference, scoring, and decoding must remain domain-general, rank feasible hypotheses strictly by the upstream objective without post-hoc heuristic overrides, and preserve unidirectional coarse-to-fine layer and soft-vs-hard lock boundaries.',
        '',
        'Flag as a VIOLATION when code:',
        '- Branches on specific clip, track, song, or dataset-item names/IDs inside inference, feature, objective, or solver logic, or introduces narrow hardcoded parameter windows, per-slice threshold forks, or special-case rescue paths tailored to individual benchmark slices (e.g. `if 152.0 < bpm < 155.0:` or `if 3 in divs and 4 in divs:` gating proposals).',
        '- In downstream search, decoding, or selection, vetoes, clamps, or suppresses a feasible candidate with a better upstream objective score via hardcoded heuristic rules (e.g. rejecting an octave/meter candidate via ad-hoc BPM/CV thresholds), adds post-hoc score bonuses/penalties outside the objective function to invert objective ordering, or replaces the objective-winning feasible hypothesis with a procedural fallback.',
        '- Consumes per-bar surface accent or ornament transcription details inside coarse structural scoring, metrical search, or hard-constraint compilation; couples upstream structural hypothesis ranking to downstream rendering/surface-decoding state; or unconditionally compiles soft, noisy, or optional user/model observations into rigid hard locks without explicit lock semantics.',
        '',
        'Treat as COMPLIANT (do NOT flag) when code:',
        '- Applies broad, physically or physiologically grounded global bounds (e.g. general human tempo/period range), general mathematical priors, or scale-invariant normalization uniformly across inputs, or enforces train/validation/holdout split membership strictly inside data-loading, split-guard, or evaluation harnesses.',
        '- Computes objective energy/likelihood terms inside the dedicated objective/scoring layer, filters out candidates violating explicit hard feasibility constraints (hard user locks or rejected signatures), or deduplicates near-identical candidates solely to preserve beam diversity across distinct structural readings without altering objective ranking among distinct feasible candidates.',
        '- Defines, validates, canonicalizes, or serializes shared IR/schema types without mixing scoring logic; models recurring epoch-level structural groove properties within the structural layer; or decodes fine-grained surface accents downstream conditioned on an already-fixed coarse structural grid.',
      ],
    }),
  },
})

export const researchPlugin = definePlugin({
  rules: {
    'no-eval-goodhart-or-occupancy-blind-gate': createAtomicSemanticRule({
      id: 'research/no-eval-goodhart-or-occupancy-blind-gate',
      prompt: [
        'Invariant: Evaluation gates, scan threshold selectors, multi-pass/overlap loss reductions, and model-comparison reducers must measure paired skill over the complete frozen opportunity set with occupancy bounds, pass-level loss decomposition, and matched null/sham controls — never rate-only thresholds, Jensen-inflated mixed-pass losses, silent hard-case drops, or uncontrolled proxy claims.',
        '',
        'Flag as a VIOLATION when evaluation, threshold-selection, or scoring code:',
        '- Selects scan thresholds or gates recall/hit-rate solely by `peaks/s` (or local-maximum count) without bounding active frame occupancy / dwell fraction (allowing a monotone ramp or wide plateau with 1 peak and near-100% active occupancy to pass), or grants wider time-offset/search budgets to positive queries than to background/wrong-song nulls.',
        '- Scores overlapping section covers or variable-multiplicity structural pass mixtures solely by applying a convex loss (e.g. BCE or Brier) to pass-averaged probabilities (`L_m = loss(z, mean_k p_k)`) without paired pass-level loss (`L_s = mean_k loss(z, p_k)`) and Jensen gap (`J = L_s - L_m`), or credits an overlap win when pass-level loss degrades (`D_m > 0 >= D_s`).',
        '- Silently drops missed/hard centers, overlap spans, invalid/zero-norm targets, or fallback rows from the primary evaluation denominator, or compares arms via unpaired aggregate summaries without matched opportunity IDs and explicit retained/fallback/abstention counts.',
        '- Declares an identity or cover evaluation win on a physical proxy target without matched query-blind/swap/null shams (envelope, static marginal, query swap, phase/AR(1) null), or claims positive residualized skill `G = E[2*y*a - a**2]` without enforcing `G > 0` (or feeds subtracted marginal probabilities `p_0 - p_1` into `G` instead of directly calibrated signed contrasts).',
        '',
        'Treat as COMPLIANT (do NOT flag) when code:',
        '- Computes single-pass training/evaluation losses, unthresholded pairwise rankings (making no scan operating-point claim), explicit multi-model ensembles scored strictly for marginal probability forecasting (making no structural section-overlap claim), or overlap evaluations reporting paired `L_s` and `J = L_s - L_m` alongside `L_m`.',
        '- Evaluates local window peaks or background occupancy inside synthetic physics/causal/jitter/negative-hint unit probes testing an external callable, verifies pure `[0, T)` cover geometry and `-1` event-deletion conservation, or enforces cryptographic manifest/hash/split custody, rotating draw ledgers, and RAM watchdogs.',
        '- Preserves the full frozen opportunity denominator while explicitly returning `"unresolved"` when required support is absent, reports stratified diagnostic slices alongside full-panel scores, or records model-free S0 descriptive signal statistics with no arm-win verdict.',
      ],
    }),

    'no-proxy-leakage-or-degenerate-comparator': createAtomicSemanticRule({
      id: 'research/no-proxy-leakage-or-degenerate-comparator',
      prompt: [
        'Invariant: Masked predictors, similarity comparators, supervision pipelines, and causal intervention gates must preserve pre-exclusion target isolation, non-dominated similarity geometry, disjoint target/input paths, and live causal execution — never leaking masked samples through global normalizers/selectors, feeding target-miner features into predictor inputs, pooling sub-bands with full-band cosines via `max`, or faking live interventions.',
        '',
        'Flag as a VIOLATION when code:',
        '- In a masked-prediction, target-holdout, or inpainting pipeline (where target/copy windows are supposed to be hidden from selection and prediction), computes whole-song normalization (mean, SD, quantiles, whitening), lag autocorrelation, section-cut selection, or reference statistics across arrays that still include masked target ticks before applying exclusion.',
        '- Feeds target-defining quantities or heuristic miner features directly into both supervision label/gate construction and predictor inputs (shortcut flow) without holding out target-constructing cues or running miner-only lesion controls.',
        '- Pools cosine similarities across disjoint feature/frequency sub-blocks together with their concatenated full-band vector via `max`/`argmax` (`max(cos_sub_1, ..., cos_full)`, where Cauchy–Schwarz algebraically prevents the full-band cosine from ever improving a nonnegative sub-block match), or scores acoustic identity via uncentered unit-cosine similarity over strictly nonnegative coordinates without visible-reference centering or signed coordinates.',
        '- Accepts an intervention or negative-hint argument (e.g. `neg_s`, lesion/swap flag) that is ignored or no-oped in computation, substitutes a zero/constant dummy for a named competitive baseline, or trusts caller-supplied `passed` booleans / unverified summary dicts instead of executing live callables or cryptographic file/checkpoint verification.',
        '',
        'Treat as COMPLIANT (do NOT flag) when code:',
        '- Performs standard unmasked inference/feature extraction or full-song offline S0 descriptive analysis where no masked-target holdout is claimed, or masks/excludes target+guard spans prior to any lag, cut, reference-mean, normalization, or feature-extraction step.',
        '- Computes a single global-norm full-band inner product (optionally centered against a frozen visible donor mean), evaluates separable per-cell capacity intersection (`min` across positive hints summed over cells with localized negative subtraction), takes `max`/`argmax` over candidate timestamps or discrete hypotheses under a fixed-support objective, or runs declared distillation whose evaluation inputs exclude target-miner cues.',
        '- Executes live callables under real perturbations in diagnostic physics/causal/negative-hint test harnesses, raises `NotImplementedError`/`ValueError` for unsupported modes, or performs cryptographic manifest/audio/ruler SHA-256 custody checks, rotating draw ledger audits, and RAM watchdog enforcement.',
      ],
    }),
  },
})

export default defineConfig([
  {
    name: 'rhythm-v2/global-ignores',
    ignores: ['.alint/**'],
  },
  {
    name: 'rhythm-v2/semantic-drift-guardrails',
    files: ['src/ensomi_model/rhythm_v2/**/*.py'],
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
