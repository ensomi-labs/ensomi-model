// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ensomi Labs

/**
 * Tier-3 `alint` v2 fast per-file semantic guardrails for `rhythm_v2`.
 *
 * Design principles:
 * - Deterministic structural checks (import DAG, LOC/knob/magic-float ratchets,
 *   config-laundering, dead contract heads, holdout literals, downstream FFT/STFT)
 *   live in Tier-1 (`tools/check_rhythm_v2_arch.py`).
 * - Fast diff linting keeps 6 atomic, repo-agnostic rules (15-35 lines each,
 *   single invariant, positive + falsifiable criteria, ZERO symbol exemptions).
 * - Project-wide patch-rot auditing lives in `alint.audit.config.ts` (`onTargetProject`).
 *
 * Ephemeral probe workflow (`.alint/_ephemeral/`, globally ignored by `.alint/**`):
 *   1. Write a one-off probe config or sample under `.alint/_ephemeral/` (e.g. targeting
 *      `.alint/fixtures/*.py` with `rhythmV2Plugin`).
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
const RULE_SCHEMA_VERSION = 2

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
  /\b(?:no\s+(?:\w+\s+){0,4}(?:violations?|issues?|problems?)|nothing\s+to\s+report|fully\s+compliant|looks?\s+good|lgtm)\b/iu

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
    'no-benchmark-overfit': createAtomicSemanticRule({
      id: 'rhythm-v2/no-benchmark-overfit',
      prompt: [
        'Invariant: Inference, scoring, and proposal logic must remain domain-general rather than fitted to specific clips, songs, or benchmark slices.',
        '',
        'Flag as a VIOLATION when code:',
        '- Branches on specific clip, track, song, or dataset-item names/IDs inside inference, feature, objective, or solver logic.',
        '- Introduces narrow hardcoded parameter windows tailored to one benchmark slice (e.g. `if 152.0 < bpm < 155.0:` or `if 3 in divs and 4 in divs:` gating proposals).',
        '- Adds per-slice threshold forks, magic lookup overrides, or special-case rescue paths aimed at rescuing individual evaluation examples.',
        '',
        'Treat as COMPLIANT (do NOT flag) when code:',
        '- Uses broad, physically or physiologically grounded global bounds (e.g. general human tempo/period range) applied uniformly to all inputs.',
        '- Implements general mathematical priors, smooth regularization, or scale-invariant normalization.',
        '- Defines or enforces train/validation/holdout split membership strictly inside data-loading, split-guard, or evaluation harnesses.',
      ],
    }),

    'no-downstream-score-override': createAtomicSemanticRule({
      id: 'rhythm-v2/no-downstream-score-override',
      prompt: [
        'Invariant: Downstream search, decoding, and selection stages must rank feasible hypotheses strictly by the upstream objective rather than overriding it with post-hoc heuristic rules.',
        '',
        'Flag as a VIOLATION when downstream search, decoding, or selection code:',
        '- Vetoes, clamps, or suppresses a feasible candidate that achieved a better upstream objective score using hardcoded heuristic rules (e.g. rejecting an octave/meter candidate via ad-hoc BPM/CV thresholds).',
        '- Adds ad-hoc post-hoc score bonuses, penalties, or tie-break overrides outside the objective function to invert objective ordering.',
        '- Inserts procedural rescue ladders that replace the objective-winning feasible hypothesis with a hand-picked fallback.',
        '',
        'Treat as COMPLIANT (do NOT flag) when code:',
        '- Filters out candidates that violate explicit hard feasibility constraints (hard user locks or explicitly rejected signatures).',
        '- Deduplicates near-identical candidates solely to preserve beam diversity across distinct structural readings without altering objective ranking among distinct feasible candidates.',
        '- Computes objective energy/likelihood terms inside the dedicated objective/scoring layer itself.',
      ],
    }),

    'no-layer-boundary-leak': createAtomicSemanticRule({
      id: 'rhythm-v2/no-layer-boundary-leak',
      prompt: [
        'Invariant: Architectural layers must preserve unidirectional responsibility: fine-grained surface/ornament realization must not leak upstream into coarse structural scoring or search, and soft observations must not be silently promoted into rigid hard constraints.',
        '',
        'Flag as a VIOLATION when code:',
        '- Consumes per-bar surface accent or ornament transcription details inside coarse structural scoring, metrical search, or hard-constraint compilation.',
        '- Couples upstream structural hypothesis ranking to downstream rendering or surface-decoding state.',
        '- Unconditionally compiles soft, noisy, or optional user/model observations into rigid hard locks without explicit lock semantics.',
        '',
        'Treat as COMPLIANT (do NOT flag) when code:',
        '- Defines, validates, canonicalizes, or serializes shared IR/schema types in schema/IR modules without mixing scoring logic.',
        '- Decodes fine-grained surface accents downstream conditioned on an already-fixed coarse structural grid.',
        '- Models recurring epoch-level structural groove properties within the structural layer itself.',
      ],
    }),

    'raw-music-and-gt-provenance': createAtomicSemanticRule({
      id: 'rhythm-v2/raw-music-and-gt-provenance',
      prompt: [
        'Invariant: Musical rhythm modeling, priors, variation analysis, sound-class attribution, and evaluation must rely strictly on raw music audio and provenance-verified human-accepted ground truth — never on game-chart proxies, unverified/rejected GT drafts, or hardcoded permanent listening-impossibility bans.',
        '',
        'Flag as a VIOLATION when code:',
        '- Parses or consumes game-chart files or gameplay mapper objects (e.g. `.osu`, `osu!mania`, `osu!taiko`, `osu!std`, `[HitObjects]`, `[TimingPoints]`, mapper column/color/pattern heuristics) as evidence, labels, priors, variation primitives, sound-class attribution, or evaluation references (outside the isolated acoustic offset-marginalized pretraining loader `neural_phi/chart_dataset.py`, which also violates this rule if extended to infer downbeats, variations, sound classes, or evaluation scores).',
        '- Admits, promotes, or scores `"unverified_agent_draft"` or `"human_rejected"` ground-truth records as accepted training/evaluation GT, passes `allow_unverified=True` into production evaluation/training gates, fabricates `"human_accepted"` status without a real `human_audit_ref`, or skips calling `require_accepted_gt` when reading `GTProvenance` payloads.',
        '- Hardcodes observed model listening/auditory failures as permanent capability bans or impossibility rules in code rather than setup-conditioned human-audit checks.',
        '',
        'Treat as COMPLIANT (do NOT flag) when code:',
        '- Defines or validates the `GTProvenance` schema, `validate_gt_provenance`, and `require_accepted_gt(..., allow_unverified: bool = False)` gates (defaulting `allow_unverified` to `False` and always rejecting `"human_rejected"`).',
        '- Discovers or caches split-verified `rhythm-gt-batch-*` / `.ensomi-tempo` audio+rendered fixtures gated by `assert_not_holdout` / `verify_neural_train_split` without admitting `unverified_agent_draft` or `human_rejected` records, or operates on raw audio features, rhythm-grammar IR structures, and in-memory metric summaries.',
        '- Performs offset-marginalized acoustic onset pretraining loading strictly inside `neural_phi/chart_dataset.py` with zero inferred downbeats, variation claims, sound-class labels, or evaluation usage.',
      ],
    }),

    'no-nominal-instrument-taxonomy': createAtomicSemanticRule({
      id: 'rhythm-v2/no-nominal-instrument-taxonomy',
      prompt: [
        'Invariant: Sound attribution, priors, regime inference, and IR logic must treat all rhythm-contributing sounds strictly as anonymous, song-local open-vocabulary equivalence classes (`sound_id`) governed by acoustic/rhythmic distinction and HITL split/merge — never as first-class nominal instrument categories.',
        '',
        'Flag as a VIOLATION when code:',
        '- Defines or consumes closed instrument/SoundFont enums, GM drum mappings, or fixed nominal sound lists (e.g. `KICK`, `SNARE`, `HIHAT`, `GUITAR`, `VOCAL`, `PIANO`) inside inference, prior, regime, or IR logic.',
        '- Splits sound classes into privileged nominal subsets or special-case branches (e.g. `is_drum`, `drum_ids`, `is_vocal`, `is_guitar`, or dedicated `promote_solo_instrument_on_drum_dropout` rules) instead of applying uniform class-anonymous birth, activity/tacet, and periodicity laws to every `sound_id`.',
        '- Keys priors, swing policies, or exclusion gates by nominal instrument labels (e.g. `SWING_PRIOR["hihat"]`, `if kind == "vocal": drop`) or branches downstream logic on hardcoded instrument string IDs.',
        '',
        'Treat as COMPLIANT (do NOT flag) when code:',
        '- Uses continuous physical or signal descriptors (frequency bands such as `< 150 Hz` / `> 5 kHz`, transient flux, spectral flatness, sustain floor, occlusion/observability) uniformly across anonymous classes.',
        '- Operates on open-vocabulary `sound_id` equivalence classes (`Split`/`Merge`, `Active`/`Tacet`, `Straight`/`Swung`, turnaround/fill zones) or purely structural metrical/layer roles unbound to specific instruments.',
        '- Declares an optional user-facing display-only label field (`display_label`) that is never read by inference/scoring, or mentions concrete instruments solely as illustrative examples in comments/docstrings.',
      ],
    }),

    'no-silent-seam-or-dead-fallback': createAtomicSemanticRule({
      id: 'rhythm-v2/no-silent-seam-or-dead-fallback',
      prompt: [
        'Invariant: Cross-boundary command/transaction/journal action dispatchers and fallback-anchor likelihood paths must fail fast on unknown action or payload fields and preserve calibrated fallbacks — never silently swallow unrecognized commands/transactions as `None`/no-ops or apply unconditional hard-death penalties to structural fallback anchors.',
        '',
        'Flag as a VIOLATION when code:',
        '- Dispatches a wire, IPC, HTTP, or journal command/transaction action discriminator (e.g. `tx.get("gesture") or ""`, `request.get("op")`, or an action `if/elif` chain without an `else` raise) and silently returns `None`, no-ops, or appends/persists an unvalidated command payload when the action is missing or unrecognized instead of raising an explicit validation error (`ValueError`, `KeyError`, `TypeError`, or HTTP 400 error DTO).',
        '- Accepts an unvalidated catch-all command/transaction dict across an interactive, RPC, or IPC boundary while silently dropping unknown or misspelled keys without schema validation.',
        '- Unconditionally assigns a hard-death constant penalty (e.g. `if not is_peak: llr = -6.5` or `np.where(is_peak, score, -6.5)`) to structural/metrical fallback candidates so fallback anchors are killed regardless of acoustic or contextual evidence.',
        '',
        'Treat as COMPLIANT (do NOT flag) when code:',
        '- Validates wire/IPC/journal command actions against an explicit allowlist and raises `ValueError` / `KeyError` / `TypeError` (or returns an explicit error DTO) on missing, unknown, or malformed action/payload fields.',
        '- Uses `.get(...)` with documented defaults for legitimate optional metadata/IR fields (e.g. optional `display_label`, `notes`, `scope`), normalizes polymorphic already-typed internal IR projections/deserializers (e.g. `from_dict` or int-vs-dict timestamp entries), routes an optional qualifier into a non-dropping default soft/baseline path rather than swallowing it as a no-op, or returns `None` for genuine "not found" lookups (cache miss, empty search/query result, absent index).',
        '- Scores fallback candidates with continuous penalties calibrated by acoustic observability/evidence, or uses `-inf`/`-1e9` masking strictly for out-of-bounds domain masks, explicit hard user locks, or argmax validity masks.',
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
