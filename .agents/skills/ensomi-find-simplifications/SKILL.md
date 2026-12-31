---
name: ensomi-find-simplifications
description: Find evidence-backed code, config, test, and guardrail simplifications across Ensomi repos. Applies subtract-before-you-add, encode-lessons-in-structure, and alint ephemeral-probe graduation / house-keeping debt harvests.
---

# Find Ensomi Simplifications

Turn simplification and cleanup work into well-proven deletions, folds, or structural upgrades. Prefer one proven deletion over speculative refactors, and never weaken an owned contract just to cut lines. Audits report candidates; edits apply only when authorized.

## Core Principles

- **Subtract before you add:** before adding a helper, parameter, config field, or wrapper, check whether deleting an obsolete branch, folding duplicate owners, or narrowing an interface solves the problem with less surface area.
- **Encode lessons in structure:** when the same bug or drift recurs, move the check into deterministic code/AST/pre-commit gates (`check_rhythm_v2_arch.py`, `check-research-budget`, `check-staged-hygiene`)—or an opt-in targeted `alint` rule only when AST cannot express the invariant—instead of adding another prose rule, then delete the redundant prose.
- **Dual Memory & `alint` lifecycle:**
  - *Deterministic invariants* (imports, LOC/knob/magic-float ratchets, dead outputs, secrets, private paths) belong in fast AST/code/pre-commit gates (`check_rhythm_v2_arch.py`, `check-research-budget`, `check-staged-hygiene`), never LLM lint rules.
  - *Cross-file, seam, and runtime audits* belong to fresh tool-equipped T3 reviewers (`Astra`/`Carbon`), never tool-less truncated diff digests.
  - *Narrow AST-inexpressible single-file research smells* (objective cheats, evaluation Goodharting, masked-target leakage) stay as opt-in targeted `alint` rules (`alint.config.ts` / `alint.bench.config.ts`); prototype candidate checks in `.alint/_ephemeral/` against `.alint/fixtures/`, graduate repeatable patterns down to deterministic AST checks, and delete `.alint/_ephemeral/` probes once calibrated.
- **Post-sprint house-keeping:** after a feature or research wave lands, harvest `known_legacy_debt` (e.g. `tools/arch_budget.json`), prune single-use `*Config`/`*Params` wrappers, dead outputs, and stale worktrees/caches (`~/ensomi/docs/hygiene.md`).

## Strong Candidates vs Intentional Boundaries

**Target:** unused production symbols/flags/fields; test-only behavior without a supported contract; duplicate owners for one fact; single-use config/wrapper laundering; defensive checks on same-process typed inputs; hand-rolled glue replaceable by stdlib or an existing dependency with net deletion.

**Protect:** explicit trust/wire/checkpoint/serialization boundaries; documented module import DAGs; Torch-free CLI help paths; contracts pinned by cross-repo `docs/ecosystem.md` or conformance fixtures. Ignore `artifacts/` and `ref-proj/` unless explicitly in scope.

## Prove or Reject Every Candidate

1. Read `AGENTS.md`, owning source, and nearby tests.
2. Search exact symbols, aliases, config keys, wire strings, and dynamic/registry/subprocess callers with `rg`; classify references as **production**, **non-production**, or **ambiguous**.
3. Reject a candidate if a live production caller requires it, it breaks an owned contract, its only evidence is generated `artifacts/`, it depends on an untested research claim, or it only relocates complexity.
4. For dependency swaps, prove net deletion after accounting for adapters, error translation, platform/license compatibility, and tests.

## Output & Verification

For each durable candidate report: **surface & owner**, **consumers**, **proposed deletion/fold**, **strongest reason to keep**, **risk/gap**, and **smallest falsifying check**. Use inline `TODO(tag): <action + safe condition>` only for small concrete follow-ups.

Validate edits with the smallest owning tests, `tools/check_rhythm_v2_arch.py` (when touching `rhythm_v2`), `~/ensomi/bin/check-research-budget` (when touching core research scripts), optional `pnpm alint:diff` (when touching objective, scoring, or evaluation code), and `git diff --check`. Report domains surveyed, accepted/rejected candidates, and checks actually run.
