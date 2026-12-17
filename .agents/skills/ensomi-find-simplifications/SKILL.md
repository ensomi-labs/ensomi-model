---
name: ensomi-find-simplifications
description: Find evidence-backed code, config, test, and guardrail simplifications across Ensomi repos. Applies subtract-before-you-add, encode-lessons-in-structure, and alint ephemeral-probe graduation / house-keeping debt harvests.
---

# Find Ensomi Simplifications

Turn simplification and cleanup work into well-proven deletions, folds, or structural upgrades. Prefer one proven deletion over speculative refactors, and never weaken an owned contract just to cut lines. Audits report candidates; edits apply only when authorized.

## Core Principles

- **Subtract before you add:** before adding a helper, parameter, config field, or wrapper, check whether deleting an obsolete branch, folding duplicate owners, or narrowing an interface solves the problem with less surface area.
- **Encode lessons in structure:** when the same bug or drift recurs, move the check into deterministic code/AST/CI gates (Tier-0, e.g. `tools/check_rhythm_v2_arch.py`) or an atomic `alint` rule instead of adding another prose rule—then delete the redundant prose.
- **Dual Memory & `alint` lifecycle:**
  - *Deterministic invariants* (imports, LOC/knob ratchets, dead outputs, forbidden literals) belong in fast AST/code checks, never LLM lint rules.
  - *Recurring semantic smells* belong in atomic 15–35 line `alint` rules with zero symbol exemptions (`alint.config.ts` for fast diff checks; `alint.audit.config.ts` for `onTargetProject` audits).
  - *Ephemeral probe → graduate / consolidate / retire:* prototype new checks in `.alint/_ephemeral/` against `.alint/fixtures/`; graduate deterministic ones down to AST checks, consolidate overlapping semantic rules, and delete `.alint/_ephemeral/` probes once calibrated.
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

Validate edits with the smallest owning tests, `tools/check_rhythm_v2_arch.py` (when touching `rhythm_v2`), `pnpm alint:diff` (when configured), and `git diff --check`. Report domains surveyed, accepted/rejected candidates, and checks actually run.
