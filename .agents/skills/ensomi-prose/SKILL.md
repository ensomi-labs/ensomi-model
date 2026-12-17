---
name: ensomi-prose
description: Write, review, trim, or audit Ensomi docs, skills, comments, diagnostics, and prompts. Preserve every technical contract while stripping filler, puffery, ungrounded claims, and authoring-session / chain-of-thought leakage.
---

# Ensomi Prose

Write enough to preserve the complete technical contract, then strip repetition, filler, puffery, and authoring-session viewpoint. Require an explicit scope before editing; audit requests report findings while fix/trim/write requests apply scoped edits.

## Ground Every Claim in Its Owner

Read `AGENTS.md`, the surrounding document, and the owning source, config, or tests before editing.
- **Single owner:** edit the source of truth before derived/generated prose, then regenerate via the repo command. Keep the local obligation at the point of use and link to the owner for extended rationale.
- **Source boundaries:** never treat `artifacts/`, caches, checkpoints, run snapshots, or `ref-proj/` as prose authority. Product commits must stand on their own without relying on private notes or local paths.
- **Visible strings are behavior:** CLI errors, protocol wording, diagnostics, and prompts are runtime contracts—validate affected behavior tests instead of calling edits "docs-only."

## Preserve the Complete Proposition

Before shortening any passage, keep every load-bearing fact: actor, action, condition, ordering/timing, modality (`must`/`may`/`never`), negative guarantee, ownership boundary, failure mode, consequence, and measurement provenance (units, slice, hardware, `±SE`). A smaller word count is not an improvement if it drops a contract clause. Add or restore prose where code and types fail to express an invariant.

## Strip Slop & Chain-of-Thought Leakage

Apply the **unaided-reader test**: *Can a reader at `HEAD`—without chat history, review threads, hidden reasoning, or uncommitted plans—resolve every reference and verify every claim?*

Cut or rewrite:
1. **Dead session citations:** audit codes, numbered decisions ("decision 12"), "as discussed above", "the user requested". Name the committed owner or drop the citation while keeping its factual clause.
2. **Publication & change narration:** "this PR", "later in the stack", "used to", "no longer", "now", "for now". State present behavior (or a present counterfactual: *"Without the mask, padding corrupts loss"*).
3. **Review choreography & derivation transcripts:** reviewer attributions, round numbers, defensive justifications ("this cast is safe because…"), and line-by-line control-flow or test walkthroughs.
4. **Filler, puffery & ungrounded hedges:** hype adjectives ("robust", "clean", "seamless", "comprehensive"), meta-signposting ("it is worth noting"), and vague nouns ("shape", "surface", "seam") where an exact API, field, type, or failure state exists.
5. **Unowned evidence & planning residue:** terminal scrollback, `/tmp/` paths, local run labels, or internal completion checklists inside durable docs.

**Preserve valid context:** issue/TODO links with action, commit SHAs in postmortems/analyses, stable model/protocol/schema IDs, external papers/standards, skip/suppression reasons, and measured bounds with units and uncertainty.

## Surface Rules

- **Docstrings / public APIs:** caller-visible return distinctions, raised errors, mutations, ownership, dtype/device constraints. Skip private helper narration.
- **Inline comments:** invariants, ownership, concurrency, numerical assumptions, surprising failures. Delete branch walkthroughs.
- **Tests:** explain non-obvious fixture or observation strategy, not the test steps.
- **Docs & skills:** triggers, scope limits, canonical owners, stop conditions, and real commands—not cleanup backlogs.
- **Diagnostics:** failing subject/field, violated rule, and expected correction.

See [references/examples.md](references/examples.md) for calibrated before/after cases.

## Verification

1. Edit owners before derivatives; check analogous passages for the same pattern.
2. Run affected behavior/doc tests (for visible strings, configs, or doc checks) and `git diff --check`.
3. Report scope inspected, edits made, deliberate keeps, and commands actually run.
