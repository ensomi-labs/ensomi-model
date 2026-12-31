---
name: ensomi-pre-push-checks
description: Inspect the final outgoing Ensomi diff, run the smallest credible executable gates and tests, and publish with safe Git history handling. Use before committing/pushing, force-pushing, marking a PR ready, or claiming checks pass.
---

# Ensomi Pre-Push Checks

Validate the exact change leaving the worktree. Never push, force-push, rewrite published history, or change PR state unless explicitly authorized by the user or task conventions.

## 1. Establish the Exact Outgoing Scope

```sh
git status --short --branch
git rev-parse --show-toplevel && git branch --show-current
git merge-base <verified-base-ref> HEAD
git diff --name-status <verified-base-ref>...HEAD
```

Include intended staged, unstaged, and untracked files; never bundle unrelated dirty files or run `git add -A`. Recompute scope after any rebase, merge, or formatter run.

## 2. Run Executable Gates & Owning Checks

Select checks that would fail on a regression of the changed behavior:
- **Workspace docs, licenses, and skill sync:** run `~/ensomi/bin/check-workspace` (includes `~/ensomi/bin/sync-skills --check`) and `git diff --check`.
- **`rhythm_v2` & research gates:** run `python3 tools/check_rhythm_v2_arch.py`, `~/ensomi/bin/check-research-budget <core.py...>` (for core research scripts), and owning `tests/rhythm_v2/` pytest suites (`PYTHONPATH=src <ensomi-model-venv>/bin/pytest ...`); use `pnpm alint:diff` or `pnpm alint:bench --no-cache <file.py...>` as optional targeted semantic checks when touching objective, scoring, or evaluation code.
- **Independent tool-equipped review:** for substantial cross-file, seam, contract, or architectural changes, delegate a fresh T3 reviewer (`Astra`/`Carbon`, read-only `isolation: "shared"`) with the exact outgoing diff and base revision to inspect unchanged callers, callees, schemas, and tests, run relevant executable checks, and separate architectural drift from justified complexity.
- **Other Python packages / packaging / deps:** run owning `tests/` with `--group dev` and explicit accelerator extras (`--extra mps` on Apple Silicon, `--extra cuda` on NVIDIA Linux; `--extra render` for Reamber). Run `tests/test_package_layout.py` for package-data edits and `uv lock` when `pyproject.toml` deps or Python range change.
- **TypeScript / Rust / Swift repos:** run the repo's canonical gate (`npm run check` in `ensomi`, `cargo test` in `ensomi-runtime`, `Tools/mac.sh` in `ensomi-app`).
- **Skills & visible strings:** verify YAML frontmatter (`name:` matches directory), links, and behavior tests for CLI errors, prompts, or protocol text.

## 3. Anti-Greenwashing & Evidence Integrity

- Never manufacture green runs by deselecting failing tests, relaxing assertions, adding skips/xfails, accepting zero collected tests, or shrinking scope below affected behavior.
- Never self-report gate compliance without running the command; report unavailable checkpoints, datasets, audio, services, or hardware explicitly as **evidence gaps** (never claim CUDA coverage from MPS or vice versa).
- Stop publication if any selected check fails. If a hook/formatter mutates files, inspect the diff and rerun invalidated checks.

## 4. Safe Git History & Publication

- Never use raw `git push --force`. For an authorized force-push, fetch first and pass an exact lease:
  `git push --force-with-lease=<branch>:<observed-remote-oid> origin HEAD:<branch>`
- After pushing, confirm remote OID equals local `HEAD`. When a PR exists, verify base/head, checks, unresolved threads, and mergeability before claiming readiness.

## 5. Report

Report concisely: branch/base/outgoing paths, exact commands and results (pass/fail counts), evidence gaps, final worktree state, and local/remote OIDs or PR state when applicable. Say *"selected local checks pass"* unless a full repo suite ran.
