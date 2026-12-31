# Ensomi Coding Agent Guide

## Start here

Use `README.md` for the project purpose, the released model, and where earlier work lives. Inspect the relevant source and nearby tests before editing.

## Task routing

Use task-specific guidance only when its scope matches the work (Antigravity reads `.agent/skills/`; Codex reads `.agents/skills/`).

| Task | Resource |
| --- | --- |
| Experiment planning, pre-flight spec, metrics/noise floor, briefs, or verification | `.agent/skills/ensomi-research-guardrails/SKILL.md` |
| Prose writing, review, trimming, and CoT-leakage removal | `.agent/skills/ensomi-prose/SKILL.md` |
| Evidence-backed simplification surveys, dead/duplicate audits, and guardrail hygiene | `.agent/skills/ensomi-find-simplifications/SKILL.md` |
| Outgoing-diff test selection, executable gates, and safe git publication | `.agent/skills/ensomi-pre-push-checks/SKILL.md` |
| Cross-repo shared facts, releases, tags, or Hugging Face uploads | `.agent/skills/ensomi-cross-repo-changes/SKILL.md`, `docs/ecosystem.md` |
| Legacy R2 Hydra configs only (skip for `rhythm-v2`) | `.agents/skills/hydra-conventions/SKILL.md` |
| Root-cause analyses, performance investigations, or postmortems | `docs/guides/technical_analysis_writing.md` |

## Research guardrails

`.agent/skills/ensomi-research-guardrails/SKILL.md` (canonical source at `.agents/skills/ensomi-research-guardrails/SKILL.md`) is the single source of truth for empirical discipline, the Pre-Flight Experiment Spec, noise-floor gating, and Lead Judgment.
Read it before planning, launching, briefing, or interpreting any experiment, and pass its absolute path plus relevant Tier-0 gate commands to every fresh delegated worker (`[relay:subagent]` on line 1).

## Repository context

- `main` holds the released R2 system (`audio_rows/`, `r2/`, `system/`, `service/`, `export/`), V3 formulation, and R1 lineage. Mapper v2/v2.1, earlier timing, and Control V3 live on `legacy/v2`; `docs/research/README.md` maps refs.
- `docs/ecosystem.md` defines facts shared across Ensomi repositories.
- Shared skills live canonically in `.agents/skills/` here; run `~/ensomi/bin/sync-skills` after editing them so `.agent/skills/` mirrors across active repos stay in sync.
- Research notes live in `ensomi-labs/commons`, branch `s3d-i/relay-notes` (`RESEARCH.md`). This repo's `relay-notes` branch is a frozen `2026-10-08` snapshot; `agent-notes` is archived read-only at `refs/archive/heads/agent-notes`.
- `artifacts/` and `dataset/` are gitignored local state, not sources of truth; do not scan them broadly unless named. Put durable conclusions in curated `docs/`.

## Verification

Run the smallest relevant check first plus `~/ensomi/bin/check-workspace` when editing docs or skills. Keep accelerator extras explicit for model-backed commands: `mps` on Apple Silicon and `cuda` on Linux with NVIDIA.
