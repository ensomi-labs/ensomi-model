# Ensomi Coding Agent Guide (`rhythm-v2`)

## Start here

Use `README.md` for project scope and released R2 refs. Inspect owning source and nearby tests before editing.

## Gates

Run before committing or claiming `rhythm_v2` work passes:
- Tier-1 deterministic gates: `python3 tools/check_rhythm_v2_arch.py` (plus `~/ensomi/bin/check-research-budget <core.py...>` for core research scripts and `python3 tools/check_pre_audition_receipt.py <receipt.json>` before Layer-4 ear review)
- Opt-in 3-rule semantic lint: `pnpm alint:diff` or `pnpm alint:bench --no-cache <file.py...>` (for AST-inexpressible objective, Goodhart, or leakage checks)
- Cross-file & architecture review: fresh tool-equipped T3 review (`Astra`/`Carbon`, read-only `isolation: "shared"`) with outgoing diff and base revision
- Unit & gate tests: `PYTHONPATH=src /Users/l/ensomi/ensomi-model/.venv/bin/pytest tests/rhythm_v2/`
- Workspace docs & skill sync: `~/ensomi/bin/check-workspace`

## Task routing

| Task | Resource |
| --- | --- |
| Experiment planning, pre-flight spec, metrics/noise floor, briefs, or verification | `.agent/skills/ensomi-research-guardrails/SKILL.md` (Codex: `.agents/skills/...`) |
| Simplification surveys, dead/duplicate audits, guardrail hygiene & debt harvest | `.agent/skills/ensomi-find-simplifications/SKILL.md` |
| Outgoing-diff checks, gates, and safe git publication | `.agent/skills/ensomi-pre-push-checks/SKILL.md` |
| Prose writing, trimming, and CoT-leakage removal | `.agent/skills/ensomi-prose/SKILL.md` |
| Cross-repo shared facts, pins, licenses, or releases | `.agent/skills/ensomi-cross-repo-changes/SKILL.md`, `docs/ecosystem.md` |
| Legacy R2 Hydra configs only (skip for `rhythm-v2`) | `.agents/skills/hydra-conventions/SKILL.md` |
| Root-cause analyses, performance investigations, or postmortems | `docs/guides/technical_analysis_writing.md` |

## Research guardrails

`.agent/skills/ensomi-research-guardrails/SKILL.md` (mirrored at `.agents/skills/ensomi-research-guardrails/SKILL.md`) is the single source of truth for empirical discipline, the Pre-Flight Experiment Spec, `eval_contract.py` (`primary_axis="HITL"`, `±SE`), and Lead Judgment.
Read it before planning, launching, briefing, or interpreting any experiment, and pass its absolute path plus the `Gates` commands to every fresh delegated worker (`[relay:subagent]` on line 1).

## Repository context

- `agy/rhythm-v2` develops the unfolded rhythm-grammar solver, `PhiThetaNet`, and `eval_contract.py` (`src/ensomi_model/rhythm_v2/`). `main` holds released R2 (`r2-1.0.1`); `legacy/v2` holds mapper v2/v2.1.
- Research notes live in `ensomi-labs/commons`, branch `s3d-i/relay-notes` (`RESEARCH.md`). Do not recreate the archived `agent-notes` branch.
- `artifacts/` and `dataset/` are gitignored local state, not sources of truth; do not scan broadly unless named.
- Keep accelerator extras explicit for model-backed commands (`mps` on Apple Silicon, `cuda` on NVIDIA Linux).
