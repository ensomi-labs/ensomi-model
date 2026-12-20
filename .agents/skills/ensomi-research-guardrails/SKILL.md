---
name: ensomi-research-guardrails
description: Empirical guardrails, pre-flight experiment spec, and verification rules for Ensomi ML research. Use when planning, briefing, launching, or reading an experiment, training run, evaluation, or design round; choosing a metric, baseline, or stop rule; or delegating research work.
---

# Ensomi Research Guardrails

Apply every guardrail whose trigger holds; record how it was applied in the plan or result. Nothing here authorizes a training run or promotion—human approval is still required. Enforce invariants via fast falsifying probes at test/receipt boundaries—never by piling defensive runtime checks, banning valid techniques in valid regimes, or gating internal research on shipping-stage copyright/license rules (copyright/licensing review applies only after a working capability moves toward release).

## Guardrails

1. **Human-aligned metric first.** A metric decides only after validation against human labels; until then it characterizes and the human's screen decides. For rhythm representations, pointwise timestamp precision is necessary but insufficient: evaluation is multi-layered and co-evolves with the project, covering acoustic grounding (`belief + confidence`), cross-phrase recall consistency, rhythm-contributing sound identification/grouping, finite-step HITL convergence with multi-hint consumption, and musician legibility. In `rhythm_v2`, follow `src/ensomi_model/rhythm_v2/neural_phi/eval_contract.py` (`primary_axis="HITL"`; never gate or block promotion on `diagnostic_only` metrics like `cold_top1`).
2. **Noise floor before margin.** Measure seed and checkpoint spread (`±SE`, `ckpt_sd`) and run null controls before setting a decision threshold. Never use a single cherry-picked checkpoint as baseline. In `eval_contract.py`, `|delta| < 2 * SE` is `WITHIN_NOISE`. Judge targeted rules on the stratum they change, not pooled averages.
3. **Prove every input and output head is used.** Before training on a new conditioning input, reader, latent, OR supervised output head, verify non-trivial utilization: teacher-forced ΔNLL ablation on trained weights for inputs, and active production consumption (`S_supervised - S_consumed == ∅`) for output heads (enforced in Tier-0 `tools/check_rhythm_v2_arch.py` `[dead-contract-head]`).
4. **Analyze what fixed inputs imply.** List every fixed input or scope choice (supplied context, warm start, panel, holdout split, unit of decision) and state what the model can/cannot learn, what evaluation can/cannot see, and which complaints it can hide.
5. **Escalate contradicting human evidence.** When human evidence contradicts the plan's premise, pause and state the contradiction concisely for human decision. If the human is unreachable, run only measurements (nulls, ablations, noise checks)—never deciding arms.
6. **Test your own warning first.** Turn any recorded risk into a cheap falsification probe before spending compute, or drop the action.
7. **Repair upstream (Rule-of-3).** A third patch near the same symptom—or one new input/knob per failure—triggers an immediate stop: name the upstream cause and follow `relay` `autoresearch` Escalation Breaker (`max_waves` / Rule-of-3 / complexity breach).
8. **Claim only what the comparison carries.** Match rows/samples, give every ratio its denominator, pair every recall/hit metric with its unconditional firing density (`hits/s` or occupancy) and background-null FPR (`r_pos == 0`), state the strongest alternative explanation, and separate *input used*, *proxy improved*, and *human outcome improved*.
9. **Keep an active kill rule.** Never drop mid-run diagnostics or kill checks to save wall-clock; keep at least one triggerable early warning with a reference scale.
10. **Break invariants with stress probes (not defensive boilerplate).** Test any "by construction" claim or shared coordinate/constant on a fixture that can break it (multi-segment, fractional boundary, non-integer tempo, end-of-song); prefer absolute invariants over parity/A-B checks. Triggered signal probes (never blanket technique bans): any `"causal"` claim must pass a unit-impulse pre-onset zero test (`max(|y[:n0]|) <= 1e-9`; non-causal offline passes are fine when labeled non-causal); any localized event feature used in polyphonic mixes must pass a stationary-background drone/pad invariance check (static power stays valid for ambient/occlusion floors); any single-source estimator (e.g. mono HNR/`f0`) must pass an equal-power 2-source interference check unless explicitly gated to verified clean passages (`C_clean`) and abstaining elsewhere.
11. **Raw music only (no game-chart proxies).** Music-understanding, rhythm, variation, prior, and stem-attribution research—including corpus analysis, IR design grounds, empirical priors, and evaluation—MUST rely solely on raw music audio and human ear-verified musical ground truth on real audio. NEVER use game-chart files (e.g., `.osu` Mania/Taiko/Std hit objects or mapper patterning) as data or evidence for musical rhythm structure, variation primitives, or source attribution.
12. **Mandatory GT provenance.** Every ground-truth artifact MUST record machine-readable provenance: `ir_version`, `author_type` (`human | agent`), `author_model`, `listen_skill_version` (or authoring pipeline commit), `verification_status` (`human_accepted | human_rejected | unverified_agent_draft`), and the human audit reference when verified. NEVER treat unverified, rejected, or stale-version agent drafts as accepted ground truth or evaluation gates.
13. **Human-feedback-only listening error reference library.** Record observed model auditory errors in a strictly line-capped (`<= 60` lines) reference table (`artifacts/listening/model-listening-capabilities.md` on `s3d-i/relay-notes`), always tagging the exact `(model, reasoning effort, prompt/skill, IR)` setup. Treat entries as setup-conditioned failure references—NEVER permanent impossibility claims—and update or retire rows ONLY from direct human ear feedback.
14. **Pre-audition executable gate, bench `alint` & paused static placement.** Before inviting Layer-4 human ear review on any bench or UI prototype (including scripts under `artifacts/` and isolated `/tempo` branches): (a) run `pnpm alint:bench --no-cache <adapter.py...>`; (b) pass `python3 tools/check_pre_audition_receipt.py <receipt.json>` (single source of truth for unmocked-seam, polarity/lesion, null/occupancy, triggered acoustic stress, and visual/audio audition thresholds); and (c) enforce **paused/static manual precision placement** for human beat/event entry—never live tapping during playback.

## Pre-Flight Experiment Spec

Before any run or deciding comparison, fill these 7 fields (in the note artifact or brief):
- **Question & Decision:** what choice changes based on the outcome.
- **Claim kind:** **research** (names a domain/data *problem property* with an *out-of-metric prediction* tested against a matched baseline) vs **engineering** (raises a metric without a problem property; generic compute/tuning explanation competes).
- **Sensitivity check:** control proving the code acts as hypothesized (#3), the measure sees the effect (#1), and expected delta exceeds `2·SE` (#2). A negative/null result refutes a hypothesis only if this passed.
- **Baseline & Uncertainty:** clean commit/checkpoint, slice, primary metric value, and `±SE`/`ckpt_sd`.
- **Causal intervention:** single change separated from behavior-neutral instrumentation.
- **Guards & Stop rule:** hard regression bounds, kill threshold, and compute/wall-clock cap.
- **Scope & Deviations:** what remains untested; any mid-run deviation downgrades to exploratory.

## Lead Judgment & Blinded Evidence

- **Lead Judgment:** classify every review or verifier finding explicitly as `Act on` (fix now), `Consider` (follow-up/tradeoff), `Noted` (context), or `Dismissed` (with technical refutation).
- **Blinded Evidence:** never self-report compliance ("followed all guardrails", "looks clean"). Prove compliance with executable commands, test outputs, AST/lint gate results, or file/transcript evidence.

## Delegating to Fresh Workers

Point fresh workers to the **exact path** of this skill (`<workspace>/ensomi-model/.agents/skills/ensomi-research-guardrails/SKILL.md` or repo-local `.agent/skills/ensomi-research-guardrails/SKILL.md`) plus the exact Tier-0 gate commands (`python3 tools/check_rhythm_v2_arch.py`, `python3 tools/check_pre_audition_receipt.py`, `pytest`, `pnpm alint:diff`, `pnpm alint:bench`); never assume inheritance from parent context.

- **Audio listening sharding:** High-quality audio clips consume context tokens rapidly; cap listening workers to small batches (`≤4` WAVs per fresh-context worker, `1` WAV/turn), shard multi-passage listening across parallel fresh Neon workers, and run downstream synthesis or experiments in a separate zero-audio-token worker.
