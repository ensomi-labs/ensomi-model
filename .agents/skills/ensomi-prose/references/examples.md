# Calibrated Ensomi Prose Examples

Use these to anchor judgment—keep every load-bearing contract clause while cutting session viewpoint, narration, and filler.

## Preserve contracts, cut filler

- **Over-trimmed:** "Validate the mapper config."
- **Balanced:** "Reject unknown mapper fields during composition or projection, and reject non-null training fields the selected runner cannot consume."

- **Over-trimmed:** "Loads a mapper bundle."
- **Balanced:** "Load the selected mapper bundle; raise a configuration error before model init if profile, vocabulary, grammar, or protocol disagree."

- **Vague diagnostic:** "Invalid configuration."
- **Balanced:** "`mapper.profile` must name an explicit packaged profile (`v2_tuple` or `v2_1_sparse`), not `auto`."

## Keep measurement scope & causal bounds

- **Overstated:** "Variable sequence length causes every MPS memory increase."
- **Balanced:** "Under the recorded workload and runtime, variable padded sequence geometry reproduced driver-memory growth absent in fixed-shape runs; residual process-footprint delta remains unassigned."

- **Workflow-shaped:** "The selected variant passed the guard, so the next-loop action is to investigate allocator heaps."
- **Balanced:** "The fixed-shape control preserved throughput without driver-memory growth; heap attribution remains open."

## Strip dead citations & publication viewpoint

- **Leaked:** "As requested above, the service rejects `profile=auto` (audit C3)."
- **Fixed:** "The service requires an explicit mapper profile and rejects `profile=auto`."

- **Leaked:** "This PR adds `v2_1_sparse`; a later PR in this stack wires the control checkpoint."
- **Fixed:** "The inference service supports `v2_1_sparse`." *(Track pending work in an issue or scoped TODO.)*

## Rewrite change narration as present behavior or counterfactual

- **Leaked:** "Padding used to let invalid token positions affect the loss."
- **Fixed:** "Without the padding mask, invalid token positions affect the loss."

- **Leaked:** "The old root-level YAML is gone now; packaged presets replaced it."
- **Fixed:** "Packaged presets under `src/ensomi_model/configs/` are canonical."

## Cut review choreography & derivation transcripts

- **Leaked:** "Rejected in review: copying profile metadata into YAML."
- **Fixed:** "**Duplicate profile metadata in YAML.** Rejected because two owners drift on vocabulary, grammar, protocol, and checkpoint compatibility."

- **Leaked:** "First check if the session exists; if not, return; otherwise send, which makes the write safe."
- **Fixed:** Delete when code shows the branch. If an invariant is non-obvious, state only: "Session removal blocks any later stream write for this request."

- **Leaked:** "This test invokes `--help`, captures stdout, and asserts exit 0."
- **Fixed:** "Exercise the real help entrypoint with Torch imports blocked to pin the import-light operator path."

## Preserve valid context (do not over-trim)

- **Keep** model/protocol/schema identifiers (`v2.1`, `rhythm-grammar-ir.v1`), commit SHAs in postmortems, actionable `TODO(owner):` tags, fresh-clone prerequisites, and suppression rationales.
- **Keep** local boundary obligations at point of use instead of replacing them with a bare "See docs."
