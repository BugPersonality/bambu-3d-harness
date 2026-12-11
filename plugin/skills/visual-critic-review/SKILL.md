---
name: visual-critic-review
description: >-
  Fresh-context visual and DfAM critic review (Tier 3). Use for Render Pack
  falsifiable VQA, Blind Read, closure/ergonomics audit, plate checks, and
  Circuit Breaker.
---

# Tier 3 Independent Visual Critic Review & Circuit Breaker

Prevent confirmation bias by enforcing `fresh-context`, Default-FAIL multimodal falsification backed by live on-disk SHA-256 proofs.

- 4-sheet Default-FAIL audit matrix, canonical `defect_classes`, and `log_critic_review` contract: read [vqa-rubric.md](./references/vqa-rubric.md).

## 1. Hard Entry Gate

Before dispatching `critic-reviewer`, verify `iterations/vNNN/` has:
- `qa-geometry.json` with **`ok: true`** (`run_geometry_qa`),
- `qa-slice.json` with verified **`ok: true`** from the Bambu Studio CLI (for Pre-Flight Ready) or `status: "slicer_unavailable"` (for CAD-only preview), and
- all 4 diagnostic PNG sheets in `renders/` (`generate_render_pack`, plus `renders/render_manifest.json` and `sheet5_targeted_slices.png` if targeted slices were generated).

## 2. `fresh-context` Dispatch, Zero-Hint Handoff & Evidence (SSOT)

- **Release-Candidate Gate:** Dispatch a full-capability multimodal `critic-reviewer` in `fresh-context` for every release or print candidate. A draft Fit-Test Coupon may skip independent review while it remains a draft. If the owner plans to print it, use the normal print gate.
- **Multi-plate inspection.** Check `assembly.glb` and each plate. Use `view_id="plate:<name>"` in geometry and slicer QA. Check each plate's own reports and renders. Record unresolved assembly issues as concerns. A combined view has no direct print approval. Open each plate separately for final checks in Bambu Studio.
- **Zero-Hint Parent Handoff:** Start `critic-reviewer` with `fork_turns: "none"`, zero builder chat history, and **zero hints in the dispatch prompt** — never leak feature names, claimed fixes (such as "centered" or "bayonet detent"), or QA status. Supply ONLY `project_id`, `iteration`, and on-disk artifact paths (`renders/*.png`, `brief.md`, `design-active.md`, `qa-geometry.json`, `qa-slice.json`).
- **Live Cryptographic Evidence:** `critic-reviewer` pulls exact live SHA-256 hashes directly via read-only **`get_iteration_evidence(project_id, iteration)`** — never rely on builder-supplied digests or shell commands.

## 3. Strict Pixels-Before-Docs Blind Functional Read

Inspect `renders/sheet1_iso.png` through `sheet4_printability.png` (and `sheet5_targeted_slices.png` if present) **BEFORE opening `brief.md`, `design-active.md`, `params.json`, or `qa-*.json`**. Record the cold `blind_read_description` strictly from pixels alone: what real-world object mates with the part, whether proportions and plate placement look right, which face sits on Textured PEI (`Z = 0`), where overhangs/stress or awkward ergonomics lie, and whether use is intuitive — never backfill JSON metrics into the Blind Read.

## 4. `CADCodeVerify` `falsifiable` VQA, Functional Gates & `OCCLUDED` Rule

Apply a **Default-FAIL** posture using [vqa-rubric.md](./references/vqa-rubric.md):

- **Original User Request Completeness:** Always check rendered geometry against immutable `## Original User Request` in `brief.md` (not just `design-active.md`) so silent feature drops or unapproved substitutions fail immediately.
- **Mechanical Function & Ergonomics Gate (`weak_mechanism`):** Any removable lid, cap, clip, latch, or user-actuated mechanism relying solely on bare PLA friction without positive mechanical retention (groove, bayonet stop/detent, snap-fit catch, threads, or magnets) or lacking accessible finger actuation fails (`CONCERNS` or `FAIL`), even when Tier 1 geometry QA is green.
- **Centered Plate Fit & TopOpt Form Gates:** Verify true centered placement inside the P2S `[-128, +128] mm` bed on `sheet4_printability.png` (`off_center_placement` fails). On TopOpt hybrids, audit that the solved body exhibits coherent, continuous, usable bone-like load paths rather than a blobby or barely-perforated slab (`poor_topopt_form` fails).
- **`OCCLUDED` Fast Re-Render & Focused Re-Review:** Never guess through hidden geometry — mark `OCCLUDED` (mechanically blocks `PASS` in `src/harness/guards/review_guard.py`) and request targeted `extra_slices` via `generate_render_pack(..., slices_only=True)`. On re-review, pass only the open `OCCLUDED` check IDs alongside `sheet5_targeted_slices.png` (still zero builder rationale).

## 5. `fail-closed` Verdict Logging (`log_critic_review`)

Record verdicts (`PASS`, `CONCERNS`, or `FAIL`) exclusively via `log_critic_review`. Pass the evidence from `get_iteration_evidence` unchanged, including `view_revision`. If that revision changes, inspect the updated view and sheets again.

- **Mandatory `qa_slice_sha256` rule:** Pass `qa_slice_sha256` **whenever `qa-slice.json` exists on disk — including when `status == "slicer_unavailable"`** (omit/null only if `qa-slice.json` is genuinely absent). Set `slicer_unavailable_acknowledged=True` ONLY when Bambu Studio CLI is absent and `qa-slice.json` reports `slicer_unavailable`.
- `src/harness/guards/review_guard.py` mechanically rejects `PASS` if any VQA item is `FAIL`/`OCCLUDED`, any hash mismatches disk, a PNG fails decode, or `slicer_unavailable` is unacknowledged.

## 6. Circuit Breaker & Escalation (`src/harness/guards/circuit_breaker.py`)

Halt autonomous repair immediately when `CircuitBreaker` trips (scoped per plate/part milestone):
- `3` autonomous repair attempts per milestone,
- canonical state-hash oscillation (`A → B → A`) or repeated identical error signature, or
- `2` consecutive edits that worsen defect severity.

On trip, stop edits and return the lowest-defect snapshot. The coordinator opens Studio and explains the `A / B` trade-offs. Read the saved trip with `uv run harness breaker status PROJECT`. Only the local human operator may continue with `uv run harness breaker approve PROJECT --trip-id HASH --option A --reason TEXT` and confirm interactively. Each stopped scope needs its own approval, including a separate approval for `project_cumulative` when it trips. A design decision in the project log does not clear a trip.

## Done when

- **Pass branch:** `fresh-context` `critic-reviewer` completed a pixels-first Blind Read, verified `## Original User Request`, mechanical retention/ergonomics, centered plate fit, TopOpt form (if applicable), and every `falsifiable` VQA check (`PASS`, zero `OCCLUDED`/`FAIL`), pulled live digests via `get_iteration_evidence`, and persisted `PASS` via `log_critic_review`.
- **Revise / OCCLUDED branch:** `CONCERNS` or `FAIL` is persisted in `review.json` with concrete `defect_classes` and exact `extra_slices` coordinates or parameter fixes for `cad-worker`.
- **Circuit Breaker trip branch:** Autonomous loop halted, lowest-defect snapshot restored, `3D Studio` opened, and `A / B` escalation options presented to the user.
