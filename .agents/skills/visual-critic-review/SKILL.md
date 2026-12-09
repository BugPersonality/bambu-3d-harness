---
name: visual-critic-review
description: >-
  Tier 3 fresh-context visual critic review. Use for Render Pack falsifiable
  VQA, Blind Read, and Circuit Breaker.
---

# Tier 3 Independent Visual Critic Review & Circuit Breaker

Prevent confirmation bias by enforcing `fresh-context`, Default-FAIL multimodal falsification backed by live on-disk SHA-256 proofs.

- 4-sheet Default-FAIL audit matrix, canonical `defect_classes`, and `log_critic_review` schema fields: read [vqa-rubric.md](./references/vqa-rubric.md).

## 1. Hard Entry Gate

Before dispatching `critic-reviewer`, verify `iterations/vNNN/` has:
- `qa-geometry.json` with **`ok: true`** (`run_geometry_qa`),
- `qa-slice.json` with **`ok: true`** or honest `status: "slicer_unavailable"` (`run_slicer_qa`), and
- all 4 diagnostic PNG sheets in `renders/` (`generate_render_pack`, plus `renders/render_manifest.json` and `sheet5_targeted_slices.png` if targeted slices were generated).

## 2. `fresh-context` Dispatch, Launch Policy & Cryptographic Evidence

- **Release-Candidate Gate & Model Bar:** Dispatch full `fresh-context` Tier 3 `critic-reviewer` ONLY on **release / print-candidate iterations** — never on 10-minute Fit-Test Coupons or intermediate drafts (Tier 1 QA + orchestrator check suffice). Always run `critic-reviewer` on the strong model (`Model="inherit"` — never downgrade visual 3D review to `flash`/`flash_lite`).
- **Unified Multi-Plate Review:** Review assembled multi-plate iterations (`assembly.glb` + plates) as one package (or parallel batch) rather than sequential partial-plate waves.
- **Zero Builder Bias:** Start `critic-reviewer` with `fork_turns: "none"`, **zero builder chat history, and zero builder rationale** — supply ONLY `project_id`, `iteration`, and on-disk artifact paths (`brief.md`, `design-active.md`, `qa-geometry.json`, `qa-slice.json`, `renders/*.png`).
- `critic-reviewer` fetches exact live SHA-256 hashes directly via read-only **`get_iteration_evidence(project_id, iteration)`** (or `renders/render_manifest.json` for render sheets) — never rely on builder-supplied digests or shell commands.

## 3. `CADCodeVerify` `falsifiable` VQA, Completeness & `OCCLUDED` Rule

Apply a **Default-FAIL** posture using [vqa-rubric.md](./references/vqa-rubric.md):

- **Original User Request Completeness:** Always check rendered geometry against the immutable `## Original User Request` section of `brief.md` (not just `design-active.md`) so silent feature drops or unapproved substitutions fail immediately.
- **Falsifiable VQA:** Derive concrete binary spatial, dimensional, completeness, and P2S DfAM checks covering every critical requirement, scoring each strictly from pixels and JSON metrics as `PASS`, `FAIL`, or `OCCLUDED`.
- **`OCCLUDED` Fast Re-Render & Focused Re-Review:** Never guess through hidden geometry — mark `OCCLUDED` (mechanically blocks `PASS` in `src/harness/guards/review_guard.py`) and request targeted sections via `generate_render_pack(..., extra_slices=[{"axis": "x"|"y"|"z", "pos_mm": ..., "label": "..."}], slices_only=True)` (renders `sheet5_targeted_slices.png` in `< 1 s` while preserving base sheets). On re-review, pass the exact open `OCCLUDED` check IDs alongside `sheet5_targeted_slices.png` for focused verification (still zero builder rationale).

## 4. Blind Functional Read

Write a concise cold assessment purely from the renders: what real-world object mates with the part, whether measured dimensions match real proportions, which face sits on Textured PEI (`Z = 0`), where stress or steep overhang risks lie, and whether orientation and use are immediately clear to a beginner.

## 5. `fail-closed` Verdict Logging (`log_critic_review`)

Record verdicts (`PASS`, `CONCERNS`, or `FAIL`) exclusively via `log_critic_review` using exact live digests from `get_iteration_evidence`:

- **Mandatory `qa_slice_sha256` rule:** Pass `qa_slice_sha256` **whenever `qa-slice.json` exists on disk — including when `status == "slicer_unavailable"`** (omit/null only if `qa-slice.json` is genuinely absent). Set `slicer_unavailable_acknowledged=True` ONLY when Bambu Studio CLI is absent and `qa-slice.json` reports `slicer_unavailable`.
- `src/harness/guards/review_guard.py` mechanically rejects `PASS` if any VQA item is `FAIL`/`OCCLUDED`, any hash mismatches disk, a PNG fails decode, or `slicer_unavailable` is unacknowledged.

## 6. Circuit Breaker & Escalation (`src/harness/guards/circuit_breaker.py`)

Halt autonomous repair immediately when `CircuitBreaker` trips:
- `3` autonomous repair attempts per milestone,
- canonical state-hash oscillation (`A → B → A`) or repeated identical error signature, or
- `2` consecutive edits that worsen defect severity.

On trip: stop edits, roll back to the lowest-defect snapshot, call `open_studio`, and escalate to the user with plain-language `A / B` trade-offs.

## Done when

- **Pass branch:** `fresh-context` `critic-reviewer` confirmed `## Original User Request` completeness and every `falsifiable` VQA check (`PASS`, zero `OCCLUDED`/`FAIL`), pulled exact digests via `get_iteration_evidence`, and persisted `PASS` via `log_critic_review`.
- **Revise / OCCLUDED branch:** `CONCERNS` or `FAIL` is persisted in `review.json` with concrete `defect_classes` and exact `extra_slices` coordinates or parameter fixes for `cad-worker`.
- **Circuit Breaker trip branch:** Autonomous loop halted, lowest-defect snapshot restored, `3D Studio` opened, and `A / B` escalation options presented to the user.
