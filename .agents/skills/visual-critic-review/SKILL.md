---
name: visual-critic-review
description: >-
  Use at Tier 3 visual and DfAM review (P3) to evaluate the 4-sheet Render Pack
  in a clean read-only critic context using CADCodeVerify falsification VQA,
  OCCLUDED re-render rules, Blind Functional Read, and Circuit Breaker logic.
---

# Tier 3 Independent Visual Critic Review & Circuit Breaker

Prevent confirmation bias ("pretty render = printable part") by enforcing clean-context multimodal falsification backed by SHA-256 deterministic proofs.

## 1. Hard Entry Gate (Never Waste Vision Tokens on Broken Geometry)

Before dispatching `critic-reviewer`, verify ALL prerequisites exist in `iterations/vNNN/`:

1. `qa-geometry.json` exists and has **`ok: true`** (`run_geometry_qa`).
2. `qa-slice.json` exists with **`ok: true`** (or honest `status: "slicer_unavailable"` when Bambu Studio CLI is absent).
3. All **4 diagnostic PNG sheets** exist in `iterations/vNNN/renders/` (`generate_render_pack`):
   - `sheet1_iso.png` — multi-angle isometric hero views + material/part header
   - `sheet2_ortho_dims.png` — Top / Front / Right orthographic projections with calibrated mm rulers & scale bar
   - `sheet3_sections.png` — X-mid, Y-mid, and horizontal Z cross-sections with morphological thin-wall highlights
   - `sheet4_printability.png` — bed-aware overhang heatmap (`Z ≤ 0.15 mm` emerald), `256 × 256 mm` plate footprint, `18 × 28 mm` cutter zone, CoM, and QA metrics

## 2. Clean Read-Only Context Rule (`fork_turns: "none"`)

- Dispatch `critic-reviewer` with **ZERO builder chat history and ZERO builder excuses**.
- Supply ONLY file paths: `brief.md`, `design-active.md`, `iterations/vNNN/qa-geometry.json`, `iterations/vNNN/qa-slice.json`, and the 4 PNG sheets in `iterations/vNNN/renders/`.
- The critic treats every iteration as **Default-FAIL** until every check passes with direct visual + numeric proof.

## 3. `CADCodeVerify` Falsification VQA + `OCCLUDED` Protocol

Follow the rubric in [vqa-rubric.md](./references/vqa-rubric.md):

1. Derive **4–8 concrete, falsifiable binary questions** directly from `brief.md`, `design-active.md`, and P2S DfAM rules (e.g., *"Does the USB-C cutout pass fully through the front wall with visible clearance on `sheet2_ortho_dims.png` and `sheet3_sections.png`?"*).
2. Answer each question strictly from observed pixels and JSON metrics as:
   - `PASS` — directly confirmed by visible geometry/dimensions.
   - `FAIL` — visibly violated, mismatched, floating, colliding, or out of proportion.
   - `OCCLUDED` — feature is hidden behind outer walls, shadows, or angle truncation.
3. **`OCCLUDED` Rule:** **NEVER guess through an occluded view.** Any `OCCLUDED` check mechanically blocks `PASS` in `review_guard.py`. Request a targeted cross-section or camera angle re-render from `cad-worker`, inspect the new PNG, and only then re-score.

## 4. Blind Functional Read

Without reading builder commentary, write a 2–4 sentence cold assessment answering:
- What real-world object mates with this part, and does the measured scale on `sheet2_ortho_dims.png` match real proportions?
- Which face sits on the Textured PEI plate (`Z = 0`), is the footprint stable, and where are the highest-stress or steepest-overhang zones?
- Would a beginner immediately understand how to orient, assemble, and use this part?

## 5. Fail-Closed Proof Logging (`log_critic_review`)

Call MCP `log_critic_review` with exact SHA-256 hashes (`model_sha256`, `qa_geometry_sha256`, `qa_slice_sha256` if sliced, and `render_sha256` for all 4 sheets). `review_guard.py` mechanically rejects `PASS` if:
- any VQA check is `FAIL` or `OCCLUDED`,
- any file hash mismatches disk or a PNG is invalid, or
- `slicer_unavailable` is not explicitly acknowledged when the slicer binary is absent.

## 6. Circuit Breaker & Constructive Escalation (`circuit_breaker.py`)

When Tier 1, Tier 2, or Tier 3 returns `FAIL` / `CONCERNS`, track attempts with `CircuitBreaker`:

- **Hard ceiling:** max **`3`** autonomous repair attempts per milestone.
- **Oscillation trip:** stop immediately if canonical state hash `(params, sorted(defect_classes), rounded_metrics)` repeats (`A → B → A`) or the exact same error signature repeats consecutively.
- **Monotonic degradation trip:** stop immediately if **`2`** consecutive edits strictly worsen defect severity.
- **Escalation action:** halt autonomous edits, roll back to the lowest-defect snapshot, open `3D Studio`, and present the user with a plain-language summary plus **`A / B`** design trade-off options.

## Verification Checklist

- [ ] `critic-reviewer` inspected all 4 PNG sheets in a clean read-only context with zero builder excuses.
- [ ] Zero unresolved `FAIL` or `OCCLUDED` VQA items before logging `PASS`.
- [ ] `iterations/vNNN/review.json` persisted cleanly via `log_critic_review` (or Circuit Breaker escalated cleanly).
