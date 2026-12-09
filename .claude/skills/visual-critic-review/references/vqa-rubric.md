# Tier 3 Visual Critic VQA Rubric & Defect Taxonomy

## 1. Render Sheet Default-FAIL Audit Matrix

| Render Sheet | Mandatory Checks | Instant FAIL Triggers |
| :--- | :--- | :--- |
| `sheet1_iso.png` | Overall silhouette, feature continuity, match against `## Original User Request`, `brief.md`, and `concepts/` | Missing requested features, floating fragments, detached pins, inverted/twisted shading |
| `sheet2_ortho_dims.png` | Calibrated mm callouts vs `brief.md` mating specs and `params.json` | Proportional distortion, wrong overall X/Y/Z dims, missing holes/slots |
| `sheet3_sections.png` | Internal pockets, through-bores, boss walls, snap-fit necks, thin-wall highlights | Blind/blocked holes meant to pass through, walls failing calibrated thresholds in `workshop/printer-calibration.json`, trapped internal supports |
| `sheet4_printability.png` | Bed contact (`Z ≤ 0.15 mm` emerald), CoM stability, calibrated cutter keep-out zone, overhangs | Geometry intersecting cutter zone, steep overhangs exceeding material limits without design rationale, unstable narrow footprint without brim |
| `sheet5_targeted_slices.png` *(optional)* | Targeted `extra_slices` cross-sections (`slices_only=True`) resolving open `OCCLUDED` items | Target internal feature still violated, occluded, or mismatched |

## 2. Standard `defect_classes` Taxonomy (for `CircuitBreaker` & `retro_harvest.py`)

Use consistent snake_case tags so oscillation detection and P6 retro mining stay aligned:
- `thin_wall` — wall thickness below calibrated material floor/target
- `overhang_droop` — unsupported overhang exceeding calibrated material angle
- `floating_island` — disconnected geometry or unsupported cantilever
- `clearance_collision` — zero or insufficient clearance between mating parts or fasteners
- `cutter_zone_violation` — placement overlapping calibrated front-left cutter keep-out
- `scale_mismatch` — overall or feature dimensions disagree with `brief.md`
- `missing_requirement` — feature requested in immutable `## Original User Request` omitted or altered
- `occluded_feature` — required geometry obscured in renders; needs `extra_slices` re-render
- `blind_intent_mismatch` — cold functional read contradicts `brief.md` / `design-active.md`
- `flush_waste` — AMS multi-color flush ratio exceeds calibrated warning cap
- `incompatible_materials` — monolithic mix of PLA Basic and PETG-CF

## 3. `log_critic_review` Evidence Contract (`CriticReviewRecord`, `extra="forbid"`)

Fetch live digests via `get_iteration_evidence(project_id, iteration)` (never builder-supplied hashes) and verify every field matches `src/harness/contracts.py`:
- `project_id`: project directory ID (e.g. `"2026-12-09-cable-clip"`)
- `iteration`: version tag (`"v001"`, `"v002"`, ...)
- `verdict`: `"PASS" | "CONCERNS" | "FAIL"`
- `summary`: concise verdict summary
- `blind_read_description`: cold Blind Functional Read written with zero builder rationale
- `vqa_checks`: list of `VqaCheckItem` objects using exact keys:
  `{"question": "...", "expected": "...", "observed": "...", "status": "PASS|FAIL|OCCLUDED", "evidence_sheet": "sheet2_ortho_dims.png"}`
- `defect_classes`: `[]` for `PASS`, or concrete taxonomy tags above
- `evidence`: exact dict from `get_iteration_evidence` (`model_sha256`, `qa_geometry_sha256`, `qa_slice_sha256` required whenever `qa-slice.json` exists on disk — including `slicer_unavailable`, `plate_sha256`, and `render_sha256` for all present sheets)
- `slicer_unavailable_acknowledged`: `true` ONLY when Bambu Studio CLI is genuinely absent and `qa-slice.json` has `status == "slicer_unavailable"`
- `recommended_actions`: concrete next steps (parameter fixes or exact `extra_slices` `{axis, pos_mm, label}` requests with `slices_only=True` for open `OCCLUDED` items)
