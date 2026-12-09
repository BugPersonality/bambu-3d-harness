# Tier 3 Visual Critic VQA Rubric & Defect Taxonomy

## 1. 4-Sheet Default-FAIL Audit Matrix

| Render Sheet | Mandatory Checks | Instant FAIL Triggers |
| :--- | :--- | :--- |
| `sheet1_iso.png` | Overall silhouette, feature continuity, aesthetic match vs `brief.md` / `concepts/` | Missing features, floating fragments, detached pins, twisted/inverted shading |
| `sheet2_ortho_dims.png` | Calibrated mm callouts vs `brief.md` mating specs and `params.json` | Proportional distortion (`BenchCAD` failure), wrong overall X/Y/Z dims, missing holes/slots |
| `sheet3_sections.png` | Internal pockets, through-bores, boss walls, snap-fit necks, thin-wall highlights | Blocked/blind holes meant to be through, thin walls `< 0.45 mm` (fail) or `< 0.84 mm` (unjustified warn), internal cavities trapping supports |
| `sheet4_printability.png` | Bed contact (`Z ≤ 0.15 mm` emerald), CoM stability, `18 × 28 mm` cutter keep-out, overhangs | Geometry intersecting cutter zone, steep `> 55°` PLA / `> 50°` PETG-CF overhangs without design rationale, unstable narrow footprint without brim |

## 2. Standard `defect_classes` Taxonomy (for `CircuitBreaker` & `retro_harvest.py`)

Use consistent snake_case tags so oscillation detection and P6 retro mining stay accurate:
- `thin_wall` — wall thickness below material target or `< 0.84 mm` / `< 0.45 mm`
- `overhang_droop` — steep unsupported overhang (`> 45°/55°` PLA or `> 40°/50°` PETG-CF)
- `floating_island` — disconnected geometry or cantilevered overhang without support
- `clearance_collision` — zero or insufficient clearance between mating parts or fasteners
- `cutter_zone_violation` — placement overlapping front-left `18 × 28 mm` cutter keep-out
- `scale_mismatch` — overall or feature dimensions disagree with `brief.md`
- `occluded_feature` — required geometry obscured in renders; needs targeted re-render
- `blind_intent_mismatch` — cold functional read contradicts `brief.md` / `design-active.md`
- `flush_waste` — AMS multi-color flush ratio `> 25%`
- `incompatible_materials` — monolithic mix of PLA Basic and PETG-CF

## 3. Minimal `log_critic_review` Evidence Checklist (`CriticReviewRecord`, `extra="forbid"`)

Before calling `log_critic_review`, verify every field matches `iterations/vNNN/` on disk and `src/harness/contracts.py`:
- `project_id`: project directory ID (e.g. `"2026-12-09-cable-clip"`)
- `iteration`: version tag (`"v001"`, `"v002"`, ...)
- `verdict`: `"PASS" | "CONCERNS" | "FAIL"`
- `summary`: 1–3 crisp sentences summarizing the verdict
- `blind_read_description`: cold Blind Functional Read description written without builder excuses
- `vqa_checks`: list of `VqaCheckItem` objects using exact keys:
  `{"question": "...", "expected": "...", "observed": "...", "status": "PASS|FAIL|OCCLUDED", "evidence_sheet": "sheet2_ortho_dims.png"}`
- `defect_classes`: `[]` for `PASS`, or concrete taxonomy tags above
- `evidence`: `{"model_sha256": "...", "qa_geometry_sha256": "...", "qa_slice_sha256": "...|null", "plate_sha256": "...|null", "render_sha256": {"sheet1_iso.png": "...", "sheet2_ortho_dims.png": "...", "sheet3_sections.png": "...", "sheet4_printability.png": "..."}}`
- `slicer_unavailable_acknowledged`: `true` ONLY if `qa-slice.json` has `status == "slicer_unavailable"` and Bambu Studio CLI is genuinely absent
- `recommended_actions`: list of concrete next-step strings (e.g. targeted re-render angles for `OCCLUDED` items or parameter fixes)
