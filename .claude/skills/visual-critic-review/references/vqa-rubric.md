# Tier 3 Visual Critic VQA Rubric & Defect Taxonomy

## 1. Render Sheet Default-FAIL Audit Matrix

| Render Sheet | Mandatory Checks | Instant FAIL Triggers |
| :--- | :--- | :--- |
| `sheet1_iso.png` | Overall silhouette, feature continuity, ergonomic usability of movable parts, root fillets/gussets on protruding ears/tabs, TopOpt organic load-path coherence, match against `## Original User Request` and `brief.md` | Missing requested features, floating fragments, detached pins, slender unsupported ear/tab with sharp 90° root, blobby/choked TopOpt slab, bare-friction removable lid |
| `sheet2_ortho_dims.png` | Calibrated mm callouts and plate-centering status vs `brief.md` mating specs and `params.json` | Proportional distortion, wrong overall X/Y/Z dims, missing holes/slots |
| `sheet3_sections.png` | Internal pockets, through-bores, boss walls, positive retention grooves/catches/detents, snap-fit necks, thin-wall highlights | Blind/blocked through-holes, missing mating catch/groove on removable cap, walls below calibrated thresholds in `workshop/printer-calibration.json`, trapped internal supports |
| `sheet4_printability.png` | Bed contact (`Z ≤ 0.15 mm` emerald), centered `[-128, +128] mm` plate bounds (zero red off-plate overflow), CoM stability, calibrated cutter, front purge (`Y < 12 mm`), and rear-right wrapping keep-out zones, overhangs | Off-center/off-plate overflow, geometry intersecting cutter/purge/wrapping keep-out zones, steep overhangs exceeding material limits without design rationale, unstable narrow footprint without brim |
| `sheet5_targeted_slices.png` *(optional)* | Targeted `extra_slices` cross-sections (`slices_only=True`) resolving open `OCCLUDED` items | Target internal feature still violated, occluded, or mismatched |

## 2. Standard `defect_classes` Taxonomy (for `CircuitBreaker` & `retro_harvest.py`)

Use consistent snake_case tags so oscillation detection and P6 retro mining stay aligned:
- `thin_wall` — wall thickness below calibrated material floor/target
- `overhang_droop` — unsupported overhang exceeding calibrated material angle
- `floating_island` — disconnected geometry or unsupported cantilever
- `clearance_collision` — zero or insufficient clearance between mating parts or fasteners
- `cutter_zone_violation` — placement overlapping calibrated front-left cutter keep-out
- `off_center_placement` — geometry uncentered or protruding outside the centered `[-128, +128] mm` P2S plate frame
- `weak_mechanism` — removable lid, cap, clip, or latch relying on bare friction without positive mechanical retention or ergonomic finger actuation
- `fragile_protrusion` — slender cantilevered ear, hook, clip, or mounting tab (`L/t >= 2.5`) likely to snap under normal handling or `15 N` load
- `missing_root_fillet` — sharp 90° stress-concentrating root (`K_t = 2.2`) at the base of a load-bearing protrusion without a fillet or gusset
- `z_delamination_risk` — cantilevered bending load oriented to peel Z-interlayer bonds above conservative P2S allowables (`PLA 14 MPa` / `PETG-CF 11 MPa`)
- `poor_topopt_form` — blobby, disconnected, or choked TopOpt geometry failing structural or aesthetic load-path intent
- `scale_mismatch` — overall or feature dimensions disagree with `brief.md`
- `missing_requirement` — feature requested in immutable `## Original User Request` omitted or altered
- `occluded_feature` — required geometry obscured in renders; needs `extra_slices` re-render
- `blind_intent_mismatch` — cold functional read contradicts `brief.md` / `design-active.md`
- `flush_waste` — AMS multi-color flush ratio exceeds calibrated warning cap
- `incompatible_materials` — monolithic mix of PLA Basic and PETG-CF

## 3. `log_critic_review` Evidence Contract (`CriticReviewRecord`, `extra="forbid"`)

Check full Pydantic field definitions in `src/harness/contracts.py`; fetch live digests via `get_iteration_evidence(project_id, iteration)` (never builder-supplied hashes) and observe these non-obvious persistence rules:

- **`vqa_checks` item shape (exact keys):** `{"question": "...", "expected": "...", "observed": "...", "status": "PASS|FAIL|OCCLUDED", "evidence_sheet": "sheet2_ortho_dims.png"}`
- **`blind_read_description`:** Cold pixels-only assessment written before inspecting `brief.md` or `qa-*.json` (zero backfilled JSON metrics).
- **`evidence` & `qa_slice_sha256` gotcha:** For `PASS`, pass the exact live dict from `get_iteration_evidence` (`model_sha256`, `qa_geometry_sha256`, `qa_slice_sha256` required **whenever `qa-slice.json` exists on disk — including `slicer_unavailable`**, `plate_sha256`, and `render_sha256` for all present sheets).
- **`slicer_unavailable_acknowledged`:** Set `true` ONLY when Bambu Studio CLI is absent and `qa-slice.json` reports `status == "slicer_unavailable"`.
- **`recommended_actions`:** Concrete next steps (parameter fixes or exact `extra_slices` `{axis, pos_mm, label}` coordinates with `slices_only=True` for open `OCCLUDED` items).
