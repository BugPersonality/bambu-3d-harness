---
name: topology-optimization
description: >-
  Track C structural topology optimization. Use for load-bearing brackets or
  arms with self-supporting ribs and mounts.
---

# Track C Sub-Flow — FDM-Aware 3D Topology Optimization

Generate lightweight, `self-supporting` structural brackets and arms with FP64 3D SIMP + Langelaar overhang filtering coupled to `workshop/printer-calibration.json`. Full `TopOptSpec` schema fields, bounds, `MeshRegion` masks, and `symmetry_x`/`symmetry_y` half/quarter-domain options live in `src/harness/topopt/spec.py`.

## 1. When TopOpt Fits vs Regular Track A

| Use Topology Optimization (`hybrid_assembly` sub-flow) | Use Regular Parametric CAD (`parametric-cad-build123d`) |
| :--- | :--- |
| Load-bearing brackets, wall/desk cantilevers, camera or monitor arms | Enclosures, trays, organizers, clips, covers, cable combs |
| Clear mechanical load path (fixed mounts + known force vector) | Fit-driven housings governed by clearances rather than load |
| Weight/filament reduction or ribbed stiffness-to-weight matters | Flat plates or simple gussets faster and cleaner in `build123d` |
| Envelope fits calibrated P2S volume | Decorative sculptures or figurines (`organic-and-hybrid-3d`) |

**Rule of thumb:** If you cannot point to where the part anchors **and** which way a real force pushes or pulls on it, build a clean Track A part in `build123d`.

## 2. Physical Well-Posedness & User Intake

Collect every physical boundary condition in plain everyday language (never FEA jargon), translating real objects into Newtons with a safety factor (1 L bottle ≈ `10 N`, DSLR ≈ `15 N`, laptop ≈ `15–20 N`, monitor/shelf ≈ `50–100 N`):

- **Supports (`fixed_regions` + keep-in pads):** Anchor mounts so all **6 rigid-body modes** (3 translations + 3 rotations) are constrained; reserve solid mounting pads via `passive_solid` or `MeshRegion` CAD masks.
- **Loads & stability:** Capture primary force direction/magnitude and keep secondary lateral/torsional perturbations enabled (`inject_secondary_perturbations`) so accidental side-bumps never snap a thin 2D web.
- **Clearances (`passive_void`):** Reserve keep-out space for hands, tools, cables, or mating bodies (box, cylinder, or `MeshRegion`).
- **Material & stiffness-vs-weight (`A / B`):** Default to **PLA Basic** (`15 m²` low-emission default, no pre-drying) vs **PETG-CF** (higher XY stiffness, stricter calibrated overhang cap, mandatory high-temp drying with the `> 48 °C` PLA-melt interlock + window micro-ventilation + HEPA/carbon; never fuse monolithically with PLA or dry-sand indoors).
- Use `symmetry_x` / `symmetry_y` when geometry and loads are symmetric for true half/quarter-domain FEM speedup. Check exact bounds and defaults in `src/harness/topopt/spec.py`.

## 3. Mandatory 2-Stage Preview Gate (`mode="preview"` → `mode="solve"`)

Never launch a multi-minute solve on unconfirmed boundary conditions:

1. **Stage 1 — Visual BC Preview Gate (`mode="preview"`):**
   - Call `run_topology_optimization(project_id=..., spec=..., mode="preview")` to emit `topopt_spec.json`, `bc_preview.png` (mirrored to `renders/bc_preview.png`), and `topopt_report.json` (voxel count and calibrated solve ETA).
   - Call `open_studio(project_id=...)` so the user visually verifies green supports, red force arrows, cyan keep-in zones, magenta keep-out zones, build direction, and overhang badge.
2. **Stage 2 — Gated FP64 Solve (`mode="solve", preview_approved=True`):**
   - `mode="solve"` is mechanically `fail-closed` unless `preview_approved=True`. Pass `preview_approved=True` ONLY after explicit user visual confirmation of `bc_preview.png`.
   - If optional TopOpt extras (`pyamg`/`mcubes`) are absent, instruct the user to run `uv sync --extra topopt`.

## 4. P2S Physics & Hybrid Precision Finish (`build123d` + `manifold3d`)

- **Self-Supporting Ribs:** Langelaar overhang filtering locks build-axis voxel aspect ratio to the material's calibrated `overhang_safe_deg` in `workshop/printer-calibration.json`; upsampled field conditioning + overhang re-projection + planar Z trim deliver `watertight`, `manifold` geometry seated flat at `Z_min = 0.0`. Slice with **Gyroid** infill and `3–4` wall loops.
- **Precision Mounting Interfaces:** Organic marching-cubes meshes should not carry precision bolt holes or heat-set pockets directly:
  1. Model crisp mounting pads, bolt clearances, and `harness.cad_lib` inserts/magnets in `build123d` (optionally archiving `non_design.step`).
  2. Inside `model.py`, import **`from harness.mesh import boolean_merge_with_interfaces`** (allowlisted by `cad_sandbox.py`; never import `harness.topopt` in CAD scripts and never import dense organic STLs into OCCT) to union precision mounts onto `topopt_organic.stl` and subtract clearances cleanly.
  3. Return the resulting `manifold3d.Manifold` directly from `build_part()` via single-call `build_cad_iteration(..., run_qa=True, render_on_pass="python")` for iterative mount drafts and `render_on_pass="auto"` for the release candidate (use `generate_render_pack(..., extra_slices=[...], slices_only=True)` for fast `OCCLUDED` re-renders).
- **Verification Funnel:** Confirm Tier 1 QA (`ok=true`, `watertight`, `manifold`, `Z_min=0.0`), Tier 2 QA, and `render_on_pass="auto"` Render Pack, then dispatch `fresh-context`, read-only `critic-reviewer` (`Model="inherit"`, `log_critic_review`) on the release candidate.

## Done when

- **Stage 1 preview branch:** Boundary conditions constrain all 6 rigid-body modes, `bc_preview.png` is generated via `mode="preview"`, and the user explicitly approves it in `3D Studio`.
- **Stage 2 solve & hybrid branch:** `mode="solve"` ran with `preview_approved=True`, precision mounts/holes are merged cleanly via `from harness.mesh import boolean_merge_with_interfaces` (or wired `keep_in_meshes`/`keep_out_meshes`/`non_design_step_path`), and the final `watertight`, `manifold` part (`Z_min = 0.0`) passes Tier 1, Tier 2, Render Pack, and `fresh-context` `critic-reviewer`.
