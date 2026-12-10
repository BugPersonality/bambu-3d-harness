---
name: topology-optimization
description: >-
  Structural topology optimization (Track C). Use for load-bearing brackets,
  arms, or organic bone-like lightweighted parts with bc_preview gate and CAD
  mounts.
---

# Track C Sub-Flow — FDM-Aware 3D Topology Optimization

Generate lightweight, `self-supporting`, organic bone-like structural brackets and arms with FP64 3D SIMP + Langelaar overhang filtering coupled to `workshop/printer-calibration.json`. **Delegate TopOpt preview/solve runs and hybrid CAD mount integration to `cad-worker`.** Full `TopOptSpec` schema fields, `MeshRegion` masks, and `symmetry_x`/`symmetry_y` half/quarter-domain options live in `src/harness/topopt/spec.py`.

## 1. When TopOpt Fits vs Regular Track A

| Use Topology Optimization (`hybrid_assembly` sub-flow) | Use Regular Parametric CAD (`parametric-cad-build123d`) |
| :--- | :--- |
| Load-bearing brackets, wall/desk cantilevers, organic bone-like frames/arms | Enclosures, trays, organizers, clips, covers, cable combs |
| Clear mechanical load path (fixed mounts + known force vector) | Fit-driven housings governed by clearances rather than load |
| Weight/filament reduction or organic ribbed stiffness-to-weight matters | Flat plates or simple gussets faster and cleaner in `build123d` |
| Envelope fits calibrated P2S volume | Decorative sculptures or figurines (`organic-and-hybrid-3d`) |

**Rule of thumb:** If you cannot point to where the part anchors **and** which way a real force pushes or pulls on it, build a clean Track A part in `build123d`. For complex Track A load-bearing parts that do not need full SIMP redesign, run a fast 1-step static orthotropic sanity-check via `run_structural_fea` (reuses the H8 solver without SIMP to report interlayer `sigma_z`, `min_fos`, `max_displacement_mm`, and `fea_heatmap.png`).

## 2. Physical Well-Posedness, Free Design Space & Organic Form Bar

Collect every boundary condition in plain everyday language (never FEA jargon), translating real objects into Newtons with a safety factor (1 L bottle ≈ `10 N`, DSLR ≈ `15 N`, laptop ≈ `15–20 N`, monitor/shelf ≈ `50–100 N`):

- **Supports (`fixed_regions` + keep-in pads):** Anchor mounts so all **6 rigid-body modes** (3 translations + 3 rotations) are constrained; reserve solid mounting pads via `passive_solid` or `MeshRegion` CAD masks.
- **Loads & stability:** Capture primary force direction/magnitude and keep secondary lateral/torsional perturbations enabled (`inject_secondary_perturbations`) so accidental side-bumps never snap a thin 2D web.
- **Clearances (`passive_void`):** Reserve keep-out space for hands, tools, cables, or mating bodies (box, cylinder, or `MeshRegion`). Use `symmetry_x` / `symmetry_y` when geometry and loads are symmetric for faster half/quarter-domain solves.
- **Free Design Space & Organic Form Bar:** Keep `passive_solid` mounts and skins minimal (**target `<= 25–30%` of the active design domain** — verify `passive_solid_fraction` on `bc_preview.png`) so SIMP has room to grow genuine, continuous, bone-like load paths (arches and struts) between supports and loads instead of solid slabs with surface bumps.
- **Material (`A / B`):** Default to **PLA Basic** vs **PETG-CF** for higher XY stiffness; follow `dfam-bambu-p2s` for PETG-CF drying, ventilation, and material-separation guardrails.

## 3. Mandatory 2-Stage Preview Gate & Stage 1 Preview UX

Never launch a multi-minute solve on unconfirmed boundary conditions:

1. **Stage 1 — Visual BC Preview Gate (`mode="preview"`):**
   - Call `run_topology_optimization(project_id=..., spec=..., mode="preview")` to emit `topopt_spec.json`, `bc_preview.png` (showing supports, load arrows, keep-in/keep-out zones, overhang badge, and `passive_solid_fraction`), and `topopt_report.json`.
   - Call `open_studio(project_id=...)` and **tell the user plainly that Stage 1 is only a 2D load/support map** (no 3D model exists in the viewport yet) and that 3D solving starts immediately once they confirm the map.
2. **Stage 2 — Gated FP64 Solve (`mode="solve", preview_approved=True`):**
   - `mode="solve"` is mechanically `fail-closed` unless `preview_approved=True`. Pass `preview_approved=True` ONLY after explicit user confirmation of `bc_preview.png` (if optional TopOpt extras `pyamg`/`mcubes` are absent, instruct the user to run `uv sync --extra topopt`).
   - **Pre-Merge Form Audit:** After solving, inspect `topopt_preview.png` and post-solve overhang/connectivity metrics BEFORE merging CAD mounts — iterate on domain freedom, volume fraction, or load cases if the mesh is blobby, disconnected, or ergonomically unusable.

## 4. P2S Physics & Hybrid Precision Finish (`build123d` + `manifold3d`)

- **Self-Supporting Ribs:** Langelaar overhang filtering locks build-axis aspect ratio to the material's calibrated `overhang_safe_deg` in `workshop/printer-calibration.json`; mask-aware conditioning, BC-anchored component retention, and planar Z trim produce `watertight`, `manifold` geometry seated flat at `Z_min = 0.0`. Slice with **Gyroid** infill and `3–4` wall loops.
- **Precision Mounting Interfaces:** Model crisp mounting pads, bolt clearances, closures, and `harness.cad_lib` inserts/magnets in `build123d` (optionally archiving `non_design.step`). Inside `model.py`, import **`from harness.mesh import boolean_merge_with_interfaces`** (never import `harness.topopt` in CAD scripts and never import dense organic STLs into OCCT) to union precision mounts onto `topopt_organic.stl` and subtract clearances cleanly.
- **Build & Verification Funnel:** Return the merged `manifold3d.Manifold` via `cad-worker` following `parametric-cad-build123d` (single-call `build_cad_iteration`, XY-centered on `(0, 0)` within `[-128, +128] mm`), then dispatch `fresh-context` `critic-reviewer` on the release candidate following `visual-critic-review`.

## Done when

- **Stage 1 preview branch:** Boundary conditions constrain all 6 rigid-body modes with `passive_solid <= 25–30%` of active domain, `bc_preview.png` is generated via `mode="preview"`, and the user explicitly confirms the 2D load map in `3D Studio`.
- **Stage 2 solve & hybrid branch:** `mode="solve"` ran with `preview_approved=True`, `topopt_preview.png` + overhang/connectivity metrics confirm coherent organic bone-like load paths, precision mounts/holes merge cleanly via `from harness.mesh import boolean_merge_with_interfaces`, and the final `watertight`, `manifold` XY-centered part (`Z_min = 0.0`) passes Tier 1/2 QA, Render Pack, and `visual-critic-review`.
