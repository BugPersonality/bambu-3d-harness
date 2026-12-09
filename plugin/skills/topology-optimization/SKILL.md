---
name: topology-optimization
description: >-
  Use for Track C structural topology optimization of load-bearing brackets,
  cantilever mounts, and stiffness-to-weight arms on Bambu Lab P2S (45 deg PLA
  Basic / 40 deg PETG-CF Langelaar overhang filter, 6-DOF support check, BC
  preview gate, and hybrid build123d + manifold3d mounting interfaces).
---

# Track C Sub-Flow — FDM-Aware 3D Topology Optimization

Generate lightweight, self-supporting structural brackets and arms using CPU FP64 3D SIMP with Langelaar overhang constraints calibrated to the **Bambu Lab P2S Combo (EU)** (`0.4 mm` nozzle, Textured PEI, `15 m²` home office).

## 1. Decision Rule: When TopOpt Fits vs When Regular Track A Is Better

| Use Topology Optimization (Track C Sub-Flow) | Use Regular Parametric CAD (Track A) |
| :--- | :--- |
| Load-bearing brackets, wall/desk cantilevers, camera or monitor arms | Simple enclosures, trays, organizers, clips, covers, cable combs |
| Clear mechanical load path (fixed bolts/mounts + known hanging/pushing force) | Fit-driven housings where geometry is governed by clearances rather than load |
| Weight/filament reduction or organic ribbed stiffness matters | Flat plates or box ribs that are faster, cleaner, and stronger in `build123d` |
| Envelope fits `<= 256 × 256 × 256 mm` (safe AMS `<= 245 × 245 × 250 mm`) | Decorative sculptures or figurines (use Track B `organic-and-hybrid-3d`) |

**Rule of thumb:** If you cannot point to where the part bolts down **and** which way a real force pushes or pulls on it, skip TopOpt and build a clean Track A part in `build123d`.

## 2. Four Plain-Language User Intake Questions (Ask Before Specifying)

Ask the user in everyday language — never dump FEA jargon ("Dirichlet DOFs", "SIMP penalization", "compliance"):

1. **Where does it attach, and how is it held?**
   - Example: *"Does it screw into a wall with two M4 bolts, clamp onto a 25 mm desk edge, or sit flat on a shelf?"*
   - Translate into `fixed_regions` + `passive_solid` (keep-in mounting pads) that eliminate all 6 rigid-body motions (3 slides + 3 twists).
2. **What is it holding, and which way does the weight pull or push?**
   - Translate everyday props into Newtons with a `2–3×` safety factor:
     - Full 1 L water bottle ≈ `10 N` | DSLR camera ≈ `15 N` | Laptop ≈ `15–20 N` | Heavy monitor/shelf load ≈ `50–100 N`.
   - Keep `inject_secondary_perturbations = true` (`±15%` orthogonal lateral/torsional loads) so accidental side-bumps never snap a razor-thin 2D web.
3. **What spaces must stay completely clear for hands, cables, tools, or mating objects?**
   - Example: *"Do you need screwdriver clearance above the mounting bolts, or a cable channel through the middle?"*
   - Translate into `passive_void` (keep-out boxes/cylinders).
4. **How rigid vs light should it be, and PLA Basic or PETG-CF?**
   - Offer a clear **A / B** trade-off:
     - **Option A — PLA Basic (Recommended default for 15 m² room):** low emissions, `45°` self-supporting ribs, great everyday stiffness, no pre-drying needed.
     - **Option B — PETG-CF (High-stiffness structural):** stiffer in XY (`E_xy = 5500 MPa`, weaker Z interlayer ratio `0.40`), steeper `40°` overhang cap, **requires drying `65 °C / 8–12 h` with all PLA spools removed from AMS 2 Pro** (`> 48 °C` PLA-melt interlock) + window micro-ventilation + HEPA H13 + carbon purifier. Never dry-sand indoors and never fuse monolithically with PLA.
   - Choose `volume_fraction` strictly in `[0.20, 0.60]` (start at `0.30–0.40` for brackets) and `min_member_size_mm >= 2.0 mm` (`2.4–3.0 mm` recommended).

## 3. Mandatory 2-Stage Workflow (`preview` Gate → `solve`)

Never jump straight into a multi-minute solve on unconfirmed boundary conditions:

1. **Stage 1 — Fast BC Preview Gate (`mode="preview"`, `< 0.5 s`):**
   - Call `run_topology_optimization(project_id=..., spec=..., mode="preview")`.
   - Generates `topopt_spec.json`, `bc_preview.png` (mirrored to `renders/bc_preview.png`), and `topopt_report.json` with exact voxel budget (`<= 45,000` active voxels) and estimated solve time.
   - Call `open_studio(project_id=...)` so the user visually inspects green fixed mounts, red force arrows with Newton labels, cyan keep-in pads, magenta keep-out zones, build direction, and overhang badge (`45°` PLA / `40°` PETG-CF) before solving.
2. **Stage 2 — P2S-Calibrated Solve (`mode="solve"`):**
   - After user confirmation, call `run_topology_optimization(project_id=..., spec=..., mode="solve", iteration=...)` (or omit `iteration` if the preview iteration is already `LOCKED`).
   - Solver runs strictly in FP64 CPU inside an isolated subprocess (`pyamg` SA-AMG + `mcubes` + pinned Taubin smoothing + `manifold3d` repair) and writes `density_field.npz`, `topopt_organic.stl`, and `topopt_report.json` (plus `model.stl`, `model.3mf`, `preview.glb` if `export_iteration_artifacts=True`).
   - If optional TopOpt extras are not installed yet, instruct the user to run `uv sync --extra topopt`.

## 4. Calibrated P2S Physics & Printability Coupling

- **Exact Overhang Geometry:** When `overhang_filter = true`, the 3D 5-cross Langelaar filter locks voxel aspect ratio `d_build / d_trans = 1 / tan(overhang_safe_deg)`:
  - **PLA Basic (`45°`):** `dz / dx = 1.0000` (cubic voxels).
  - **PETG-CF (`40°`):** `dz / dx = 1.1918` (taller Z voxels so every organic rib stays `<= 40°` from vertical).
- **Minimum Strut Thickness:** `min_member_size_mm >= 2.0 mm` keeps organic ribs well above the `0.45 mm` hard-fail and `0.84 mm` warn thresholds (`target >= 1.2 mm` PLA / `>= 1.6 mm` PETG-CF).
- **Bed Seating & Adhesion:** Post-processing pins build-bed and `passive_solid` vertices during Taubin smoothing, trims any sub-zero overhang at `Z = 0.0`, and seats the final watertight manifold flat at `Z_min = 0.0`.
- **Infill & Slicing:** Slice with **Gyroid** (`20–25%`, never Grid) and `3–4` wall loops so organic struts carry shell bending loads cleanly.

## 5. Hybrid Precision Finish (`build123d` + `manifold3d`) & 3-Tier QA

Organic marching-cubes surfaces should never carry precision M3/M4 bolt holes or heat-set pockets directly:

1. Build crisp mounting pads, countersunk bolt holes, and `harness.cad_lib.inserts` / `magnets` features in `build123d` (exporting optional `non_design.step` for CAD archival).
2. In `model.py` (using allowlisted `harness.mesh` + `manifold3d`), boolean-union the precision `build123d` mounting interfaces onto `topopt_organic.stl` and subtract bolt clearances via `boolean_merge_with_interfaces` (never import dense organic STL meshes into OCCT B-Rep!).
3. Return the watertight `manifold3d.Manifold` directly from `build_part()` (or call `export_mesh_iteration_artifacts`) — `build_cad_iteration` exports Z-up mm `model.stl`, Bambu `model.3mf`, and Y-up m `preview.glb` cleanly without requiring `model.step`.
4. **Mandatory Verification Gate:** Run `run_geometry_qa` (verify `is_watertight=True`, `is_manifold=True`, `Z_min=0.0`, zero high-risk overhangs, zero `< 0.45 mm` walls) → `run_slicer_qa` → `generate_render_pack` → clean read-only `critic-reviewer` (`log_critic_review`).

## Verification Checklist

- [ ] Asked the 4 plain-language intake questions and confirmed TopOpt beats a simpler Track A part.
- [ ] `bc_preview.png` generated via `mode="preview"` and approved by the user in `3D Studio` before `mode="solve"`.
- [ ] 6/6 rigid-body modes constrained, `volume_fraction ∈ [0.20, 0.60]`, `min_member_size_mm >= 2.0 mm`, `±15%` perturbations enabled.
- [ ] Precision bolt/insert interfaces merged cleanly in `manifold3d` (`Z_min = 0.0`, watertight) and passed full Tier 1 → Tier 2 → Render Pack → Tier 3 review.
