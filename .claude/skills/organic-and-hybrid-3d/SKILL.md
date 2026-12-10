---
name: organic-and-hybrid-3d
description: >-
  Organic 3D sculpts and mesh hybrids (Track B/C). Use for decorative art,
  EU-compliant image-to-3D, manifold3d booleans, and keyed color splits.
---

# Track B & C Organic Sculpting & Hybrid Assemblies

Create decorative sculptures and organic-plus-precision hybrid models that are EU-license-compliant, `watertight`, `manifold`, XY-centered, and AMS-flush-efficient. **Delegate mesh normalization, `manifold3d` merges, color splits, and QA/render loops to `cad-worker`.**

- EU provider matrix, built-in `harness.mesh` pipeline helpers, and keyed color-split bar: read [hybrid-pipeline.md](./references/hybrid-pipeline.md).

## 1. Hard EU Legal Compliance Guardrail

> **FORBIDDEN IN EU — NEVER use Tencent Hunyuan3D 2.0 / 2.1** (API or local weights). Its Community License prohibits use in the EU, UK, and South Korea.

Use only EU-compliant providers (`FLUX.2` / `FLUX Kontext` for 2D concepts, `fal.ai` Rodin v2.5 or MIT `TRELLIS.2` for image-to-3D, optional `Meshy API v2` for repair/split).

## 2. External/Host Tools vs Built-In Harness Primitives

- **External / host-side tools** (outside `harness-mcp`): `generate_image` or external `FLUX.2`/`Kontext` for 2D concepts and 4-view sheets; external `fal.ai` or `Meshy` APIs for 3D mesh generation; headless Blender CLI (`0.15–0.25 mm` voxel remesh) when raw AI meshes are self-intersecting.
- **Built-in harness primitives:** `harness.mesh` (`load_mesh_cad_mm`, `build_manifold_with_repair`, `boolean_merge_with_interfaces`, `brep_to_manifold`, `write_bambu_3mf`, `export_mesh_iteration_artifacts`, `normalize_glb`) and `build_cad_iteration` — `build_part()` natively returns a `manifold3d.Manifold` directly (exports Z-up mm `model.stl`, Bambu `model.3mf`, and creased-normal Y-up m `preview.glb`).

## 3. Cheap 2D Proof Before 3D Credits

Before generating a 3D mesh for an unapproved silhouette (`P1` / `T2_studio`):

- Generate contrasting concept directions in `projects/<id>/concepts/` and open `3D Studio` (`open_studio`) so the user picks the winning look (`app_select_concept` → `concepts/selection.json`).
- Expand the winning direction into consistent Front/Back/Left/Right orthographic views, run EU-compliant image-to-3D, and record provenance (provider, model ID, seed, license note) in `iterations/vNNN/params.json`.

## 4. Mesh Normalization & Hybrid Bridge (`build123d` + `manifold3d`)

- Normalize raw Y-up/unitless meshes into **Z-up, millimeters, `Z_min = 0.0`, XY-centered on `(0, 0)` within `[-128, +128] mm`** scaled to `brief.md`, repair to `watertight` `manifold`, and seat a stable flat base (`45°` bottom bevel where geometry allows).
- **Instead of importing dense organic triangle meshes into OpenCASCADE (`build123d`)** (which stalls OCCT) **→** build precision interfaces (magnet pockets, heat-set bosses, mounts, closures) in `build123d` (`harness.cad_lib`), convert via `brep_to_manifold`, and execute guaranteed-`watertight` booleans in `manifold3d` via `harness.mesh` (`boolean_merge_with_interfaces`).

## 5. Keyed Color-Splits & AMS Strategy

Follow the AMS swap-minimization hierarchy and material-separation guardrails in `dfam-bambu-p2s` (never fuse PLA Basic and PETG-CF monolithically). When layer-swap purge exceeds the calibrated ratio in `workshop/printer-calibration.json`, split along natural planar color boundaries in `manifold3d` keyed with asymmetric `harness.cad_lib.joints` pins/sockets (`fit="snug"`) so each piece prints flat and support-free.

## 6. Verification Funnel

- Execute single-call `build_cad_iteration` QA/render loops and fast `OCCLUDED` re-renders via `cad-worker` following `parametric-cad-build123d`.
- Dispatch `fresh-context`, read-only `critic-reviewer` on release/print candidates (unified multi-plate package when split) following `visual-critic-review`.

## Done when

- **All release Track B/C iterations:** Zero Hunyuan3D usage; `params.json` records EU-compliant provenance; final mesh is `watertight` and `manifold` in Z-up mm (`Z_min = 0.0`, XY-centered on `(0, 0)` within `[-128, +128] mm`) with `preview.glb`, passing Tier 1/2 QA, full Render Pack, and `visual-critic-review`.
- **Concept gate branch (`T2_studio`):** Winning 2D concept confirmed in `concepts/selection.json` before 3D mesh generation.
- **Hybrid / multi-color branch:** Precision interfaces or color splits execute in `manifold3d` (`harness.mesh`) without OCCT mesh imports, respecting `dfam-bambu-p2s` AMS flush and material-separation rules.
