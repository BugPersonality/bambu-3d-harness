---
name: organic-and-hybrid-3d
description: >-
  Track B sculpts and Track C mesh hybrids. Use for organic art, EU image-to-3D,
  manifold3d booleans, and color splits.
---

# Track B & C Organic Sculpting & Hybrid Assemblies

Create decorative sculptures and organic-plus-precision hybrid models that are EU-license-compliant, `watertight`, `manifold`, and AMS-flush-efficient.

- EU provider matrix, built-in `harness.mesh` pipeline helpers, and keyed color-split recipe: read [hybrid-pipeline.md](./references/hybrid-pipeline.md).

## 1. Hard EU Legal Compliance Guardrail

> **FORBIDDEN IN EU — NEVER use Tencent Hunyuan3D 2.0 / 2.1** (API or local weights). Its Community License prohibits use in the EU, UK, and South Korea.

Use only EU-compliant providers (`FLUX.2` / `FLUX Kontext` for 2D concepts, `fal.ai` Rodin v2.5 or MIT `TRELLIS.2` for image-to-3D, optional `Meshy API v2` for repair/split).

## 2. External/Host Tools vs Built-In Harness Primitives

- **External / host-side tools** (outside `harness-mcp`): `generate_image` or external `FLUX.2`/`Kontext` for 2D concepts and 4-view sheets; external `fal.ai` or `Meshy` APIs for 3D mesh generation; headless Blender CLI (`0.15–0.25 mm` voxel remesh) when raw AI meshes are self-intersecting.
- **Built-in harness primitives:** `harness.mesh` (`load_mesh_cad_mm`, `build_manifold_with_repair`, `boolean_merge_with_interfaces`, `export_mesh_iteration_artifacts`, `normalize_glb`) and `build_cad_iteration` — `build_part()` natively accepts returning a `manifold3d.Manifold` directly (exports Z-up mm `model.stl`, Bambu `model.3mf`, and Y-up m `preview.glb` cleanly without requiring `model.step`).

## 3. Cheap 2D Proof Before 3D Credits

Before generating a 3D mesh for an unapproved silhouette (`P1` / `T2_studio`):

- Generate contrasting concept directions in `projects/<id>/concepts/` and open `3D Studio` (`open_studio`) so the user picks the winning look (`app_select_concept` → `concepts/selection.json`).
- Expand the winning direction into consistent Front/Back/Left/Right orthographic views, run EU-compliant image-to-3D, and record provenance (provider, model ID, seed, license note) in `iterations/vNNN/params.json`.

## 4. Mesh Normalization & Hybrid Bridge (`build123d` + `manifold3d`)

- Normalize raw Y-up/unitless meshes into **Z-up, millimeters, `Z_min = 0.0`** scaled to `brief.md`, repair to `watertight` `manifold`, and seat a stable flat base (`45°` bottom bevel where geometry allows).
- **Instead of importing dense organic triangle meshes into OpenCASCADE (`build123d`)** (which stalls OCCT) **→** build precision interfaces (magnet pockets, heat-set bosses, mounts, sockets) in `build123d` (`harness.cad_lib`), tessellate cleanly, and execute guaranteed-`watertight` booleans in `manifold3d` via `harness.mesh` (`boolean_merge_with_interfaces`).

## 5. Keyed Color-Splits vs AMS Flush Waste

- Compare multi-color purge against the calibrated AMS flush warning threshold in `workshop/printer-calibration.json`. When layer swaps exceed the threshold (or natural color planes exist), split into per-color `watertight` bodies in `manifold3d` keyed with asymmetric `alignment_pin` / `alignment_socket` (`harness.cad_lib.joints`, `fit="snug"`) so each piece prints flat with minimal purge waste.
- Never fuse PLA Basic and PETG-CF in one monolithic body; separate them mechanically with keyed joints.

## 6. Verification Funnel

- Use single-call `build_cad_iteration(..., run_qa=True, render_on_pass="python")` for iterative drafts and `render_on_pass="auto"` for release/print candidates (plus `generate_render_pack(..., extra_slices=[...], slices_only=True)` for fast `OCCLUDED` `sheet5_targeted_slices.png` re-renders).
- Dispatch `fresh-context`, read-only `critic-reviewer` (`Model="inherit"`, never `flash`/`flash_lite`) ONLY on release/print-candidate iterations; review multi-plate assemblies (`assembly.glb` + plates) as one package or parallel batch rather than sequential partial-plate waves.

## Done when

- **All release Track B/C iterations:** Zero Hunyuan3D usage; `params.json` records EU-compliant provenance; final mesh is `watertight` and `manifold` at Z-up mm `Z_min = 0.0` with `preview.glb`, passing Tier 1 QA, Tier 2 QA (or honest `slicer_unavailable`), `render_on_pass="auto"` Render Pack, and `fresh-context` `critic-reviewer` (`Model="inherit"`).
- **Concept gate branch (`T2_studio`):** Winning 2D concept confirmed in `concepts/selection.json` before 3D mesh generation.
- **Hybrid / multi-color branch:** Precision interfaces or color splits are executed in `manifold3d` (`harness.mesh`) without OCCT mesh imports, keeping AMS flush within the calibrated threshold or using keyed split parts (never monolithic PLA + PETG-CF).
