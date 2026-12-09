---
name: organic-and-hybrid-3d
description: >-
  Use for Track B artistic/organic 3D models and Track C hybrid assemblies using
  EU-compliant FLUX.2/Kontext 4-view concepts, fal.ai Rodin v2.5 or TRELLIS.2
  (strictly no Hunyuan3D in EU), manifold3d booleans, and keyed color splits.
---

# Track B & C Organic Sculpting & Hybrid Assemblies

Build figurines, planters, decorative sculptures, and organic-plus-precision hybrid models while staying 100% EU-license-compliant, watertight, and AMS-waste-efficient.

## 1. Hard EU Legal Compliance Rule

> **FORBIDDEN IN EU:** **NEVER use Tencent Hunyuan3D 2.0 / 2.1** (API or local weights). Its Community License explicitly prohibits usage in the European Union, United Kingdom, and South Korea.

Approved EU-compliant Track B stack:
- **2D Concept & 4-View Sheet:** `FLUX.2` / `FLUX Kontext` (Front, Back, Left, Right orthographic views on neutral background, flat lighting, zero base clutter).
- **Image-to-3D Serverless API:** **`fal.ai`** running **Rodin v2.5** (best clean topology & sculpted detail) or MIT-licensed **TRELLIS.2** (fast, permissive MIT license).
- **Optional Post-Processing API:** **Meshy API v2** (optional print-repair and auto-part-splitting when requested).

## 2. Two-Step Track B Workflow (Cheap 2D Proof Before 3D)

Never spend 3D generation credits on an unapproved silhouette:

1. **Step 1 — 2D Concept Gate (`P1` / `T2_studio`):**
   - Generate 2–3 distinct `A / B / C` concept visuals in `projects/<id>/concepts/` using `FLUX.2` / `FLUX Kontext`.
   - Open `3D Studio` (`open_studio`) so the user picks the winning direction (`app_select_concept` → `concepts/selection.json`).
   - Expand the chosen concept into a consistent 4-view orthographic sheet before 3D generation.
2. **Step 2 — EU-Compliant 3D Mesh Generation:**
   - Send the approved 4-view sheet to `fal.ai` (`Rodin v2.5` or MIT `TRELLIS.2`).
   - Save provenance metadata (provider, model ID, seed, license note) in `iterations/vNNN/params.json`.

## 3. Mesh Cleanup & Coordinate Normalization

Raw AI meshes frequently arrive Y-up, unitless, non-manifold, or paper-thin:

1. Normalize orientation and scale into the canonical CAD contract: **Z-up, millimeters, `Z_min = 0.0`**, scaled explicitly to the user's target height in `brief.md`.
2. Verify watertightness and manifoldness (`trimesh` → `manifold3d.Manifold`; if raw mesh is messy or self-intersecting, run headless Blender CLI Voxel Remesh at `0.15–0.25 mm` voxel size before `manifold3d` import).
3. Flatten the base cleanly (`Z = 0.0`) with a subtle `0.4 mm` 45° bottom bevel where appropriate so Textured PEI adhesion passes Tier 1 stability checks (`footprint >= 400 mm²` or outer brim flag).

## 4. Hybrid Assembly Bridge (`build123d` + `manifold3d`)

Follow the recipes in [hybrid-pipeline.md](./references/hybrid-pipeline.md):

- **NEVER import heavy organic triangle meshes into OpenCASCADE B-Rep (`build123d`)** — OCCT chokes on 50k+ triangle soups.
- Instead:
  1. Model all precision interfaces (magnet pockets, M2–M5 heat-set insert bosses, charger cradles, mounting brackets, alignment sockets) cleanly in `build123d` via `harness.cad_lib`, and export high-res watertight mesh (`0.015 mm` deflection).
  2. Convert both the cleaned organic mesh and precision `build123d` mesh into **`manifold3d.Manifold`** objects and execute guaranteed-watertight boolean union/difference/intersection in `manifold3d`.
- **Color-Split Slicing with Keyed Alignment Pins (AMS Flush Saver):**
  - Multi-color organic prints with frequent horizontal layer swaps easily blow past `25%` AMS purge waste.
  - Whenever `flush_g / total_g > 25%` (or color boundaries allow clean part separation), split the model into per-color watertight bodies in `manifold3d` and subtract matching keyed pins/sockets (`alignment_pin` / `alignment_socket` from `harness.cad_lib.joints`, `snug` clearance `0.18 mm` PLA / `0.20 mm` PETG-CF) so each color prints flat with near-zero purge waste and snaps/glues cleanly!
  - Never fuse PLA Basic and PETG-CF in one monolithic body (hard-fail); keep them as separate snapped/pinned parts if both materials are needed.

## 5. Mandatory Export & Verification

1. Export final `model.3mf` (Z-up mm), `model.stl`, and `preview.glb` (via `normalize_glb` → glTF 2.0 Y-up meters with `asset.extras`).
2. Run full Tier 1 (`run_geometry_qa`) → Tier 2 (`run_slicer_qa`) → 4-sheet Render Pack (`generate_render_pack`) → clean read-only `critic-reviewer`.

## Verification Checklist

- [ ] Zero Hunyuan3D usage; `params.json` records EU-compliant source (`Rodin v2.5` / `TRELLIS.2` / `Meshy`).
- [ ] Final mesh is watertight (`manifold3d` valid), Z-up mm, `Z_min = 0.0`, passes Tier 1 wall (`>= 0.84 mm`, target `>= 1.2 mm` PLA) and overhang checks.
- [ ] Multi-color parts either keep AMS flush `<= 25%` or use keyed pin splits.
