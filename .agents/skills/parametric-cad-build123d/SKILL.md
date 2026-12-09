---
name: parametric-cad-build123d
description: >-
  Track A parametric CAD in build123d. Use for functional parts, cad_lib
  joints, inserts, magnets, and fit coupons.
---

# Track A Parametric CAD (`build123d` + `harness.cad_lib`)

Build deterministic, `watertight`, `manifold` functional B-Rep parts inside an unlocked `iterations/vNNN/model.py` and execute via `build_cad_iteration`.

- Non-obvious `harness.cad_lib` cutter conventions, parameter gotchas, `harness.mesh` helpers, and CAD sandbox allowlist: read [cad-lib-api.md](./references/cad-lib-api.md).

## 1. Core CAD & Tolerance Contracts

- **Coordinate Contract:** Right-handed **Z-up, millimeters**, resting flat at **`Z_min = 0.0`**. `export_iteration_artifacts` handles Z-up mm → glTF 2.0 Y-up meters for `preview.glb`.
- **Single-Source Clearances:** Slicer `xy_hole_compensation_mm = 0.0`. Query clearances, target wall thicknesses, and overhang/bridge limits dynamically from `harness.cad_lib.profiles` (`get_clearance`, `get_min_wall_mm`, `get_overhang_thresholds`, `get_bridge_limit_mm`) backed by `workshop/printer-calibration.json` rather than hardcoding tolerances.
- **Parametric Entry Point & `params.json`:** Expose `def build_part(material: str = "pla_basic") -> bd.Part | bd.Compound | manifold3d.Manifold:` with clean named dimension constants in `model.py`. Pass the parameter dictionary explicitly via `build_cad_iteration(..., parameters=...)` — that argument populates `params.json` (`build_cad_iteration` does not auto-read a `PARAMS` global from `model.py`).
- **Reusable Primitives:** Import verified joints, CNC Kitchen/Ruthex inserts, magnet pockets, and coupons from `harness.cad_lib` (see [cad-lib-api.md](./references/cad-lib-api.md)) instead of re-coding clearance geometry.

## 2. Monolithic-by-Default DfAM Rule

Default to a **single monolithic print** rather than splitting into pinned or glued multi-part assemblies unless build envelope, incompatible materials (`PLA` vs `PETG-CF`), excessive AMS flush waste, or real mechanical/overhang limits require separation:

- **Interlayer Stress Check:** Before splitting out of concern for Z-layer weakness, estimate actual interlayer bending stress ($\sigma_z = M / S$) against printed Z-axis tensile strength (`~20–35 MPa`) — light desk/holder loads rarely need multi-part re-orientation.
- **Self-Supporting Openings:** Use `45°` teardrop holes, chamfered/pitched roof channels, or part orientation before splitting to eliminate supports inside horizontal bores and slots.

## 3. `build123d` Stability & Printability Guardrails

- Prefer `bd.BuildPart()` builder mode and explicit geometric predicates (e.g., Z coordinate or `bd.Axis.Z` filters) over brittle edge-index chains.
- Extend subtractive cutters `+0.5 mm` past outer faces to prevent coplanar OCCT artifacts (`harness.cad_lib` subtractive cutters place their mouth at `Z = 0.0` with `+0.5 mm` top overshoot).
- **Fillets & Chamfers Last:** Apply `bd.fillet()` / `bd.chamfer()` only after all booleans succeed.
  - Use `apply_bottom_chamfer(part, chamfer_mm=0.4)` on bed-contact edges instead of bottom fillets (which curl off Textured PEI).
  - Keep fillet radius `< 0.45 × min_adjacent_thickness` so OCCT `StdFail_NotDone` never triggers.
- Respect calibrated minimum walls from `workshop/printer-calibration.json`; use `0.35 mm` deep debossed labels or tactile bars instead of tiny raised text strokes.

## 4. 10-Minute Fit-Test Coupons

Before a multi-hour print with a tight mating interface (USB-C slot, magnet pocket, snap-fit, shaft bore, insert boss), offer a cropped coupon via `build_fit_test_coupon(part, crop_bbox_mm, ...)` or Day-1 machine baseline `preset="p2s_calibration_coupon"`. Verify coupons with Tier 1/2 QA and an orchestrator check (skip full Tier 3 `critic-reviewer`).

## 5. Single-Call Build & Verification Funnel

1. Verify the target `iterations/vNNN/` is unlocked (`LOCKED` iterations are `immutable`; bump via `next_iteration`).
2. Prefer single-call `build_cad_iteration(..., run_qa=True, render_on_pass=...)` (isolated temp staging, atomic commit on exit 0, auto-clears stale QA/renders on rebuild):
   - **Iterative drafts & coupons:** `run_qa=True, render_on_pass="python"` (runs Tier 1/2 QA + fast Python rasterized sheets without launching Playwright).
   - **Release / print candidates:** `run_qa=True, render_on_pass="auto"` (full Playwright WebGL renders + live `evidence` digests in one call).
3. For `OCCLUDED` re-renders, call `generate_render_pack(..., extra_slices=[...], slices_only=True)` to emit `sheet5_targeted_slices.png` in `< 1 s` without recomposing base sheets.
4. Dispatch `fresh-context`, read-only `critic-reviewer` (`Model="inherit"`, never downgraded to `flash`/`flash_lite`) ONLY on release/print-candidate iterations — never on intermediate drafts or Fit-Test Coupons, and never self-grade `log_critic_review`.

## Done when

- **Release / print-candidate part:** `model.py` uses `harness.cad_lib` clearances (`xy_hole_compensation_mm = 0.0`), passes `parameters=` to `build_cad_iteration(..., run_qa=True, render_on_pass="auto")`, seats at `Z_min = 0.0`, produces green `qa-geometry.json`, `qa-slice.json` (or honest `slicer_unavailable`), `preview.glb`, and all 4 render sheets, ready for `fresh-context` `critic-reviewer` (`Model="inherit"`).
- **Split assembly branch:** Multi-part split is justified by envelope, material incompatibility, AMS flush cap, or failing $\sigma_z = M/S$ / overhang constraints and uses calibrated `harness.cad_lib.joints`.
- **Tight-fit coupon / draft branch:** Cropped `build_fit_test_coupon(..., crop_bbox_mm=...)` (or baseline preset) passes Tier 1/2 QA (`render_on_pass="python"`) and orchestrator check without invoking Tier 3 `critic-reviewer`.
