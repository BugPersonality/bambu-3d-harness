---
name: parametric-cad-build123d
description: >-
  Parametric CAD in build123d (Track A). Use for functional parts,
  closures/latches, cad_lib joints, inserts, magnets, centered plates, and fit
  coupons.
---

# Track A Parametric CAD (`build123d` + `harness.cad_lib`)

Build deterministic, `watertight`, `manifold` functional B-Rep parts inside an unlocked `iterations/vNNN/model.py` and execute via `build_cad_iteration`. **Delegate iterative modeling, QA, and render loops to `cad-worker`** rather than running build storms in coordinator context.

- `harness.cad_lib` primitives (joints, closures, mounts, plate packing), `harness.mesh` helpers, cutter gotchas, and sandbox allowlist: read [cad-lib-api.md](./references/cad-lib-api.md).

## 1. Core CAD & Coordinate Contracts

- **Coordinate Contract:** Right-handed **Z-up, millimeters**, resting flat at **`Z_min = 0.0`**, **XY-centered on `(0, 0)` within `[-128, +128] mm`** (clear of the front-left cutter zone). `export_iteration_artifacts` centers by default (`center_xy=True`) and converts to Y-up meters for `preview.glb`; `run_slicer_qa` shifts centered coordinates into Bambu Studio's `[0, 256]` bed frame automatically.
- **Single-Source Tolerances:** Query clearances, minimum walls, overhang angles, and bridge limits dynamically from `harness.cad_lib.profiles` (`get_clearance`, `get_min_wall_mm`, `get_overhang_thresholds`, `get_bridge_limit_mm`) backed by `workshop/printer-calibration.json` (slicer hole compensation stays zero per `dfam-bambu-p2s`).
- **Drive the geometry from dimensions.** Declare `def build_part(*, parameters, material="pla_basic"):` or `build_bundle(*, parameters)`. Read the dimensions from that dictionary and pass them into the sketch. Supply `parameters=...` to `build_cad_iteration`. An omitted dictionary reuses the saved draft values, while `{}` requests defaults. Verify both the changed dimension and the preserved mating features on the exported model. See [cad-lib-api.md](./references/cad-lib-api.md).
- **Search Reusable Library First:** Before inventing any fastener bore/counterbore/nut trap, thread, bearing pocket, hinge/visor pivot, cable ear, bracket, clamp, closure, insert boss, or magnet pocket from scratch, call `search_cad_library` (EN or RU) and `get_cad_component` to reuse verified P2S-calibrated primitives from `harness.cad_lib` / `library`.

## 2. Monolithic-by-Default DfAM Rule

Default to a **single monolithic print** unless build envelope, incompatible materials (`PLA` vs `PETG-CF`), AMS flush waste (`dfam-bambu-p2s`), or real mechanical/overhang limits justify separation:

- **Interlayer Stress & Structural Mechanics Check:** Estimate bending, shear, snap strain, insert pull-out, and bolt tear-out with `harness.cad_lib.mechanics` (`check_cantilever_ear`, `check_snap_fit`, `check_insert_boss`, `check_bolt_bearing_and_tearout`, `check_magnet_hold`, `check_living_hinge`). Use the P2S Z-layer allowables from `workshop/printer-calibration.json` and record their source. Use root fillets or gussets instead of sharp roots on load-bearing protrusions. Check complex Track A load paths with `run_structural_fea` when simple estimates are insufficient.
- **Self-Supporting Openings:** Use `teardrop_bore`, `gothic_vault_profile`, `keyhole_mount_cutter`, or chamfered roofs before splitting to avoid internal supports.

## 3. Closures, Movable Parts & Anti-Reward-Hacking

Any removable lid, cap, clip, latch, or sliding insert must deliver **positive mechanical retention** and **clear finger actuation**:

- Use proven positive-lock primitives — quarter-turn bayonet with end-stop and clipped tactile detent (`bayonet_cap` + `bayonet_housing_cutters`), XY-oriented cantilever snap-fit with a real mating catch (`cantilever_snap_fit` + `cantilever_snap_fit_catch`), threaded collar, or captive magnets — sized to survive repeated PLA cycling.
- **Anti-Reward-Hacking:** Never degrade a removable closure into a bare PLA friction plug without a mating groove or mechanical stop just to chase zero overhang warnings. Verify collision-free insertion/lock travel and positive pull-out retention.

## 4. `build123d` Stability & Printability Guardrails

- Prefer `bd.BuildPart()` with explicit geometric predicates (`bd.Axis.Z`, coordinate filters) over brittle edge-index chains, and extend subtractive cutters `+0.5 mm` past outer faces to prevent coplanar OCCT artifacts.
- **Fillets & Chamfers Last:** Apply `bd.fillet()` / `bd.chamfer()` after all booleans succeed. Use `apply_bottom_chamfer(part, chamfer_mm=0.4)` on bed-contact edges (never bottom fillets, which curl off Textured PEI) and keep fillet radii `< 0.45 × min_adjacent_thickness` (or use `safe_edge_radius`).
- **Nozzle-Width Relief:** Respect calibrated wall minimums from `workshop/printer-calibration.json`. Keep text, logos, and tactile icons wide enough for a `0.4 mm` nozzle (`>= 2` perimeters) — either clean debossed relief or high-contrast Z-band raised relief.

## 5. Fast 10-Minute Fit-Test Coupons

Before a multi-hour print with a tight mating interface (USB-C slot, bayonet/snap latch, magnet pocket, shaft bore, insert boss), offer a tightly cropped coupon via `build_fit_test_coupon(part, crop_bbox_mm=...)` or `preset="p2s_calibration_coupon"`. Keep every coupon genuinely fast (**`~10–15 min`**, **`<= 15 g`**) by cropping to the tight feature. For a printable coupon, use the same release gate as any other part.

## 6. Single-Call Build & Verification Funnel (SSOT)

1. Confirm target `iterations/vNNN/` is unlocked (`LOCKED` iterations are `immutable`; allocate a new `vNNN` by omitting `iteration` in `build_cad_iteration` or running `uv run harness project next-iteration`).
2. Use single-call `build_cad_iteration(..., run_qa=True, render_on_pass=...)` (isolated temp staging, atomic commit on exit 0, auto-clears stale QA/renders on rebuild):
   - **Iterative drafts & coupons:** `run_qa=True, render_on_pass="python"` (Tier 1/2 QA + fast Python rasterized sheets).
   - **Release / print candidates:** `run_qa=True, render_on_pass="auto"` (full Playwright WebGL renders + live evidence digests).
3. For `OCCLUDED` re-renders, call `generate_render_pack(..., extra_slices=[...], slices_only=True)` to emit `sheet5_targeted_slices.png` in `< 1 s` while preserving base sheets.
4. The coordinator dispatches `critic-reviewer` for the release or print candidate under `visual-critic-review`.

## Done when

- **Release / print-candidate part:** `model.py` queries tolerances via `harness.cad_lib.profiles`, passes `parameters=` to `build_cad_iteration(..., run_qa=True, render_on_pass="auto")`, seats at `Z_min = 0.0` centered on `(0, 0)` within `[-128, +128] mm`, uses positive mechanical retention for any removable closure, and passes Tier 1/2 QA + full Render Pack ready for `visual-critic-review`.
- **Multi-part / split assembly branch:** Split is justified per `dfam-bambu-p2s` (or $\sigma_z = M/S$ / overhang limits), uses `harness.cad_lib.joints` / `build_bundle()`, and exports a unified `assembly.glb` alongside centered plates.
- **Fast coupon draft:** Verify fit geometry and estimate time/material with Tier 1/2 QA (`render_on_pass="python"`). Preserve the pending release checks when presenting the draft.
