---
name: parametric-cad-build123d
description: >-
  Use for Track A engineering and functional CAD parts written in Python
  build123d 0.14.0 with harness.cad_lib clearances, joints, heat-set inserts,
  magnet pockets, and 10-minute Fit-Test Coupons.
---

# Track A Parametric CAD (`build123d 0.14.0` + `harness.cad_lib`)

Write clean, deterministic, parametric Python B-Rep scripts inside an unlocked `iterations/vNNN/model.py` and execute builds strictly via `build_cad_iteration` (or `uv run python`).

## 1. Non-Negotiable CAD Conventions

1. **Coordinate Contract:** Right-handed **Z-up, millimeters**, primary print resting face flat on **`Z_min = 0.0`**. Never export Y-up CAD files (`export_iteration_artifacts` handles CAD Z-up mm → glTF 2.0 Y-up meters automatically for `preview.glb`).
2. **Single-Source Tolerances:** Slicer `xy_hole_compensation_mm` is always `0.0`. Query clearances dynamically via `harness.cad_lib.profiles.get_clearance(material, fit)` (PLA: `press 0.12 / snug 0.18 / sliding 0.28 mm`; PETG-CF: `0.15 / 0.20 / 0.30 mm`). Never hardcode magic tolerances or double-compensate.
3. **One Parametric Source of Truth:** Put all key dimensions in a typed `PARAMS` dict at the top of `model.py` and expose `def build_part(material: str = "pla_basic") -> bd.Part | bd.Compound:` so `build_cad_iteration` can execute, export, and snapshot `params.json` cleanly.
4. **Reusable `harness.cad_lib` Primitives:** Always import verified builders from [cad-lib-api.md](./references/cad-lib-api.md) instead of re-coding pins, dovetails, snap-fits, M2–M5 heat-set bosses, or magnet pockets.

## 2. `build123d 0.14.0` Stability Rules (Anti-Kernel-Crash)

- **Prefer Builder Mode (`with bd.BuildPart() as bp:`):** Keep sketches, extrusions, and booleans readable and scoped.
- **Boolean Overshoot (`+0.5 mm`):** Extend subtractive pockets, holes, and slots `0.5 mm` past outer faces to eliminate coplanar OCCT face artifacts. All `harness.cad_lib` subtractive cutters (`alignment_socket`, `heat_set_insert_pocket`, `magnet_pocket_press_fit`) place their mouth at `Z = 0.0` with `+0.5 mm` top overshoot so you place them with `Pos(x, y, face_z) * cutter`.
- **Fillets & Chamfers Strictly Last:** Apply `bd.fillet()` and `bd.chamfer()` ONLY after all major boolean unions and subtractions succeed.
  - Use **`45°` bottom chamfers** (`apply_bottom_chamfer(part, chamfer_mm=0.4)`) on bed-contact edges — NEVER bottom fillets (bottom fillets create shallow `< 30°` overhangs that curl off Textured PEI!).
  - Keep fillet radius strictly `< 0.45 * min_adjacent_thickness` so OCCT `StdFail_NotDone` never triggers.
- **Wall & Feature Guards:** Target `≥ 1.2 mm` walls for PLA (`≥ 1.6 mm` for PETG-CF). Never emit `< 0.45 mm` slivers or raised tiny text strokes (use `0.35 mm` deep debossed markings or tactile bars instead).
- **Avoid Brittle Selector Chains:** Filter edges/faces with explicit geometric predicates (`lambda e: abs(e.center().Z - top_z) < 0.05` or `bd.Axis.Z`) instead of fragile chained index guesses.

## 3. Risk-First 10-Minute Fit-Test Coupons

Before printing a multi-hour part with a tight mechanical fit (USB-C slot, magnet pocket, snap-fit, screw boss, shaft bore):

1. Offer a **10-minute cropped Fit-Test Coupon** via `build_fit_test_coupon(part, crop_bbox_mm, *, pad_mm=0.0, seat_on_bed=True, center_xy=True)` (crops only the mating zone into a compact bed-flat test block) or `preset="p2s_calibration_coupon"` (`build_p2s_calibration_coupon`) for Day-1 machine baseline calibration (`Ø4/6/8 mm` holes, `0.10..0.30 mm` clearance steps, `0.8/1.2/1.6 mm` walls).
2. Run full Tier 1/2 QA on the coupon just like any iteration.

## 4. Build, Export & Deterministic Verification Loop

1. Verify target iteration is unlocked (never edit a `LOCKED` `vNNN`; allocate a fresh iteration if locked).
2. Call MCP `build_cad_iteration(project_id, script_code=..., material=..., parameters=..., summary=...)`:
   - Runs `model.py` in an isolated Python 3.12 subprocess.
   - Exports `model.step`, `model.stl`, `model.3mf` (Bambu AMS slot metadata + `0.015 mm` deflection), and `preview.glb` (Y-up meters + `asset.extras.brep_faces`).
3. Immediately run `run_geometry_qa(project_id, iteration)` (Tier 1: `BRepCheck_Analyzer`, watertightness, Z-slice `shapely` walls, bed-aware overhangs, cutter zone `18 × 28 mm`, stability CoM).
4. Once Tier 1 is green (`ok=true`), run `run_slicer_qa(project_id, iteration)` (Tier 2) and `generate_render_pack(project_id, iteration)` (4 PNG sheets).
5. Hand off to clean read-only `critic-reviewer`; never self-grade `log_critic_review`.

## Verification Checklist

- [ ] `model.py` uses `harness.cad_lib` clearances (`xy_hole_compensation_mm = 0.0`), applies chamfers/fillets last, and rests at `Z_min = 0.0`.
- [ ] `qa-geometry.json` has `ok: true` with zero thin-wall `< 0.45 mm` fails and zero cutter-zone violations.
- [ ] `preview.glb` and all 4 render PNG sheets exist in `iterations/vNNN/`.
