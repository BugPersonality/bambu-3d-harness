# `harness.cad_lib` Verified API Reference

All modules live under `src/harness/cad_lib/` and load calibrated P2S values from `workshop/printer-calibration.json`.

## 1. Calibration & Profiles (`harness.cad_lib.profiles`)
- `load_calibration_profile() -> CalibrationProfile`
- `get_clearance(material="pla_basic", fit="snug", *, profile=None) -> float` — returns per-side mm clearance (`pla_basic`: `press=0.12`, `snug=0.18`, `sliding=0.28`; `petg_cf`: `press=0.15`, `snug=0.20`, `sliding=0.30`).
- `get_min_wall_mm(material, *, profile=None)` — target wall (`1.2 mm` PLA, `1.6 mm` PETG-CF).
- `get_overhang_thresholds(material, *, profile=None)` — `(safe_deg, warn_max_deg)` (`45/55` PLA, `40/50` PETG-CF).
- `get_bridge_limit_mm(material, *, profile=None)` — `25.0 mm` PLA, `20.0 mm` PETG-CF.
- `has_incompatible_monolithic_materials(part_materials)` — returns `True` if PLA and PETG/PETG-CF are mixed in one monolithic body.

## 2. Mechanical Joints (`harness.cad_lib.joints`)
- `alignment_pin(diameter_mm=6.0, length_mm=8.0, lead_in_chamfer_mm=0.5, bottom_chamfer_mm=0.4) -> bd.Part`
- `alignment_socket(pin_diameter_mm=6.0, depth_mm=8.5, material="pla_basic", fit="snug", lead_in_chamfer_mm=0.5, overshoot_mm=0.5, *, profile=None) -> bd.Part` *(subtractive cutter, mouth at `Z=0`)*
- `alignment_socket_diameter(pin_diameter_mm, material="pla_basic", fit="snug", *, profile=None) -> float`
- `dovetail_tenon(base_width_mm=10.0, height_mm=5.0, length_mm=15.0, angle_deg=60.0, lead_in_chamfer_mm=0.5) -> bd.Part`
- `dovetail_slot(base_width_mm=10.0, height_mm=5.0, length_mm=15.0, angle_deg=60.0, material="pla_basic", fit="snug", overshoot_mm=0.5, *, profile=None) -> bd.Part`
- `cantilever_snap_fit(length_mm=14.0, base_thickness_mm=2.0, tip_thickness_mm=1.0, width_mm=6.0, hook_overhang_mm=1.2, material="pla_basic", orientation="xy") -> SnapFitResult` — returns `.part`, `.estimated_strain_pct`, `.xy_oriented`, `.warnings` (print snap arms in XY plane for maximum layer strength!).
- `apply_bottom_chamfer(part, chamfer_mm=0.5, *, z_tol_mm=0.05) -> bd.Part` — 45° bed-edge relief against elephant's foot.

## 3. CNC Kitchen / Ruthex Heat-Set Inserts (`harness.cad_lib.inserts`)
- `get_insert_spec(size: "M2"|"M3"|"M4"|"M5", material="pla_basic") -> HeatSetInsertSpec`
  - M2: `Ø3.38` (PLA) / `Ø3.42` (PETG-CF), wall `≥ 1.5 / 1.6 mm`
  - M3: `Ø4.22` (PLA) / `Ø4.28` (PETG-CF), wall `≥ 1.8 / 2.0 mm`
  - M4: `Ø5.82` (PLA) / `Ø5.88` (PETG-CF), wall `≥ 2.0 / 2.2 mm`
  - M5: `Ø6.62` (PLA) / `Ø6.68` (PETG-CF), wall `≥ 2.2 / 2.4 mm`
- `heat_set_insert_pocket(size="M3", material="pla_basic", *, depth_mm=None, lead_in_chamfer_mm=0.4, overshoot_mm=0.5) -> bd.Part` *(subtractive cutter, mouth at `Z=0`)*
- `heat_set_insert_boss(size="M3", material="pla_basic", *, outer_diameter_mm=None, height_mm=None, bottom_floor_mm=2.0, lead_in_chamfer_mm=0.4) -> bd.Part` *(positive cylindrical boss enforcing min radial wall)*

## 4. Neodymium Magnet Pockets (`harness.cad_lib.magnets`)
- `magnet_pocket_press_fit(diameter_mm=6.0, thickness_mm=3.0, material="pla_basic", *, lead_in_chamfer_mm=0.4, depth_clearance_mm=0.15, overshoot_mm=0.5, profile=None) -> bd.Part`
- `magnet_pocket_captive(diameter_mm=6.0, thickness_mm=3.0, material="pla_basic", *, top_skin_mm=0.6, z_clearance_mm=0.25, profile=None) -> CaptiveMagnetPocket` *(for `M400 U1` pause-print embedded magnets; requires `top_skin_mm >= 0.4`)*
- `magnet_bar_pocket(length_mm, width_mm, thickness_mm, material="pla_basic", fit="press", *, corner_fillet_mm=0.4, depth_clearance_mm=0.15, overshoot_mm=0.5, profile=None) -> bd.Part`

## 5. Calibration & Fit-Test Coupons (`harness.cad_lib.coupons`)
- `build_p2s_calibration_coupon(material="pla_basic", *, include_pin=True, engrave_labels=True) -> bd.Compound | bd.Part` (`78 × 46 × 4.5 mm`, ~10 min print)
- `build_fit_test_coupon(part, crop_bbox_mm, *, pad_mm=0.0, seat_on_bed=True, center_xy=True) -> bd.Part | bd.Compound` — intersects `part` with `(xmin, ymin, zmin, xmax, ymax, zmax)` into a standalone bed-flat coupon.

## 6. Deterministic Artifact Export (`harness.cad_lib.export`)
- `export_iteration_artifacts(shape, out_dir, material="pla_basic", *, part_slots=None, part_materials=None, linear_deflection=0.015, angular_deflection=0.05, seat_on_bed=True, center_xy=False, profile=None) -> ExportResult`
  - Writes `model.step`, `model.stl`, `model.3mf` (Z-up mm, `0.015 mm` deflection, Bambu AMS metadata), and `preview.glb` (Y-up meters, `asset.extras.brep_faces`).
