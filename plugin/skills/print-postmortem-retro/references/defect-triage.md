# Physical & Telemetry Defect Triage (`_DEFECT_TO_CAL_RULE` Canonical Map)

Every standard tag below matches `src/harness/memory/retro_harvest.py` (`_DEFECT_TO_CAL_RULE`) 1:1 so P5 watchdog logs, Tier 3 critic reviews, and P6 postmortems reinforce the exact `[CAL-NN]` rules in `workshop/printer-profile.md`.

| Observed Physical / Telemetry Defect | Canonical Tag | `[CAL-NN]` Rule | Remedy (`v+1` vs Workshop) |
| :--- | :--- | :---: | :--- |
| Holes/sockets bind or pin will not seat | `fit_too_tight` | `[CAL-04]` | Verify single-source CAD clearances (`dfam-bambu-p2s`); run `harness memory retro` (auto-clamped by `retro_harvest.py` for `printer-calibration.json`) or loosen fit class in `v+1` |
| Parts rattle or slip out | `fit_too_loose` | `[CAL-04]` | Run `harness memory retro` to tighten CAD clearance or add positive mechanical retention/ribs in `v+1` |
| Flared bottom rim jamming fit | `elephants_foot` | `[CAL-04]` | Apply `45°` bottom chamfer (`apply_bottom_chamfer(..., chamfer_mm=0.4)`) and verify `elefant_foot_compensation_mm` in `printer-calibration.json` |
| Drooping undersides or curled curves | `overhang_droop` | `[CAL-05]` | Replace bottom fillets with `45°` chamfers, re-orient part, or add `45°` teardrop/roof geometry |
| Weak, missing, or razor-thin walls | `thin_wall` | `[CAL-05]` | Thicken walls to calibrated material target in `printer-calibration.json` (`v+1`) |
| Nozzle scrape or infill chatter | `infill_strike` | `[CAL-05]` | Enforce **Gyroid** infill (never Grid at CoreXY speeds) |
| Excessive multi-color purge pile | `flush_waste` | `[CAL-06]` | Split by color with `alignment_pin` / `alignment_socket` or orient color bands along Z |
| Split/delamination between colored layers | `material_delamination` | `[CAL-06]` | Never fuse PLA Basic + PETG-CF monolithically; separate into mechanically keyed parts |
| Stringing or wisps on print | `stringing` | `[CAL-07]` | Dry filament per `printer-calibration.json` (enforce `> 48 °C` PLA-melt interlock before PETG-CF drying) |
| Rough matte surface, popping, moisture blobs | `wet_filament` | `[CAL-07]` | Dry PETG-CF per calibrated recipe after physically removing all PLA spools from AMS 2 Pro |
| Nozzle jam or under-extrusion | `nozzle_clog` | `[CAL-07]` | Dry CF, avoid PLA ↔ PETG-CF temp transitions, inspect PTFE tubes; consider `0.6 mm` hardened nozzle if CF > 20% |
| Molten blob clumping on nozzle tip | `nozzle_clumping` | `[CAL-07]` | Pause/inspect first layer and hotend sock, dry filament, clean nozzle before restarting |
| AMS spool bind or feed resistance | `ams_tangle` | `[CAL-07]` | Reseat/untangle spool, inspect AMS PTFE path and spool rim integrity |
| General first-layer detachment | `bed_adhesion` | `[CAL-08]` | Wash Textured PEI with warm water + plain dish soap; add outer brim or widen footprint |
| Corner lift or curling off bed | `warping` | `[CAL-08]` | Clean Textured PEI, keep chamber draft-free, add brim or bottom chamfer in `v+1` |
| Edge lifting during early layers | `first_layer_lift` | `[CAL-08]` | Wash Textured PEI with dish soap (skin oils are #1 cause); verify bed seating `Z_min = 0.0` |
| Mid-air extrusion / spaghetti failure | `spaghetti` | `[CAL-08]` | Verify bed adhesion, floating islands, and support stability; inspect P5 `snapshots/` |
| Build plate localization marker error | `build_plate_marker` | `[CAL-08]` | Confirm Textured PEI plate alignment, cleanliness, and chamber lighting |
| Degraded or dark RTSPS / AI camera view | `camera_degraded` | `[CAL-09]` | Check LAN Liveview RTSPS port `322`, turn chamber light ON, set NPU AI sensitivity *Low* for black PETG-CF |
| Nozzle/bed/chamber thermal anomaly or odor | `thermal_anomaly` | `[CAL-10]` | Inspect HMS thermal alert, verify HEPA H13 + carbon purifier and window micro-ventilation, let PETG-CF cool `< 35 °C` |
