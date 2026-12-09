# Physical Print Defect Triage & `[CAL-NN]` Mapping

| Observed Physical Defect | Standard Tag | Primary Cause Check | Remedy (`v+1` vs Workshop) |
| :--- | :--- | :--- | :--- |
| Holes / sockets bind or pin won't seat | `fit_too_tight` | Hole shrinkage on `0.4 mm` nozzle or aggressive `press` fit | Check `xy_hole_compensation_mm == 0.0`; run `harness memory retro` to step CAD clearance `+0.03 mm` in `printer-calibration.json` (`[CAL-04]`) or switch `press -> snug` in `v+1` |
| Parts rattle or slip out | `fit_too_loose` | Excessive clearance or chamfered engagement too short | Step CAD clearance `-0.03 mm` via retro (`[CAL-04]`) or add retention lip/ribs in `v+1` |
| Flared bottom rim jamming fit | `elephants_foot` | First-layer squish on Textured PEI | Add/verify `0.4 mm` 45° bottom chamfer (`apply_bottom_chamfer`) and check `elefant_foot_compensation_mm = 0.15 mm` (`[CAL-04]`, `[CAL-10]`) |
| Corner lift / bed detachment | `first_layer_lift` / `warping` | Skin oils on Textured PEI or small footprint (`< 400 mm²`) | Wash Textured PEI with warm water + plain dish soap (`[CAL-08]`); enable outer brim or widen base in `v+1` |
| Stringing, blobs, rough matte surface on PETG-CF | `wet_filament` / `stringing` | Moisture in PETG-CF | Dry PETG-CF at **`65 °C / 8–12 h`** in AMS 2 Pro **after physically removing all 3 PLA spools** (`[CAL-01]`, `[CAL-07]`) |
| Drooping undersides / curled curves | `overhang_droop` | Overhang `> 45°` (PLA) / `> 40°` (PETG-CF) or bottom fillet | Replace bottom fillets with `45°` chamfers, re-orient part, or split into two flat-printed halves (`[CAL-05]`, `[CAL-10]`) |
| Nozzle scrape / infill chatter | `infill_strike` | Crossing Grid infill at CoreXY speeds | Enforce **Gyroid** `15–25%` infill (`[CAL-05]`) |
| Split/delamination between colored layers | `material_delamination` | Accidental PLA + PETG-CF bonding or cold layer | Hard-ban monolithic PLA + PETG-CF mixing; split into keyed mechanical parts (`[CAL-06]`) |
| Huge purge poop pile (`> 25%` waste) | `flush_waste` | Multi-color swaps across many Z layers | Split by color with `alignment_pin` / `alignment_socket` or orient color bands along Z (`[CAL-06]`) |
| Nozzle jam / under-extrusion on PETG-CF | `nozzle_clog` | Wet CF, PLA↔PETG-CF temp transition, or PTFE wear | Dry PETG-CF `65 °C`, inspect PTFE tubes, avoid PLA/CF swaps; consider 0.6 mm hardened hotend if CF > 20% (`[CAL-07]`) |
