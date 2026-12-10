# Bambu Lab P2S Combo + AMS 2 Pro — ACE Playbook

> Format: `[CAL-NN]` rules with empirical counters (`helpful`, `harmful`, `verified=YYYY-MM-DD`). Updated via `P6` Physical Retro (`retro_harvest.py`). Keep `<= 120` lines.

## Hardware Baseline
- **Printer:** Bambu Lab P2S Combo (EU), target firmware `01.03.00.00+` (Z-axis noise reduction, 1000 mm/s travel, post-print air purification, Print-While-Drying support).
- **Hotend & Plate:** 0.4 mm hardened steel quick-swap nozzle (30 s latch), PMSM DynaSense extruder (hardened gears), eddy-current flow sensor, **Textured PEI Plate**, 8 GB internal eMMC + USB (no microSD slot).
- **Camera & NPU AI:** 1080p RTSPS on port `322` (not `6000`). Local NPU spaghetti/bed AI works in LAN-Only mode when chamber light is ON.

## Calibration & Safety Rules (`[CAL-01..10]`)

- **[CAL-01] AMS 2 Pro `> 48 °C` PLA-Melt Hard Interlock** `(helpful=0 harmful=0 verified=2026-12-09)`
  All 4 AMS 2 Pro slots share one heated chamber. Bambu PLA Basic Vicat softening is **57 °C**, while PETG-CF requires **65 °C / 8–12 h**. Hard-block any drying `> 48 °C` if PLA/TPU is present or without explicit human confirmation that all PLA spools were physically removed into sealed bags with silica gel.

- **[CAL-02] AMS 2 Pro Power & Active-Print Drying Limits** `(helpful=0 harmful=0 verified=2026-12-09)`
  P2S Combo ships **without** the external 24V/4A Switching Adapter. Bus power allows drying **only while printer is IDLE/FINISH**. Block drying during `RUNNING` unless `has_external_24v_adapter=true`; never enable `rotate_tray` on an actively printing spool.

- **[CAL-03] Build Volume, AMS Safe Envelope & P2S Keep-Out Zones** `(helpful=0 harmful=0 verified=2026-12-10)`
  Hard volume limit `256 × 256 × 256 mm`; keep AMS prints inside `≤ 245 × 245 × 250 mm`. Respect P2S keep-out zones: front-left cutter **`18 × 28 mm`** (`x <= 18 && y <= 28`), front purge strip (`Y < 12 mm` bed / `Y < -116 mm` centered), and rear-right `wrapping_exclude_area` (`[153, 235]..[216, 256]` bed). Print-by-Object toolhead clearances (from P2S 0.4 profile): `72 mm` radius, `32.5 mm` height-to-rod, `36.5 mm` dist-to-rod, `141.5 mm` height-to-lid.

- **[CAL-04] Single-Source Clearances (0.4 mm Hardened Nozzle)** `(helpful=0 harmful=0 verified=2026-12-09)`
  Keep slicer `xy_hole_compensation_mm = 0.0` so CAD and slicer never double-compensate. Starting per-side CAD clearances (from `printer-calibration.json`): PLA `press 0.12 / snug 0.18 / sliding 0.28 mm`; PETG-CF `0.15 / 0.20 / 0.30 mm`; `elefant_foot_compensation_mm = 0.15 mm`. Calibrate on Day 1 with the 10-min coupon.

- **[CAL-05] Wall Thickness, Overhangs, Structural Allowables & Gyroid Infill** `(helpful=0 harmful=0 verified=2026-12-10)`
  Z-slice walls: `< 0.45 mm` FAIL, `< 0.84 mm` WARN, target `≥ 1.2 mm` (PLA, 3 walls) / `≥ 1.6 mm` (PETG-CF, 4 walls). Overhangs (excluding bed band `Z ≤ 0.15 mm`): PLA `≤ 45°` safe / `45–55°` warn / `> 55°` high-risk; PETG-CF `5°` stricter (`40° / 50°`). Conservative Z-interlayer allowable bending stress: **PLA Basic `14 MPa`**, **PETG-CF `11 MPa`** — add generous root fillets (`r ≥ 1.5–2.0 mm`) or gussets on protruding ears/tabs so sharp 90° roots (`K_t = 2.2`) do not delaminate. Default infill: **15–25% Gyroid** — **never Grid** (crossing paths cause nozzle strikes at CoreXY speeds).

- **[CAL-06] No Monolithic PLA + PETG-CF Mixing & Flush Waste Guard** `(helpful=0 harmful=0 verified=2026-12-09)`
  Hard-fail monolithic parts mixing PLA Basic and PETG-CF (zero chemical bond, carbon bleed into light PLA, 600–800 mm³ purge, 260 °C ↔ 220 °C clog risk on 0.4 mm nozzle). Keep cross-material support interfaces OFF by default. Warn whenever AMS `flush_g / total_g > 25%` (`flush_multiplier = 0.75`); prefer split-by-color keyed assemblies or Z-band color changes.

- **[CAL-07] PETG-CF Nozzle, Drying & Post-Processing Hygiene** `(helpful=0 harmful=0 verified=2026-12-09)`
  PETG-CF is approved for AMS 2 Pro and 0.4 mm hardened steel (prohibited on 0.2 mm / 0.4 mm High-Flow). Always dry PETG-CF at **65 °C for 8–12 h** (extend in rooms `< 24 °C`). Inspect PTFE tubes every 3–5 kg; upgrade to quick-swap 0.6 mm hardened hotend if PETG-CF > 20% of usage. Wet-sand CF outdoors only; wear gloves on sharp supports.

- **[CAL-08] Textured PEI Plate Hygiene & Release** `(helpful=0 harmful=0 verified=2026-12-09)`
  Wash Textured PEI with warm water and plain dish soap to remove skin oils (#1 cause of first-layer lift). Let PETG-CF cool below **35 °C** before flexing off. If Smooth PEI is ever added, glue-stick release is mandatory for PETG-CF.

- **[CAL-09] Headless Slicing & Phase 0 → Phase 1 Network Rules** `(helpful=0 harmful=0 verified=2026-12-10)`
  Never pass raw `.step` to headless Bambu Studio CLI (`calc_exclude_triangles` crash). Keep CAD/mesh artifacts XY-centered on `(0, 0)` in `[-128, +128] mm`; headless slicing automatically shifts `(+128, +128)` into Bambu's `[0, 256]` bed frame using indexed BBL P2S JSON profiles (no `p2s_base_template.3mf` required) and enforces `;======== P2S start gcode` plus `Metadata/plate_1.gcode.md5` integrity. In Phase 1 (LAN-Only + Dev Mode + LAN Liveview), probe P2S eMMC FTPS upload directory (`/` vs `/cache/` vs `/model/`) before locking URI; set NPU AI sensitivity to *Low* for black PETG-CF.

- **[CAL-10] 15 m² Air Quality & Thermal Discipline** `(helpful=0 harmful=0 verified=2026-12-09)`
  Keep HEPA H13 + granular carbon purifier running beside P2S, crack window for PETG-CF and >2 h PLA jobs, and enable post-print air purification. Prefer 45° bottom chamfers over bottom fillets to avoid curled overhangs near the heated bed.
