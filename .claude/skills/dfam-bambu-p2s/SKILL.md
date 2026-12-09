---
name: dfam-bambu-p2s
description: >-
  Use when designing for printability, slicing, staging prints, or staging AMS
  drying on Bambu Lab P2S Combo (EU) + AMS 2 Pro (0.4 mm hardened nozzle,
  Textured PEI, PLA Basic / PETG-CF, 15 m2 home office air safety).
---

# DfAM & Physical Safety for Bambu Lab P2S Combo (EU) + AMS 2 Pro

Source of numerical truth: `workshop/printer-calibration.json`, `workshop/printer-profile.md`, and `workshop/maker.md`. See hardware details in [p2s-hardware-specs.md](./references/p2s-hardware-specs.md).

## 1. Build Envelope & Nozzle Constraints (0.4 mm Hardened Steel)

- **Hard volume limit:** `256 × 256 × 256 mm` (hard-fail above `256 mm` on any axis).
- **Safe AMS envelope:** keep multi-color/AMS builds within **`≤ 245 × 245 × 250 mm`**.
- **Filament-cutter keep-out zone:** never place geometry inside the front-left **`18 × 28 mm`** zone (`x <= 18 && y <= 28`).
- **Single-source clearances (`[CAL-04]`):** keep slicer **`xy_hole_compensation_mm = 0.0`** and `xy_contour_compensation_mm = 0.0` (all clearances live in CAD via `harness.cad_lib.profiles.get_clearance()`). Slicer `elefant_foot_compensation_mm = 0.15 mm`:
  - **PLA Basic** (Slots 1–3: Yellow, White, Red): `press 0.12 mm` / `snug 0.18 mm` / `sliding 0.28 mm` per side.
  - **PETG-CF** (Slot 4: Black): `press 0.15 mm` / `snug 0.20 mm` / `sliding 0.30 mm` per side.

## 2. Geometry & Slicing Thresholds (Tier 1 & Tier 2 QA)

| Parameter | Bambu PLA Basic | Bambu PETG-CF | Enforcement |
| :--- | :---: | :---: | :--- |
| Wall thickness (Z-slice `shapely`) | Target `≥ 1.2 mm` (3 walls) | Target `≥ 1.6 mm` (4 walls) | `< 0.45 mm` FAIL, `< 0.84 mm` WARN |
| Overhangs (excluding bed `Z ≤ 0.15 mm`) | `≤ 45°` safe / `45–55°` warn / `> 55°` high-risk | `≤ 40°` safe / `40–50°` warn / `> 50°` high-risk | Prefer 45° chamfers / orientation changes |
| Unsupported bridges | `≤ 25 mm` | `≤ 20 mm` | Split or support beyond limit |
| Infill pattern & density | **Gyroid** `15–25%` | **Gyroid** `15–25%` | **Never Grid** (nozzle strikes at CoreXY speeds) |
| Bottom bed edges | `45°` chamfer (`0.4 mm`) | `45°` chamfer (`0.4 mm`) | Avoid bottom fillets (curl off Textured PEI) |
| Nozzle / Bed temp baseline | `220 °C` / `55 °C` | `260 °C` / `70 °C` | `0.4 mm` hardened steel (`0.2 mm` / HF forbidden for CF) |

- **Headless Slicing Rule (`[CAL-09]`):** Never pass raw `.step` directly to Bambu Studio CLI (`calc_exclude_triangles` crash). Always inject high-res `.3mf`/`.stl` (`0.015 mm` deflection) into `workshop/p2s_base_template.3mf` via `run_slicer_qa`.

## 3. Material Mixing & AMS 2 Pro Drying Interlocks

1. **Monolithic PLA + PETG-CF Hard-Fail (`[CAL-06]`):** Never fuse PLA Basic and PETG-CF in one monolithic body (zero chemical bond, carbon bleed into light PLA, 600–800 mm³ purge, 260 °C ↔ 220 °C clog risk). Keep cross-material support interfaces OFF by default; use snapped/pinned separate parts instead.
2. **AMS Flush Waste Guard:** Warn whenever **`flush_g / total_g > 25%`** (`flush_multiplier = 0.75`). Recommend Z-band color changes or split-by-color keyed assemblies with `alignment_pin` / `alignment_socket`.
3. **CRITICAL — AMS 2 Pro `> 48 °C` PLA-Melt Hard Interlock (`[CAL-01]`):**
   - All 4 AMS 2 Pro slots share **one heated chamber**. PLA Basic softens at **`57 °C`** (Vicat), while PETG-CF requires mandatory drying at **`65 °C / 8–12 h`** (extend to 10–12 h if room `< 24 °C`).
   - **Hard block any drying `> 48 °C`** if ANY slot holds PLA/TPU or unknown material, OR without explicit human confirmation in `3D Studio` that all 3 PLA spools were physically removed into sealed bags with silica gel.
4. **Power & Active-Print Drying Limit (`[CAL-02]`):** `has_external_24v_adapter = false` out of the box — drying runs **ONLY while P2S is IDLE/FINISH**, and `rotate_tray` is forbidden during active printing.

## 4. 15 m² Home Office Air Quality & Carbon-Fiber Hygiene

- **Default to PLA Basic** unless heat resistance or stiffness explicitly requires PETG-CF.
- Keep the **HEPA H13 + granular activated carbon** purifier running beside P2S and enable P2S **"Purify Air at the End of Printing"**.
- **Crack the window for micro-ventilation** on every PETG-CF print and any PLA print `> 2 hours` (P2S Cold-Air Intake leaks some displaced air past the internal filter).
- **PETG-CF Handling:** **NEVER dry-sand PETG-CF indoors** — wet-sand outdoors or over water only; wear nitrile gloves when snapping off sharp CF supports; wash hands after handling; no untreated food contact.
- **Textured PEI Plate (`[CAL-08]`):** Wash with warm water and plain dish soap to remove skin oils. Let PETG-CF cool **`< 35 °C`** before flexing off.

## 5. Stage-Only Pre-Flight Protocol (Zero Agent Self-Approval)

1. Verify `qa-geometry.json` (`ok=true`), `qa-slice.json` (`ok=true`), and `review.json` (`PASS`) all match `plate.gcode.3mf` SHA-256.
2. Call stage-only MCP `stage_print_job` (or `stage_ams_dry`), then call `open_studio` so the **human** completes the live bed-clear / plate / ventilation checklist and clicks Print or Dry (`app_start_print` / `app_start_ams_drying` are `visibility: ["app"]`).
3. Never call raw MQTT (`:8883`) or FTPS (`:990`) commands from the shell.

## Verification Checklist

- [ ] `qa-geometry.json` passes walls, overhangs, cutter zone `18 × 28 mm`, and material compatibility.
- [ ] `qa-slice.json` has zero floating-region warnings and flush waste `≤ 25%` (or user accepted the trade-off).
- [ ] Pre-Flight ticket staged via `stage_print_job` / `stage_ams_dry` and handed off to `3D Studio` for human launch.
