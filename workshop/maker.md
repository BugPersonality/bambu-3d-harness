# Maker Profile & Home Workshop Policy

## Operator & Cockpit
- **Platform:** macOS on Apple M5 Pro (24 GB unified RAM), supported cockpits **Antigravity** (chat + embedded 3D Studio MCP App), **Codex App**, and **Codex CLI** (plus Claude Code parity), with native macOS **Touch ID / LocalAuthentication** hardware barrier on standalone `3D Studio` and CLI print execution.
- **3D Experience:** Software developer starting out in 3D/CAD. Prefer plain-language explanations, `A / B` trade-off forks, real-world scale props (€1 coin, credit card, AA battery), and 10-minute **Fit-Test Coupons** before multi-hour prints with tight fits.
- **Workflow Preference:** Use `T1_express` (fast 2–4 min CAD → QA → slice loop) for everyday functional parts; reserve `T2_studio` (2D concepts, multi-part reviews) for organic/decorative or complex assemblies.

## Hardware & Loaded Spools
- **Printer:** Bambu Lab P2S Combo (EU) + **AMS 2 Pro**, 0.4 mm hardened steel quick-swap nozzle, Textured PEI Plate, 256 × 256 × 256 mm build volume.
- **AMS Spools (4-slot default):**
  1. Slot 1 — Bambu PLA Basic (Yellow)
  2. Slot 2 — Bambu PLA Basic (White)
  3. Slot 3 — Bambu PLA Basic (Red)
  4. Slot 4 — Bambu PETG-CF (Black)
- **Rollout Mode:** Phase 0 starts in Cloud Mode (local Bambu Studio CLI slicing + 1-click GUI open); Phase 1 switches to official LAN-Only + Developer Mode + LAN Liveview.

## 15 m² Home Office Air Quality & Material Safety
- **Material Default:** Always default to **PLA Basic** unless strength, heat resistance, or matte-carbon stiffness explicitly requires **PETG-CF**.
- **Ventilation Protocol:**
  - Room is a ~15 m² study near a window with a **HEPA H13 + granular activated carbon** air purifier placed beside the P2S.
  - Enable P2S **"Purify Air at the End of Printing"**; note that P2S Cold-Air Intake leaks some displaced air past the internal carbon filter.
  - Crack the window for micro-ventilation on **every PETG-CF print** and any **PLA print > 2 hours**.
  - Planned high-ROI upgrade: official Bambu P2S External Exhaust Fan Kit + 100 mm window duct.
- **Carbon-Fiber (PETG-CF) Safety:**
  - **NEVER dry-sand PETG-CF indoors** — wet-sand outdoors or over water only.
  - Wear nitrile gloves when removing sharp PETG-CF supports and wash hands after handling.
  - Do not use untreated PETG-CF for food contact or prolonged skin friction.

## Physical Safety Boundaries
- Never bypass Pre-Flight human confirmation in 3D Studio (`app_start_print` and `app_start_ams_drying` are human-only).
- Never dry AMS 2 Pro above **48 °C** while any PLA spool remains inside the shared chamber.
