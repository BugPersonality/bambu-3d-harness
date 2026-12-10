# Harness Evolution Log (SIM)

> Structured changelog of architectural rules, workshop policies, and safety invariants. Entries use monotonic IDs `[EV-NN]` and record rationale and retirement conditions.

## [EV-01] 2026-12-09 — Initialize Antigravity-First `3d-harness` Foundation (Stage M0)
- **Context:** Greenfield setup for personal agentic 3D CAD & printing on macOS Apple Silicon targeting **Bambu Lab P2S Combo (EU) + AMS 2 Pro** (3× PLA Basic + 1× PETG-CF) in a 15 m² home office.
- **Decisions Locked:**
  1. **Python 3.12 via `uv`:** `.python-version = 3.12` and `requires-python = ">=3.12,<3.14"` to guarantee native `arm64` wheels (`build123d==0.14.0`, `cadquery-ocp-novtk==8.0.1.1.0`, `manifold3d==3.5.5`, `trimesh==5.2.2`, `shapely==2.2.0`, `lib3mf==2.5.0`) and never invoke system Homebrew Python 3.15.2.
  2. **MCP App Safety Boundary:** Pinned `mcp>=1.20.0,<2.0.0` (`mcp==1.30.0`) to preserve `FastMCP` native `_meta` (`visibility: ["app"]`, `aux_pane`/`global` entrypoints), `structuredContent`, and `text/html;profile=mcp-app` resource metadata.
  3. **Frozen Cross-Stage Contracts (`src/harness/contracts.py` & `config.py`):** Strict `extra="forbid"` Pydantic v2 schemas for project state, calibration, GLB `brep_faces`, Tier 1/2/3 QA & SHA-256 proofs, 3D feedback pins, circuit breakers, Pre-Flight print tickets, and the hard `>48 °C` AMS 2 Pro PLA-melt drying interlock.
  4. **Single-Source Tolerance Policy:** Slicer `xy_hole_compensation_mm = 0.0` with per-side CAD clearances in `workshop/printer-calibration.json` (to be refined on Day 1 via the 10-minute P2S calibration coupon).
- **Retire / Revisit When:** Day-1 physical P2S calibration coupon measurements arrive (updates `printer-calibration.json` and `[CAL-04]`) or when migrating MCP server from `mcp 1.x` (`FastMCP`) to `mcp 2.x` (`MCPServer`).

## [EV-02] 2026-12-10 — Pre-Production Hardening, P2S Protocol/Slicer Alignment & Structural/Library Upgrade
- **Context:** Offline pre-production hardening sprint (Stages 0.0, P0, and P1) preparing `3d-harness` for Day-1 live P2S + AMS 2 Pro bring-up across Antigravity, Codex App, and Codex CLI.
- **Decisions Locked:**
  1. **Live P2S Protocol & Cross-Host Touch ID Boundary (P0):** Eliminated FTPS `conn.unwrap()` stalls, implemented positional MQTT `ams_mapping` (`-1` unused slots, `(ams_id*4)+tray_id`) and `IDLE` `plate_type` handling, fixed RTSPS `:322` `ffmpeg` `ffconcat` option ordering, defaulted `PrintWatchdog` to `advisory-only`, and enforced zero-self-approval via MCP UI capability gating + `ui_session_token` (Antigravity) and loopback `StandaloneHttpTransport` + macOS Touch ID (`LocalAuthentication`) for Codex App/CLI.
  2. **Indexed BBL P2S Slicing, MD5 & OS Sandbox Hardening (P1):** Extracted `bambu_profiles.py` indexing all BBL JSONs by `"name"`, added `fit_coupon_rd` preset and strict `;======== P2S start gcode` + `plate_1.gcode.md5` checks, locked Tier 3 critic verification (`--role builder|critic`, auto-lock on `stage_print_job`, UI-only `T1_express` waiver), made `PreToolUse` fail-closed with OS `0444`/`0555` lock permissions, and sandboxed CAD/TopOpt workers under macOS `/usr/bin/sandbox-exec` + `rlimit` + 4 GiB RSS watchdog.
  3. **Orthotropic Structural Mechanics & Searchable `cad_lib` (P1):** Added P2S bed purge/wrapping exclude zones (`12 mm` front, `[153,235]..[216,256]` rear-right) and toolhead clearances (`72/32.5/36.5/141.5 mm`), conservative Z-interlayer allowables (`PLA 14 MPa`, `PETG-CF 11 MPa`), `cad_lib.mechanics` + Tier 1 fragile-protrusion detector, bilingual RU+EN FTS5 component catalog (`fasteners`, `hinges`, `brackets`), portable client configs, GitHub Actions CI, and `MIT` `LICENSE`.
- **Retire / Revisit When:** First 5 live P2S + AMS 2 Pro prints and Day-1 calibration coupon (PA/flow/clearance) complete; revisit `PrintWatchdog` `advisory_only` default and replace baseline `mechanics` / `pressure_advance_k` / `flow_ratio` values with measured P2S data.
