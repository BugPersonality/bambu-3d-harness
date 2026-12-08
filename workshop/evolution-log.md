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
