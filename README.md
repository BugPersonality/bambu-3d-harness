# `bambu-3d-harness`

Antigravity-first agentic **3D CAD, deterministic DfAM QA, embedded 3D Studio MCP App, and physical safety harness** for **Bambu Lab** printers (tuned out of the box for **Bambu Lab P2S Combo (EU) + AMS 2 Pro**, compatible with the Bambu Lab `256³ mm` CoreXY / LAN MQTT+FTPS / Bambu Studio ecosystem).

Full parity across **Antigravity** (primary cockpit + embedded MCP App plugin), **Claude Code** (`.claude/`, `CLAUDE.md`, `.mcp.json`), and **Codex** (`.agents/`, `.codex/config.toml`).

---

## Core Architecture

```text
Chat / Agent Loop (Antigravity / Claude Code / Codex)
  ├─ Layer 1 Kernel & Skills   AGENTS.md + 6 modular skills + 4 roles (research, architect, cad, critic)
  ├─ Track A Parametric CAD    build123d 0.14 + harness.cad_lib + native C++ OCCT -> glTF 2.0 (brep_faces)
  ├─ 3-Tier Verification
  │   ├─ Tier 1 Geometry QA    BRepCheck + manifold3d + layered Z-slice shapely (walls, islands, bridges, overhangs, CoM)
  │   ├─ Tier 2 Slicer QA      Bambu Studio headless CLI + .gcode.3mf parser (flush %, M620 swaps, CAL checks)
  │   └─ Tier 3 Visual Critic  4-sheet diagnostic Render Pack + clean-context CADCodeVerify VQA + fail-closed log_review
  ├─ Embedded 3D Studio App    Single-file React 19 + R3F v9 MCP App (< 2 MiB, 0 external CDN requests)
  └─ Hardware Safety Boundary  Human-only MCP visibility:["app"] actuation + SHA-256 plate binding + >48°C AMS PLA-melt interlock
```

### Physical Safety & Verification Invariants

1. **Zero Agent Self-Approval of Physical Hardware:** `app_start_print` and `app_start_ams_drying` are declared with `_meta.ui.visibility = ["app"]` — completely invisible to the LLM and callable only by the human operator inside **3D Studio**.
2. **Defense-in-Depth Isolation:**
   - `build_cad_iteration` validates scripts with a fail-closed AST allowlist and runs inside a subprocess with `sys.addaudithook` blocking outbound sockets, subprocesses, and writes outside the active iteration folder.
   - `plugin/hooks/pre_tool_guard.py` (`PreToolUse`) blocks edits inside `LOCKED` iterations and direct MQTT `:8883` / FTPS `:990` shell bypasses.
   - P2S LAN credentials are stored strictly in **macOS Keychain** (`keyring`), never in project files.
3. **Bambu Lab P2S + AMS 2 Pro Hardware Guards:**
   - **AMS 2 Pro `> 48 °C` PLA-Melt Hard Interlock:** Hard-blocks drying above `48 °C` whenever PLA/PLA+/TPU/unknown spools are present or physical PLA removal has not been explicitly confirmed; blocks drying during active printing without an external 24V/4A adapter.
   - **SHA-256 Print Binding:** `app_start_print` verifies the exact SHA-256 hash of `plate.gcode.3mf` against the staged ticket (1-byte tamper = hard reject) plus a 4-box physical Pre-Flight checklist.
   - **Single-Source Clearances:** Enforces slicer `xy_hole_compensation = 0.0` (preventing double compensation), CAD per-side clearances (`workshop/printer-calibration.json`), `18 × 28 mm` front-left cutter keep-out zone, `Gyroid` infill, and monolithic `PLA + PETG-CF` hard-fail.

### Embedded `3D Studio` MCP App (`studio/`)

Single-file self-contained HTML bundle (`vite-plugin-singlefile`, **~1.79 MiB**, zero external CDN calls):
- Virtual **Bambu Lab P2S** build plate (`256 × 256 × 256 mm`), `18 × 28 mm` red hatched cutter exclusion zone, safe AMS envelope (`245 × 245 × 250 mm`), realistic PLA/PETG-CF material presets, and real-world scale props (€1 coin, credit card, AA battery).
- **Bed-Aware Overhang Heatmap** custom GLSL shader (`Z <= 0.15 mm` emerald bed contact, PLA `45°/55°`, PETG-CF `40°/50°`).
- **Solid Section Planes (X/Y/Z)** via custom two-pass stencil cap, **3D Caliper** (`three-mesh-bvh`), **B-Rep face highlighting** (`brep_faces`), **Synchronized Diff** (`v(n-1) ↔ v(n)`), **G-code Layer Scrubber** (`.gcode.3mf` + Bambu `M620 → T<n>` normalizer), and **AR Quick Look `.usdz`** export.
- **HITL Panels:** Decision Cards (`[Focus]` / `[Override]`), **3D Spatial Pin Annotations** (`Shift+Click` → CAD mm + normal + `brep_face_index` + canvas PNG), **Pre-Flight Safety Gate**, and **AMS 2 Pro Drying Card**.

---

## Quick Start (macOS / Apple Silicon)

### Prerequisites
- Python **3.12** managed via [`uv`](https://docs.astral.sh/uv/)
- Node.js 22+ & `pnpm`
- Optional for local Tier 2 headless slicing: `brew install --cask bambu-studio`

### Install & Verify

```bash
git clone https://github.com/BugPersonality/bambu-3d-harness.git
cd bambu-3d-harness

# 1. Python 3.12 environment
make sync

# 2. Build 3D Studio single-file bundle (< 8 MiB)
pnpm --dir studio install
pnpm --dir studio build

# 3. Sync cross-agent adapters (.agents / .claude / .codex / plugin) and run all gates
make sync-adapters
make check
```

### Install Antigravity Plugin

> **Note:** Update the local `uv` and repository paths in `.mcp.json` and `plugin/hooks.json` to match your machine before running `make install-plugin`, then run:

```bash
make install-plugin
```

This installs the plugin bundle into `~/.gemini/config/plugins/3d-harness/` (automatically discovered by Antigravity without touching `~/.gemini/config/config.json`).

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `src/harness/contracts.py`, `config.py` | Frozen Pydantic v2 schemas and P2S hardware constants |
| `src/harness/cad_lib/`, `library/` | Parametric `build123d 0.14` primitives, joints, CNC Kitchen inserts, magnets, calibration coupons, native OCCT→glTF 2.0 (`brep_faces`) |
| `src/harness/validators/` | Tier 1 `geometry_qa.py`, Tier 2 `slicer_qa.py`, and `instruction_qa.py` |
| `src/harness/guards/` | `lock_guard.py`, fail-closed `review_guard.py`, `circuit_breaker.py`, `print_guard.py` |
| `src/harness/memory/` | 0-token `design_compile.py`, SQLite `FTS5` `fts_search.py`, P6 `retro_harvest.py` |
| `src/harness/printer/` | `MacOSKeychainStore`, `BambuP2SLanAdapter` (MQTT `:8883` + Implicit FTPS `:990` + RTSPS `:322`), `MockP2SAdapter` |
| `src/harness/mcp_server.py`, `asset_server.py`, `render/` | Unified MCP server (`14` model + `8` app-only tools), loopback `127.0.0.1` asset server, 4-sheet diagnostic Render Pack |
| `studio/` | Embedded Antigravity MCP App (`3D Studio`) |
| `workshop/` | Operator profile, ACE printer playbook (`printer-profile.md`), machine calibration (`printer-calibration.json`), evolution log |
| `.agents/`, `.claude/`, `.codex/`, `plugin/` | Synchronized skills, subagent roles, `AGENTS.md`, `PreToolUse` safety hook, and Antigravity plugin bundle |
| `docs/stage-notes/` | Stage-by-stage technical research notes (`m0`–`m5`) |
| `tests/` | Unit, adversarial security, MCP wire-level, Render Pack, instruction parity, and full 11-step Playwright E2E lifecycle suite (`117` tests) |
