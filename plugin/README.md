# 3D Harness — Antigravity Plugin

Personal Antigravity-first 3D CAD, DfAM QA, **3D Studio** MCP App, and **Bambu Lab P2S Combo (EU) + AMS 2 Pro** printing bundle.

## Bundled Components

- **Always-on Kernel (`rules/AGENTS.md`):** Universal project laws, P2S hardware/air-safety limits, and progressive-disclosure routing (`<= 100` lines, synced byte-exact with repository `AGENTS.md`).
- **6 Modular Skills (`skills/`):**
  1. `intake-and-routing` — P0 analog search, jargon-free intake, `Track × Ceremony Tier` routing.
  2. `parametric-cad-build123d` — Track A `build123d 0.14.0` + `harness.cad_lib` + 10-min Fit-Test Coupons.
  3. `organic-and-hybrid-3d` — EU-compliant Track B/C (`FLUX.2/Kontext` → `fal.ai` Rodin v2.5 / TRELLIS.2; no Hunyuan3D in EU; `manifold3d` + color-split pins).
  4. `dfam-bambu-p2s` — Bambu P2S + AMS 2 Pro DfAM rules, `xy_hole_compensation_mm = 0.0`, `> 48 °C` PLA-melt drying interlock, 15 m² air safety.
  5. `visual-critic-review` — Clean-context Tier 3 `CADCodeVerify` VQA, `OCCLUDED` re-render gate, Circuit Breaker.
  6. `print-postmortem-retro` — P6 caliper/photo postmortem → `v+1` or human-gated calibration & ACE playbook retro.
- **4 Canonical Subagent Roles (`agents/`):** `research-scout`, `design-architect`, `cad-worker`, `critic-reviewer`.
- **MCP Server + 3D Studio App (`mcp_config.json` → `3d-harness_harness`):** Model-visible CAD/QA/render/stage tools + human-only `visibility: ["app"]` actuation (`app_start_print`, `app_start_ams_drying`).
- **PreToolUse Safety Hook (`hooks.json` + `hooks/pre_tool_guard.py`):** Mechanically denies writes into `LOCKED` iterations, direct MQTT `:8883` / FTPS `:990` printer bypass commands, and manual edits to `~/.gemini/config/config.json`.

## Sync & Install

From `/Users/danildubov/Code/3d-harness`:

```bash
make sync-adapters
make install-plugin
make check
```
