<h1 align="center">bambu-3d-harness</h1>

<p align="center">
  <strong>AI-assisted 3D CAD, automated printability QA, and a human-gated 3D Studio for Bambu Lab printers.</strong>
</p>

<p align="center">
  <img src="docs/assets/hero.jpg" alt="Isometric workshop of tiny agents designing, inspecting, and 3D printing a bracket inside a Bambu Lab printer with AMS spools" width="420" />
</p>

## What is this?

`bambu-3d-harness` is a personal agentic workflow for turning plain-language ideas into verified, printable 3D parts. AI agents handle parametric CAD modeling, mesh checks, headless slicing, and visual inspection, while **you always stay in control of the physical printer** inside an embedded **3D Studio** viewer.

It is tuned out of the box for a **Bambu Lab P2S Combo (EU) + AMS 2 Pro** (`0.4 mm` hardened nozzle, Textured PEI plate, PLA Basic & PETG-CF) in a `15 m²` home office, and works across **Antigravity**, **Claude Code**, and **Codex** from a single shared instruction kernel.

## How it works

```mermaid
flowchart LR
    A["1. Brief"] --> B["2. CAD / Hybrid Build"]
    B --> C["3. 3-Tier QA & Visual Critic"]
    C -->|"Needs fix (max 3 loops)"| B
    C -->|"Pass"| D["4. 3D Studio Human Pre-Flight"]
    D -->|"Approved"| E["5. Print & Calibrate"]
```

1. **Brief** — Clarify fit, material, and trade-offs in plain language and scaffold a durable project folder under `projects/`.
2. **CAD / Hybrid Build** — Agents write parametric `build123d` Python parts (or hybrid organic assemblies) inside a sandboxed subprocess and export Z-up `.step`, `.3mf`, `.stl`, and an interactive `preview.glb`.
3. **3-Tier QA & Visual Critic** — Every iteration passes deterministic geometry checks (walls, islands, bridges, overhangs, center of mass), headless Bambu Studio slicer checks (flush waste, AMS swaps, clearance rules), and a clean-context **Visual Critic** inspecting a 4-sheet diagnostic Render Pack.
4. **3D Studio Human Pre-Flight** — Inspect the model on a virtual P2S build plate, place spatial feedback pins if anything needs tweaking, complete the physical safety checklist, and trigger the print or drying cycle yourself.
5. **Print & Calibrate** — After printing, feed back photos and caliper measurements to separate one-off geometry fixes from durable printer calibration updates in `workshop/`.

## Core ideas & why it's safe

- **Zero agent self-approval of physical hardware** — `app_start_print` and `app_start_ams_drying` are strictly app-only MCP tools (`visibility: ["app"]`), invisible to the LLM. Only the human operator can start a print or drying cycle from **3D Studio**, backed by SHA-256 plate verification and a physical Pre-Flight checklist.
- **3-tier verification with a circuit breaker** — Geometry QA, headless slicer QA, and a read-only visual critic with zero builder excuses run before anything reaches the printer. Autonomous fix loops stop after `3` attempts (or oscillation) and escalate to you with clear `A / B` choices.
- **Hardware & 15 m² home-office interlocks** — Hard-blocks AMS 2 Pro drying above `48 °C` whenever PLA/TPU spools are loaded (PLA softens at `57 °C`), enforces the `18 × 28 mm` front-left cutter keep-out zone and `245 × 245 × 250 mm` safe AMS envelope, keeps clearances single-source in CAD (`xy_hole_compensation_mm = 0.0`), rejects monolithic `PLA + PETG-CF` mixes, and encodes room air filtration / carbon-fiber safety rules.
- **Sandboxed CAD & immutable `LOCKED` iterations** — CAD scripts run through a fail-closed AST allowlist and `sys.addaudithook` subprocess blocking outbound sockets and out-of-folder writes. Once an iteration is `LOCKED`, both the CLI and a `PreToolUse` safety hook block edits to it as well as direct LAN MQTT/FTPS bypasses. Printer credentials stay strictly in **macOS Keychain**.
- **Single-file embedded 3D Studio (`studio/`)** — Bundles into one self-contained HTML MCP App with zero external CDN calls: virtual P2S bed with real-world scale props (€1 coin, credit card, AA battery), bed-aware overhang heatmap, solid X/Y/Z section planes, 3D caliper, synchronized iteration diff, G-code layer scrubber, and 3D spatial pin annotations.
- **Cross-agent parity** — One canonical `AGENTS.md` kernel, 6 modular skills, and 4 specialized roles (`research-scout`, `design-architect`, `cad-worker`, `critic-reviewer`) stay byte-synchronized across **Antigravity**, **Claude Code**, and **Codex**.

## Quickstart

### Prerequisites

- macOS (Apple Silicon) with Python **3.12** managed via [`uv`](https://docs.astral.sh/uv/)
- Node.js **22+** and `pnpm`
- Optional for local headless Tier 2 slicing: `brew install --cask bambu-studio`

### Install & verify

```bash
git clone https://github.com/BugPersonality/bambu-3d-harness.git
cd bambu-3d-harness

# 1. Install the Python 3.12 environment
make sync

# 2. Build the single-file 3D Studio MCP App
pnpm --dir studio install
pnpm --dir studio build

# 3. Run linters, type checks, tests, instruction parity, and Studio checks
make check
```

### Run with your agent or CLI

- **Antigravity plugin (includes embedded 3D Studio):** Update the local `uv` and repository paths in `.mcp.json` and `plugin/hooks.json` for your machine, then run:

  ```bash
  make install-plugin
  ```

  This syncs cross-agent adapters and installs the bundle into `~/.gemini/config/plugins/3d-harness/`.

- **MCP server (Claude Code / Codex / standalone):**

  ```bash
  uv run harness-mcp
  ```

  Serves `14` model-visible tools, `8` human-only app tools, and the `3D Studio` UI resource over `stdio`.

- **CLI helpers:**

  ```bash
  uv run harness project --help
  uv run harness memory search "<query>"
  uv run harness check-lock <path>
  ```

## Repository map

| Path | What lives here |
| :--- | :--- |
| `src/harness/` | Core engine: Pydantic contracts, sandboxed `build123d` runner, `cad_lib/`, Tier 1/2 QA validators, Render Pack generator, safety guards, 5-layer memory, P2S LAN/mock printer adapters, CLI, and unified MCP server |
| `studio/` | Embedded React 19 + React Three Fiber `3D Studio` MCP App (`vite-plugin-singlefile`) |
| `workshop/` | Durable workshop truth: operator profile (`maker.md`), ACE printer playbook (`printer-profile.md`), calibrated clearances & limits (`printer-calibration.json`), and evolution log |
| `plugin/` | Antigravity plugin bundle (`plugin.json`, `mcp_config.json`, `hooks.json`, `PreToolUse` safety guard, synced rules/skills/agents) |
| `.agents/`, `.claude/`, `.codex/` | Canonical and byte-synchronized skills, subagent roles, and agent host configs (`AGENTS.md`, `CLAUDE.md`, `.mcp.json`) |
| `docs/` | Hero artwork (`docs/assets/`) and stage-by-stage technical design notes (`docs/stage-notes/`) |
| `library/` | Workspace-level re-exports of `harness.cad_lib` primitives (clearances, joints, inserts, magnets, coupons) for project CAD scripts |
| `tests/` | Unit, security/adversarial, MCP wire-level, Render Pack, instruction parity, and Playwright 3D Studio E2E tests |
