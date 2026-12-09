# Stage M4 — Deep Stage Research: Antigravity Plugin, Agents, Skills, Hooks & Claude/Codex Parity

> **Date:** 2026-12-09  
> **Role:** `plugin-agents-worker` (Wave 4 / Stage M4)  
> **Host:** macOS 26.6.2 (Apple M5 Pro), `uv 0.9.13` at `/Users/danildubov/.local/bin/uv`, Python `3.12.12` (`.venv`), Antigravity Language Server healthy at `http://localhost:5387/healthz`

---

## 1. Live Antigravity Plugin & Customization Specification Audit

Verified directly against Antigravity's built-in docs (`plugin/SKILL.md`, `agy-customizations/docs/{plugins,hooks,skills,mcp_servers,rules,json_configs}.md`, `mcp-app-development/SKILL.md`, `migrate-agent-settings/SKILL.md`) and live Language Server `GetAllPlugins` (piped through `jq`):

### 1.1 Pre-Install Inventory Check (`GetAllPlugins` via `jq`)
- Installed plugins prior to M4: `super-review` (`dir: "super-review"`, global) and `swarm` (`dir: "swarm"`, builtin/global).
- **Zero namespace collision** for `name: "3d-harness"` installed at `~/.gemini/config/plugins/3d-harness/`.
- **Hard runtime rule:** NEVER edit `~/.gemini/config/config.json` manually and NEVER invoke `JetboxWriteState`, `DeletePlugin`, or `InstallCustomization`. Dropping `~/.gemini/config/plugins/3d-harness/` with a valid `plugin.json` (and no unset MCP `variables`) auto-discovers and enables the plugin live (`disabled: false`).

### 1.2 `plugin.json` Strict Schema (10 Allowed Top-Level Keys Only)
Per `plugin/SKILL.md`, unknown top-level keys are silently discarded. Only these 10 keys are allowed:
- `name` (string, lowercase kebab-case; global unique key -> `"3d-harness"`)
- `displayName` (string -> `"3D Harness"`)
- `version` (string -> `"0.1.0"`)
- `description` (string, concise 1–2 sentences)
- `logo` (string, relative path inside plugin root, e.g. `"assets/logo.svg"`; square viewBox, ~10% empty margin, high-contrast on light & dark themes)
- `suggestedPrompts` (string[], up to 3 starter prompts; 3 Russian prompts covering functional CAD, organic figurine, and post-print retro)
- Optional metadata keys if needed: `author`, `homepage`, `repository`, `disabled`
- **Forbidden:** `$schema`, `license`, `keywords`, or any other unknown top-level field (enforced by `instruction_qa.py`).

### 1.3 `mcp_config.json` & Antigravity Namespacing
- Plugin MCP servers live in `<plugin_root>/mcp_config.json` under `{"mcpServers": {<server_key>: {...}}}`.
- Antigravity namespaces every plugin MCP server as `<plugin>_<server>`. Naming the server `"harness"` inside plugin `"3d-harness"` yields exact namespaced ID **`3d-harness_harness`** (avoiding both global collisions and redundant `3d-harness_3d-harness`).
- **Critical launcher detail:** Antigravity's GUI/Language Server runner may not include `~/.local/bin` in its default launchd `PATH`, so `command` uses absolute `/Users/danildubov/.local/bin/uv` with `args: ["--directory", "/Users/danildubov/Code/3d-harness", "run", "harness-mcp"]` and `env: {"HARNESS_REPO_ROOT": "/Users/danildubov/Code/3d-harness"}`.
- **Critical env-var detail:** Plugin `mcp_config.json` does **not** expand arbitrary `${VAR}` placeholders unless declared in `variables` (which forces the plugin to start disabled). Only `${PLUGIN_ROOT}` and `${PLUGIN_DATA}` expand natively; we use concrete paths and zero `variables` so the plugin activates immediately.
- Live restart/verification RPC: `POST /exa.language_server_pb.LanguageServerService/RefreshMcpServers` with `{"serverName": "3d-harness_harness"}`.

### 1.4 `hooks.json` & `PreToolUse` Strict camelCase JSON Contract
Verified against `agy-customizations/docs/hooks.md` and `plugins.md`:
- Native plugins MUST place `hooks.json` directly at the plugin root (`<plugin_dir>/hooks.json`), never inside `hooks/hooks.json`.
- Top-level keys are named hooks (e.g. `"3d-harness-safety-guard"`), containing `"PreToolUse": [{"matcher": "<regex>", "hooks": [{"type": "command", "command": "...", "timeout": 10}]}]`.
- **Execution CWD subtlety:** The hook process runs with working directory set to the **plugin root** (`PLUGIN_ROOT` and `PLUGIN_DATA` env vars are exported), while the agent's working directory arrives in stdin JSON as `payload.cwd`. Therefore `hooks/pre_tool_guard.py` MUST resolve relative tool paths against `payload.cwd` (never `os.getcwd()`!).
- **Strict camelCase I/O:**
  - Stdin: `toolCall.id`, `toolCall.name`, `toolCall.args`, `stepIdx`, `conversationId`, `workspacePaths`, `hookEventName`, `cwd`.
  - Stdout: `{"decision": "allow" | "deny" | "ask" | "force_ask", "reason": "..."}`.
- **Hook responsibilities:**
  1. Block (`"deny"`) file writes/edits/deletes/moves/patches targeting any `LOCKED` iteration via `harness.guards.lock_guard.check_path_lock()` (including relative paths, `..` traversal, symlinks, and corrupt `state.json` fail-closed).
  2. Block (`"deny"`) raw shell commands attempting direct MQTT (`:8883`, `mosquitto_pub`, `mqtts://`) or FTPS (`:990`, `ftps://`, `lftp`/`curl`/`nc`/`openssl`/inline scripts) writes to the printer bypassing `3D Studio`, plus destructive shell writes (`rm`, `mv`, `>`, `tee`, `sed -i`, etc.) targeting `LOCKED` iterations or manual edits to `~/.gemini/config/config.json`.
  3. Allow normal safe tool calls (`"allow"`) and handle malformed/empty stdin safely without crashing.
- **Invocation speed & Python 3.12 enforcement:** Invoke `/Users/danildubov/.local/bin/uv --directory /Users/danildubov/Code/3d-harness run --no-sync python "$PLUGIN_ROOT/hooks/pre_tool_guard.py"` so `uv` guarantees Python 3.12 `.venv` with minimal lock-check latency.

### 1.5 `rules/AGENTS.md`, `skills/*/SKILL.md`, and `agents/*.md`
- **`rules/AGENTS.md`:** Plain markdown without frontmatter (`<= 100` lines, `< 24 KB`), always active while plugin is enabled; byte-exact mirror of root `AGENTS.md`.
- **`skills/<name>/SKILL.md`:** YAML frontmatter requiring `name` (matching directory name, lowercase kebab-case) and `description`; strictly `< 300` lines; zero orphan files in `references/` (every file in `references/` must be linked from its parent `SKILL.md`); byte-exact mirror across `.agents/skills/`, `.claude/skills/`, and `plugin/skills/`.
- **`agents/<name>.md`:** Verified against live `GetAllPlugins` output on `super-review` and `migrate-agent-settings/SKILL.md`:
  - Required frontmatter: `name`, `description`, `subagent: true`, `mainAgent: false`, explicit `tools: [...]` using native Antigravity tool names (`read_file`, `search_web`, `edit_file`, `write_file`, `run_command`, `manage_task`), plus `commandExecutionPolicy: off` on read-only roles (`research-scout`, `design-architect`, `critic-reviewer`).
  - Omit `mcpServers: []` so subagents can invoke the `3d-harness_harness` MCP tools scoped by their role instructions (e.g. `critic-reviewer` invokes fail-closed `log_critic_review`; `cad-worker` invokes `build_cad_iteration`, `run_geometry_qa`, `run_slicer_qa`, `generate_render_pack`).

---

## 2. Cross-Runtime Parity Architecture (Antigravity + Claude Code + Codex)

| Layer | Canonical Source | Antigravity Plugin (`plugin/`) | Claude Code (`.claude/` + root) | OpenAI Codex (`.agents/` + `.codex/`) |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1 Rules** | `AGENTS.md` (`<= 100` lines) | `plugin/rules/AGENTS.md` (byte-exact copy) | `CLAUDE.md` (`@AGENTS.md`, 1 line) | `AGENTS.md` (native) |
| **Layer 2/3 Skills (6)** | `.agents/skills/<name>/` (`SKILL.md < 300L` + zero-orphan `references/`) | `plugin/skills/<name>/` (byte-exact mirror) | `.claude/skills/<name>/` (byte-exact mirror) | `.agents/skills/<name>/` (native) |
| **4 Subagent Roles** | `.agents/roles/<role>.toml` | `plugin/agents/<role>.md` (generated with AGY frontmatter) | `.claude/agents/<role>.md` (generated with Claude frontmatter) | `.agents/roles/<role>.toml` + `.codex/config.toml` |
| **MCP Server** | `.mcp.json` (`3d-harness`) | `plugin/mcp_config.json` (key `harness` -> `3d-harness_harness`) | `.mcp.json` (native) | `.codex/config.toml` (`[mcp_servers."3d-harness"]`) |
| **Safety Hooks** | `plugin/hooks/pre_tool_guard.py` | `plugin/hooks.json` (`PreToolUse`, camelCase JSON) | Enforced via MCP/CLI guards + shared `pre_tool_guard.py` | Enforced via MCP/CLI guards + shared `pre_tool_guard.py` |

Deterministic synchronization is owned by `scripts/sync_adapters.py` (`make sync-adapters`) and verified in CI by `src/harness/validators/instruction_qa.py` (`make check-instructions` inside `make check`).

---

## 3. Threshold Truth Anchor (`workshop/printer-calibration.json` & `src/harness/config.py`)

All instructions, skills, and `instruction_qa.py` consistency checks anchor to these frozen numbers:
- Nozzle: `0.4 mm` hardened steel; Plate: `Textured PEI`
- Build volume hard-fail: `256 × 256 × 256 mm`; Safe AMS envelope: `245 × 245 × 250 mm`; Cutter keep-out: `18 × 28 mm` (`x <= 18 && y <= 28`)
- Slicer hole compensation: `xy_hole_compensation_mm = 0.0` (single-source CAD clearances: PLA `0.12 / 0.18 / 0.28 mm`, PETG-CF `0.15 / 0.20 / 0.30 mm`, `elefant_foot_compensation_mm = 0.15 mm`)
- Wall thickness (Z-slice `shapely`): `< 0.45 mm` fail, `< 0.84 mm` warn, target `≥ 1.2 mm` (PLA) / `≥ 1.6 mm` (PETG-CF)
- Overhangs (bed band `Z ≤ 0.15 mm`): PLA `≤ 45°` safe / `45–55°` warn / `> 55°` high-risk; PETG-CF `≤ 40°` safe / `40–50°` warn / `> 50°` high-risk
- Infill: `Gyroid` (15–25%, never Grid); AMS flush warning: `> 25%` (`flush_multiplier = 0.75`); Monolithic PLA + PETG-CF mixing: hard-fail
- AMS 2 Pro drying hard interlock: **`> 48 °C`** blocked with PLA/TPU present (PLA Vicat softening `57 °C`; PETG-CF drying `65 °C / 8–12 h`); no external 24V/4A adapter (`has_external_24v_adapter = false`, idle-only drying)
- Air quality (15 m² room): HEPA H13 + granular carbon purifier, micro-ventilation window for PETG-CF and `> 2 h` PLA, never dry-sand PETG-CF indoors (wet-sand outdoors only)
- EU legal rule (Track B): **Tencent Hunyuan3D is explicitly forbidden in the EU** — use `FLUX.2/Kontext` 4-view -> `fal.ai` `Rodin v2.5` / MIT `TRELLIS.2` / optional `Meshy API`.
