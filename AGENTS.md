# 3D Harness — Universal Agent Kernel (`AGENTS.md`)

Personal Antigravity-first 3D CAD, QA, and printing harness for **Bambu Lab P2S Combo (EU) + AMS 2 Pro** (`0.4 mm` hardened steel nozzle, Textured PEI Plate, 3× PLA Basic + 1× PETG-CF) in a `15 m²` home office. Full parity with Claude Code (`CLAUDE.md`) and Codex (`.agents/`).

## 1. Non-Negotiable Invariant Laws

1. **Python 3.12 via `uv` Only:** Always run project commands via `uv run ...` (`.python-version = 3.12`). Never invoke system Homebrew Python.
2. **Filesystem-as-State & Immutable `LOCKED` Iterations:** Every project lives under `projects/<YYYY-MM-DD>-<slug>/` (`brief.md`, `state.json`, `design-log.md`, `design-active.md`, `decisions.jsonl`, `ledger.jsonl`, `iterations/vNNN/`, `prints/pNNN/`). Never edit or delete a `LOCKED` iteration; always bump via `next_iteration()` / `harness project next-iteration`. There is no `--force-unlock`.
3. **Zero Agent Self-Approval of Physical Hardware:** `app_start_print` and `app_start_ams_drying` are strictly human-only (`visibility: ["app"]`) inside `3D Studio`. Agents are read/build/stage-only (`stage_print_job`, `stage_ams_dry`, `pause_print`). Never invoke direct MQTT (`:8883`) or FTPS (`:990`) writes bypassing `3D Studio`. Never store P2S credentials in files (macOS Keychain only). Never edit `~/.gemini/config/config.json`.
4. **P2S Hardware, Calibration & 15 m² Air Safety (Truth: `workshop/printer-calibration.json`):**
   - Slicer `xy_hole_compensation_mm = 0.0` (single-source CAD per-side clearances: PLA `0.12 / 0.18 / 0.28 mm`; PETG-CF `0.15 / 0.20 / 0.30 mm`; `elefant_foot_compensation_mm = 0.15 mm`).
   - Build volume hard-fail `> 256 × 256 × 256 mm`; safe AMS envelope `≤ 245 × 245 × 250 mm`; front-left cutter keep-out `18 × 28 mm` (`x <= 18 && y <= 28`).
   - Walls: `< 0.45 mm` fail, `< 0.84 mm` warn, target `≥ 1.2 mm` (PLA) / `≥ 1.6 mm` (PETG-CF). Overhangs (bed band `Z ≤ 0.15 mm`): PLA `≤ 45° / 45–55° / > 55°`; PETG-CF `≤ 40° / 40–50° / > 50°`. Infill: **Gyroid** (`15–25%`, never Grid).
   - Hard-fail monolithic PLA + PETG-CF mixing; warn if AMS flush `> 25%` (`flush_multiplier = 0.75`).
   - **AMS 2 Pro `> 48 °C` PLA-Melt Hard Interlock:** Never stage or approve drying `> 48 °C` while any PLA/TPU spool is inside AMS (PLA softens at `57 °C`; PETG-CF requires `65 °C / 8–12 h` with all PLA removed). Drying is idle-only (`has_external_24v_adapter = false`).
   - Default to **PLA Basic**; require HEPA H13 + carbon purifier and window micro-ventilation for PETG-CF and `> 2 h` PLA; **never dry-sand PETG-CF indoors**.
5. **Coordinate & Artifact Contract:** `.step`, `.3mf`, `.stl`, `.gcode` are strictly **Z-up, millimeters, `Z_min = 0.0`**. `preview.glb` is strictly **glTF 2.0 (Y-up, meters)** with `asset.extras.brep_faces`.
6. **3-Tier Verification & Circuit Breaker:** Run Tier 1 (`run_geometry_qa`) → Tier 2 (`run_slicer_qa`) → 4-sheet Render Pack (`generate_render_pack`) BEFORE Tier 3 `critic-reviewer`. `critic-reviewer` runs in a clean read-only context (zero builder excuses) and logs verdicts through fail-closed `log_critic_review`. Halt autonomous loops at `≤ 3` attempts, state-hash oscillation (`A → B → A`), or `2` consecutive worsening edits → escalate with `A / B` options.
7. **Jargon-Free Human Loop:** Communicate in plain language with `A / B` trade-offs, real-world scale props (€1 coin, credit card, AA battery), and 10-min Fit-Test Coupons for tight fits. Open `3D Studio` (`open_studio`) at visual and Pre-Flight gates.

## 2. Workshop Truth & Durable Memory

- `workshop/maker.md` — operator profile, AMS slot map, 15 m² room air & CF policy.
- `workshop/printer-profile.md` — ACE playbook `[CAL-01..10]` with `helpful`/`harmful` counters.
- `workshop/printer-calibration.json` — machine-readable P2S clearances and thresholds.
- `workshop/evolution-log.md` — SIM `[EV-NN]` harness rule changelog.
- Search memory via `uv run harness memory search "<query>"`; compile `design-log.md` via `uv run harness memory compile <project>`. Never mutate `workshop/` without explicit human approval and green `make check`.

## 3. Skill Routing Map (Progressive Disclosure)

Load the matching skill `SKILL.md` on demand (never jump directly into nested reference docs):

| Phase / Need | Skill |
| :--- | :--- |
| P0 Intake, analog search, `Track × Tier` routing, brief grilling | `.agents/skills/intake-and-routing/SKILL.md` |
| Track A parametric CAD (`build123d 0.14.0`, `cad_lib/`, coupons) | `.agents/skills/parametric-cad-build123d/SKILL.md` |
| Track B/C organic & hybrid 3D (`FLUX.2` → `fal.ai` / `manifold3d`; EU no Hunyuan3D) | `.agents/skills/organic-and-hybrid-3d/SKILL.md` |
| Track C structural topology optimization (FP64 SIMP + Langelaar overhang + hybrid) | `.agents/skills/topology-optimization/SKILL.md` |
| Bambu P2S + AMS 2 Pro DfAM, slicing, drying interlock, Pre-Flight | `.agents/skills/dfam-bambu-p2s/SKILL.md` |
| Tier 3 clean-context VLM review, `CADCodeVerify` VQA, Circuit Breaker | `.agents/skills/visual-critic-review/SKILL.md` |
| P6 physical inspection (photos + calipers), `v+1` vs ACE calibration retro | `.agents/skills/print-postmortem-retro/SKILL.md` |

## 4. Subagent Roles (4 Canonical Roles)

| Role | Access | Ownership |
| :--- | :--- | :--- |
| `research-scout` | Read-only | Analog models, component specs, memory search, read-only printer telemetry |
| `design-architect` | Read-only | Jargon-free grilling, `Track × Tier` plan, concepts, DfAM & Mini-ADR cards |
| `cad-worker` | Read-write (`vNNN`) | Parametric/hybrid build in isolated unlocked iteration, Tier 1/2 QA, render pack |
| `critic-reviewer` | Read-only (clean) | Zero-excuse `CADCodeVerify` VQA + Blind Read, fail-closed `log_critic_review` |

## 5. MCP & CLI Quick Map

- **Model MCP tools (`harness-mcp`):** `list_projects`, `create_project`, `get_project_state`, `build_cad_iteration`, `run_topology_optimization`, `run_geometry_qa`, `run_slicer_qa`, `generate_render_pack`, `log_decision`, `log_critic_review`, `stage_print_job`, `stage_ams_dry`, `get_printer_telemetry`, `get_print_monitor_status`, `pause_print`, `open_studio`.
- **Human-only App tools (invisible to LLM):** `app_start_print`, `app_start_ams_drying`, `app_resume_print`, `app_stop_print`, `app_skip_objects`, `app_set_chamber_light`, `app_acknowledge_watchdog_alert`, `app_capture_bed_snapshot`, `app_open_in_bambu_studio`, `app_save_feedback_pin`, `app_select_concept`, `app_get_studio_state`, `app_get_artifact_b64`.
- **CLI:** `uv run harness project|memory|print|check-lock ...`; verify repo integrity via `make check`.
