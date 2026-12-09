# 3D Harness — Agent Kernel

## Invariants
1. **Runtime:** Python 3.12 via `uv run ...` (never system Python); verify repo via `make check`.
2. **Immutable State:** Projects live in `projects/<YYYY-MM-DD>-<slug>/`. `LOCKED` iterations are `immutable` (no `--force-unlock`); bump via `next_iteration`.
3. **Human-Only Hardware:** `app_start_print` and `app_start_ams_drying` are `human-only` (`visibility: ["app"]`) in `3D Studio`; agents stay `stage-only` (`stage_print_job`, `stage_ams_dry`, `pause_print`). No raw MQTT `:8883`/FTPS `:990`; secrets in macOS Keychain only; leave `~/.gemini/config/config.json` untouched.
4. **P2S SSOT & 15 m² Air:** `workshop/printer-calibration.json` is `single-source` truth (`xy_hole_compensation_mm = 0.0`). Block AMS drying `> 48 °C` with PLA/TPU inside (idle-only without 24V adapter). Default PLA Basic; never fuse PLA + PETG-CF monolithically; HEPA H13 + carbon + cracked window for PETG-CF and `> 2 h` PLA; wet-sand PETG-CF outdoors only (never dry-sand indoors).
5. **Coordinates:** `.step`/`.3mf`/`.stl`/`.gcode` = Z-up mm `Z_min = 0.0`; `preview.glb` = glTF 2.0 (Y-up m) with `asset.extras.brep_faces`.
6. **QA & Breaker:** Run `run_geometry_qa` → `run_slicer_qa` → `generate_render_pack` before `fresh-context` read-only `critic-reviewer` (`fail-closed` `log_critic_review`). Halt at `3` attempts, oscillation, or `2` worsening edits; escalate with `A / B` choices.
7. **Human Loop:** Plain language, `A / B` choices, scale props, 10-min Fit-Test Coupons, `open_studio` at visual/Pre-Flight gates.

## Workshop Truth
`workshop/maker.md`, `printer-profile.md` (`[CAL-NN]`), `printer-calibration.json`, `evolution-log.md`; `uv run harness memory search|compile`. Edit `workshop/` only after human sign-off + green `make check`.

## Skill Router
Load by name on demand; reference docs load only via their skill.

| Need | Skill |
| :--- | :--- |
| P0 intake, analogs, `Track × Tier`, brief | `intake-and-routing` |
| Track A parametric CAD (`build123d`, `cad_lib`, coupons) | `parametric-cad-build123d` |
| Track B/C organic sculpts & hybrids (EU no-Hunyuan3D) | `organic-and-hybrid-3d` |
| Track C structural topology optimization | `topology-optimization` |
| P2S DfAM, slicing, AMS dry, Pre-Flight, P5 watch | `dfam-bambu-p2s` |
| Tier 3 `fresh-context` critic, VQA, Circuit Breaker | `visual-critic-review` |
| P6 postmortem, caliper triage, workshop retro | `print-postmortem-retro` |

## Subagent Roles
| Role | Access | Scope |
| :--- | :--- | :--- |
| `research-scout` | Read-only | Analogs, specs, memory & telemetry |
| `design-architect` | Read-only | Intake, `Track × Tier`, DfAM, `DecisionCard`s |
| `cad-worker` | Read-write (`vNNN`) | Unlocked CAD/hybrid/TopOpt, QA, renders |
| `critic-reviewer` | Read-only (`fresh-context`) | Zero-excuse VQA, Blind Read, `fail-closed` verdict |
