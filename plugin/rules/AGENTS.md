# 3D Harness — Agent Kernel

## Invariants
1. **Runtime:** Python 3.12 via `uv run ...` (never system Python); verify repo via `make check`.
2. **Immutable State:** Projects live in `projects/<YYYY-MM-DD>-<slug>/`. `LOCKED` iterations are `immutable` (no `--force-unlock`); allocate a new `vNNN` (omit `iteration` in `build_cad_iteration`, or run `uv run harness project next-iteration`).
3. **Human-Only Hardware:** `app_start_print` and `app_start_ams_drying` are `human-only` (`visibility: ["app"]`) in `3D Studio`; agents stay `stage-only` (`stage_print_job`, `stage_ams_dry`, `pause_print`). No raw MQTT `:8883`/FTPS `:990`; secrets in macOS Keychain only; leave `~/.gemini/config/config.json` untouched.
4. **P2S SSOT & 15 m² Air:** `workshop/printer-calibration.json` is `single-source` truth (`xy_hole_compensation_mm = 0.0`). Block AMS drying `> 48 °C` with PLA/TPU inside (idle-only without 24V adapter). Default PLA Basic; never fuse PLA + PETG-CF monolithically; HEPA H13 + carbon + cracked window for PETG-CF and `> 2 h` PLA; wet-sand PETG-CF outdoors only (never dry-sand indoors).
5. **Coordinates:** `.step`/`.3mf`/`.stl`/`.gcode` = Z-up mm, `Z_min = 0.0`, XY-centered on `(0, 0)` within `[-128, +128] mm` (`run_slicer_qa` auto-translates to Bambu Studio's `[0, 256]` bed frame); `preview.glb` = glTF 2.0 (Y-up m) with `asset.extras.brep_faces`.
6. **Pre-Flight Evidence & Breaker Gate:** Separate **CAD-only preview** (`slicer_unavailable`) from **No-Printer Pre-Flight Ready**, which requires passing Tier 1 geometry QA, real Tier 2 Bambu Studio CLI slicing via `run_slicer_qa`, a complete Render Pack, and `fresh-context` read-only `critic-reviewer` `PASS` (`fail-closed` `log_critic_review`). Halt autonomous repair on `CircuitBreaker` stall, oscillation, or worsening defects; roll back to the best snapshot and escalate with `A / B` choices.
7. **Human Loop & Plain Language:** Write for a maker, not a CAD debug log — lead with physical changes, everyday analogies/scale props, and a crisp `A / B` recommendation. Keep CAD internals (angles, coordinate bounds, voxel stats, mm³, VQA tallies) in on-disk artifacts unless driving a user choice, and never spam per-subagent interim status blasts. Keep Fit-Test Coupons genuinely fast (`~10–15 min`, `<= 15 g`, never a mini-chassis) and call `open_studio` at visual/Pre-Flight gates (one call per turn, never parallel races).

## Workshop Truth
`workshop/maker.md`, `printer-profile.md` (`[CAL-NN]`), `printer-calibration.json`, `evolution-log.md`; `uv run harness memory search|compile`. Edit `workshop/` only after human sign-off + green `make check`.

## Skill Router
Load by name on demand; reference docs load only via their skill.

| Need | Skill |
| :--- | :--- |
| New 3D intake, analogs, `Track × Tier`, AMS/plate scoping | `intake-and-routing` |
| Parametric CAD (`build123d`, closures, `cad_lib`, fit coupons) | `parametric-cad-build123d` |
| Organic sculpts & mesh hybrids (EU no-Hunyuan3D, color splits) | `organic-and-hybrid-3d` |
| Structural topology optimization (bone-like load paths, mounts) | `topology-optimization` |
| P2S DfAM, plate/AMS swaps, Bambu CLI slicing, Pre-Flight, P5 watch | `dfam-bambu-p2s` |
| `fresh-context` visual/DfAM critic, ergonomics/plate VQA, Breaker | `visual-critic-review` |
| P6 postmortem, caliper triage, human-gated workshop retro | `print-postmortem-retro` |

## Delegation & Subagent Roles
Coordinator owns plain-language user dialogue, `brief.md`/`decisions.jsonl`, CLI `memory search|compile`, `open_studio`, Pre-Flight staging, and specialist orchestration — keep heavy CAD/TopOpt scripting and QA repair loops out of main context by actively dispatching specialists:

| Role | Access | Dispatch Trigger & Scope |
| :--- | :--- | :--- |
| `research-scout` | Read-only (fast model) | File/MCP/web scouting when mating specs or analogs are unknown (coordinator runs CLI `memory search`). |
| `design-architect` | Read-only | Dispatch on `T2_studio`, multi-part/multi-color, or TopOpt designs to lock DfAM, plate/AMS strategy, and closures before modeling (skip on simple single-body `T1_express`). |
| `cad-worker` | Read-write (`vNNN`) | Dispatch for all CAD (`build123d`), hybrid (`manifold3d`), and TopOpt build/QA/render loops, parallel branches, and critic repair rounds. |
| `critic-reviewer` | Read-only (`fresh-context`, full model) | Dispatch on every release/print candidate with zero builder rationale (`log_critic_review`). |
