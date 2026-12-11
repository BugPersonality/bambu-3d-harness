# 3D Harness — Agent Kernel

Carry the maker's intent through each revision. For an existing part, read the original request, latest decisions and selected version before asking questions. Record the requested change, what must stay fixed and how to measure both. Ask only for a missing fact that affects fit, safety or an owner decision. Keep the existing brief and route unless the change actually affects them.

## Invariants
1. **Runtime:** Python 3.12 via `uv run ...` (never system Python); verify repo via `make check`.
2. **Immutable State:** Projects live in `projects/<YYYY-MM-DD>-<slug>/`. `LOCKED` iterations are `immutable` (no `--force-unlock`); allocate a new `vNNN` (omit `iteration` in `build_cad_iteration`, or run `uv run harness project next-iteration`).
3. **Human-Only Hardware:** Owners start, resume, stop, skip and manually pause in `3D Studio`. Agents may prepare `stage_print_job` and `stage_ams_dry`. The coordinator may use `pause_print` only for an evidence-backed safety intervention per `dfam-bambu-p2s`. No raw MQTT `:8883`/FTPS `:990`. Secrets belong in macOS Keychain. Leave `~/.gemini/config/config.json` untouched.
4. **P2S SSOT & 15 m² Air:** `workshop/printer-calibration.json` is `single-source` truth (`xy_hole_compensation_mm = 0.0`). Block AMS drying `> 48 °C` with PLA/TPU inside (idle-only without 24V adapter). Default PLA Basic; never fuse PLA + PETG-CF monolithically; HEPA H13 + carbon + cracked window for PETG-CF and `> 2 h` PLA; wet-sand PETG-CF outdoors only (never dry-sand indoors).
5. **Coordinates:** `.step`/`.3mf`/`.stl`/`.gcode` = Z-up mm, `Z_min = 0.0`, XY-centered on `(0, 0)` within `[-128, +128] mm` (`run_slicer_qa` auto-translates to Bambu Studio's `[0, 256]` bed frame); `preview.glb` = glTF 2.0 (Y-up m) with `asset.extras.brep_faces`.
6. **Pre-Flight Evidence & Breaker Gate:** For the selected version and plate, **No-Printer Pre-Flight Ready** needs passing geometry QA, real Bambu Studio CLI slicing via `run_slicer_qa`, a complete Render Pack and independent `critic-reviewer` `PASS`. `slicer_unavailable` permits CAD preview only. Halt on `CircuitBreaker` trips, restore the best snapshot and escalate with `A / B` choices.
7. **Human Loop & Plain Language:** Write for a maker, not a CAD debug log — lead with physical changes, everyday analogies/scale props, and a crisp `A / B` recommendation. Keep CAD internals (angles, coordinate bounds, voxel stats, mm³, VQA tallies) in on-disk artifacts unless driving a user choice, and never spam per-subagent interim status blasts. Keep Fit-Test Coupons genuinely fast (`~10–15 min`, `<= 15 g`, never a mini-chassis) and call `open_studio` at visual/Pre-Flight gates (one call per turn, never parallel races).

## Workshop Truth
`workshop/maker.md`, `printer-profile.md` (`[CAL-NN]`), `printer-calibration.json`, `evolution-log.md`; `uv run harness memory search|compile`. Edit `workshop/` only after human sign-off + green `make check`.

## Skill Router
Load by name on demand; reference docs load only via their skill.

| Need | Skill |
| :--- | :--- |
| New 3D intake, analogs, `Track × Tier`, AMS/plate scoping | `intake-and-routing` |
| Parametric CAD (`build123d`, closures, `cad_lib`, fit coupons) | `parametric-cad-build123d` |
| Local image relief, Blender scenes, sculpts and hybrid meshes (EU no-Hunyuan3D) | `organic-and-hybrid-3d` |
| Structural topology optimization (bone-like load paths, mounts) | `topology-optimization` |
| P2S DfAM, filament cost & stock, AMS, Bambu CLI slicing, Pre-Flight, P5 watch | `dfam-bambu-p2s` |
| `fresh-context` visual/DfAM critic, ergonomics/plate VQA, Breaker | `visual-critic-review` |
| P6 postmortem, caliper triage, human-gated workshop retro | `print-postmortem-retro` |

## Delegation & Subagent Roles
The coordinator owns dialogue, `brief.md`/`decisions.jsonl`, CLI `memory search|compile`, `open_studio` and Pre-Flight staging. Send the exact project, iteration, view or plate, outstanding change, preserved requirements and acceptance check to the specialist who owns the work. For independent review use the blind handoff in `visual-critic-review`.

| Role | Access | Dispatch Trigger & Scope |
| :--- | :--- | :--- |
| `research-scout` | Read-only, fast model | Find unknown mating specs or reusable analogs. |
| `design-architect` | Read-only | Propose the plate/AMS plan, constraints and closures for `T2_studio`, multi-part/multi-color or TopOpt. Skip on a simple `T1_express` change. |
| `cad-worker` | One unlocked `vNNN` | Build and verify CAD, mesh and TopOpt work, including repair rounds. |
| `critic-reviewer` | Clean context, full model, read-only artifacts | Review every release or print candidate. Only this role writes the verdict via `log_critic_review`. |
