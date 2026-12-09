---
name: print-postmortem-retro
description: >-
  Use at P6 after a physical 3D print completes to analyze user photos and
  caliper measurements, triage geometry bugs vs printer calibration drift, and
  harvest human-gated updates to printer-calibration.json and printer-profile.md.
---

# P6 Physical Postmortem & Sim-to-Real Workshop Retro

Turn every physical print (and every 10-minute Fit-Test Coupon) into durable calibration and design intelligence without ever auto-mutating `workshop/`.

## 1. Capture Structured Physical Evidence (`prints/pNNN/postmortem/`)

Ask the user (in plain language) for:
1. **Photos** of the printed part (close-up of any defect, bottom first layer, mating fit, overhang undersides) saved in `projects/<id>/prints/pNNN/postmortem/`.
2. **Caliper Measurements & Fit Feel** for key features (expected mm vs measured mm, and whether each joint felt `too_tight`, `perfect`, or `too_loose`).
3. **Material, drying state, and plate notes** (e.g., fresh Textured PEI wash, PETG-CF dried 65 °C / 8 h, window cracked).

Persist a structured `PrintPostmortemRecord` JSON file in `prints/pNNN/postmortem/postmortem.json` containing `print_id`, `iteration`, `material_id`, `outcome` (`success | partial | failed`), `defects[]`, `measurements[]` (`feature`, `expected_mm`, `measured_mm`, `fit_class`, `fit_result`), `photos[]`, and `notes`.

## 2. Root-Cause Triage: Project Fix (`v+1`) vs Workshop Learning

Use [defect-triage.md](./references/defect-triage.md) to separate one-off part geometry issues from systemic P2S/filament patterns:

| Root Cause | Action | Target |
| :--- | :--- | :--- |
| **Part-specific geometry bug** (wrong cable width, sharp corner stress, missing bevel, support scar) | Append explicit steering entry `## [DL-NN]` (with `Supersedes:` if overriding prior rule) to `design-log.md`, run `uv run harness memory compile <project>`, allocate `vNNN+1` (leaving prior version `LOCKED`), and rebuild via `cad-worker`. | `projects/<id>/iterations/vNNN+1/` |
| **Systemic clearance / tolerance bias** (e.g., consistent `too_tight` or `too_loose` across holes/coupons on P2S `0.4 mm`) | Harvest `CalibrationPatchProposal` adjusting CAD per-side clearances in `workshop/printer-calibration.json` while strictly keeping **`xy_hole_compensation_mm == 0.0`**. | `workshop/printer-calibration.json` |
| **Hardware / material / plate pattern** (bed lift, PETG-CF stringing, flush waste, overhang droop) | Harvest `AceBulletProposal` (`ADD`, `BUMP_HELPFUL`, `BUMP_HARMFUL`, or `SUPERSEDE` with `verified=YYYY-MM-DD`) targeting `[CAL-NN]` rules in `workshop/printer-profile.md`. | `workshop/printer-profile.md` |
| **Proven reusable parametric mechanism** (verified print + clean fit) | Offer to graduate the generalized `build123d` builder (with print receipt notes) into `library/`. | `library/` |

## 3. Run Deterministic Retro Harvester (`retro_harvest.py`)

Execute the read-only harvester over the project ledger, reviews, and postmortem JSONs:

```bash
uv run harness memory retro <project_id> --json
```

Review the emitted `RetroHarvestPacket`:
- `recurring_defects` counts across reviews and physical postmortems.
- `calibration_proposals` (`CalibrationPatchProposal` with `±0.03 mm` bounded steps inside `[0.05, 0.50] mm`, always preserving `xy_hole_compensation_mm == 0.0`).
- `ace_proposals` (`AceBulletProposal` updating `helpful`/`harmful` counters or adding/superseding `[CAL-NN]` bullets while keeping `workshop/printer-profile.md <= 120` lines).

## 4. Human-Gated Workshop Update Protocol (One-Way Door)

1. **NEVER auto-edit `workshop/` files silently.** Present the exact proposed diff for `workshop/printer-calibration.json`, `workshop/printer-profile.md`, and (for architectural/policy shifts) `workshop/evolution-log.md` (`[EV-NN]`) with plain-language impact.
2. Wait for explicit user approval.
3. After applying approved edits, run **`make check`** (which validates schema integrity, line budgets `maker.md <= 60L` / `printer-profile.md <= 120L`, and cross-instruction threshold consistency in `instruction_qa.py`) before closing the project phase to `DONE`.

## Verification Checklist

- [ ] `prints/pNNN/postmortem/*.json` captures objective caliper measurements, defect tags, and photo paths.
- [ ] `uv run harness memory retro <project_id>` ran cleanly with zero errors.
- [ ] Any `workshop/` update received explicit human sign-off and passed `make check`.
