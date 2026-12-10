---
name: print-postmortem-retro
description: >-
  Print postmortem and workshop retro (P6). Use after printing to triage photos,
  calipers, and P5 telemetry into v+1 fixes or human-gated workshop updates.
---

# P6 Physical Postmortem & Sim-to-Real Workshop Retro

Turn physical prints, Fit-Test Coupons, and Phase P5 telemetry into `v+1` design fixes or human-gated `workshop/` improvements without ever auto-mutating `workshop/`.

- Canonical physical & telemetry defect tags mapped to `[CAL-NN]` rules: read [defect-triage.md](./references/defect-triage.md).

## 1. Ingest P5 Telemetry & Capture Physical Evidence

Combine automated print records with physical inspection:

1. **Phase P5 Print Artifacts:** Inspect `prints/pNNN/telemetry.json` (watchdog health, HMS alerts, pauses, inferred defects) and `prints/pNNN/snapshots/` alongside the print ticket.
2. **Physical Inspection (Plain Language):** Ask the user for close-up photos (saved under `prints/pNNN/postmortem/`), caliper measurements (`expected_mm` vs `measured_mm`), fit feel (`too_tight`, `perfect`, `too_loose`), and material/drying/plate notes.
3. **Structured Record:** Persist `PrintPostmortemRecord` JSON in `prints/pNNN/postmortem/postmortem.json` using canonical defect tags from [defect-triage.md](./references/defect-triage.md).

## 2. Root-Cause Triage: Part Fix (`v+1`) vs Workshop Learning

| Root Cause | Action | Target |
| :--- | :--- | :--- |
| **Part-specific geometry bug** (wrong mating spec, missing bevel, stress corner) | Append `## [DL-NN]` (with `Supersedes:` if overriding) to `design-log.md`, verify via `uv run harness memory compile <project_id> --verify`, allocate `vNNN+1` (leaving prior version `LOCKED`), and rebuild via `cad-worker`. | `projects/<id>/iterations/vNNN+1/` |
| **Systemic clearance bias** (repeatable tight/loose fit across holes or coupons) | Harvest `CalibrationPatchProposal` adjusting CAD per-side clearances in `workshop/printer-calibration.json` (keeping slicer hole compensation at zero per `dfam-bambu-p2s`). | `workshop/printer-calibration.json` |
| **Hardware, plate, or filament pattern** (bed lift, wet CF, flush waste, overhang droop, watchdog HMS) | Harvest `AceBulletProposal` (`ADD`, `BUMP_HELPFUL`, `BUMP_HARMFUL`, or `SUPERSEDE` with `verified=YYYY-MM-DD`) targeting `[CAL-NN]`. | `workshop/printer-profile.md` |
| **Proven reusable parametric mechanism** | Offer to graduate the generalized `build123d` builder into `library/`. | `library/` |

## 3. Run Deterministic Retro Harvester (`src/harness/memory/retro_harvest.py`)

```bash
uv run harness memory retro <project_id> --json
```

Review the emitted `RetroHarvestPacket` (ingests `ledger.jsonl`, `review.json`, `prints/pNNN/telemetry.json`, `snapshots/`, and `postmortem/*.json`):
- `recurring_defects` & `watchdog_summary` across reviews, P5 logs, and physical postmortems.
- `calibration_proposals` (`CalibrationPatchProposal` automatically step-floored and clamped by `retro_harvest.py` while keeping single-source CAD clearances in `workshop/printer-calibration.json`).
- `ace_proposals` (`AceBulletProposal` updating counters or rules while respecting `workshop/printer-profile.md` line budget).

## 4. Human-Gated Workshop Update Protocol (One-Way Door)

1. Never mutate `workshop/` silently. Present exact proposed diffs for `workshop/printer-calibration.json`, `workshop/printer-profile.md`, and (for policy shifts) `workshop/evolution-log.md` (`[EV-NN]`) with plain-language impact.
2. Wait for explicit human approval before editing `workshop/`.
3. After applying approved edits, run **`make check`** before advancing the project to `DONE`.

## Done when

- **All P6 postmortems:** `prints/pNNN/postmortem/postmortem.json` captures measurements, photos, and canonical defect tags alongside any `prints/pNNN/telemetry.json` and `snapshots/`; `uv run harness memory retro <project_id>` exits `0`.
- **Part revision (`v+1`) branch:** `design-log.md` is updated, `uv run harness memory compile <project_id> --verify` exits `0`, and a fresh unlocked `vNNN+1` is allocated with prior versions left `LOCKED`.
- **Workshop update branch:** Every `workshop/` edit received explicit human approval and `make check` exits `0`.
