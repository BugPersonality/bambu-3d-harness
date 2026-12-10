"""P6 Physical Retro Harvester (``src/harness/memory/retro_harvest.py``).

Collects evidence from ``ledger.jsonl``, ``iterations/*/review.json``, and
``prints/*/postmortem/*.json`` to propose structured, human-gated updates to:
- ``workshop/printer-calibration.json`` (CAD per-side clearances; keeps slicer
  ``xy_hole_compensation_mm == 0.0``)
- ``workshop/printer-profile.md`` (ACE ``[CAL-NN]`` bullets with ``helpful``,
  ``harmful``, and ``verified=YYYY-MM-DD``)

Never mutates ``workshop/`` automatically.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, ValidationError, model_validator

from harness.config import (
    IterationFiles,
    PrintFiles,
    ProjectFiles,
    get_calibration_path,
    get_workshop_dir,
)
from harness.contracts import (
    CalibrationProfile,
    CriticReviewRecord,
    FitClass,
    HarnessModel,
    LedgerEntry,
    MaterialId,
    PrintTelemetryLog,
    ProjectState,
    VersionTag,
    normalize_material_id,
    utc_now,
)
from harness.validators.calibration_cli import (
    CALIBRATION_RECORD_FILENAME,
    CalibrationMeasurementRecord,
)

_CAL_RULE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*-\s*\*\*\[(?P<id>CAL-\d+)\]\s*(?P<title>[^*]+?)\*\*\s*"
    r"`\(helpful=(?P<helpful>\d+)\s+harmful=(?P<harmful>\d+)\s+verified=(?P<verified>[^)]+)\)`"
)

_DEFECT_TO_CAL_RULE: Final[dict[str, tuple[str, str]]] = {
    "bed_adhesion": ("CAL-08", "Textured PEI Plate Hygiene & Release"),
    "warping": ("CAL-08", "Textured PEI Plate Hygiene & Release"),
    "first_layer_lift": ("CAL-08", "Textured PEI Plate Hygiene & Release"),
    "spaghetti": ("CAL-08", "Textured PEI Plate Hygiene & Release"),
    "build_plate_marker": ("CAL-08", "Textured PEI Plate Hygiene & Release"),
    "overhang_droop": (
        "CAL-05",
        "Wall Thickness, Overhangs, Structural Allowables & Gyroid Infill",
    ),
    "thin_wall": (
        "CAL-05",
        "Wall Thickness, Overhangs, Structural Allowables & Gyroid Infill",
    ),
    "infill_strike": (
        "CAL-05",
        "Wall Thickness, Overhangs, Structural Allowables & Gyroid Infill",
    ),
    "fragile_protrusion": (
        "CAL-05",
        "Wall Thickness, Overhangs, Structural Allowables & Gyroid Infill",
    ),
    "z_delamination_risk": (
        "CAL-05",
        "Wall Thickness, Overhangs, Structural Allowables & Gyroid Infill",
    ),
    "missing_root_fillet": (
        "CAL-05",
        "Wall Thickness, Overhangs, Structural Allowables & Gyroid Infill",
    ),
    "snapped_ear": ("CAL-05", "Wall Thickness, Overhangs, Structural Allowables & Gyroid Infill"),
    "snapped_tab": ("CAL-05", "Wall Thickness, Overhangs, Structural Allowables & Gyroid Infill"),
    "stringing": ("CAL-07", "PETG-CF Nozzle, Drying & Post-Processing Hygiene"),
    "wet_filament": ("CAL-07", "PETG-CF Nozzle, Drying & Post-Processing Hygiene"),
    "nozzle_clog": ("CAL-07", "PETG-CF Nozzle, Drying & Post-Processing Hygiene"),
    "nozzle_clumping": ("CAL-07", "PETG-CF Nozzle, Drying & Post-Processing Hygiene"),
    "ams_tangle": ("CAL-07", "PETG-CF Nozzle, Drying & Post-Processing Hygiene"),
    "camera_degraded": ("CAL-09", "Headless Slicing & Phase 0 → Phase 1 Network Rules"),
    "thermal_anomaly": ("CAL-10", "15 m² Air Quality & Thermal Discipline"),
    "fit_too_tight": ("CAL-04", "Single-Source Clearances (0.4 mm Hardened Nozzle)"),
    "fit_too_loose": ("CAL-04", "Single-Source Clearances (0.4 mm Hardened Nozzle)"),
    "elephants_foot": ("CAL-04", "Single-Source Clearances (0.4 mm Hardened Nozzle)"),
    "flush_waste": ("CAL-06", "No Monolithic PLA + PETG-CF Mixing & Flush Waste Guard"),
    "material_delamination": ("CAL-06", "No Monolithic PLA + PETG-CF Mixing & Flush Waste Guard"),
}

logger = logging.getLogger(__name__)
_SNAPSHOT_SUFFIXES: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png", ".webp"})

_CLEARANCE_STEP_MM: Final[float] = 0.03
_MIN_CLEARANCE_MM: Final[float] = 0.05
_MAX_CLEARANCE_MM: Final[float] = 0.50
_STRUCTURAL_FAILURE_DEFECTS: Final[frozenset[str]] = frozenset(
    {
        "fragile_protrusion",
        "z_delamination_risk",
        "missing_root_fillet",
        "snapped_ear",
        "snapped_tab",
    }
)
_MIN_SIGMA_Z_ALLOW_MPA: Final[float] = 6.0
_SIGMA_Z_DERATE_FACTOR: Final[float] = 0.90


class PostmortemMeasurement(HarnessModel):
    """Single caliper measurement or physical fit test in a print postmortem."""

    feature: str = Field(min_length=1)
    expected_mm: float = Field(gt=0.0)
    measured_mm: float = Field(gt=0.0)
    fit_class: FitClass | None = None
    fit_result: Literal["too_tight", "perfect", "too_loose"] | None = None


class PrintPostmortemRecord(HarnessModel):
    """Structured physical inspection record stored in ``prints/pNNN/postmortem/*.json``."""

    print_id: str = Field(min_length=1)
    iteration: VersionTag | None = None
    material_id: str = MaterialId.PLA_BASIC
    outcome: Literal["success", "partial", "failed"] = "success"
    defects: list[str] = Field(default_factory=list)
    measurements: list[PostmortemMeasurement] = Field(default_factory=list)
    photos: list[str] = Field(default_factory=list)
    notes: str = ""
    recorded_at: datetime = Field(default_factory=utc_now)


class CalibrationPatchProposal(HarnessModel):
    """Proposed numeric calibration update for ``workshop/printer-calibration.json``."""

    material_id: str
    fit_class: FitClass | None = None
    field_path: str
    parameter: Literal["clearance", "pressure_advance_k", "flow_ratio"] = "clearance"
    unit: str = "mm"
    current_value: float | None = None
    proposed_value: float | None = None
    delta: float | None = None
    current_value_mm: float = 0.0
    proposed_value_mm: float = 0.0
    delta_mm: float = 0.0
    rationale: str
    evidence_sources: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_clearance_values(self) -> CalibrationPatchProposal:
        if self.parameter == "clearance" and self.proposed_value is None:
            self.current_value = self.current_value_mm
            self.proposed_value = self.proposed_value_mm
            self.delta = self.delta_mm
        return self


class MechanicsPatchProposal(HarnessModel):
    """Proposed structural allowable update for ``workshop/printer-calibration.json``."""

    material_id: str
    field_path: str
    current_value_mpa: float
    proposed_value_mpa: float
    delta_mpa: float
    trigger_defects: list[str] = Field(default_factory=list)
    rationale: str
    evidence_sources: list[str] = Field(default_factory=list)


class AceBulletProposal(HarnessModel):
    """Proposed ACE playbook delta for ``workshop/printer-profile.md``."""

    action: Literal["ADD", "BUMP_HELPFUL", "BUMP_HARMFUL", "SUPERSEDE"]
    rule_id: str | None = None
    title: str
    body: str
    helpful_delta: int = 0
    harmful_delta: int = 0
    verified_date: str
    evidence_sources: list[str] = Field(default_factory=list)


class RetroHarvestPacket(HarnessModel):
    """Structured P6 Physical Retro packet awaiting human review & approval."""

    project_id: str
    harvested_at: datetime = Field(default_factory=utc_now)
    ledger_event_counts: dict[str, int] = Field(default_factory=dict)
    review_verdict_counts: dict[str, int] = Field(default_factory=dict)
    recurring_defects: dict[str, int] = Field(default_factory=dict)
    postmortems_analyzed: int = Field(default=0, ge=0)
    calibration_records_analyzed: int = Field(default=0, ge=0)
    telemetry_logs_analyzed: int = Field(default=0, ge=0)
    print_snapshot_paths: list[str] = Field(default_factory=list)
    watchdog_summary: list[dict[str, Any]] = Field(default_factory=list)
    calibration_proposals: list[CalibrationPatchProposal] = Field(default_factory=list)
    mechanics_proposals: list[MechanicsPatchProposal] = Field(default_factory=list)
    ace_proposals: list[AceBulletProposal] = Field(default_factory=list)
    summary_markdown: str = ""


def _parse_existing_cal_rules(profile_path: Path) -> dict[str, tuple[str, int, int, str]]:
    """Parse existing ``[CAL-NN]`` bullets from ``workshop/printer-profile.md``."""
    rules: dict[str, tuple[str, int, int, str]] = {}
    if not profile_path.is_file():
        return rules
    for line in profile_path.read_text(encoding="utf-8").splitlines():
        match = _CAL_RULE_RE.match(line)
        if match:
            rules[match.group("id")] = (
                match.group("title").strip(),
                int(match.group("helpful")),
                int(match.group("harmful")),
                match.group("verified").strip(),
            )
    return rules


def _load_postmortems(project_dir: Path) -> list[tuple[str, PrintPostmortemRecord]]:
    records: list[tuple[str, PrintPostmortemRecord]] = []
    prints_dir = project_dir / ProjectFiles.PRINTS_DIR
    if not prints_dir.is_dir():
        return records

    for pdir in sorted(prints_dir.iterdir()):
        pm_dir = pdir / PrintFiles.POSTMORTEM_DIR
        if not (pdir.is_dir() and pm_dir.is_dir()):
            continue
        for json_file in sorted(pm_dir.glob("*.json")):
            if json_file.name.lower() == CALIBRATION_RECORD_FILENAME:
                continue
            rel = str(json_file.relative_to(project_dir))
            raw = json_file.read_text(encoding="utf-8")
            record = PrintPostmortemRecord.model_validate_json(raw)
            records.append((rel, record))
    return records


def _load_calibration_measurements(
    project_dir: Path,
) -> list[tuple[str, CalibrationMeasurementRecord]]:
    """Load PA / Flow ``prints/*/postmortem/calibration.json`` measurements."""
    records: list[tuple[str, CalibrationMeasurementRecord]] = []
    prints_dir = project_dir / ProjectFiles.PRINTS_DIR
    if not prints_dir.is_dir():
        return records

    for pdir in sorted(prints_dir.iterdir()):
        cal_file = pdir / PrintFiles.POSTMORTEM_DIR / CALIBRATION_RECORD_FILENAME
        if not (pdir.is_dir() and cal_file.is_file()):
            continue
        rel = str(cal_file.relative_to(project_dir))
        raw = cal_file.read_text(encoding="utf-8")
        record = CalibrationMeasurementRecord.model_validate_json(raw)
        records.append((rel, record))
    return records


def _load_telemetry_logs(project_dir: Path) -> list[tuple[str, PrintTelemetryLog]]:
    """Load Phase P5 ``prints/*/telemetry.json`` logs (tolerating legacy/corrupt files)."""
    logs: list[tuple[str, PrintTelemetryLog]] = []
    prints_dir = project_dir / ProjectFiles.PRINTS_DIR
    if not prints_dir.is_dir():
        return logs

    for pdir in sorted(prints_dir.iterdir()):
        tel_path = pdir / PrintFiles.TELEMETRY_JSON
        if not (pdir.is_dir() and tel_path.is_file()):
            continue
        try:
            rec = PrintTelemetryLog.model_validate_json(tel_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            continue
        logs.append((str(tel_path.relative_to(project_dir)), rec))
    return logs


def _discover_print_snapshots(
    project_dir: Path,
    telemetry_logs: list[tuple[str, PrintTelemetryLog]],
) -> list[str]:
    """Collect relative paths of all P5 watchdog snapshots strictly inside ``project_dir``."""
    found: set[str] = set()
    root_resolved = project_dir.resolve()
    prints_dir = root_resolved / ProjectFiles.PRINTS_DIR
    if prints_dir.is_dir():
        for pdir in sorted(prints_dir.iterdir()):
            snap_dir = pdir / PrintFiles.SNAPSHOTS_DIR
            if not (pdir.is_dir() and snap_dir.is_dir()):
                continue
            for item in sorted(snap_dir.iterdir()):
                try:
                    item_resolved = item.resolve()
                except OSError:
                    continue
                if (
                    item_resolved.is_relative_to(root_resolved)
                    and item_resolved.is_file()
                    and item_resolved.suffix.lower() in _SNAPSHOT_SUFFIXES
                ):
                    found.add(str(item_resolved.relative_to(root_resolved)))

    for _, log in telemetry_logs:
        for rel in log.snapshot_rel_paths:
            cleaned = rel.strip()
            if not cleaned or "\x00" in cleaned:
                continue
            cand_rel = Path(cleaned)
            if cand_rel.is_absolute():
                logger.warning(
                    "Ignoring absolute snapshot_rel_path outside project root: %r", cleaned
                )
                continue
            try:
                resolved = (root_resolved / cand_rel).resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(root_resolved):
                logger.warning(
                    "Ignoring path-traversal snapshot_rel_path outside project root: %r",
                    cleaned,
                )
                continue
            if resolved.is_file() and resolved.suffix.lower() in _SNAPSHOT_SUFFIXES:
                found.add(str(resolved.relative_to(root_resolved)))
    return sorted(found)


def _load_reviews(project_dir: Path) -> list[tuple[str, CriticReviewRecord]]:
    reviews: list[tuple[str, CriticReviewRecord]] = []
    iters_dir = project_dir / ProjectFiles.ITERATIONS_DIR
    if not iters_dir.is_dir():
        return reviews

    for vdir in sorted(iters_dir.iterdir()):
        review_path = vdir / IterationFiles.REVIEW_JSON
        if vdir.is_dir() and review_path.is_file():
            rel = str(review_path.relative_to(project_dir))
            rec = CriticReviewRecord.model_validate_json(review_path.read_text(encoding="utf-8"))
            reviews.append((rel, rec))
    return reviews


def _propose_calibration_patches(
    postmortems: list[tuple[str, PrintPostmortemRecord]],
    calibration: CalibrationProfile | None,
) -> list[CalibrationPatchProposal]:
    if calibration is None:
        return []

    # Group signed per-side clearance adjustments by (material_id, fit_class)
    deltas: dict[tuple[str, FitClass], list[tuple[float, str]]] = {}
    for rel_src, record in postmortems:
        mat_id = record.material_id
        if mat_id not in calibration.materials:
            continue
        for meas in record.measurements:
            if meas.fit_class is None:
                continue
            error_mm = meas.expected_mm - meas.measured_mm  # >0 means actual hole/gap too small
            suggested_delta = 0.0
            if meas.fit_result == "too_tight":
                suggested_delta = max(_CLEARANCE_STEP_MM, abs(error_mm) / 2.0)
            elif meas.fit_result == "too_loose":
                suggested_delta = -max(_CLEARANCE_STEP_MM, abs(error_mm) / 2.0)
            elif abs(error_mm) >= 0.04:
                suggested_delta = error_mm / 2.0

            if abs(suggested_delta) >= 0.01:
                deltas.setdefault((mat_id, meas.fit_class), []).append(
                    (suggested_delta, f"{rel_src}:{meas.feature}")
                )

    proposals: list[CalibrationPatchProposal] = []
    for (mat_id, fit_cls), samples in sorted(deltas.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        avg_delta = round(sum(s[0] for s in samples) / len(samples), 3)
        if abs(avg_delta) < 0.01:
            continue
        current = calibration.get_clearance(mat_id, fit_cls)
        proposed = round(
            min(_MAX_CLEARANCE_MM, max(_MIN_CLEARANCE_MM, current + avg_delta)),
            3,
        )
        if proposed == current:
            continue
        field_name = f"{fit_cls.value}_mm"
        proposals.append(
            CalibrationPatchProposal(
                material_id=mat_id,
                fit_class=fit_cls,
                field_path=f"materials.{mat_id}.clearances.{field_name}",
                current_value_mm=current,
                proposed_value_mm=proposed,
                delta_mm=round(proposed - current, 3),
                rationale=(
                    f"Averaged {len(samples)} physical caliper/fit measurement(s) for "
                    f"{mat_id} ({fit_cls.value} fit); keeps slicer xy_hole_compensation_mm=0.0."
                ),
                evidence_sources=[s[1] for s in samples],
            )
        )
    return proposals


def _propose_extrusion_calibration_patches(
    cal_records: list[tuple[str, CalibrationMeasurementRecord]],
    calibration: CalibrationProfile | None,
) -> list[CalibrationPatchProposal]:
    """Propose human-gated ``pressure_advance_k`` and ``flow_ratio`` workshop updates."""
    if calibration is None or not cal_records:
        return []

    pa_samples: dict[str, list[tuple[datetime, int, str, float, CalibrationMeasurementRecord]]] = {}
    flow_samples: dict[
        str, list[tuple[datetime, int, str, float, CalibrationMeasurementRecord]]
    ] = {}
    pa_mode_rank = {"flow1": 0, "flow2": 1, "combined": 2, "pa": 3}
    flow_mode_rank = {"pa": 0, "flow1": 1, "combined": 2, "flow2": 3}

    for rel_src, rec in cal_records:
        mat_id = normalize_material_id(rec.material_id)
        if mat_id not in calibration.materials:
            continue
        if rec.pressure_advance_k is not None:
            pa_samples.setdefault(mat_id, []).append(
                (
                    rec.recorded_at,
                    pa_mode_rank.get(rec.mode, 0),
                    rel_src,
                    round(float(rec.pressure_advance_k), 4),
                    rec,
                )
            )
        if rec.flow_ratio is not None:
            flow_samples.setdefault(mat_id, []).append(
                (
                    rec.recorded_at,
                    flow_mode_rank.get(rec.mode, 0),
                    rel_src,
                    round(float(rec.flow_ratio), 4),
                    rec,
                )
            )

    proposals: list[CalibrationPatchProposal] = []
    for mat_id in sorted(set(pa_samples) | set(flow_samples)):
        mat_cal = calibration.materials[mat_id]

        if mat_id in pa_samples:
            ordered_pa = sorted(pa_samples[mat_id], key=lambda item: (item[0], item[1], item[2]))
            latest_pa = ordered_pa[-1]
            proposed_k = latest_pa[3]
            current_k = mat_cal.pressure_advance_k
            if current_k is None or abs(proposed_k - current_k) >= 1e-4:
                delta_k = round(proposed_k - current_k, 4) if current_k is not None else None
                rec_latest = latest_pa[4]
                proposals.append(
                    CalibrationPatchProposal(
                        material_id=mat_id,
                        fit_class=None,
                        field_path=f"materials.{mat_id}.pressure_advance_k",
                        parameter="pressure_advance_k",
                        unit="K",
                        current_value=current_k,
                        proposed_value=proposed_k,
                        delta=delta_k,
                        rationale=(
                            f"Recorded PA calibration measurement (K={proposed_k:.4f}, "
                            f"print {rec_latest.print_id}, mode={rec_latest.mode}) for {mat_id}; "
                            "human-gated proposal for workshop/printer-calibration.json."
                        ),
                        evidence_sources=[item[2] for item in ordered_pa],
                    )
                )

        if mat_id in flow_samples:
            ordered_flow = sorted(
                flow_samples[mat_id], key=lambda item: (item[0], item[1], item[2])
            )
            latest_flow = ordered_flow[-1]
            proposed_flow = latest_flow[3]
            current_flow = mat_cal.flow_ratio
            if current_flow is None or abs(proposed_flow - current_flow) >= 1e-4:
                delta_flow = (
                    round(proposed_flow - current_flow, 4) if current_flow is not None else None
                )
                rec_latest = latest_flow[4]
                pass_bits: list[str] = []
                if rec_latest.pass1_selected_pct is not None:
                    pass_bits.append(f"pass1={rec_latest.pass1_selected_pct:+g}%")
                if rec_latest.pass2_selected_pct is not None:
                    pass_bits.append(f"pass2={rec_latest.pass2_selected_pct:+g}%")
                pass_detail = f", {', '.join(pass_bits)}" if pass_bits else ""
                proposals.append(
                    CalibrationPatchProposal(
                        material_id=mat_id,
                        fit_class=None,
                        field_path=f"materials.{mat_id}.flow_ratio",
                        parameter="flow_ratio",
                        unit="ratio",
                        current_value=current_flow,
                        proposed_value=proposed_flow,
                        delta=delta_flow,
                        rationale=(
                            f"Recorded Flow calibration measurement (flow_ratio={proposed_flow:.4f}"
                            f", print {rec_latest.print_id}, mode={rec_latest.mode}{pass_detail}) "
                            f"for {mat_id}; human-gated proposal for "
                            "workshop/printer-calibration.json."
                        ),
                        evidence_sources=[item[2] for item in ordered_flow],
                    )
                )

    return proposals


def _propose_mechanics_patches(
    postmortems: list[tuple[str, PrintPostmortemRecord]],
    calibration: CalibrationProfile | None,
) -> list[MechanicsPatchProposal]:
    """Propose conservative Z-layer allowable derating when physical prints snap/delaminate."""
    if calibration is None:
        return []

    hits_by_mat: dict[str, tuple[set[str], list[str]]] = {}
    for rel_src, record in postmortems:
        mat_id = record.material_id
        if mat_id not in calibration.materials:
            continue
        matched = {
            d.strip().lower()
            for d in record.defects
            if d.strip().lower() in _STRUCTURAL_FAILURE_DEFECTS
        }
        if not matched:
            continue
        defects_set, sources_list = hits_by_mat.setdefault(mat_id, (set(), []))
        defects_set.update(matched)
        sources_list.append(rel_src)

    proposals: list[MechanicsPatchProposal] = []
    for mat_id, (defects_set, sources_list) in sorted(hits_by_mat.items()):
        mat_cal = calibration.materials[mat_id]
        mech = mat_cal.mechanics
        if mech is None:
            continue
        current = float(mech.sigma_z_allow_mpa)
        proposed = round(max(_MIN_SIGMA_Z_ALLOW_MPA, current * _SIGMA_Z_DERATE_FACTOR), 2)
        if proposed >= current:
            continue
        sorted_defects = sorted(defects_set)
        proposals.append(
            MechanicsPatchProposal(
                material_id=mat_id,
                field_path=f"materials.{mat_id}.mechanics.sigma_z_allow_mpa",
                current_value_mpa=current,
                proposed_value_mpa=proposed,
                delta_mpa=round(proposed - current, 2),
                trigger_defects=sorted_defects,
                rationale=(
                    f"Physical postmortem reported structural failure(s) "
                    f"({', '.join(sorted_defects)}) in {mat_id}; propose 10% conservative "
                    f"sigma_z_allow_mpa derating and enforce root fillets/gussets via "
                    f"cad_lib.mechanics."
                ),
                evidence_sources=sorted(set(sources_list)),
            )
        )
    return proposals


def _propose_ace_deltas(
    postmortems: list[tuple[str, PrintPostmortemRecord]],
    reviews: list[tuple[str, CriticReviewRecord]],
    telemetry_logs: list[tuple[str, PrintTelemetryLog]],
    existing_rules: dict[str, tuple[str, int, int, str]],
    verified_date: str,
) -> list[AceBulletProposal]:
    proposals: list[AceBulletProposal] = []
    defect_sources: dict[str, list[str]] = {}

    for rel_src, record in postmortems:
        for defect in record.defects:
            key = defect.strip().lower()
            if key:
                defect_sources.setdefault(key, []).append(rel_src)
        for meas in record.measurements:
            if meas.fit_result == "too_tight":
                defect_sources.setdefault("fit_too_tight", []).append(rel_src)
            elif meas.fit_result == "too_loose":
                defect_sources.setdefault("fit_too_loose", []).append(rel_src)

    for rel_src, review in reviews:
        for defect in review.defect_classes:
            key = defect.strip().lower()
            if key:
                defect_sources.setdefault(key, []).append(rel_src)

    for rel_src, tlog in telemetry_logs:
        for defect in tlog.inferred_defects:
            key = defect.strip().lower()
            if key:
                defect_sources.setdefault(key, []).append(rel_src)

    # Map known defects to existing [CAL-NN] rules or propose new ADD bullets
    touched_rules: dict[str, list[str]] = {}
    novel_defects: dict[str, list[str]] = {}
    for defect_key, sources in sorted(defect_sources.items()):
        mapping = _DEFECT_TO_CAL_RULE.get(defect_key)
        if mapping and mapping[0] in existing_rules:
            touched_rules.setdefault(mapping[0], []).extend(sources)
        else:
            novel_defects[defect_key] = sources

    for rule_id, sources in sorted(touched_rules.items()):
        title = existing_rules[rule_id][0]
        unique_sources = sorted(set(sources))
        proposals.append(
            AceBulletProposal(
                action="BUMP_HELPFUL",
                rule_id=rule_id,
                title=title,
                body=(
                    f"Confirmed relevance of [{rule_id}] across {len(unique_sources)} "
                    f"review/postmortem evidence file(s); refresh verified={verified_date}."
                ),
                helpful_delta=1,
                harmful_delta=0,
                verified_date=verified_date,
                evidence_sources=unique_sources,
            )
        )

    for defect_key, sources in sorted(novel_defects.items()):
        unique_sources = sorted(set(sources))
        proposals.append(
            AceBulletProposal(
                action="ADD",
                rule_id=None,
                title=f"Mitigate recurring `{defect_key}` defect",
                body=(
                    f"Observed `{defect_key}` in {len(unique_sources)} artifact(s). "
                    f"Document concrete P2S DfAM countermeasure (verified={verified_date})."
                ),
                helpful_delta=1,
                harmful_delta=0,
                verified_date=verified_date,
                evidence_sources=unique_sources,
            )
        )

    # Clean successful postmortems with perfect fits reinforce [CAL-04]
    perfect_sources = [
        rel_src
        for rel_src, rec in postmortems
        if rec.outcome == "success"
        and not rec.defects
        and any(m.fit_result == "perfect" for m in rec.measurements)
    ]
    if perfect_sources and "CAL-04" in existing_rules and "CAL-04" not in touched_rules:
        proposals.append(
            AceBulletProposal(
                action="BUMP_HELPFUL",
                rule_id="CAL-04",
                title=existing_rules["CAL-04"][0],
                body=(
                    f"Physical print fit confirmed perfect across {len(perfect_sources)} "
                    f"postmortem(s); bump helpful counter and verified={verified_date}."
                ),
                helpful_delta=1,
                harmful_delta=0,
                verified_date=verified_date,
                evidence_sources=sorted(set(perfect_sources)),
            )
        )

    return proposals


def _render_retro_markdown(
    project_id: str,
    ledger_counts: dict[str, int],
    verdict_counts: dict[str, int],
    recurring_defects: dict[str, int],
    cal_proposals: list[CalibrationPatchProposal],
    ace_proposals: list[AceBulletProposal],
    watchdog_summary: list[dict[str, Any]] | None = None,
    snapshot_paths: list[str] | None = None,
    mechanics_proposals: list[MechanicsPatchProposal] | None = None,
) -> str:
    lines = [
        f"# P6 Physical Retro Harvest — `{project_id}`",
        "",
        "## Telemetry & Review Summary",
        f"- Ledger events: `{sum(ledger_counts.values())}` ({ledger_counts})",
        f"- Critic verdicts: `{verdict_counts}`",
        f"- Defects observed: `{recurring_defects}`",
    ]
    if watchdog_summary:
        lines.append(f"- P5 Watchdog logs analyzed: `{len(watchdog_summary)}`")
        for item in watchdog_summary:
            lines.append(
                f"  - `{item['print_id']}` ({item['iteration']}): health=`{item['final_health']}`, "
                f"layers=`{item['max_layer_reached']}`, auto_pauses=`{item['auto_pause_count']}`, "
                f"defects=`{item['inferred_defects']}`"
            )
    if snapshot_paths:
        lines.append(f"- P5 Watchdog snapshots available: `{len(snapshot_paths)}`")
    lines.extend(["", "## Proposed Calibration Patches (`workshop/printer-calibration.json`)"])
    if not cal_proposals:
        lines.append("- _No numeric tolerance changes proposed._")
    else:
        for patch in cal_proposals:
            if patch.parameter == "clearance":
                lines.append(
                    f"- `{patch.field_path}`: `{patch.current_value_mm} mm` -> "
                    f"`{patch.proposed_value_mm} mm` (delta `{patch.delta_mm:+.3f} mm`) — "
                    f"{patch.rationale}"
                )
            else:
                cur_str = (
                    "unset (null)"
                    if patch.current_value is None
                    else f"{patch.current_value:.4f}"
                )
                prop_str = (
                    f"{patch.proposed_value:.4f}"
                    if patch.proposed_value is not None
                    else "unset"
                )
                delta_str = "" if patch.delta is None else f" (delta `{patch.delta:+.4f}`)"
                lines.append(
                    f"- `{patch.field_path}`: `{cur_str}` -> `{prop_str}`{delta_str} — "
                    f"{patch.rationale}"
                )

    if mechanics_proposals:
        lines.extend(
            ["", "## Proposed Mechanics Allowables Updates (`workshop/printer-calibration.json`)"]
        )
        for mpatch in mechanics_proposals:
            lines.append(
                f"- `{mpatch.field_path}`: `{mpatch.current_value_mpa} MPa` -> "
                f"`{mpatch.proposed_value_mpa} MPa` (delta `{mpatch.delta_mpa:+.2f} MPa`, "
                f"defects={mpatch.trigger_defects}) — {mpatch.rationale}"
            )

    lines.extend(["", "## Proposed ACE Playbook Updates (`workshop/printer-profile.md`)"])
    if not ace_proposals:
        lines.append("- _No ACE playbook bullet updates proposed._")
    else:
        for prop in ace_proposals:
            tag = f"[{prop.rule_id}]" if prop.rule_id else "[NEW]"
            lines.append(
                f"- **{prop.action}** {tag} **{prop.title}** "
                f"(`helpful+{prop.helpful_delta} harmful+{prop.harmful_delta} "
                f"verified={prop.verified_date}`): {prop.body}"
            )

    lines.append("")
    return "\n".join(lines)


def harvest_retro(
    project_dir: Path,
    *,
    repo_root: Path | None = None,
    workshop_dir: Path | None = None,
    verified_date: str | None = None,
) -> RetroHarvestPacket:
    """Harvest ``ledger.jsonl``, ``review.json``, and ``postmortem/*.json`` for P6 Retro."""
    resolved_dir = project_dir.resolve()
    state_path = resolved_dir / ProjectFiles.STATE
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing {ProjectFiles.STATE} in {resolved_dir}")
    state = ProjectState.model_validate_json(state_path.read_text(encoding="utf-8"))
    date_tag = verified_date or datetime.now(UTC).strftime("%Y-%m-%d")

    ledger_path = resolved_dir / ProjectFiles.LEDGER
    ledger_entries: list[LedgerEntry] = []
    if ledger_path.is_file():
        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            stripped = ln.strip()
            if stripped:
                ledger_entries.append(LedgerEntry.model_validate_json(stripped))
    ledger_counts: dict[str, int] = dict(
        sorted(Counter(str(e.event_type) for e in ledger_entries).items())
    )

    reviews = _load_reviews(resolved_dir)
    verdict_counts = dict(sorted(Counter(r.verdict.value for _, r in reviews).items()))

    postmortems = _load_postmortems(resolved_dir)
    cal_records = _load_calibration_measurements(resolved_dir)
    telemetry_logs = _load_telemetry_logs(resolved_dir)
    snapshot_paths = _discover_print_snapshots(resolved_dir, telemetry_logs)
    watchdog_summary: list[dict[str, Any]] = [
        {
            "print_id": tlog.print_id,
            "iteration": tlog.iteration,
            "final_health": tlog.final_health.value,
            "final_printer_state": tlog.final_printer_state.value,
            "duration_s": tlog.duration_s,
            "max_layer_reached": tlog.max_layer_reached,
            "pause_count": tlog.pause_count,
            "auto_pause_count": tlog.auto_pause_count,
            "hms_codes_seen": list(tlog.hms_codes_seen),
            "print_errors_seen": list(tlog.print_errors_seen),
            "inferred_defects": list(tlog.inferred_defects),
            "snapshot_count": len(tlog.snapshot_rel_paths),
        }
        for _, tlog in telemetry_logs
    ]

    defect_counter: Counter[str] = Counter()
    for _, review in reviews:
        for d in review.defect_classes:
            if d.strip():
                defect_counter[d.strip().lower()] += 1
    for _, pm in postmortems:
        for d in pm.defects:
            if d.strip():
                defect_counter[d.strip().lower()] += 1
        for meas in pm.measurements:
            if meas.fit_result == "too_tight":
                defect_counter["fit_too_tight"] += 1
            elif meas.fit_result == "too_loose":
                defect_counter["fit_too_loose"] += 1
    for _, tlog in telemetry_logs:
        for d in tlog.inferred_defects:
            if d.strip():
                defect_counter[d.strip().lower()] += 1
    recurring_defects = dict(sorted(defect_counter.items()))

    ws_dir = (workshop_dir or get_workshop_dir(repo_root)).resolve()
    cal_path = (
        ws_dir / "printer-calibration.json"
        if workshop_dir is not None
        else get_calibration_path(repo_root)
    )
    calibration: CalibrationProfile | None = None
    if cal_path.is_file():
        calibration = CalibrationProfile.model_validate_json(cal_path.read_text(encoding="utf-8"))

    existing_rules = _parse_existing_cal_rules(ws_dir / "printer-profile.md")

    cal_proposals = _propose_calibration_patches(
        postmortems, calibration
    ) + _propose_extrusion_calibration_patches(cal_records, calibration)
    mech_proposals = _propose_mechanics_patches(postmortems, calibration)
    ace_proposals = _propose_ace_deltas(
        postmortems, reviews, telemetry_logs, existing_rules, date_tag
    )
    summary_md = _render_retro_markdown(
        state.project_id,
        ledger_counts,
        verdict_counts,
        recurring_defects,
        cal_proposals,
        ace_proposals,
        watchdog_summary=watchdog_summary,
        snapshot_paths=snapshot_paths,
        mechanics_proposals=mech_proposals,
    )

    return RetroHarvestPacket(
        project_id=state.project_id,
        ledger_event_counts=ledger_counts,
        review_verdict_counts=verdict_counts,
        recurring_defects=recurring_defects,
        postmortems_analyzed=len(postmortems),
        calibration_records_analyzed=len(cal_records),
        telemetry_logs_analyzed=len(telemetry_logs),
        print_snapshot_paths=snapshot_paths,
        watchdog_summary=watchdog_summary,
        calibration_proposals=cal_proposals,
        mechanics_proposals=mech_proposals,
        ace_proposals=ace_proposals,
        summary_markdown=summary_md,
    )


__all__ = [
    "AceBulletProposal",
    "CalibrationPatchProposal",
    "MechanicsPatchProposal",
    "PostmortemMeasurement",
    "PrintPostmortemRecord",
    "RetroHarvestPacket",
    "harvest_retro",
]
