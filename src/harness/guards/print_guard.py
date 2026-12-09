"""Physical print and AMS 2 Pro drying safety gates (``src/harness/guards/print_guard.py``).

Enforces:
- ``stage_print_job``: verifies Tier 1/2/3 proofs & hashes, computes exact SHA-256 of
  ``plate.gcode.3mf``, attaches 15 m² room air-quality advisory, writes ``prints/pNNN/staged.json``
- ``verify_print_execution``: tamper-proof SHA-256 re-verification, full 4-item human
  checklist check, printer ``IDLE``/``FINISH`` state, zero critical HMS alerts, nozzle &
  build plate matching
- ``validate_ams_drying``: HARD BLOCK on ``temp_c > 48 °C`` if ANY loaded tray contains
  PLA/PLA+/TPU or unknown material OR ``human_pla_removed_confirmed is not True``;
  HARD BLOCK on drying during ``RUNNING`` without external 24V/4A adapter;
  HARD BLOCK on ``rotate_tray`` during active printing.
"""

from __future__ import annotations

import hmac
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from harness.cad_lib.profiles import load_calibration_profile
from harness.config import (
    AMS_PLA_DRYING_MAX_TEMP_C,
    PETG_CF_DRYING_HOURS_MIN,
    PRINT_ID_RE,
    ROOM_AREA_M2,
    IterationFiles,
    PrintFiles,
    ProjectFiles,
)
from harness.contracts import (
    AmsTrayInfo,
    CalibrationProfile,
    CriticReviewRecord,
    LedgerEntry,
    MaterialId,
    PrintChecklistAck,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    ReviewVerdict,
    SafetyGateResult,
    Severity,
    StagedAmsDryTicket,
    StagedPrintTicket,
    has_incompatible_monolithic_materials,
    normalize_material_id,
)
from harness.guards._artifact_proofs import (
    verify_geometry_qa_artifact,
    verify_slicer_qa_artifact,
)
from harness.io_atomic import atomic_write_text, flock_directory, sha256_bytes, sha256_file
from harness.project import (
    append_ledger,
    get_iteration_dir,
    load_project_state,
)

_PRINT_ID_RE: Final[re.Pattern[str]] = PRINT_ID_RE
_ACTIVE_PRINT_STATES: Final[frozenset[PrinterRunState]] = frozenset(
    {
        PrinterRunState.RUNNING,
        PrinterRunState.PREPARE,
        PrinterRunState.PAUSE,
    }
)
_SAFE_START_STATES: Final[frozenset[PrinterRunState]] = frozenset(
    {
        PrinterRunState.IDLE,
        PrinterRunState.FINISH,
    }
)


class PrintGuardError(ValueError):
    """Raised when print staging or physical safety verification fails closed."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        super().__init__("Print safety gate blocked: " + "; ".join(reasons))


def _normalize_plate_type(raw: str | None) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    cleaned = re.sub(r"_plate$", "", cleaned)
    aliases = {
        "textured_pei": "textured_pei",
        "pei_textured": "textured_pei",
        "smooth_pei": "smooth_pei",
        "high_temp": "smooth_pei",
        "high_temp_pei": "smooth_pei",
        "cool": "cool_plate",
        "cool_plate": "cool_plate",
        "supertack": "cool_plate",
        "engineering": "engineering_plate",
    }
    return aliases.get(cleaned, cleaned)


def _contains_petg_cf(material_ids: Sequence[str]) -> bool:
    for mat in material_ids:
        norm = mat.strip().lower()
        if "petg" in norm or "cf" in norm:
            return True
    return False


def build_air_quality_advisory(
    material_ids: Sequence[str],
    *,
    estimated_time_s: int = 0,
) -> str:
    """Build 15 m² home-office air quality & handling advisory for the staged materials."""
    hours = estimated_time_s / 3600.0 if estimated_time_s > 0 else 0.0
    if _contains_petg_cf(material_ids):
        return (
            f"PETG-CF in {ROOM_AREA_M2:.0f} m² home office: crack window for micro-ventilation, "
            "run HEPA H13 + granular activated carbon purifier on Medium/High during print + "
            "20 min after, and enable P2S post-print air purification. Wear nitrile gloves on "
            "sharp supports; NEVER dry-sand PETG-CF indoors (wet-sand outdoors only)."
        )
    if hours > 2.0:
        return (
            f"PLA Basic long print ({hours:.1f} h) in {ROOM_AREA_M2:.0f} m² study: "
            "run HEPA H13 + granular carbon purifier, enable P2S post-print purification, and "
            "crack window (P2S Cold-Air Intake leaks some chamber air past internal carbon filter)."
        )
    return (
        f"PLA Basic (low-emission default) in {ROOM_AREA_M2:.0f} m² study: run HEPA H13 + "
        "granular carbon purifier beside P2S, enable post-print purification, and crack window "
        "if total session exceeds 2 hours."
    )


def _check_incompatible_materials(material_ids: Sequence[str]) -> list[str]:
    if not has_incompatible_monolithic_materials(material_ids):
        return []
    normalized = sorted({normalize_material_id(m) for m in material_ids if str(m).strip()})
    return [
        f"Incompatible materials {normalized} cannot be fused in one monolithic body"
    ]


def _allocate_next_print_dir(project_dir: Path) -> tuple[str, Path]:
    prints_root = project_dir / ProjectFiles.PRINTS_DIR
    prints_root.mkdir(parents=True, exist_ok=True)
    max_num = 0
    for child in prints_root.iterdir():
        if child.is_dir():
            match = _PRINT_ID_RE.match(child.name)
            if match:
                max_num = max(max_num, int(match.group(1)))
    ticket_id = f"p{max_num + 1:03d}"
    print_dir = prints_root / ticket_id
    print_dir.mkdir(parents=True, exist_ok=False)
    (print_dir / PrintFiles.POSTMORTEM_DIR).mkdir(parents=True, exist_ok=True)
    return ticket_id, print_dir


def stage_print_job(
    project_dir: Path,
    iteration: str,
    material_info: Mapping[str, Any] | None = None,
    *,
    require_tier3_pass: bool = True,
    actor: str = "harness",
    profile: CalibrationProfile | None = None,
    repo_root: Path | None = None,
) -> StagedPrintTicket:
    """Verify Tier 1/2/3 artifacts, hash ``plate.gcode.3mf``, and write ``prints/pNNN/staged.json``.

    Stage-only: never transmits files or sends print commands to the printer.
    """
    resolved_project = project_dir.resolve()
    cal = profile if profile is not None else load_calibration_profile(repo_root=repo_root)
    state = load_project_state(resolved_project)
    iter_dir = get_iteration_dir(resolved_project, iteration).resolve()
    if not iter_dir.is_dir():
        raise PrintGuardError([f"Iteration directory does not exist: {iter_dir}"])

    info = dict(material_info) if material_info else {}
    reasons: list[str] = []
    warnings: list[str] = []

    # 1. Verify plate.gcode.3mf exists, is non-empty, and hash it
    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
    plate_sha: str | None = None
    if not plate_path.is_file():
        reasons.append(f"Missing {IterationFiles.PLATE_GCODE_3MF} in {iteration}")
    elif plate_path.stat().st_size == 0:
        reasons.append(f"Empty (0-byte) {IterationFiles.PLATE_GCODE_3MF} in {iteration}")
    else:
        plate_sha = sha256_file(plate_path)

    # 2. Verify Tier 1 qa-geometry.json + model artifact SHA-256 binding
    geom_proof = verify_geometry_qa_artifact(
        resolved_project,
        iter_dir,
        iteration,
        check_mixed_incompatible=True,
    )
    reasons.extend(geom_proof.reasons)
    geom_report = geom_proof.report
    actual_geom_sha = geom_proof.qa_sha256
    actual_model_sha = geom_proof.model_sha256

    # 3. Verify Tier 2 qa-slice.json (single read + strict plate/model SHA-256 binding)
    slice_proof = verify_slicer_qa_artifact(
        resolved_project,
        iter_dir,
        iteration,
        actual_model_sha=actual_model_sha,
        actual_plate_sha=plate_sha,
        require_plate_binding=True,
        allow_slicer_unavailable=False,
        check_floating_warning=True,
    )
    reasons.extend(slice_proof.reasons)
    slice_report = slice_proof.report
    actual_slice_sha = slice_proof.qa_sha256

    # 4. Verify Tier 3 review.json (iteration + full evidence SHA-256 binding)
    review_path = iter_dir / IterationFiles.REVIEW_JSON
    review_verdict: ReviewVerdict | None = None
    if review_path.is_file():
        try:
            review = CriticReviewRecord.model_validate_json(
                review_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError, ValueError) as exc:
            reasons.append(f"Corrupt {IterationFiles.REVIEW_JSON}: {exc}")
        else:
            review_verdict = review.verdict
            if review.iteration != iteration:
                reasons.append(
                    f"{IterationFiles.REVIEW_JSON} iteration mismatch: "
                    f"file says {review.iteration!r}, expected {iteration!r}"
                )
            if require_tier3_pass and review.verdict is not ReviewVerdict.PASS:
                reasons.append(
                    f"Tier 3 critic review is {review.verdict.value}; PASS required before staging"
                )
            if review.verdict is ReviewVerdict.PASS or require_tier3_pass:
                if actual_model_sha is not None and (
                    review.evidence.model_sha256 is None
                    or not hmac.compare_digest(actual_model_sha, review.evidence.model_sha256)
                ):
                    reasons.append("Model SHA-256 differs from review.json evidence")
                if actual_geom_sha is not None and (
                    review.evidence.qa_geometry_sha256 is None
                    or not hmac.compare_digest(actual_geom_sha, review.evidence.qa_geometry_sha256)
                ):
                    reasons.append("qa-geometry.json SHA-256 differs from review.json evidence")
                if actual_slice_sha is not None and (
                    review.evidence.qa_slice_sha256 is None
                    or not hmac.compare_digest(actual_slice_sha, review.evidence.qa_slice_sha256)
                ):
                    reasons.append("qa-slice.json SHA-256 differs from review.json evidence")
            if (
                plate_sha is not None
                and review.evidence.plate_sha256 is not None
                and not hmac.compare_digest(plate_sha, review.evidence.plate_sha256)
            ):
                reasons.append("plate.gcode.3mf SHA-256 differs from review.json evidence")
    elif require_tier3_pass:
        reasons.append(f"Missing Tier 3 {IterationFiles.REVIEW_JSON} in {iteration}")

    # 5. Material metadata & advisories (never allow caller material_info to suppress PETG-CF)
    geom_materials: list[str] = []
    if geom_report is not None:
        if geom_report.part_materials:
            geom_materials = [str(m) for m in geom_report.part_materials if str(m).strip()]
        elif geom_report.material:
            geom_materials = [str(geom_report.material)]

    slice_materials: list[str] = []
    if slice_report is not None:
        slice_materials = [
            str(u.material) for u in slice_report.filament_usage if str(u.material).strip()
        ]

    caller_materials: list[str] = []
    raw_materials = info.get("material_ids")
    if isinstance(raw_materials, list) and raw_materials:
        caller_materials = [str(m) for m in raw_materials if str(m).strip()]
    elif info.get("material"):
        caller_materials = [str(info["material"])]

    if caller_materials:
        material_ids = list(caller_materials)
    elif geom_materials:
        material_ids = list(geom_materials)
    elif slice_materials:
        material_ids = list(slice_materials)
    else:
        material_ids = [str(MaterialId.PLA_BASIC)]

    has_petg_cf = (
        _contains_petg_cf(material_ids)
        or _contains_petg_cf(geom_materials)
        or _contains_petg_cf(slice_materials)
    )
    if has_petg_cf and not _contains_petg_cf(material_ids):
        material_ids.append(str(MaterialId.PETG_CF))

    raw_nozzle = info.get("expected_nozzle_mm", cal.nozzle_diameter_mm)
    try:
        if isinstance(raw_nozzle, bool):
            raise ValueError("expected_nozzle_mm must be a positive finite number")
        expected_nozzle = float(raw_nozzle)
    except (TypeError, ValueError):
        expected_nozzle = float("nan")
    if not math.isfinite(expected_nozzle) or expected_nozzle <= 0.0:
        reasons.append(f"Invalid expected_nozzle_mm ({raw_nozzle!r}); must be > 0 and finite")

    expected_plate = str(info.get("expected_plate_type", cal.plate_type))

    if not info.get("separate_parts", False):
        incompat_reasons: list[str] = []
        for source_mats in (caller_materials, geom_materials, slice_materials):
            for msg in _check_incompatible_materials(source_mats):
                if msg not in incompat_reasons:
                    incompat_reasons.append(msg)
        reasons.extend(incompat_reasons)
    if has_petg_cf and math.isfinite(expected_nozzle) and expected_nozzle <= 0.25:
        reasons.append("PETG-CF is prohibited on <= 0.2 mm nozzles (guaranteed fiber clog)")

    if reasons:
        append_ledger(
            resolved_project,
            LedgerEntry(
                event_type="print_blocked",
                project_id=state.project_id,
                actor=actor,
                iteration=iteration,
                status="blocked",
                artifact_sha256=plate_sha,
                summary=f"Staging blocked for {iteration}",
                details={"reasons": reasons},
            ),
        )
        raise PrintGuardError(reasons)

    assert plate_sha is not None
    assert actual_model_sha is not None
    assert geom_report is not None
    assert slice_report is not None

    required_slots_raw = info.get("required_ams_slots")
    if isinstance(required_slots_raw, list):
        required_slots = [int(s) for s in required_slots_raw]
    else:
        required_slots = sorted({u.slot for u in slice_report.filament_usage})

    flush_warn_ratio = cal.ams_flush_warn_ratio
    if slice_report.flush_ratio > flush_warn_ratio or slice_report.flush_warning:
        warnings.append(
            f"High AMS flush waste ({slice_report.flush_ratio * 100:.1f}% > "
            f"{flush_warn_ratio * 100:.0f}%): consider split-by-color parts or Z-band swaps."
        )
    if has_petg_cf:
        if slice_report.estimated_time_s > 6 * 3600 and expected_nozzle <= 0.45:
            warnings.append(
                "Long PETG-CF print (>6 h) on 0.4 mm hardened steel nozzle: monitor for CF clog; "
                "ensure filament is freshly dried (65 °C / 8–12 h)."
            )
        if _normalize_plate_type(expected_plate) == "smooth_pei":
            warnings.append("Smooth PEI + PETG-CF detected: glue-stick release layer is MANDATORY.")

    advisory = build_air_quality_advisory(
        material_ids, estimated_time_s=slice_report.estimated_time_s
    )

    with flock_directory(resolved_project):
        ticket_id, print_dir = _allocate_next_print_dir(resolved_project)
        ticket = StagedPrintTicket(
            ticket_id=ticket_id,
            project_id=state.project_id,
            iteration=iteration,
            plate_rel_path=str(plate_path.relative_to(resolved_project)),
            plate_sha256=plate_sha,
            model_sha256=actual_model_sha,
            material_ids=material_ids,
            required_ams_slots=required_slots,
            expected_nozzle_mm=expected_nozzle,
            expected_plate_type=expected_plate,
            estimated_time_s=slice_report.estimated_time_s,
            total_weight_g=slice_report.total_weight_g,
            flush_ratio=slice_report.flush_ratio,
            filament_usage=list(slice_report.filament_usage),
            tier1_qa_ok=geom_report.ok,
            tier2_slice_ok=slice_report.ok,
            tier3_review_verdict=review_verdict,
            air_quality_advisory=advisory,
            warnings=warnings,
            status="staged",
        )
        atomic_write_text(
            print_dir / PrintFiles.STAGED_JSON,
            ticket.model_dump_json(indent=2) + "\n",
        )

    append_ledger(
        resolved_project,
        LedgerEntry(
            event_type="print_staged",
            project_id=state.project_id,
            actor=actor,
            iteration=iteration,
            ticket_id=ticket.ticket_id,
            status="ok",
            artifact_sha256=plate_sha,
            summary=f"Staged print ticket {ticket.ticket_id} for {iteration}",
            details={
                "material_ids": material_ids,
                "estimated_time_s": ticket.estimated_time_s,
                "total_weight_g": ticket.total_weight_g,
            },
        ),
    )

    return ticket


def verify_print_execution(
    staged_ticket: StagedPrintTicket,
    plate_path: Path,
    checklist_ack: PrintChecklistAck,
    telemetry: PrinterTelemetrySnapshot,
    *,
    max_safe_nozzle_temp_c: float = 60.0,
    plate_bytes: bytes | None = None,
) -> SafetyGateResult:
    """Fail-closed physical Pre-Flight execution gate before transmitting a print job.

    Verifies:
    1. Ticket status is ``staged`` and Tier 1 + Tier 2 QA passed
    2. Exact SHA-256 of ``plate_path`` (or in-memory ``plate_bytes`` for zero-TOCTOU
       upload) matches ``staged_ticket.plate_sha256`` (blocks any 1-byte tamper)
    3. All four human Pre-Flight checklist boxes are confirmed
    4. Printer is online, in ``IDLE`` or ``FINISH`` state, with zero critical HMS alerts
    5. Installed nozzle diameter and build plate type match the staged ticket
    6. Required AMS slots are loaded and humidity/safety warnings are surfaced
    """
    reasons: list[str] = []
    warnings: list[str] = []

    if staged_ticket.status != "staged":
        reasons.append(
            f"Ticket {staged_ticket.ticket_id} is in status {staged_ticket.status!r}; "
            "only 'staged' tickets may be executed"
        )
    if not staged_ticket.tier1_qa_ok:
        reasons.append("Ticket does not have Tier 1 geometry QA approval")
    if not staged_ticket.tier2_slice_ok:
        reasons.append("Ticket does not have Tier 2 slicer QA approval")
    if staged_ticket.tier3_review_verdict is ReviewVerdict.FAIL:
        reasons.append("Ticket has Tier 3 critic review verdict FAIL; cannot execute print")

    # 1. Cryptographic SHA-256 binding against non-empty plate.gcode.3mf bytes
    if plate_bytes is not None:
        if len(plate_bytes) == 0:
            reasons.append(f"HARD BLOCK: Staged plate {plate_path.name} is empty (0 bytes)")
        else:
            actual_sha = sha256_bytes(plate_bytes)
            if not hmac.compare_digest(actual_sha, staged_ticket.plate_sha256):
                reasons.append(
                    f"HARD BLOCK: SHA-256 mismatch for {plate_path.name} — file was modified "
                    f"after staging (expected {staged_ticket.plate_sha256[:16]}..., "
                    f"got {actual_sha[:16]}...)"
                )
    elif not plate_path.is_file():
        reasons.append(f"Staged plate file missing on disk: {plate_path}")
    elif plate_path.stat().st_size == 0:
        reasons.append(f"HARD BLOCK: Staged plate {plate_path.name} is empty (0 bytes)")
    else:
        actual_sha = sha256_file(plate_path)
        if not hmac.compare_digest(actual_sha, staged_ticket.plate_sha256):
            reasons.append(
                f"HARD BLOCK: SHA-256 mismatch for {plate_path.name} — file was modified "
                f"after staging (expected {staged_ticket.plate_sha256[:16]}..., "
                f"got {actual_sha[:16]}...)"
            )

    # 2. Mandatory 4-item human Pre-Flight checklist
    if not checklist_ack.all_confirmed:
        missing_checks: list[str] = []
        if not checklist_ack.bed_clear_confirmed:
            missing_checks.append("bed_clear_confirmed")
        if not checklist_ack.plate_clean_and_correct:
            missing_checks.append("plate_clean_and_correct")
        if not checklist_ack.material_and_ventilation_ok:
            missing_checks.append("material_and_ventilation_ok")
        if not checklist_ack.nozzle_and_preview_verified:
            missing_checks.append("nozzle_and_preview_verified")
        reasons.append(
            "Incomplete human Pre-Flight checklist; missing confirmations: "
            + ", ".join(missing_checks)
        )

    # 3. Live printer state & HMS health
    if not telemetry.online:
        reasons.append("Printer is offline; cannot verify physical readiness")
    if telemetry.state not in _SAFE_START_STATES:
        reasons.append(
            f"Printer state is {telemetry.state.value}; must be IDLE or FINISH before starting"
        )
    blocking_hms = [
        alert
        for alert in telemetry.hms_alerts
        if alert.severity in {Severity.CRITICAL, Severity.FAIL}
    ]
    if blocking_hms:
        reasons.append(
            "Active critical HMS alert(s): "
            + ", ".join(f"{a.code} ({a.message or a.module})" for a in blocking_hms)
        )

    # 4. Nozzle diameter & build plate verification (reject None/NaN/inf fail-closed)
    if telemetry.nozzle_diameter_mm is None:
        reasons.append(
            "Printer telemetry did not report installed nozzle_diameter_mm "
            f"(expected {staged_ticket.expected_nozzle_mm} mm)"
        )
    elif (
        not math.isfinite(telemetry.nozzle_diameter_mm)
        or not math.isfinite(staged_ticket.expected_nozzle_mm)
        or abs(telemetry.nozzle_diameter_mm - staged_ticket.expected_nozzle_mm) > 0.01
    ):
        reasons.append(
            f"Nozzle diameter mismatch: printer reports {telemetry.nozzle_diameter_mm} mm "
            f"but plate expects {staged_ticket.expected_nozzle_mm} mm"
        )

    actual_plate = _normalize_plate_type(telemetry.plate_type)
    expected_plate = _normalize_plate_type(staged_ticket.expected_plate_type)
    if not actual_plate:
        reasons.append(
            f"Printer telemetry did not report installed plate_type (expected {expected_plate!r})"
        )
    elif actual_plate != expected_plate:
        reasons.append(
            f"Build plate mismatch: printer reports {telemetry.plate_type!r} ({actual_plate}) "
            f"but plate expects {staged_ticket.expected_plate_type!r} ({expected_plate})"
        )

    # 5. Required AMS slots presence check (fail-closed even if ams_trays is empty)
    if staged_ticket.required_ams_slots:
        ams0_trays = [tray for tray in telemetry.ams_trays if tray.ams_id == 0]
        scoped_trays = ams0_trays if ams0_trays else list(telemetry.ams_trays)
        tray_by_slot = {tray.slot: tray for tray in scoped_trays}
        for req_slot in staged_ticket.required_ams_slots:
            tray = tray_by_slot.get(req_slot)
            if tray is None or not tray.present:
                reasons.append(f"Required AMS slot {req_slot} is empty or not reported")

    # 6. Non-blocking operational advisories / warnings
    if telemetry.nozzle_temp_c > max_safe_nozzle_temp_c:
        warnings.append(
            f"Hotend temperature is currently {telemetry.nozzle_temp_c:.1f} °C "
            f"(> {max_safe_nozzle_temp_c:.0f} °C); verify bed safely before touching plate."
        )
    if telemetry.chamber_light_on is False:
        warnings.append(
            "Chamber LED is OFF; turn chamber light ON so P2S onboard NPU AI can inspect bed/print."
        )
    if telemetry.ams_humidity_pct is not None:
        if _contains_petg_cf(staged_ticket.material_ids) and telemetry.ams_humidity_pct > 25:
            warnings.append(
                f"AMS humidity is {telemetry.ams_humidity_pct}% RH (> 25%): dry PETG-CF at "
                "65 °C for 8–12 h (with all PLA spools removed) to avoid stringing/clogs."
            )
        elif telemetry.ams_humidity_pct > 40:
            warnings.append(
                f"AMS humidity is {telemetry.ams_humidity_pct}% RH (> 40%): consider a 45 °C "
                "maintenance dry cycle."
            )
    if _contains_petg_cf(staged_ticket.material_ids) and actual_plate == "smooth_pei":
        warnings.append("Smooth PEI with PETG-CF requires glue-stick release agent.")

    return SafetyGateResult(
        allowed=len(reasons) == 0,
        reasons=reasons,
        warnings=warnings,
    )


def validate_ams_drying(
    temp_c: float,
    duration_h: float,
    trays: Sequence[AmsTrayInfo],
    human_pla_removed_confirmed: bool,
    has_external_24v_adapter: bool,
    printer_state: PrinterRunState | str,
    rotate_tray: bool = False,
    *,
    ams_id: int = 0,
    profile: CalibrationProfile | None = None,
    repo_root: Path | None = None,
) -> SafetyGateResult:
    """Hard hardware safety interlock for Bambu Lab AMS 2 Pro active filament drying.

    HARD BLOCK conditions:
    1. ``temp_c > 48.0 °C`` (or stricter calibration cap) AND ANY of:
       - any loaded tray in the target ``ams_id`` contains PLA / PLA+ / TPU / PVA / BVOH
       - any loaded tray in the target ``ams_id`` has unknown/unidentified material
       - target ``ams_id`` has no tray telemetry while other AMS units are reported
       - ``human_pla_removed_confirmed is not True``
    2. Printer is actively printing (``RUNNING``/``PREPARE``/``PAUSE``) AND
       ``not has_external_24v_adapter`` (P2S Combo ships without the 24V/4A adapter!)
    3. ``rotate_tray is True`` while printer is actively printing
    4. Printer is ``OFFLINE`` or ``UNKNOWN``, or temperature/duration/``ams_id`` is out of bounds
    """
    cal = profile if profile is not None else load_calibration_profile(repo_root=repo_root)
    pla_max_temp_c = min(cal.ams_pla_max_dry_temp_c, AMS_PLA_DRYING_MAX_TEMP_C)
    petg_cal = cal.materials.get(str(MaterialId.PETG_CF))
    petg_min_hours = (
        petg_cal.recommended_drying_hours
        if petg_cal is not None and petg_cal.recommended_drying_hours is not None
        else PETG_CF_DRYING_HOURS_MIN
    )

    reasons: list[str] = []
    warnings: list[str] = []

    ams_id_valid = isinstance(ams_id, int) and not isinstance(ams_id, bool) and ams_id >= 0
    if not ams_id_valid:
        reasons.append(
            f"HARD BLOCK: Invalid ams_id {ams_id!r}; expected non-negative integer >= 0"
        )

    temp_finite = (
        isinstance(temp_c, (int, float))
        and not isinstance(temp_c, bool)
        and math.isfinite(temp_c)
    )
    dur_finite = (
        isinstance(duration_h, (int, float))
        and not isinstance(duration_h, bool)
        and math.isfinite(duration_h)
    )
    if not temp_finite or temp_c < 30.0 or temp_c > 85.0:
        reasons.append(
            f"HARD BLOCK: Drying temperature {temp_c} °C outside safe bounds [30, 85] °C"
        )
    if not dur_finite or duration_h <= 0.0 or duration_h > 24.0:
        reasons.append(f"HARD BLOCK: Drying duration {duration_h} h outside safe bounds (0, 24] h")

    try:
        state = (
            printer_state
            if isinstance(printer_state, PrinterRunState)
            else PrinterRunState(str(printer_state).upper())
        )
    except ValueError:
        state = PrinterRunState.UNKNOWN
        reasons.append(f"HARD BLOCK: Unrecognized printer state {printer_state!r} (fail-closed)")

    scoped_trays = [t for t in trays if t.ams_id == ams_id] if ams_id_valid else []
    reported_ams_ids = sorted({t.ams_id for t in trays})

    # 1. Shared-chamber PLA/TPU/PVA/BVOH/unknown spool-melt interlock (> 48 °C)
    if temp_finite and temp_c > pla_max_temp_c:
        temp_label = f"{temp_c:g}"
        if not trays:
            warnings.append(
                f"No AMS tray telemetry provided for >{pla_max_temp_c:g} °C drying; relying "
                "strictly on physical human confirmation that all PLA/TPU spools were removed."
            )
        elif ams_id_valid and not scoped_trays:
            reasons.append(
                f"HARD BLOCK: No tray telemetry reported for target AMS unit {ams_id} "
                f"(reported AMS units: {reported_ams_ids}); refusing > {pla_max_temp_c:g} °C "
                f"drying without verified slot state for AMS {ams_id}."
            )
        for tray in scoped_trays:
            if tray.is_low_temp_meltable():
                mat_label = tray.tray_sub_brands or tray.material_type or "PLA/TPU"
                reasons.append(
                    f"HARD BLOCK: Slot {tray.slot} (AMS {tray.ams_id}) contains low-temp "
                    f"material ({mat_label}); drying at {temp_label} °C (> {pla_max_temp_c:g} °C) "
                    "will soften/melt PLA/TPU spools (57 °C Vicat) inside the shared AMS 2 Pro."
                )
            elif tray.is_unknown_material():
                reasons.append(
                    f"HARD BLOCK: Slot {tray.slot} (AMS {tray.ams_id}) holds a spool with "
                    f"unknown material (unidentified/generic); refusing > {pla_max_temp_c:g} °C "
                    "drying because non-RFID PLA/TPU could melt inside the shared AMS 2 Pro."
                )

        if human_pla_removed_confirmed is not True:
            reasons.append(
                f"HARD BLOCK: Drying at {temp_label} °C (> {pla_max_temp_c:g} °C) "
                "requires explicit human confirmation (human_pla_removed_confirmed=True) that "
                "ALL PLA/TPU spools have been physically removed from the AMS 2 Pro."
            )
    elif trays and ams_id_valid and not scoped_trays:
        warnings.append(
            f"No tray telemetry reported for AMS unit {ams_id} "
            f"(reported AMS units: {reported_ams_ids})."
        )

    # 2. Power budget & printer run-state interlocks
    if state in {PrinterRunState.OFFLINE, PrinterRunState.UNKNOWN}:
        reasons.append(
            f"HARD BLOCK: Cannot start AMS drying while printer state is {state.value}"
        )

    if state in _ACTIVE_PRINT_STATES:
        if has_external_24v_adapter is not True:
            reasons.append(
                f"HARD BLOCK: Cannot dry while printer is {state.value} without external "
                "24V/4A AMS 2 Pro switching adapter (not included with P2S Combo)."
            )
        if bool(rotate_tray):
            reasons.append(
                f"HARD BLOCK: rotate_tray=True is prohibited while printer is {state.value} "
                "(cannot rotate an actively loaded spool during printing)."
            )

    # Helpful operational advisories (guarded against non-finite/non-numeric inputs)
    if temp_finite:
        if temp_c > 65.0:
            warnings.append("AMS 2 Pro maximum rated chamber temperature is 65 °C.")
        if 30.0 <= temp_c < 45.0:
            warnings.append(
                "Bambu P2S / AMS 2 Pro firmware typically clamps minimum drying temp to 45 °C."
            )
        if dur_finite and temp_c >= 60.0 and duration_h < petg_min_hours:
            warnings.append(
                f"Bambu PETG-CF drying typically requires >= {petg_min_hours:.0f} h "
                "(10–12 h if room ambient < 24 °C)."
            )

    return SafetyGateResult(
        allowed=len(reasons) == 0,
        reasons=reasons,
        warnings=warnings,
    )


def stage_ams_dry(
    target_material: str,
    temp_c: float,
    duration_h: float,
    *,
    ams_id: int = 0,
    project_id: str | None = None,
    rotate_tray: bool = False,
    has_external_24v_adapter: bool | None = None,
    ticket_id: str | None = None,
    profile: CalibrationProfile | None = None,
    repo_root: Path | None = None,
) -> StagedAmsDryTicket:
    """Create a validated stage-only ``StagedAmsDryTicket`` for 3D Studio human confirmation."""
    if (
        isinstance(temp_c, bool)
        or not isinstance(temp_c, (int, float))
        or not math.isfinite(temp_c)
    ):
        raise ValueError(f"Drying temperature must be a finite number; got {temp_c!r}")
    if (
        isinstance(duration_h, bool)
        or not isinstance(duration_h, (int, float))
        or not math.isfinite(duration_h)
    ):
        raise ValueError(f"Drying duration must be a finite number; got {duration_h!r}")
    if isinstance(ams_id, bool) or not isinstance(ams_id, int) or ams_id < 0:
        raise ValueError(f"ams_id must be a non-negative integer; got {ams_id!r}")

    cal = profile if profile is not None else load_calibration_profile(repo_root=repo_root)
    pla_max_temp_c = min(cal.ams_pla_max_dry_temp_c, AMS_PLA_DRYING_MAX_TEMP_C)
    effective_24v = (
        cal.has_external_24v_adapter
        if has_external_24v_adapter is None
        else bool(has_external_24v_adapter)
    )

    requires_removal = temp_c > pla_max_temp_c
    warnings: list[str] = []
    if requires_removal:
        warnings.append(
            f"Target {temp_c:.1f} °C exceeds {pla_max_temp_c:.0f} °C PLA safety cap: "
            "physically remove ALL PLA/TPU spools into sealed desiccant bags before starting."
        )
    if not effective_24v:
        warnings.append(
            "No external 24V/4A adapter configured: AMS 2 Pro drying runs only while P2S is IDLE."
        )

    return StagedAmsDryTicket(
        ticket_id=ticket_id or f"dry-{int(temp_c)}c-{int(duration_h)}h",
        ams_id=ams_id,
        project_id=project_id,
        target_material=target_material,
        temp_c=temp_c,
        duration_h=duration_h,
        rotate_tray=rotate_tray,
        requires_pla_removal=requires_removal,
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=effective_24v,
        warnings=warnings,
        status="staged",
    )


__all__ = [
    "PrintGuardError",
    "build_air_quality_advisory",
    "stage_ams_dry",
    "stage_print_job",
    "validate_ams_drying",
    "verify_print_execution",
]
