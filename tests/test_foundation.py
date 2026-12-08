"""Stage M0 foundation verification tests.

Validates:
- Python 3.12 runtime constraint and MCP FastMCP metadata support
- Config constants and path resolution
- Workshop memory files, line budgets, and printer-calibration.json schema
- Round-trip JSON serialization and safety invariants for ALL contracts.py models
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError

from harness import config
from harness.contracts import (
    AmsSpoolSlotConfig,
    AmsTrayInfo,
    BRepFaceMeta,
    CalibrationProfile,
    CameraFocusTarget,
    CeremonyTier,
    ClearanceProfile,
    ConceptOption,
    ConceptSelection,
    CriticReviewRecord,
    DecisionCard,
    EscalationOption,
    EscalationPacket,
    FeedbackPin,
    FeedbackSubmission,
    FilamentUsage,
    FitClass,
    FloatingIsland,
    GeometryQAReport,
    GlbAssetExtras,
    HmsAlert,
    IterationParams,
    IterationRef,
    LedgerEntry,
    LockedItem,
    MaterialCalibration,
    MaterialId,
    OverhangSummary,
    PrintChecklistAck,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    ProjectPhase,
    ProjectState,
    QAFinding,
    RenderPackManifest,
    RenderSheetArtifact,
    ReviewEvidenceHashes,
    ReviewVerdict,
    SafetyGateResult,
    Severity,
    SlicerQAReport,
    SlicerWarning,
    StabilitySummary,
    StagedAmsDryTicket,
    StagedPrintTicket,
    TrackType,
    VqaCheckItem,
    WallThicknessSummary,
)

SHA_A = hashlib.sha256(b"artifact-a").hexdigest()
SHA_B = hashlib.sha256(b"artifact-b").hexdigest()
SHA_C = hashlib.sha256(b"artifact-c").hexdigest()
SHA_D = hashlib.sha256(b"artifact-d").hexdigest()


def _roundtrip(model: Any) -> Any:
    raw = model.model_dump_json()
    restored = type(model).model_validate_json(raw)
    assert restored == model
    return restored


# ---------------------------------------------------------------------------
# Runtime, Config & MCP SDK sanity
# ---------------------------------------------------------------------------
def test_python_version_is_3_12() -> None:
    assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"


def test_config_constants_match_frozen_p2s_spec() -> None:
    assert config.BUILD_VOLUME_MM == (256.0, 256.0, 256.0)
    assert config.SAFE_AMS_ENVELOPE_MM == (245.0, 245.0, 250.0)
    assert config.CUTTER_EXCLUSION_ZONE_MM == (18.0, 28.0)
    assert config.WALL_HARD_FAIL_MM == 0.45
    assert config.WALL_WARN_MM == 0.84
    assert config.WALL_TARGET_PLA_MM == 1.2
    assert config.WALL_TARGET_PETG_CF_MM == 1.6
    assert config.BED_FOOTPRINT_Z_MAX_MM == 0.15
    assert config.OVERHANG_PLA_SAFE_DEG == 45.0
    assert config.OVERHANG_PLA_WARN_MAX_DEG == 55.0
    assert config.OVERHANG_PETG_CF_SAFE_DEG == 40.0
    assert config.OVERHANG_PETG_CF_WARN_MAX_DEG == 50.0
    assert config.AMS_PLA_DRYING_MAX_TEMP_C == 48.0
    assert config.AMS_FLUSH_WARN_RATIO == 0.25
    assert config.MCP_STUDIO_RESOURCE_URI == "ui://3d-harness/studio.html"
    assert config.MCP_APP_MIME_TYPE == "text/html;profile=mcp-app"
    assert config.KEYCHAIN_SERVICE_NAME == "com.3d-harness.bambu-p2s"
    assert frozenset({"pla_plus", "petg_cf"}) in config.INCOMPATIBLE_MONOLITHIC_PAIRS
    assert frozenset({"pla_plus", "petg"}) in config.INCOMPATIBLE_MONOLITHIC_PAIRS


def test_config_path_resolution_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo_root = config.resolve_repo_root()
    assert (repo_root / "pyproject.toml").is_file()
    assert config.get_workshop_dir(repo_root).is_dir()
    assert config.get_calibration_path(repo_root).is_file()
    assert config.get_projects_dir(repo_root) == repo_root / "projects"
    assert config.get_library_dir(repo_root) == repo_root / "library"

    monkeypatch.setenv(config.ENV_REPO_ROOT, str(tmp_path))
    assert config.resolve_repo_root() == tmp_path.resolve()

    custom_html = tmp_path / "custom_studio.html"
    monkeypatch.setenv(config.ENV_STUDIO_HTML, str(custom_html))
    assert config.get_studio_html_path() == custom_html.resolve()


async def test_mcp_fastmcp_supports_antigravity_app_metadata() -> None:
    srv = FastMCP("test-m0")

    @srv.tool(
        name="open_studio",
        title="3D Studio",
        meta={
            "ui": {"resourceUri": config.MCP_STUDIO_RESOURCE_URI},
            "com.google.antigravity/ui": {
                "entrypoints": [
                    {"type": "aux_pane", "title": "3D Studio"},
                    {"type": "global", "title": "3D Studio"},
                ]
            },
        },
    )
    def open_studio(project: str | None = None) -> dict[str, Any]:
        return {"project": project}

    @srv.tool(meta={"ui": {"visibility": ["app"]}})
    def app_start_print(ticket_id: str) -> dict[str, Any]:
        return {"ticket_id": ticket_id}

    @srv.resource(
        config.MCP_STUDIO_RESOURCE_URI,
        name="3D Studio",
        mime_type=config.MCP_APP_MIME_TYPE,
        meta={"ui": {"prefersBorder": False}},
    )
    def studio_html() -> str:
        return "<!doctype html><html><body>ok</body></html>"

    tools = {t.name: t.model_dump(by_alias=True, exclude_none=True) for t in await srv.list_tools()}
    assert tools["app_start_print"]["_meta"] == {"ui": {"visibility": ["app"]}}
    assert tools["open_studio"]["_meta"]["ui"]["resourceUri"] == config.MCP_STUDIO_RESOURCE_URI
    assert len(tools["open_studio"]["_meta"]["com.google.antigravity/ui"]["entrypoints"]) == 2

    resources = [r.model_dump(by_alias=True, exclude_none=True) for r in await srv.list_resources()]
    assert len(resources) == 1
    assert resources[0]["mimeType"] == config.MCP_APP_MIME_TYPE
    assert resources[0]["_meta"] == {"ui": {"prefersBorder": False}}


# ---------------------------------------------------------------------------
# Workshop files & printer-calibration.json validation
# ---------------------------------------------------------------------------
def test_workshop_markdown_line_budgets_and_key_content() -> None:
    workshop = config.get_workshop_dir()

    maker_path = workshop / "maker.md"
    maker_lines = maker_path.read_text(encoding="utf-8").splitlines()
    assert 0 < len(maker_lines) <= config.MAKER_MD_MAX_LINES
    maker_text = "\n".join(maker_lines)
    assert "PLA Basic" in maker_text
    assert "PETG-CF" in maker_text
    assert "15 m²" in maker_text
    assert "48 °C" in maker_text

    profile_path = workshop / "printer-profile.md"
    profile_lines = profile_path.read_text(encoding="utf-8").splitlines()
    assert 0 < len(profile_lines) <= config.PRINTER_PROFILE_MD_MAX_LINES
    profile_text = "\n".join(profile_lines)
    assert "[CAL-01]" in profile_text
    assert "[CAL-10]" in profile_text
    assert "Gyroid" in profile_text
    assert "18 × 28 mm" in profile_text
    assert "Textured PEI" in profile_text

    evo_path = workshop / "evolution-log.md"
    assert "[EV-01]" in evo_path.read_text(encoding="utf-8")


def test_workshop_calibration_json_validates_strictly() -> None:
    cal_path = config.get_calibration_path()
    profile = CalibrationProfile.model_validate_json(cal_path.read_text(encoding="utf-8"))

    assert profile.xy_hole_compensation_mm == 0.0
    assert profile.elefant_foot_compensation_mm == 0.15
    assert profile.flush_multiplier == 0.75
    assert profile.ams_flush_warn_ratio == 0.25
    assert profile.ams_pla_max_dry_temp_c == 48.0
    assert profile.has_external_24v_adapter is False
    assert profile.default_infill_pattern == "gyroid"

    assert profile.get_clearance("pla_basic", FitClass.PRESS) == 0.12
    assert profile.get_clearance("pla_basic", FitClass.SNUG) == 0.18
    assert profile.get_clearance("pla_basic", FitClass.SLIDING) == 0.28

    assert profile.get_clearance("petg_cf", FitClass.PRESS) == 0.15
    assert profile.get_clearance("petg_cf", FitClass.SNUG) == 0.20
    assert profile.get_clearance("petg_cf", FitClass.SLIDING) == 0.30

    assert len(profile.ams_slots) == 4
    assert [s.slot for s in profile.ams_slots] == [1, 2, 3, 4]
    assert sum(1 for s in profile.ams_slots if s.material_id == "pla_basic") == 3
    assert sum(1 for s in profile.ams_slots if s.material_id == "petg_cf") == 1

    _roundtrip(profile)


# ---------------------------------------------------------------------------
# Comprehensive round-trip tests for ALL Pydantic schemas in contracts.py
# ---------------------------------------------------------------------------
def test_project_state_iteration_and_concept_roundtrips() -> None:
    it_ref = IterationRef(
        version="v001",
        summary="Initial cable clip",
        material=MaterialId.PLA_BASIC,
        is_locked=True,
        qa_geometry_ok=True,
        qa_slice_ok=True,
        review_verdict=ReviewVerdict.PASS,
        model_sha256=SHA_A.upper(),
    )
    assert it_ref.model_sha256 == SHA_A  # normalized lowercase

    lock = LockedItem(
        kind="iteration",
        target="v001",
        rel_path="iterations/v001",
        artifact_sha256=SHA_A,
    )
    state = ProjectState(
        project_id="2026-12-09-cable-clip",
        slug="cable-clip",
        title="Desk Cable Clip",
        goal="Hold 3 USB-C cables on 24 mm desk edge",
        track=TrackType.PARAMETRIC_CAD,
        tier=CeremonyTier.T1_EXPRESS,
        phase=ProjectPhase.PREFLIGHT,
        active_version="v001",
        iterations=[it_ref],
        locked=[lock],
        design_active_source_hash=SHA_B,
    )
    _roundtrip(state)

    params = IterationParams(
        version="v001",
        material=MaterialId.PLA_BASIC,
        part_materials=[MaterialId.PLA_BASIC],
        calibration_profile_sha256=SHA_C,
        parameters={"desk_thickness_mm": 24.0, "slot_count": 3},
    )
    _roundtrip(params)

    selection = ConceptSelection(
        selected_concept_id="c01",
        rationale="Clean minimal chamfered form",
        options=[
            ConceptOption(
                concept_id="c01",
                label="A",
                title="Low-profile clip",
                image_rel_path="concepts/c01.png",
            )
        ],
    )
    _roundtrip(selection)


def test_glb_brep_faces_and_geometry_qa_roundtrips() -> None:
    face = BRepFaceMeta(
        face_id=0,
        first_tri=0,
        last_tri=11,
        geom_type="plane",
        area_mm2=250.0,
        center_cad_mm=(10.0, 20.0, 0.0),
        normal_cad=(0.0, 0.0, -1.0),
        material_id=MaterialId.PLA_BASIC,
    )
    extras = GlbAssetExtras(
        source_bbox_mm=(40.0, 30.0, 20.0),
        source_min_cad_mm=(0.0, 0.0, 0.0),
        source_max_cad_mm=(40.0, 30.0, 20.0),
        brep_faces=[face],
        triangle_count=12,
    )
    restored_extras = _roundtrip(extras)
    assert restored_extras.harness_up_axis == "Y"
    assert restored_extras.harness_units == "m"

    qa = GeometryQAReport(
        ok=True,
        status="pass",
        material=MaterialId.PLA_BASIC,
        part_materials=[MaterialId.PLA_BASIC],
        model_path="iterations/v001/model.3mf",
        model_sha256=SHA_A,
        step_path="iterations/v001/model.step",
        step_sha256=SHA_B,
        bbox_mm=(40.0, 30.0, 20.0),
        bbox_max_mm=(40.0, 30.0, 20.0),
        volume_cm3=12.4,
        triangle_count=1420,
        brep_valid=True,
        solid_count=1,
        walls=WallThicknessSummary(
            min_detected_mm=1.6,
            target_mm=1.2,
            sample_layers_checked=25,
        ),
        overhangs=OverhangSummary(max_overhang_angle_deg=35.0),
        floating_islands=[],
        stability=StabilitySummary(
            bed_contact_area_mm2=800.0,
            com_cad_mm=(20.0, 15.0, 9.5),
            com_inside_support_hull=True,
            min_hull_radius_mm=14.0,
            height_to_radius_ratio=1.43,
            auto_brim_recommended=False,
        ),
        footprint_image_path="iterations/v001/renders/sheet4_footprint.png",
        findings=[
            QAFinding(
                code="INFO_OK",
                severity=Severity.INFO,
                message="All Tier 1 checks passed",
                location_cad_mm=(20.0, 15.0, 0.0),
            )
        ],
    )
    _roundtrip(qa)

    # Also verify FloatingIsland serialization
    island = FloatingIsland(layer_z_mm=5.2, centroid_cad_mm=(12.0, 8.0, 5.2), area_mm2=14.5)
    _roundtrip(island)


def test_slicer_qa_render_pack_and_critic_review_roundtrips() -> None:
    sliced = SlicerQAReport(
        ok=True,
        status="warn",
        slicer_version="02.09.02.62",
        plate_path="iterations/v001/plate.gcode.3mf",
        plate_sha256=SHA_A,
        model_sha256=SHA_B,
        estimated_time_s=1820,
        layer_count=100,
        total_weight_g=18.5,
        total_flush_g=5.2,
        flush_ratio=0.281,
        flush_warning=True,
        filament_usage=[
            FilamentUsage(
                slot=1,
                material="PLA",
                color_hex="#F4D03F",
                used_g=13.3,
                used_m=4.4,
                flush_g=5.2,
            )
        ],
        toolchanges=["M620 S0A", "M620 S1A"],
        toolchange_count=2,
        warnings=[
            SlicerWarning(
                code="AMS_FLUSH_HIGH",
                message="Flush waste 28.1% exceeds 25% threshold",
                severity=Severity.WARN,
            )
        ],
    )
    _roundtrip(sliced)

    unavailable = SlicerQAReport(
        ok=False,
        status="slicer_unavailable",
        message="BambuStudio.app is not installed on this Mac",
    )
    _roundtrip(unavailable)

    manifest = RenderPackManifest(
        iteration="v001",
        sheets=[
            RenderSheetArtifact(
                name="sheet1_iso.png",
                rel_path="iterations/v001/renders/sheet1_iso.png",
                sha256=SHA_C,
                width_px=1280,
                height_px=960,
            )
        ],
    )
    _roundtrip(manifest)

    review = CriticReviewRecord(
        iteration="v001",
        verdict=ReviewVerdict.PASS,
        summary="Dimensions, clearances, and printability verified.",
        blind_read_description="Three-slot desk edge cable clip with chamfered bottom.",
        vqa_checks=[
            VqaCheckItem(
                question="Are all 3 cable slots visibly open toward the front edge?",
                expected="3 open U-slots",
                observed="3 open U-slots on sheet2_ortho_dims.png",
                status="PASS",
                evidence_sheet="renders/sheet2_ortho_dims.png",
            )
        ],
        evidence=ReviewEvidenceHashes(
            model_sha256=SHA_A,
            qa_geometry_sha256=SHA_B,
            qa_slice_sha256=SHA_C,
            plate_sha256=SHA_D,
            render_sha256={"sheet1_iso.png": SHA_C},
        ),
    )
    _roundtrip(review)


def test_decisions_feedback_pins_and_escalation_roundtrips() -> None:
    card = DecisionCard(
        id="DC-001",
        iteration="v001",
        category="tolerance",
        title="Use 0.18 mm snug fit for desk clamp",
        rationale="Matches P2S PLA Basic baseline with zero slicer XY hole compensation.",
        alternatives=["0.12 mm press fit", "0.28 mm sliding fit"],
        focus=CameraFocusTarget(
            position_cad_mm=(50.0, -40.0, 30.0),
            target_cad_mm=(20.0, 15.0, 10.0),
            overlay="overhang",
            brep_face_index=3,
        ),
        metrics={"clearance_mm": 0.18},
    )
    _roundtrip(card)

    pin = FeedbackPin(
        pin_number=1,
        cad_mm=(12.5, 4.0, 18.2),
        normal_cad=(0.0, -1.0, 0.0),
        brep_face_index=7,
        comment="Add 1 mm chamfer on this inner cable entry edge",
        severity="change",
        camera_position_cad_mm=(45.0, -35.0, 30.0),
        camera_target_cad_mm=(12.5, 4.0, 18.2),
    )
    submission = FeedbackSubmission(
        feedback_id="fb-001",
        project_id="2026-12-09-cable-clip",
        iteration="v001",
        pins=[pin],
        general_comment="Looks great overall, just soften the inner edge.",
        screenshot_rel_path="interventions/feedback_fb-001.png",
        screenshot_sha256=SHA_A,
        sent_to_chat=True,
    )
    _roundtrip(submission)

    escalation = EscalationPacket(
        project_id="2026-12-09-cable-clip",
        milestone="tier1_wall_fix",
        reason="oscillation_detected",
        attempts_count=3,
        best_iteration="v002",
        state_hashes=["h1", "h2", "h1"],
        summary="Fillet radius conflicts with 1.2 mm minimum wall constraint.",
        options=[
            EscalationOption(
                label="A",
                title="Reduce fillet to 0.8 mm",
                description="Preserves compact outer width while meeting 1.2 mm wall.",
                tradeoff="Slightly sharper outer edge.",
            ),
            EscalationOption(
                label="B",
                title="Increase clip wall thickness by 1.0 mm",
                description="Keeps 2.0 mm smooth fillet.",
                tradeoff="Slightly bulkier clip (+2 mm total width).",
            ),
        ],
    )
    _roundtrip(escalation)


def test_hardware_telemetry_preflight_tickets_and_ledger_roundtrips() -> None:
    pla_tray = AmsTrayInfo(
        slot=1,
        tray_id=0,
        present=True,
        material_type="PLA",
        tray_sub_brands="PLA Basic",
        color_hex="#F4D03F",
        remain_pct=85,
    )
    petg_tray = AmsTrayInfo(
        slot=4,
        tray_id=3,
        present=True,
        material_type="PETG-CF",
        tray_sub_brands="PETG-CF",
        color_hex="#1F2937",
        remain_pct=90,
    )
    empty_tray = AmsTrayInfo(slot=2, tray_id=1, present=False, material_type="PLA")

    assert pla_tray.is_pla_or_tpu() is True
    assert petg_tray.is_pla_or_tpu() is False
    assert empty_tray.is_pla_or_tpu() is False

    telemetry = PrinterTelemetrySnapshot(
        mode=PrinterConnectionMode.MOCK,
        online=True,
        firmware_version="01.03.00.00",
        state=PrinterRunState.IDLE,
        nozzle_diameter_mm=0.4,
        plate_type="textured_pei",
        chamber_light_on=True,
        ams_humidity_pct=22,
        ams_humidity_level=2,
        ams_trays=[pla_tray, empty_tray, petg_tray],
        hms_alerts=[HmsAlert(code="0700_2000_0002_0001", module="ams", message="Dry advised")],
    )
    _roundtrip(telemetry)

    ack = PrintChecklistAck(
        bed_clear_confirmed=True,
        plate_clean_and_correct=True,
        material_and_ventilation_ok=True,
        nozzle_and_preview_verified=False,
    )
    assert ack.all_confirmed is False
    ack_full = ack.model_copy(update={"nozzle_and_preview_verified": True})
    assert ack_full.all_confirmed is True
    _roundtrip(ack_full)

    ticket = StagedPrintTicket(
        ticket_id="p001",
        project_id="2026-12-09-cable-clip",
        iteration="v001",
        plate_rel_path="iterations/v001/plate.gcode.3mf",
        plate_sha256=SHA_A.upper(),
        model_sha256=SHA_B,
        material_ids=[MaterialId.PLA_BASIC],
        required_ams_slots=[1],
        estimated_time_s=1820,
        total_weight_g=18.5,
        tier1_qa_ok=True,
        tier2_slice_ok=True,
        tier3_review_verdict=ReviewVerdict.PASS,
        air_quality_advisory=(
            "PLA Basic in 15 m² study: run HEPA H13 purifier; crack window if >2 h."
        ),
    )
    restored_ticket = _roundtrip(ticket)
    assert restored_ticket.plate_sha256 == SHA_A

    dry_pla = StagedAmsDryTicket(
        ticket_id="dry-001",
        target_material="pla_basic",
        temp_c=45.0,
        duration_h=6.0,
        requires_pla_removal=False,
    )
    _roundtrip(dry_pla)

    dry_petg = StagedAmsDryTicket(
        ticket_id="dry-002",
        target_material="petg_cf",
        temp_c=65.0,
        duration_h=8.0,
        requires_pla_removal=True,
        human_pla_removed_confirmed=True,
    )
    _roundtrip(dry_petg)

    gate = SafetyGateResult(allowed=False, reasons=["PLA spool present in slot 1 for 65 C dry"])
    _roundtrip(gate)

    ledger = LedgerEntry(
        event_type="print_staged",
        project_id="2026-12-09-cable-clip",
        iteration="v001",
        ticket_id="p001",
        status="ok",
        artifact_sha256=SHA_A,
        summary="Staged verified PLA Basic plate",
    )
    _roundtrip(ledger)


# ---------------------------------------------------------------------------
# Strict safety & schema negative invariant tests
# ---------------------------------------------------------------------------
def test_safety_and_strict_schema_invariants_reject_invalid_payloads() -> None:
    # 1. Unknown fields are forbidden (prevents cross-stage drift)
    with pytest.raises(ValidationError):
        FeedbackPin.model_validate(
            {
                "pin_number": 1,
                "cad_mm": (0.0, 0.0, 0.0),
                "normal_cad": (0.0, 0.0, 1.0),
                "face_index": 2,  # wrong name; must be brep_face_index
                "comment": "typo test",
            }
        )

    # 2. Clearances must be monotonic: press <= snug <= sliding
    with pytest.raises(ValidationError):
        ClearanceProfile(press_mm=0.25, snug_mm=0.18, sliding_mm=0.28)

    # 3. Overhang safe angle must be < warn max angle
    with pytest.raises(ValidationError):
        MaterialCalibration(
            material_id="bad",
            display_name="Bad",
            clearances=ClearanceProfile(press_mm=0.12, snug_mm=0.18, sliding_mm=0.28),
            min_wall_target_mm=1.2,
            overhang_safe_deg=55.0,
            overhang_warn_max_deg=45.0,
            bridge_max_mm=20.0,
            nozzle_temp_c=220,
            bed_temp_c=55,
            max_safe_drying_temp_c=45.0,
        )

    # 4. Slicer unavailable / floating warning can NEVER claim ok=True
    with pytest.raises(ValidationError):
        SlicerQAReport(ok=True, status="slicer_unavailable")

    with pytest.raises(ValidationError):
        SlicerQAReport(ok=True, status="pass", has_floating_region_warning=True)

    # 5. Geometry QA mixed PLA+PETG-CF or build volume overflow can NEVER claim ok=True
    with pytest.raises(ValidationError):
        GeometryQAReport(
            ok=True,
            status="pass",
            bbox_mm=(50.0, 50.0, 50.0),
            mixed_incompatible_materials=True,
        )

    with pytest.raises(ValidationError):
        GeometryQAReport(
            ok=True,
            status="pass",
            bbox_mm=(300.0, 50.0, 50.0),
            exceeds_build_volume=True,
        )

    # 6. Drying >48 C MUST declare requires_pla_removal=True
    with pytest.raises(ValidationError):
        StagedAmsDryTicket(
            ticket_id="dry-bad",
            target_material="petg_cf",
            temp_c=65.0,
            duration_h=8.0,
            requires_pla_removal=False,
        )

    # 7. Invalid SHA-256 rejected on staged print ticket
    with pytest.raises(ValidationError):
        StagedPrintTicket(
            ticket_id="p001",
            project_id="demo",
            iteration="v001",
            plate_rel_path="iterations/v001/plate.gcode.3mf",
            plate_sha256="not-a-valid-sha256",
            model_sha256=SHA_A,
            tier1_qa_ok=True,
            tier2_slice_ok=True,
            air_quality_advisory="PLA Basic",
        )

    # 8. BRepFaceMeta rejects inverted triangle range
    with pytest.raises(ValidationError):
        BRepFaceMeta(
            face_id=1,
            first_tri=10,
            last_tri=5,
            geom_type="plane",
            area_mm2=10.0,
            center_cad_mm=(0.0, 0.0, 0.0),
            normal_cad=(0.0, 0.0, 1.0),
        )

    # 9. Duplicate AMS slots rejected
    with pytest.raises(ValidationError):
        CalibrationProfile(
            materials={
                "pla_basic": MaterialCalibration(
                    material_id="pla_basic",
                    display_name="PLA Basic",
                    clearances=ClearanceProfile(press_mm=0.12, snug_mm=0.18, sliding_mm=0.28),
                    min_wall_target_mm=1.2,
                    overhang_safe_deg=45.0,
                    overhang_warn_max_deg=55.0,
                    bridge_max_mm=25.0,
                    nozzle_temp_c=220,
                    bed_temp_c=55,
                    max_safe_drying_temp_c=48.0,
                )
            },
            ams_slots=[
                AmsSpoolSlotConfig(
                    slot=1, material_id="pla_basic", color_name="Yellow", color_hex="#F4D03F"
                ),
                AmsSpoolSlotConfig(
                    slot=1, material_id="pla_basic", color_name="White", color_hex="#F8F9FA"
                ),
            ],
        )

    # 10. CriticReviewRecord PASS fails closed without model/qa/render proofs,
    #     while FAIL/CONCERNS can be logged even when artifacts are missing.
    with pytest.raises(ValidationError):
        CriticReviewRecord(
            iteration="v001",
            verdict=ReviewVerdict.PASS,
            summary="Missing render proofs",
            evidence=ReviewEvidenceHashes(model_sha256=SHA_A, qa_geometry_sha256=SHA_B),
        )
    with pytest.raises(ValidationError):
        CriticReviewRecord(
            iteration="v001",
            verdict=ReviewVerdict.PASS,
            summary="Missing model sha256",
            evidence=ReviewEvidenceHashes(
                qa_geometry_sha256=SHA_B, render_sha256={"sheet1_iso.png": SHA_C}
            ),
        )
    with pytest.raises(ValidationError):
        CriticReviewRecord(
            iteration="v001",
            verdict=ReviewVerdict.PASS,
            summary="Missing qa_geometry sha256",
            evidence=ReviewEvidenceHashes(
                model_sha256=SHA_A, render_sha256={"sheet1_iso.png": SHA_C}
            ),
        )
    fail_without_artifacts = CriticReviewRecord(
        iteration="v001",
        verdict=ReviewVerdict.FAIL,
        summary="CAD build failed before QA or render artifacts existed",
    )
    _roundtrip(fail_without_artifacts)

    # 11. AmsTrayInfo auto-syncs tray_id = slot - 1, rejects mismatch,
    #     and flags empty/unknown/none/? tokens as unknown material.
    auto_tray = AmsTrayInfo(slot=4, present=True)
    assert auto_tray.tray_id == 3
    assert auto_tray.is_unknown_material() is True
    for token in ("Unknown", "NONE", "?", "n/a", "  "):
        tray = AmsTrayInfo(slot=1, present=True, material_type=token)
        assert tray.is_unknown_material() is True
    assert not AmsTrayInfo(slot=1, present=False, material_type="unknown").is_unknown_material()
    assert not AmsTrayInfo(slot=1, present=True, material_type="PETG-CF").is_unknown_material()
    with pytest.raises(ValidationError):
        AmsTrayInfo(slot=2, tray_id=0)

    # 12. Status 'pass' cannot have ok=False
    with pytest.raises(ValidationError):
        GeometryQAReport(ok=False, status="pass", bbox_mm=(10.0, 10.0, 10.0))
    with pytest.raises(ValidationError):
        SlicerQAReport(ok=False, status="pass")

    # 13. Zero-contact StabilitySummary round-trips with ratio=None and rejects inf/nan
    zero_contact = StabilitySummary(
        bed_contact_area_mm2=0.0,
        com_cad_mm=(10.0, 10.0, 20.0),
        com_inside_support_hull=False,
        min_hull_radius_mm=0.0,
        height_to_radius_ratio=None,
        auto_brim_recommended=True,
    )
    _roundtrip(zero_contact)
    with pytest.raises(ValidationError):
        StabilitySummary(
            bed_contact_area_mm2=0.0,
            com_cad_mm=(10.0, 10.0, 20.0),
            com_inside_support_hull=False,
            min_hull_radius_mm=0.0,
            height_to_radius_ratio=math.inf,
        )
    with pytest.raises(ValidationError):
        StabilitySummary(
            bed_contact_area_mm2=0.0,
            com_cad_mm=(10.0, 10.0, 20.0),
            com_inside_support_hull=False,
            min_hull_radius_mm=0.0,
            height_to_radius_ratio=math.nan,
        )


def test_cross_stage_contract_extensions_and_gitignore() -> None:
    # External rear spool / >4 slot filament usage in slice_info.config
    ext_spool = FilamentUsage(slot=5, material="TPU", used_g=12.0)
    _roundtrip(ext_spool)

    # Expanded DecisionCard categories
    for category in ("concept", "workflow", "slicer", "fit_test", "postmortem", "other"):
        card = DecisionCard(
            id=f"DC-{category}",
            category=category,
            title=f"Decision for {category}",
            rationale="Cross-stage category coverage",
        )
        _roundtrip(card)

    # StagedAmsDryTicket with ams_id & project_id and telemetry humidity_level=0
    dry_ticket = StagedAmsDryTicket(
        ticket_id="dry-003",
        ams_id=0,
        project_id="2026-12-09-bracket",
        target_material="petg_cf",
        temp_c=65.0,
        duration_h=8.0,
        requires_pla_removal=True,
    )
    _roundtrip(dry_ticket)

    telem_init = PrinterTelemetrySnapshot(ams_humidity_level=0)
    _roundtrip(telem_init)

    # Expanded M2/M3/M4 lifecycle ledger events
    for event_type in (
        "phase_changed",
        "concept_selected",
        "decision_logged",
        "design_compiled",
        "lock_denied",
        "opened_in_bambu_studio",
        "bed_snapshot_captured",
        "print_blocked",
        "print_completed",
        "print_failed",
    ):
        entry = LedgerEntry(
            event_type=event_type,
            project_id="2026-12-09-bracket",
        )
        _roundtrip(entry)

    # Verify .gitignore ignores project binaries/images (incl. bed snapshots & uppercase)
    # while keeping project metadata/code, workshop template, and slicer test fixtures.
    repo_root = config.resolve_repo_root()
    should_ignore = [
        "projects/2026-12-09-demo/iterations/v001/model.step",
        "projects/2026-12-09-demo/iterations/v001/plate.gcode.3mf",
        "projects/2026-12-09-demo/iterations/v001/preview.glb",
        "projects/2026-12-09-demo/iterations/v001/renders/sheet1_iso.png",
        "projects/2026-12-09-demo/prints/p001/bed_snapshot.jpg",
        "projects/2026-12-09-demo/prints/p001/postmortem/IMG_0001.JPG",
        "projects/2026-12-09-demo/interventions/pin_1.PNG",
        "projects/2026-12-09-demo/concepts/c01.webp",
    ]
    should_keep = [
        "projects/2026-12-09-demo/brief.md",
        "projects/2026-12-09-demo/state.json",
        "projects/2026-12-09-demo/iterations/v001/model.py",
        "projects/2026-12-09-demo/iterations/v001/qa-geometry.json",
        "projects/2026-12-09-demo/prints/p001/staged.json",
        "workshop/p2s_base_template.3mf",
        "tests/fixtures/slicer/sample.gcode.3mf",
    ]
    proc = subprocess.run(
        ["git", "check-ignore", *should_ignore, *should_keep],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    ignored = set(proc.stdout.splitlines())
    for path in should_ignore:
        assert path in ignored, f"Expected {path} to be gitignored"
    for path in should_keep:
        assert path not in ignored, f"Expected {path} NOT to be gitignored"
