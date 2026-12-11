"""Adversarial print_guard tests (SHA-256 tamper, preflight gates, AMS >48 C PLA-melt locks)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from harness.config import IterationFiles
from harness.contracts import (
    AmsTrayInfo,
    CeremonyTier,
    CriticReviewRecord,
    GeometryQAReport,
    HmsAlert,
    MaterialId,
    PrinterRunState,
    ReviewEvidenceHashes,
    ReviewVerdict,
    Severity,
    SlicerQAReport,
    StagedPrintTicket,
    VqaCheckItem,
)
from harness.guards import (
    PrintGuardError,
    log_review,
    stage_ams_dry,
    stage_print_job,
    validate_ams_drying,
    verify_app_pause_print,
    verify_print_execution,
)
from harness.guards.print_guard import Tier3ReviewWaiver
from harness.guards.review_guard import CANONICAL_RENDER_SHEETS
from harness.printer import MockP2SAdapter, default_p2s_ams_trays
from harness.printer.telemetry import parse_p2s_telemetry_payload
from harness.project import create_project, next_iteration
from harness.selection import view_revision
from tests.factories import (
    full_checklist_ack,
    idle_telemetry,
    log_valid_pass_review,
    populate_valid_iteration,
    write_real_png,
)


@pytest.fixture
def staged_petg_cf_ticket(tmp_path: Path) -> tuple[Path, Path, dict[str, Any], StagedPrintTicket]:
    """Create a project with verified PETG-CF v001 artifacts and a staged ``p001`` ticket."""
    proj_dir = create_project(
        slug="tamper-test",
        goal="Adversarial SHA-256 print guard check",
        projects_dir=tmp_path / "projects",
        date_str="2026-12-09",
    )
    v1 = next_iteration(proj_dir, summary="Verified print", repo_root=tmp_path)
    art = populate_valid_iteration(proj_dir, v1, include_slice=True, material=MaterialId.PETG_CF)
    renders_dir = v1 / IterationFiles.RENDERS_DIR
    all_renders = {name: write_real_png(renders_dir / name) for name in CANONICAL_RENDER_SHEETS}

    log_review(
        proj_dir,
        CriticReviewRecord(
            iteration="v001",
            view_revision=view_revision(v1, "default"),
            verdict=ReviewVerdict.PASS,
            summary="Verified PETG-CF bracket",
            blind_read_description=(
                "40x30x20 mm matte black PETG-CF structural bracket resting flat at Z=0 "
                "with uniform >=1.6 mm perimeter walls and zero unsupported overhangs."
            ),
            vqa_checks=[
                VqaCheckItem(
                    question="Is the PETG-CF bracket flat on the bed with valid walls?",
                    expected="Z_min=0 and >=1.6 mm walls",
                    observed="Verified clean on Sheet 1 and Tier 1 QA.",
                    status="PASS",
                )
            ],
            evidence=ReviewEvidenceHashes(
                model_sha256=art["model_sha"],
                qa_geometry_sha256=art["geom_sha"],
                qa_slice_sha256=art["slice_sha"],
                plate_sha256=art["plate_sha"],
                render_sha256=all_renders,
            ),
        ),
        slicer_available=True,
    )
    ticket = stage_print_job(proj_dir, "v001", {"material_ids": [MaterialId.PETG_CF]})
    return proj_dir, v1, art, ticket


def test_print_guard_happy_path_and_one_byte_plate_tamper(
    tmp_path: Path,
    staged_petg_cf_ticket: tuple[Path, Path, dict[str, Any], StagedPrintTicket],
) -> None:
    _proj_dir, _v1, art, ticket = staged_petg_cf_ticket

    assert ticket.ticket_id == "p001"
    assert ticket.plate_sha256 == art["plate_sha"]
    assert "15 m²" in ticket.air_quality_advisory
    assert "wet-sand outdoors" in ticket.air_quality_advisory

    # Happy path passes
    ok_res = verify_print_execution(
        ticket, art["plate_path"], full_checklist_ack(), idle_telemetry()
    )
    assert ok_res.allowed is True

    # ADVERSARIAL 1: Modify plate.gcode.3mf by 1 single byte after staging -> HARD BLOCK!
    original_bytes = art["plate_path"].read_bytes()
    tampered_bytes = original_bytes[:-1] + bytes([original_bytes[-1] ^ 0x01])
    # Staging now locks the original, so present a damaged copy to the adapter gate.
    damaged = tmp_path / IterationFiles.PLATE_GCODE_3MF
    damaged.write_bytes(tampered_bytes)
    tamper_res = verify_print_execution(
        ticket, damaged, full_checklist_ack(), idle_telemetry()
    )
    assert tamper_res.allowed is False
    assert any("SHA-256 mismatch" in r for r in tamper_res.reasons)


@pytest.mark.parametrize(
    "unchecked_field",
    [
        "bed_clear_confirmed",
        "plate_clean_and_correct",
        "material_and_ventilation_ok",
        "nozzle_and_preview_verified",
    ],
)
def test_print_guard_blocks_partial_checklist(
    staged_petg_cf_ticket: tuple[Path, Path, dict[str, Any], StagedPrintTicket],
    unchecked_field: str,
) -> None:
    _proj_dir, _v1, art, ticket = staged_petg_cf_ticket
    partial_ack = full_checklist_ack().model_copy(update={unchecked_field: False})
    res = verify_print_execution(ticket, art["plate_path"], partial_ack, idle_telemetry())
    assert res.allowed is False
    assert any(unchecked_field in r for r in res.reasons)


@pytest.mark.parametrize(
    ("telemetry_overrides", "expected_reason_fragment"),
    [
        ({"state": PrinterRunState.RUNNING}, None),
        ({"ams_dry_time_remaining_min": 1, "has_external_24v_adapter": False}, "24V/4A"),
        ({"nozzle_diameter_mm": 0.6}, None),
        ({"plate_type": "smooth_pei"}, None),
        (
            {
                "hms_alerts": [
                    HmsAlert(
                        code="0300_0200_0001_0001",
                        module="mc",
                        severity=Severity.CRITICAL,
                        message="Thermal fault",
                    )
                ]
            },
            None,
        ),
        ({"ams_trays": []}, "Required AMS slot"),
    ],
    ids=["running", "drying", "nozzle_0_6", "smooth_pei", "critical_hms", "empty_ams_trays"],
)
def test_print_guard_blocks_preflight_telemetry_violations(
    staged_petg_cf_ticket: tuple[Path, Path, dict[str, Any], StagedPrintTicket],
    telemetry_overrides: dict[str, Any],
    expected_reason_fragment: str | None,
) -> None:
    _proj_dir, _v1, art, ticket = staged_petg_cf_ticket
    res = verify_print_execution(
        ticket,
        art["plate_path"],
        full_checklist_ack(),
        idle_telemetry(**telemetry_overrides),
    )
    assert res.allowed is False
    if expected_reason_fragment is not None:
        assert any(expected_reason_fragment in r for r in res.reasons)


def test_print_guard_blocks_bad_tickets_mixed_materials_and_adversarial_staging(
    tmp_path: Path,
    staged_petg_cf_ticket: tuple[Path, Path, dict[str, Any], StagedPrintTicket],
) -> None:
    proj_dir, _v1, art, ticket = staged_petg_cf_ticket

    # ADVERSARIAL 4: Staging monolithic mixed PLA + PETG-CF -> BLOCKED
    with pytest.raises(PrintGuardError, match="Incompatible materials"):
        stage_print_job(
            proj_dir,
            "v001",
            {"material_ids": [MaterialId.PLA_BASIC, MaterialId.PETG_CF]},
        )

    # ADVERSARIAL 5 (W2): verify_print_execution blocks FAIL tier3 verdict and 0-byte plate
    failed_review_ticket = ticket.model_copy(update={"tier3_review_verdict": ReviewVerdict.FAIL})
    assert (
        verify_print_execution(
            failed_review_ticket, art["plate_path"], full_checklist_ack(), idle_telemetry()
        ).allowed
        is False
    )
    assert (
        verify_print_execution(
            ticket, art["plate_path"], full_checklist_ack(), idle_telemetry(), plate_bytes=b""
        ).allowed
        is False
    )

    # ADVERSARIAL 6 (W2): stage_print_job rejects 0-byte plate, copied wrong-iteration review,
    # fake qa_geometry_sha256 in review, and escaping geom.model_path
    v2 = next_iteration(proj_dir, summary="W2 adversarial staging", repo_root=tmp_path)
    art2 = populate_valid_iteration(proj_dir, v2, include_slice=True)

    # 6a. 0-byte plate -> REJECT
    art2["plate_path"].write_bytes(b"")
    with pytest.raises(PrintGuardError, match=r"Empty \(0-byte\)"):
        stage_print_job(proj_dir, "v002", require_tier3_pass=False)

    # 6b. Copied review.json from another iteration + fake qa_geometry_sha256 -> REJECT
    art2 = populate_valid_iteration(proj_dir, v2, include_slice=True)
    copied_review = CriticReviewRecord(
        iteration="v001",
        verdict=ReviewVerdict.PASS,
        summary="Copied from v001",
        evidence=ReviewEvidenceHashes(
            model_sha256=art2["model_sha"],
            qa_geometry_sha256="0" * 64,
            qa_slice_sha256="0" * 64,
            render_sha256={IterationFiles.SHEET1_ISO: art2["render_sha"]},
        ),
    )
    (v2 / IterationFiles.REVIEW_JSON).write_text(
        copied_review.model_dump_json(indent=2), encoding="utf-8"
    )
    with pytest.raises(PrintGuardError, match="iteration mismatch"):
        stage_print_job(proj_dir, "v002", require_tier3_pass=True)

    # 6c. Escaping geom.model_path must NOT fall back to default model.3mf -> REJECT
    bad_geom = GeometryQAReport(
        ok=True,
        status="pass",
        model_path="../../outside.3mf",
        model_sha256=art2["model_sha"],
        bbox_mm=(40.0, 30.0, 20.0),
    )
    (v2 / IterationFiles.QA_GEOMETRY).write_text(
        bad_geom.model_dump_json(indent=2), encoding="utf-8"
    )
    with pytest.raises(PrintGuardError, match="escapes v002"):
        stage_print_job(proj_dir, "v002", require_tier3_pass=False)


@pytest.mark.parametrize(
    ("sliced", "required"),
    [([1, 2], [254]), ([1], [2]), ([1], []), ([1, 2], [1])],
)
def test_staging_rejects_omitted_or_redirected_slicer_slots(
    tmp_path: Path, sliced: list[int], required: list[int]
) -> None:
    project = create_project(slug="redirect", goal="test", repo_root=tmp_path)
    folder = next_iteration(project, summary="tested", repo_root=tmp_path)
    populate_valid_iteration(project, folder)
    report_path = folder / IterationFiles.QA_SLICE
    report = SlicerQAReport.model_validate_json(report_path.read_bytes())
    report.filament_slots = sliced
    report.filament_usage = [
        report.filament_usage[0].model_copy(update={"slot": slot, "used_g": 16.0 / len(sliced)})
        for slot in sliced
    ]
    report_path.write_text(report.model_dump_json())
    log_valid_pass_review(project, folder)
    with pytest.raises(PrintGuardError, match=r"omit slicer slots|slot 254"):
        stage_print_job(project, folder.name, {"required_ams_slots": required})
    assert not (project / "prints/p001/staged.json").exists()


def test_extra_slots_cannot_change_the_selected_ams_and_only_one_filament_can_use_vt(
    staged_petg_cf_ticket: tuple[Path, Path, dict[str, Any], StagedPrintTicket],
) -> None:
    project, folder, art, ticket = staged_petg_cf_ticket
    telemetry = idle_telemetry(
        primary_ams_id=1,
        ams_trays=[
            AmsTrayInfo(ams_id=0, slot=4, material_type="PETG-CF"),
            AmsTrayInfo(ams_id=1, slot=4, present=False),
            AmsTrayInfo(ams_id=1, slot=2, material_type="PETG-CF"),
        ],
        vt_tray=AmsTrayInfo(slot=254, material_type="PETG-CF"),
    )
    extra = stage_print_job(project, folder.name, {"required_ams_slots": [4, 6]})
    assert extra.filament_slots == [4]
    gate = verify_print_execution(extra, art["plate_path"], full_checklist_ack(), telemetry)
    assert not gate.allowed and any("slot 4" in reason for reason in gate.reasons)

    adapter = MockP2SAdapter(ams_trays=[
        AmsTrayInfo(slot=4, material_type="PETG-CF"),
        AmsTrayInfo(slot=6, material_type="PLA"),
    ])
    assert adapter.start_print(extra, art["plate_path"], full_checklist_ack()).allowed
    assert adapter.command_log[-1]["ams_mapping"] == [-1, -1, -1, 3]

    external = stage_print_job(project, folder.name, {"required_ams_slots": [254]})
    assert verify_print_execution(
        external, art["plate_path"], full_checklist_ack(), telemetry
    ).allowed
    for changed in (
        external.model_copy(update={"filament_slots": [1, 2]}),
        ticket.model_copy(update={"required_ams_slots": [2]}),
    ):
        assert not verify_print_execution(
            changed, art["plate_path"], full_checklist_ack(), telemetry
        ).allowed


def test_drying_on_secondary_unit_interlocks_print_without_external_power(
    staged_petg_cf_ticket: tuple[Path, Path, dict[str, Any], StagedPrintTicket],
) -> None:
    _, _, art, ticket = staged_petg_cf_ticket
    snapshot = parse_p2s_telemetry_payload(
        {
            "gcode_state": "IDLE",
            "nozzle_diameter": 0.4,
            "ams": {"ams": [
                {"id": "0", "dry_time": 0, "tray": [{"id": "3", "tray_type": "PETG-CF"}]},
                {"id": "1", "dry_time": "40"},
            ]},
        }
    )
    assert snapshot.primary_ams_id == 0
    assert snapshot.ams_dry_time_remaining_min == 40
    gate = verify_print_execution(ticket, art["plate_path"], full_checklist_ack(), snapshot)
    assert not gate.allowed and any("24V/4A" in reason for reason in gate.reasons)
    powered = snapshot.model_copy(update={"has_external_24v_adapter": True})
    assert verify_print_execution(ticket, art["plate_path"], full_checklist_ack(), powered).allowed


# ---------------------------------------------------------------------------
# Parametrized AMS 2 Pro >48 C PLA-melt, power, rotation, and boundary tests
# ---------------------------------------------------------------------------
def _petg_only_trays() -> list[AmsTrayInfo]:
    return [
        AmsTrayInfo(slot=1, present=False),
        AmsTrayInfo(slot=2, present=False),
        AmsTrayInfo(slot=3, present=False),
        AmsTrayInfo(slot=4, present=True, material_type="PETG-CF", tray_sub_brands="PETG-CF"),
    ]


@pytest.mark.parametrize(
    (
        "temp_c",
        "duration_h",
        "trays",
        "human_confirmed",
        "has_24v",
        "printer_state",
        "rotate_tray",
        "expected_allowed",
        "reason_fragments",
    ),
    [
        # 1. 65 C with PLA in slot 1 -> HARD BLOCK (even if human confirms!)
        (
            65.0,
            8.0,
            default_p2s_ams_trays(),
            True,
            False,
            PrinterRunState.IDLE,
            False,
            False,
            ("Slot 1", "HARD BLOCK"),
        ),
        # 2. 65 C with TPU in slot 2 -> HARD BLOCK
        (
            65.0,
            8.0,
            [AmsTrayInfo(slot=2, present=True, material_type="TPU", tray_sub_brands="TPU 95A")],
            True,
            False,
            PrinterRunState.IDLE,
            False,
            False,
            (),
        ),
        # 3. 65 C with unknown/non-RFID spool loaded -> HARD BLOCK
        (
            65.0,
            8.0,
            [
                AmsTrayInfo(slot=1, present=True, material_type=""),
                AmsTrayInfo(slot=4, present=True, material_type="PETG-CF"),
            ],
            True,
            False,
            PrinterRunState.IDLE,
            False,
            False,
            ("unknown material",),
        ),
        # 4. 65 C with EMPTY slots, BUT human_pla_removed_confirmed=False -> HARD BLOCK
        (
            65.0,
            8.0,
            [],
            False,
            False,
            PrinterRunState.IDLE,
            False,
            False,
            ("human_pla_removed_confirmed=True",),
        ),
        # 5. 65 C with ONLY PETG-CF AND confirmed AND IDLE -> ALLOWED
        (
            65.0,
            8.0,
            _petg_only_trays(),
            True,
            False,
            PrinterRunState.IDLE,
            True,
            True,
            (),
        ),
        # 6. 45 C routine dry with all 4 spools (including PLA) while IDLE -> ALLOWED
        (
            45.0,
            8.0,
            default_p2s_ams_trays(),
            False,
            False,
            PrinterRunState.IDLE,
            False,
            True,
            (),
        ),
        # 7. Drying while RUNNING without external 24V/4A adapter -> HARD BLOCK
        (
            45.0,
            6.0,
            default_p2s_ams_trays(),
            False,
            False,
            PrinterRunState.RUNNING,
            False,
            False,
            ("24V/4A",),
        ),
        # 8. Drying while RUNNING WITH 24V/4A adapter and rotate_tray=True -> HARD BLOCK
        (
            45.0,
            6.0,
            default_p2s_ams_trays(),
            False,
            True,
            PrinterRunState.RUNNING,
            True,
            False,
            ("rotate_tray",),
        ),
        # 9. Drying while RUNNING WITH 24V/4A adapter and rotate_tray=False at 45 C -> ALLOWED
        (
            45.0,
            6.0,
            default_p2s_ams_trays(),
            False,
            True,
            PrinterRunState.RUNNING,
            False,
            True,
            (),
        ),
        # 13a. B2: Generic/Generic unidentified spool BLOCKED at 65 C
        (
            65.0,
            8.0,
            [AmsTrayInfo(slot=1, present=True, material_type="Generic", tray_sub_brands="Generic")],
            True,
            False,
            PrinterRunState.IDLE,
            False,
            False,
            (),
        ),
        # 13b. B2: Generic PETG ALLOWED at 65 C w/ confirm
        (
            65.0,
            8.0,
            [
                *_petg_only_trays()[:3],
                AmsTrayInfo(
                    slot=4, present=True, material_type="PETG", tray_sub_brands="Generic PETG"
                )
            ],
            True,
            False,
            PrinterRunState.IDLE,
            False,
            True,
            (),
        ),
        # 14a. Boundary 48.0 C allowed with no lower reported spool limit
        (
            48.0,
            6.0,
            [AmsTrayInfo(slot=1, material_type="PLA", drying_temp_c=48)],
            False,
            False,
            PrinterRunState.IDLE,
            False,
            True,
            (),
        ),
    ],
    ids=[
        "65c_pla_loaded_blocked",
        "65c_tpu_loaded_blocked",
        "65c_unknown_non_rfid_blocked",
        "65c_empty_trays_unconfirmed_blocked",
        "65c_petg_only_confirmed_idle_allowed",
        "45c_all_spools_idle_allowed",
        "45c_running_no_24v_adapter_blocked",
        "45c_running_24v_rotate_blocked",
        "45c_running_24v_no_rotate_allowed",
        "65c_generic_unidentified_blocked",
        "65c_generic_petg_allowed",
        "48c_boundary_allowed",
    ],
)
def test_validate_ams_drying_safety_interlocks(
    temp_c: float,
    duration_h: float,
    trays: list[AmsTrayInfo],
    human_confirmed: bool,
    has_24v: bool,
    printer_state: PrinterRunState,
    rotate_tray: bool,
    expected_allowed: bool,
    reason_fragments: tuple[str, ...],
) -> None:
    res = validate_ams_drying(
        temp_c=temp_c,
        duration_h=duration_h,
        trays=trays,
        human_pla_removed_confirmed=human_confirmed,
        has_external_24v_adapter=has_24v,
        printer_state=printer_state,
        rotate_tray=rotate_tray,
    )
    assert res.allowed is expected_allowed
    for fragment in reason_fragments:
        assert any(fragment in r for r in res.reasons), (
            f"Expected {fragment!r} in {res.reasons!r}"
        )


def test_validate_ams_drying_edge_types_boundary_48_01_and_stage_ticket() -> None:
    default_trays = default_p2s_ams_trays()

    # 10. Stage ticket helper enforces requires_pla_removal=True for >48 C
    staged_dry = stage_ams_dry("petg_cf", temp_c=65.0, duration_h=8.0)
    assert staged_dry.requires_pla_removal is True
    assert staged_dry.human_pla_removed_confirmed is False

    # 11. NaN / Inf / None / string inputs on temp_c & duration_h -> HARD BLOCK (no TypeError!)
    for bad_temp in (float("nan"), float("inf"), None, "65"):
        res_bad = validate_ams_drying(
            temp_c=bad_temp,  # type: ignore[arg-type]
            duration_h=8.0,
            trays=default_trays,
            human_pla_removed_confirmed=True,
            has_external_24v_adapter=True,
            printer_state=PrinterRunState.IDLE,
        )
        assert res_bad.allowed is False

    res_nan_dur = validate_ams_drying(
        temp_c=45.0,
        duration_h=float("nan"),
        trays=default_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=True,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_nan_dur.allowed is False

    # 12. B2: Non-bool truthy bypasses (rotate_tray=1, has_external_24v_adapter="false") -> BLOCK
    res_rot_int = validate_ams_drying(
        temp_c=45.0,
        duration_h=6.0,
        trays=default_trays,
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=True,
        printer_state=PrinterRunState.RUNNING,
        rotate_tray=1,  # type: ignore[arg-type]
    )
    assert res_rot_int.allowed is False
    assert any("rotate_tray" in r for r in res_rot_int.reasons)

    res_str_adapter = validate_ams_drying(
        temp_c=45.0,
        duration_h=6.0,
        trays=default_trays,
        human_pla_removed_confirmed=False,
        has_external_24v_adapter="false",  # type: ignore[arg-type]
        printer_state=PrinterRunState.RUNNING,
        rotate_tray=False,
    )
    assert res_str_adapter.allowed is False
    assert any("24V/4A" in r for r in res_str_adapter.reasons)

    # 14b. Even human confirmation cannot replace missing live tray telemetry.
    res_4801 = validate_ams_drying(
        temp_c=48.01,
        duration_h=6.0,
        trays=[],
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_4801.allowed is False
    assert any("48.01" in r for r in res_4801.reasons)
    assert any("No tray telemetry" in reason for reason in res_4801.reasons)


@pytest.mark.parametrize(
    ("temp_c", "trays", "state", "adapter", "reason"),
    [
        (65.01, _petg_only_trays(), "IDLE", True, "65"),
        (85.0, _petg_only_trays(), "IDLE", False, "65"),
        (48.01, [], "IDLE", False, "No tray telemetry"),
        (50.0, [AmsTrayInfo(slot=1, material_type="mystery")], "IDLE", True, "unknown"),
        (50.0, [AmsTrayInfo(slot=254, material_type="PETG")], "IDLE", True, "No tray"),
        (65.0, [AmsTrayInfo(slot=1, material_type="PETG", drying_temp_c=55)], "IDLE", True, "55"),
        (48.0, default_p2s_ams_trays(), "IDLE", True, "45"),
        (45.0, _petg_only_trays(), "FINISH", False, "IDLE"),
        (45.0, _petg_only_trays(), "FAILED", True, "FAILED"),
        (45.0, _petg_only_trays(), "UNKNOWN", True, "UNKNOWN"),
    ],
)
def test_dryer_never_overrides_limits_with_confirmation(
    temp_c: float, trays: list[AmsTrayInfo], state: str, adapter: bool, reason: str
) -> None:
    gate = validate_ams_drying(temp_c, 8, trays, True, adapter, state)
    assert not gate.allowed
    assert any(reason in message for message in gate.reasons)


@pytest.mark.parametrize(("material", "temp"), [("petg_cf", 65.01), ("tpu", 49), ("???", 65)])
def test_cannot_stage_unsupported_drying_profile(material: str, temp: float) -> None:
    with pytest.raises(ValueError):
        stage_ams_dry(material, temp, 8)


@pytest.mark.parametrize(
    "trays",
    [
        _petg_only_trays()[3:],
        [*_petg_only_trays()[1:], AmsTrayInfo(slot=2, present=False)],
        [*_petg_only_trays(), AmsTrayInfo(slot=4, present=False)],
        [*_petg_only_trays()[1:], AmsTrayInfo(ams_id=1, slot=1, present=False)],
        [*_petg_only_trays()[1:], AmsTrayInfo(slot=254, present=False)],
    ],
    ids=["one-slot", "duplicate", "extra", "another-unit", "external-spool"],
)
def test_hot_drying_requires_all_four_physical_trays(trays: list[AmsTrayInfo]) -> None:
    gate = validate_ams_drying(65, 8, trays, True, True, "IDLE", ams_id=0)
    assert not gate.allowed
    assert any("all four slots" in reason for reason in gate.reasons)


@pytest.mark.parametrize(
    "damaged",
    [None, {}, {"id": "oops"}, {"id": 2.5}, {"id": 2, "present": "?"},
     {"id": 2, "present": False, "tray_type": "PLA", "remain": 80}],
)
def test_damaged_tray_is_not_an_empty_tray(damaged: object) -> None:
    def can_dry(tray: object, unit: str = "0") -> bool:
        rows = [{"id": 0}, {"id": 1, "present": False}, tray, {"id": 3, "tray_type": "PETG"}]
        snapshot = parse_p2s_telemetry_payload(
            {"gcode_state": "IDLE", "ams": {"ams": [{"id": unit, "tray": rows}]}}
        )
        return validate_ams_drying(
            65, 8, snapshot.ams_trays, True, False, snapshot.state, ams_id=0
        ).allowed

    assert can_dry({"id": 2, "present": False})
    assert not can_dry(damaged)
    assert not can_dry({"id": 2}, unit="unknown")


def test_spool_temperature_applies_even_below_pla_limit() -> None:
    trays = [
        AmsTrayInfo(ams_id=0, slot=1, material_type="PLA", drying_temp_c=45),
        AmsTrayInfo(ams_id=0, slot=2, present=False, drying_temp_c=40),
        AmsTrayInfo(ams_id=1, slot=1, material_type="PLA", drying_temp_c=40),
    ]
    assert validate_ams_drying(45, 8, trays, True, False, "IDLE", ams_id=0).allowed
    assert not validate_ams_drying(46, 8, trays, True, False, "IDLE", ams_id=0).allowed


# ---------------------------------------------------------------------------
# Stage P0: IDLE plate_type warning, aliases, effective_plate, primary_ams_id, app_pause
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("unreported_plate", [None, "", "auto", "AUTO"])
def test_print_guard_idle_unreported_plate_warns_not_blocks_when_checklist_confirmed(
    staged_petg_cf_ticket: tuple[Path, Path, dict[str, Any], StagedPrintTicket],
    unreported_plate: str | None,
) -> None:
    _proj_dir, _v1, art, ticket = staged_petg_cf_ticket

    # 1. With full checklist (plate_clean_and_correct=True): ALLOWED + non-blocking warning!
    res = verify_print_execution(
        ticket,
        art["plate_path"],
        full_checklist_ack(),
        idle_telemetry(plate_type=unreported_plate),
    )
    assert res.allowed is True
    assert any("plate_type" in w for w in res.warnings)

    # 2. Without plate_clean_and_correct confirmation: HARD-BLOCKED!
    partial = full_checklist_ack().model_copy(update={"plate_clean_and_correct": False})
    res_no_ack = verify_print_execution(
        ticket,
        art["plate_path"],
        partial,
        idle_telemetry(plate_type=unreported_plate),
    )
    assert res_no_ack.allowed is False
    assert any("plate_clean_and_correct" in r for r in res_no_ack.reasons)

    # 3. Smooth PEI + PETG-CF glue-stick advisory STILL fires via effective_plate when IDLE!
    smooth_ticket = ticket.model_copy(update={"expected_plate_type": "smooth_pei"})
    res_smooth = verify_print_execution(
        smooth_ticket,
        art["plate_path"],
        full_checklist_ack(),
        idle_telemetry(plate_type=unreported_plate),
    )
    assert res_smooth.allowed is True
    assert any("glue-stick" in w for w in res_smooth.warnings)


def test_print_guard_plate_aliases_explicit_mismatch_primary_ams_and_app_pause(
    staged_petg_cf_ticket: tuple[Path, Path, dict[str, Any], StagedPrintTicket],
) -> None:
    _proj_dir, _v1, art, ticket = staged_petg_cf_ticket

    # 1. Bambu wire aliases normalize cleanly
    ok_alias = verify_print_execution(
        ticket,
        art["plate_path"],
        full_checklist_ack(),
        idle_telemetry(plate_type="textured_plate"),
    )
    assert ok_alias.allowed is True
    assert not any("plate_type" in w for w in ok_alias.warnings)

    # 2. Explicit non-empty mismatch (hot_plate -> smooth_pei != textured_pei) HARD-BLOCKS!
    mismatch = verify_print_execution(
        ticket,
        art["plate_path"],
        full_checklist_ack(),
        idle_telemetry(plate_type="hot_plate"),
    )
    assert mismatch.allowed is False
    assert any("Build plate mismatch" in r and "smooth_pei" in r for r in mismatch.reasons)

    # 3. eng_plate alias matches engineering_plate
    eng_ok = verify_print_execution(
        ticket.model_copy(update={"expected_plate_type": "engineering_plate"}),
        art["plate_path"],
        full_checklist_ack(),
        idle_telemetry(plate_type="eng_plate"),
    )
    assert eng_ok.allowed is True

    # 4. primary_ams_id lookup across verify_print_execution, stage_ams_dry, validate, adapter
    ams1_trays = [
        AmsTrayInfo(ams_id=0, slot=1, present=False),
        AmsTrayInfo(ams_id=1, slot=1, present=True, material_type="PETG-CF"),
        *(AmsTrayInfo(ams_id=1, slot=slot, present=False) for slot in (2, 3, 4)),
    ]
    tel_ams1 = idle_telemetry(primary_ams_id=1, ams_trays=ams1_trays)
    slot1_ticket = ticket.model_copy(
        update={
            "required_ams_slots": [1],
            "filament_slots": [1],
            "filament_usage": [ticket.filament_usage[0].model_copy(update={"slot": 1})],
        }
    )
    assert (
        verify_print_execution(
            slot1_ticket, art["plate_path"], full_checklist_ack(), tel_ams1
        ).allowed
        is True
    )
    assert stage_ams_dry("petg_cf", temp_c=65.0, duration_h=8.0, telemetry=tel_ams1).ams_id == 1
    assert (
        validate_ams_drying(
            temp_c=65.0,
            duration_h=8.0,
            trays=ams1_trays,
            human_pla_removed_confirmed=True,
            has_external_24v_adapter=False,
            printer_state=PrinterRunState.IDLE,
            primary_ams_id=1,
        ).allowed
        is True
    )
    mock_ams1 = MockP2SAdapter(ams_trays=ams1_trays)
    mock_ams1._telemetry = mock_ams1._telemetry.model_copy(update={"primary_ams_id": 1})
    dry_ams1 = mock_ams1.start_ams_drying(
        temp_c=65.0, duration_h=8.0, human_pla_removed_confirmed=True
    )
    assert dry_ams1.allowed is True
    assert mock_ams1.command_log[-1]["ams_id"] == 1

    # 5. StagedPrintTicket persisted filament_slots from qa-slice.json (PETG-CF = Slot 4)
    assert ticket.filament_slots == [4]

    # 6. verify_app_pause_print gate for human UI pause
    assert (
        verify_app_pause_print(idle_telemetry(state=PrinterRunState.RUNNING), reason="ui").allowed
        is True
    )
    assert (
        verify_app_pause_print(idle_telemetry(state=PrinterRunState.PREPARE), reason="ui").allowed
        is True
    )
    assert (
        verify_app_pause_print(idle_telemetry(state=PrinterRunState.IDLE), reason="ui").allowed
        is False
    )
    assert (
        verify_app_pause_print(idle_telemetry(state=PrinterRunState.PAUSE), reason="ui").allowed
        is False
    )
    assert (
        verify_app_pause_print(
            idle_telemetry(online=False, state=PrinterRunState.RUNNING), reason="ui"
        ).allowed
        is False
    )


def test_verify_print_execution_requires_strict_pass_or_verified_t1_waiver(
    staged_petg_cf_ticket: tuple[Path, Path, dict[str, Any], StagedPrintTicket],
) -> None:
    """verify_print_execution rejects None/CONCERNS/FAIL unless valid UI T1_express waiver."""
    _proj_dir, _v1, art, ticket = staged_petg_cf_ticket
    ack = full_checklist_ack()
    tel = idle_telemetry()

    # 1. None, CONCERNS, FAIL all rejected without waiver
    for bad_verdict in (None, ReviewVerdict.CONCERNS, ReviewVerdict.FAIL):
        t_bad = ticket.model_copy(update={"tier3_review_verdict": bad_verdict})
        gate = verify_print_execution(t_bad, art["plate_path"], ack, tel)
        assert gate.allowed is False, f"Expected block for verdict={bad_verdict!r}"

    valid_waiver = Tier3ReviewWaiver(
        project_id=ticket.project_id,
        iteration=ticket.iteration,
        ticket_id=ticket.ticket_id,
        plate_sha256=ticket.plate_sha256,
        tier=CeremonyTier.T1_EXPRESS,
        reason="Simple quick-fit coupon inspected visually in 3D Studio.",
        ui_authenticated=True,
    )

    # 2. Valid UI-authenticated T1_express waiver allows None and CONCERNS with warning
    for waivable in (None, ReviewVerdict.CONCERNS):
        t_waive = ticket.model_copy(update={"tier3_review_verdict": waivable})
        ok_gate = verify_print_execution(
            t_waive, art["plate_path"], ack, tel, tier3_waiver=valid_waiver
        )
        assert ok_gate.allowed is True, ok_gate.reasons
        assert any("app_waive_tier3_review" in w for w in ok_gate.warnings)

    # 3. FAIL verdict is NEVER waivable even with valid T1 waiver
    t_fail = ticket.model_copy(update={"tier3_review_verdict": ReviewVerdict.FAIL})
    fail_gate = verify_print_execution(
        t_fail, art["plate_path"], ack, tel, tier3_waiver=valid_waiver
    )
    assert fail_gate.allowed is False
    assert any("cannot be waived" in r for r in fail_gate.reasons)

    # 4. Invalid waivers MUST fail closed: T2_studio, unauthenticated, wrong tool, wrong hash/id
    t_none = ticket.model_copy(update={"tier3_review_verdict": None})
    bad_waivers = [
        Tier3ReviewWaiver(
            project_id=ticket.project_id,
            iteration=ticket.iteration,
            ticket_id=ticket.ticket_id,
            plate_sha256=ticket.plate_sha256,
            tier=CeremonyTier.T2_STUDIO,
            reason="T2 must never be waived",
            ui_authenticated=True,
        ),
        Tier3ReviewWaiver(
            project_id=ticket.project_id,
            iteration=ticket.iteration,
            ticket_id=ticket.ticket_id,
            plate_sha256=ticket.plate_sha256,
            tier=CeremonyTier.T1_EXPRESS,
            reason="Missing UI auth",
            ui_authenticated=False,
        ),
        Tier3ReviewWaiver(
            project_id=ticket.project_id,
            iteration=ticket.iteration,
            ticket_id=ticket.ticket_id,
            plate_sha256=ticket.plate_sha256,
            tier=CeremonyTier.T1_EXPRESS,
            reason="Spoofed tool",
            ui_authenticated=True,
            issued_by_tool="stage_print_job",
        ),
        Tier3ReviewWaiver(
            project_id=ticket.project_id,
            iteration=ticket.iteration,
            ticket_id=ticket.ticket_id,
            plate_sha256="0" * 64,
            tier=CeremonyTier.T1_EXPRESS,
            reason="Wrong plate hash",
            ui_authenticated=True,
        ),
        Tier3ReviewWaiver(
            project_id=ticket.project_id,
            iteration=ticket.iteration,
            ticket_id="p999",
            plate_sha256=ticket.plate_sha256,
            tier=CeremonyTier.T1_EXPRESS,
            reason="Wrong ticket id",
            ui_authenticated=True,
        ),
        Tier3ReviewWaiver(
            project_id=ticket.project_id,
            iteration=ticket.iteration,
            ticket_id=ticket.ticket_id,
            plate_sha256=ticket.plate_sha256,
            tier=CeremonyTier.T1_EXPRESS,
            reason="   ",
            ui_authenticated=True,
        ),
    ]
    for bad_w in bad_waivers:
        bad_gate = verify_print_execution(
            t_none, art["plate_path"], ack, tel, tier3_waiver=bad_w
        )
        assert bad_gate.allowed is False, f"Invalid waiver unexpectedly allowed: {bad_w}"

    # 5. Authoritative project_tier=T2_STUDIO rejects even a waiver claiming T1_express
    forged_tier_gate = verify_print_execution(
        t_none,
        art["plate_path"],
        ack,
        tel,
        tier3_waiver=valid_waiver,
        project_tier=CeremonyTier.T2_STUDIO,
    )
    assert forged_tier_gate.allowed is False
    assert any("T1_express" in r for r in forged_tier_gate.reasons)
