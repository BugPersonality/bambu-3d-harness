"""Direct unit tests for ``harness.studio_state`` aggregation, sanitization, and isolation."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from harness.config import (
    ENV_BAMBU_STUDIO_APP,
    STAGED_AMS_DRY_FILENAME,
    IterationFiles,
    PrintFiles,
    ProjectFiles,
)
from harness.contracts import (
    FeedbackPin,
    FeedbackSubmission,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    StagedAmsDryTicket,
    StagedPrintTicket,
)
from harness.project import create_project, load_project_state, next_iteration, save_project_state
from harness.studio_state import (
    build_studio_state_payload,
    count_existing_pins,
    is_bambu_studio_available,
    read_feedback_pins,
    read_latest_staged_print,
    read_staged_ams_dry,
    resolve_bambu_studio_app_path,
    sanitize_bed_snapshot_url,
)
from tests.factories import setup_isolated_workspace, write_real_png


def _make_print_ticket(
    project_id: str,
    ticket_id: str,
    iteration: str,
    created_at: datetime,
) -> StagedPrintTicket:
    sha = "a" * 64
    return StagedPrintTicket(
        ticket_id=ticket_id,
        project_id=project_id,
        iteration=iteration,
        created_at=created_at,
        plate_rel_path=f"iterations/{iteration}/{IterationFiles.PLATE_GCODE_3MF}",
        plate_sha256=sha,
        model_sha256=sha,
        tier1_qa_ok=True,
        tier2_slice_ok=True,
        air_quality_advisory="PLA Basic in 15 m² study.",
    )


def test_sanitize_bed_snapshot_url_valid_traversal_symlink_and_outside_paths(
    tmp_path: Path,
) -> None:
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="snap-check",
        goal="Test bed snapshot URL sanitization",
        repo_root=repo,
        date_str="2026-12-09",
    )
    projects_dir = repo / "projects"
    snap_file = proj_dir / ProjectFiles.PRINTS_DIR / "bed_snapshot.png"
    write_real_png(snap_file)

    expected_url = f"/projects/{proj_dir.name}/prints/bed_snapshot.png"

    # 1. Valid in-project URL and absolute path normalize cleanly
    assert sanitize_bed_snapshot_url(projects_dir, expected_url) == expected_url
    assert sanitize_bed_snapshot_url(projects_dir, str(snap_file)) == expected_url

    # 2. Non-string / empty / missing file / malformed URL rejected
    for bad in (
        None,
        123,
        "",
        "   ",
        "/projects/only-pid",
        f"/projects/{proj_dir.name}/missing.png",
    ):
        assert sanitize_bed_snapshot_url(projects_dir, bad) is None

    # 3. Path traversal rejected
    assert (
        sanitize_bed_snapshot_url(
            projects_dir, f"/projects/{proj_dir.name}/../../workshop/maker.md"
        )
        is None
    )

    # 4. Symlink pointing outside projects_dir rejected
    outside = tmp_path / "outside.png"
    write_real_png(outside)
    sym_snap = proj_dir / ProjectFiles.PRINTS_DIR / "escape.png"
    sym_snap.symlink_to(outside)
    assert (
        sanitize_bed_snapshot_url(projects_dir, f"/projects/{proj_dir.name}/prints/escape.png")
        is None
    )
    assert sanitize_bed_snapshot_url(projects_dir, str(sym_snap)) is None

    # 5. Absolute path outside projects_dir (e.g. .harness_cache) never leaked
    cache_snap = repo / ".harness_cache" / "bed_snapshot.png"
    write_real_png(cache_snap)
    assert sanitize_bed_snapshot_url(projects_dir, str(cache_snap)) is None


def test_read_staged_ams_dry_precedence_corrupt_fallback_and_project_isolation(
    tmp_path: Path,
) -> None:
    repo = setup_isolated_workspace(tmp_path)
    proj_a = create_project(slug="proj-a", goal="A", repo_root=repo, date_str="2026-12-09")
    proj_b = create_project(slug="proj-b", goal="B", repo_root=repo, date_str="2026-12-09")

    disk_a = StagedAmsDryTicket(
        ticket_id="dry-disk-a",
        project_id=proj_a.name,
        target_material="petg_cf",
        temp_c=65.0,
        duration_h=8.0,
        requires_pla_removal=True,
    )
    fallback_a = StagedAmsDryTicket(
        ticket_id="dry-mem-a",
        project_id=proj_a.name,
        target_material="pla_basic",
        temp_c=45.0,
        duration_h=6.0,
    )
    global_fallback = StagedAmsDryTicket(
        ticket_id="dry-global",
        project_id=None,
        target_material="pla_basic",
        temp_c=45.0,
        duration_h=4.0,
    )

    disk_path_a = proj_a / ProjectFiles.PRINTS_DIR / STAGED_AMS_DRY_FILENAME
    disk_path_a.write_text(disk_a.model_dump_json(indent=2), encoding="utf-8")

    # Disk takes precedence over matching in-memory fallback
    got = read_staged_ams_dry(proj_a, fallback_ticket=fallback_a)
    assert got is not None and got["ticket_id"] == "dry-disk-a"

    # Corrupt disk JSON degrades cleanly to matching fallback
    disk_path_a.write_text("{corrupt json", encoding="utf-8")
    got_fb = read_staged_ams_dry(proj_a, fallback_ticket=fallback_a)
    assert got_fb is not None and got_fb["ticket_id"] == "dry-mem-a"

    # Project B MUST NOT see Project A's fallback ticket
    assert read_staged_ams_dry(proj_b, fallback_ticket=fallback_a) is None

    # Project B MUST NOT see a copied disk ticket carrying Project A's project_id
    disk_path_b = proj_b / ProjectFiles.PRINTS_DIR / STAGED_AMS_DRY_FILENAME
    disk_path_b.write_text(disk_a.model_dump_json(indent=2), encoding="utf-8")
    assert read_staged_ams_dry(proj_b, fallback_ticket=fallback_a) is None

    # Global fallback (project_id=None) is allowed when project has no valid disk ticket
    got_global = read_staged_ams_dry(proj_b, fallback_ticket=global_fallback)
    assert got_global is not None and got_global["ticket_id"] == "dry-global"


def test_read_latest_staged_print_sort_active_preference_and_corrupt_tolerance(
    tmp_path: Path,
) -> None:
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="tickets", goal="Print ticket sort", repo_root=repo, date_str="2026-12-09"
    )
    prints_dir = proj_dir / ProjectFiles.PRINTS_DIR

    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=UTC)
    for tid, it, delta in (
        ("p001", "v001", timedelta(minutes=0)),
        ("p002", "v001", timedelta(minutes=10)),
        ("p003", "v002", timedelta(minutes=20)),
    ):
        pdir = prints_dir / tid
        pdir.mkdir(parents=True, exist_ok=True)
        ticket = _make_print_ticket(proj_dir.name, tid, it, t0 + delta)
        (pdir / PrintFiles.STAGED_JSON).write_text(ticket.model_dump_json(), encoding="utf-8")

    # Add corrupt p004 ticket — must be tolerated without crashing
    bad_dir = prints_dir / "p004"
    bad_dir.mkdir()
    (bad_dir / PrintFiles.STAGED_JSON).write_text("not valid json", encoding="utf-8")

    # Active v001 prefers newest v001 ticket (p002) over newer v002 ticket (p003)
    v1_latest = read_latest_staged_print(proj_dir, "v001")
    assert v1_latest is not None and v1_latest["ticket_id"] == "p002"

    # Active v003 (no tickets) falls back to globally newest valid ticket (p003)
    fallback_latest = read_latest_staged_print(proj_dir, "v003")
    assert fallback_latest is not None and fallback_latest["ticket_id"] == "p003"


def test_read_feedback_pins_chronological_filter_and_corrupt_tolerance(tmp_path: Path) -> None:
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="pins", goal="Pin ordering", repo_root=repo, date_str="2026-12-09"
    )
    interv = proj_dir / ProjectFiles.INTERVENTIONS_DIR

    t0 = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    later = FeedbackSubmission(
        feedback_id="b_later",
        project_id=proj_dir.name,
        iteration="v001",
        created_at=t0 + timedelta(minutes=5),
        pins=[
            FeedbackPin(
                pin_number=2, cad_mm=(2.0, 0.0, 1.0), normal_cad=(0.0, 0.0, 1.0), comment="Second"
            )
        ],
    )
    earlier = FeedbackSubmission(
        feedback_id="z_earlier",
        project_id=proj_dir.name,
        iteration="v001",
        created_at=t0,
        pins=[
            FeedbackPin(
                pin_number=1, cad_mm=(1.0, 0.0, 1.0), normal_cad=(0.0, 0.0, 1.0), comment="First"
            )
        ],
    )
    other_iter = FeedbackSubmission(
        feedback_id="c_v2",
        project_id=proj_dir.name,
        iteration="v002",
        created_at=t0 + timedelta(minutes=1),
        pins=[
            FeedbackPin(
                pin_number=1, cad_mm=(3.0, 0.0, 1.0), normal_cad=(0.0, 0.0, 1.0), comment="V2 pin"
            )
        ],
    )
    (interv / "feedback_b_later.json").write_text(later.model_dump_json(), encoding="utf-8")
    (interv / "feedback_z_earlier.json").write_text(earlier.model_dump_json(), encoding="utf-8")
    (interv / "feedback_c_v2.json").write_text(other_iter.model_dump_json(), encoding="utf-8")
    (interv / "feedback_corrupt.json").write_text("{broken", encoding="utf-8")

    v1_pins = read_feedback_pins(proj_dir, "v001")
    assert [p["comment"] for p in v1_pins] == ["First", "Second"]
    assert count_existing_pins(proj_dir, "v001") == 2
    assert count_existing_pins(proj_dir, "v002") == 1
    assert len(read_feedback_pins(proj_dir, None)) == 3


def test_resolve_and_check_bambu_studio_app_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_app = tmp_path / "CustomBambuStudio.app"
    monkeypatch.setenv(ENV_BAMBU_STUDIO_APP, str(fake_app))
    assert resolve_bambu_studio_app_path() == fake_app
    assert is_bambu_studio_available() is False

    fake_app.mkdir()
    assert is_bambu_studio_available() is True


def test_build_studio_state_payload_edges_renders_corrupt_qa_and_modes(
    tmp_path: Path,
) -> None:
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="studio-edges", goal="Studio payload edges", repo_root=repo, date_str="2026-12-09"
    )
    v1 = next_iteration(proj_dir, summary="v1", repo_root=repo)
    v2 = next_iteration(proj_dir, summary="v2", repo_root=repo)
    v3 = next_iteration(proj_dir, summary="v3", repo_root=repo)

    # Point v3's parent_version explicitly to v1 (tests parent_version precedence over index v2)
    st = load_project_state(proj_dir)
    updated_iters = [
        ref.model_copy(update={"parent_version": "v001"}) if ref.version == "v003" else ref
        for ref in st.iterations
    ]
    save_project_state(proj_dir, st.model_copy(update={"iterations": updated_iters}))

    (v1 / IterationFiles.PREVIEW_GLB).write_bytes(b"glTF-v1")
    (v3 / IterationFiles.PREVIEW_GLB).write_bytes(b"glTF-v3")

    # Populate renders including hidden file and sheet4_footprint.png (both MUST be excluded!)
    renders_dir = v3 / IterationFiles.RENDERS_DIR
    write_real_png(renders_dir / IterationFiles.SHEET1_ISO)
    write_real_png(renders_dir / IterationFiles.SHEET2_ORTHO_DIMS)
    write_real_png(renders_dir / IterationFiles.SHEET3_SECTIONS)
    write_real_png(renders_dir / IterationFiles.SHEET4_PRINTABILITY)
    write_real_png(renders_dir / IterationFiles.SHEET4_FOOTPRINT)
    write_real_png(renders_dir / ".hidden_preview.png")

    # Corrupt QA & review files MUST degrade cleanly to None
    (v3 / IterationFiles.QA_GEOMETRY).write_text("{corrupt", encoding="utf-8")
    (v3 / IterationFiles.QA_SLICE).write_text(json.dumps({"bad": True}), encoding="utf-8")
    (v3 / IterationFiles.REVIEW_JSON).write_text("not json", encoding="utf-8")

    # Invalid / missing explicit iteration errors
    with pytest.raises(ValueError, match="Invalid iteration"):
        build_studio_state_payload(
            repo, "http://127.0.0.1:9999", project_id=proj_dir.name, iteration="bad"
        )
    with pytest.raises(FileNotFoundError, match="not found"):
        build_studio_state_payload(
            repo, "http://127.0.0.1:9999", project_id=proj_dir.name, iteration="v099"
        )

    # LAN mode telemetry -> studio_mode == "phase1_lan"
    lan_tel = PrinterTelemetrySnapshot(
        mode=PrinterConnectionMode.PHASE1_LAN_DEV,
        online=True,
        state=PrinterRunState.IDLE,
    )
    payload_lan = build_studio_state_payload(
        repo,
        "http://127.0.0.1:9999/",
        project_id=proj_dir.name,
        iteration="v003",
        telemetry=lan_tel,
    )
    assert payload_lan["studio_mode"] == "phase1_lan"
    assert payload_lan["active_iteration"] == "v003"
    assert payload_lan["prev_iteration"] == "v001"
    assert payload_lan["artifacts"]["prev_preview_glb_url"].endswith("/v001/preview.glb")
    assert payload_lan["qa_geometry"] is None
    assert payload_lan["qa_slice"] is None
    assert payload_lan["review"] is None

    render_names = [r["name"] for r in payload_lan["artifacts"]["renders"]]
    assert render_names == [
        IterationFiles.SHEET1_ISO,
        IterationFiles.SHEET2_ORTHO_DIMS,
        IterationFiles.SHEET3_SECTIONS,
        IterationFiles.SHEET4_PRINTABILITY,
    ]
    assert IterationFiles.SHEET4_FOOTPRINT not in render_names
    assert ".hidden_preview.png" not in render_names

    # Mock / None telemetry -> studio_mode == "phase0_offline"
    payload_offline = build_studio_state_payload(
        repo,
        "http://127.0.0.1:9999",
        project_id=proj_dir.name,
        iteration="v002",
        telemetry=None,
    )
    assert payload_offline["studio_mode"] == "phase0_offline"
    assert payload_offline["prev_iteration"] == "v001"
    assert v2.is_dir()
