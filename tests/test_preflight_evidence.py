"""The same selected plate must remain provable from review through confirmation."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import Any

import pytest

from harness.config import IterationFiles as Files
from harness.contracts import StagedPrintTicket
from harness.guards import print_guard
from harness.guards.print_guard import (
    PrintGuardError,
    Tier3ReviewWaiver,
    preflight_ready,
    stage_print_job,
    verify_staged_evidence,
)
from harness.guards.review_guard import ReviewGuardError
from harness.project import create_project, load_project_state, next_iteration
from tests.factories import log_valid_pass_review, populate_valid_iteration


@pytest.fixture
def reviewed(tmp_path: Path) -> tuple[Path, Path]:
    project = create_project(slug="proof", goal="test", repo_root=tmp_path)
    folder = next_iteration(project, summary="tested", repo_root=tmp_path)
    populate_valid_iteration(project, folder)
    (folder / Files.PREVIEW_GLB).write_bytes(b"mock original view")
    log_valid_pass_review(project, folder)
    assert preflight_ready(project, folder)
    return project, folder


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source", "synthetic"),
        ("source", "unknown"),
        ("slicer_version", "unknown"),
        ("plate_path", "iterations/v002/plate.gcode.3mf"),
        ("plate_sha256", None),
        ("filament_slots", [1, 2]),
    ],
)
def test_success_summary_cannot_replace_real_proof(
    reviewed: tuple[Path, Path],
    field: str,
    value: str | list[int] | None,
) -> None:
    project, folder = reviewed
    path = folder / Files.QA_SLICE
    report = json.loads(path.read_bytes())
    report[field] = value
    path.write_text(json.dumps(report))
    with pytest.raises(ReviewGuardError):
        log_valid_pass_review(project, folder)
    assert not preflight_ready(project, folder)
    with pytest.raises(PrintGuardError):
        stage_print_job(project, folder.name)
    assert not load_project_state(project).locked


@pytest.mark.parametrize(
    "relative",
    [
        Files.PREVIEW_GLB,
        Files.QA_GEOMETRY,
        Files.QA_SLICE,
        Files.PLATE_GCODE_3MF,
        "renders/sheet4_printability.png",
        ".build-incomplete",
    ],
)
def test_changes_after_review_block_staging(reviewed: tuple[Path, Path], relative: str) -> None:
    project, folder = reviewed
    (folder / relative).write_bytes(b"different")
    assert not preflight_ready(project, folder)
    with pytest.raises(PrintGuardError):
        stage_print_job(project, folder.name)
    assert not load_project_state(project).locked


def test_geometry_and_slice_must_agree_on_material(reviewed: tuple[Path, Path]) -> None:
    project, folder = reviewed
    path = folder / Files.QA_SLICE
    report = json.loads(path.read_bytes())
    report["filament_usage"][0]["material"] = "PETG-CF"
    path.write_text(json.dumps(report))
    with pytest.raises(ReviewGuardError, match="Material mismatch"):
        log_valid_pass_review(project, folder)
    assert not preflight_ready(project, folder)


def test_nested_plate_cannot_inherit_root_verdict(reviewed: tuple[Path, Path]) -> None:
    project, folder = reviewed
    nested = folder / "plates" / "plate_b"
    nested.mkdir(parents=True)
    (nested / Files.MODEL_3MF).write_bytes((folder / Files.MODEL_3MF).read_bytes())
    for view in ("default", "assembly", "plate:plate_b"):
        assert not preflight_ready(project, folder, view)
    with pytest.raises(PrintGuardError, match="Multi-plate"):
        stage_print_job(project, folder.name)


@pytest.mark.parametrize(
    "relative",
    [
        Files.QA_GEOMETRY,
        Files.QA_SLICE,
        Files.REVIEW_JSON,
        "renders/sheet3_sections.png",
    ],
)
def test_confirmation_rechecks_raw_proofs_even_if_status_has_not_changed(
    reviewed: tuple[Path, Path],
    relative: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, folder = reviewed
    stage_print_job(project, folder.name)
    ticket = StagedPrintTicket.model_validate_json(
        (project / "prints/p001/staged.json").read_bytes()
    )
    verify_staged_evidence(project, ticket)
    original_read = Path.read_bytes

    def stale_read(path: Path) -> bytes:
        # Keep the locked iteration immutable. Even a parseable replacement must be detected.
        data = original_read(path)
        return data + b" " if path == folder / relative else data

    monkeypatch.setattr(Path, "read_bytes", stale_read)
    with pytest.raises(PrintGuardError, match="SHA-256"):
        verify_staged_evidence(project, ticket)


@pytest.mark.parametrize(
    "changed",
    [
        {"iteration": "v011"},
        {"view_id": "assembly"},
        {"view_revision": None},
        {"evidence_sha256": None},
        {"plate_rel_path": "iterations/v011/plate.gcode.3mf"},
        {"required_ams_slots": []},
        {"status": "dispatching"},
    ],
)
def test_swapped_or_legacy_ticket_not_executable(
    reviewed: tuple[Path, Path],
    changed: dict[str, Any],
) -> None:
    project, folder = reviewed
    ticket = stage_print_job(project, folder.name)
    with pytest.raises(PrintGuardError):
        verify_staged_evidence(project, ticket.model_copy(update=changed))


def test_staging_interruption_cannot_publish_an_unlocked_ticket(
    reviewed: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, folder = reviewed
    original_write = print_guard.atomic_write_text

    def fail_before_publish(path: Path, data: str) -> None:
        if path.name == "staged.json" and json.loads(data)["status"] == "staged":
            assert load_project_state(project).iterations[0].is_locked
            raise OSError("disk full")
        original_write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(print_guard, "atomic_write_text", fail_before_publish)
        with pytest.raises(PrintGuardError, match="Staging interrupted"):
            stage_print_job(project, folder.name)
    interrupted = StagedPrintTicket.model_validate_json(
        (project / "prints/p001/staged.json").read_bytes()
    )
    assert interrupted.status == "rejected"
    with pytest.raises(PrintGuardError):
        verify_staged_evidence(project, interrupted)
    retry = stage_print_job(project, folder.name)
    assert retry.ticket_id == "p002"
    verify_staged_evidence(project, retry)


def test_proof_read_and_publication_hold_one_project_lock(
    reviewed: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, folder = reviewed
    original_read = Path.read_bytes
    observed: list[str] = []

    def check_lock(path: Path) -> bytes:
        if path.name in (Files.REVIEW_JSON, Files.QA_GEOMETRY, Files.QA_SLICE):
            fd = os.open(project, os.O_RDONLY)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            observed.append(path.name)
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", check_lock)
    stage_print_job(project, folder.name)
    assert sorted(observed) == sorted([Files.REVIEW_JSON, Files.QA_GEOMETRY, Files.QA_SLICE])


def test_human_waiver_cannot_exempt_a_changed_slice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = create_project(slug="waiver", goal="test", repo_root=tmp_path)
    folder = next_iteration(project, summary="tested", repo_root=tmp_path)
    populate_valid_iteration(project, folder)
    ticket = stage_print_job(project, folder.name, require_tier3_pass=False)
    assert not preflight_ready(project, folder)
    with pytest.raises(PrintGuardError):
        verify_staged_evidence(project, ticket)
    waiver = Tier3ReviewWaiver(
        project_id=project.name,
        iteration=folder.name,
        ticket_id=ticket.ticket_id,
        plate_sha256=ticket.plate_sha256,
        tier=load_project_state(project).tier,
        reason="human inspected a simple coupon",
        ui_authenticated=True,
    )
    verify_staged_evidence(project, ticket, tier3_waiver=waiver)
    original_read = Path.read_bytes

    def swap_slice(path: Path) -> bytes:
        raw = original_read(path)
        if path.name == Files.QA_SLICE:
            return json.dumps({**json.loads(raw), "estimated_time_s": 1}).encode()
        return raw

    monkeypatch.setattr(Path, "read_bytes", swap_slice)
    with pytest.raises(PrintGuardError, match="SHA-256"):
        verify_staged_evidence(project, ticket, tier3_waiver=waiver)
