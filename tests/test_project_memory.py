"""Stage M2 tests for durable project ledger, 5-layer memory, concurrency, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from harness.cli import main as cli_main
from harness.config import IterationFiles, PrintFiles, ProjectFiles
from harness.contracts import (
    CeremonyTier,
    CriticReviewRecord,
    DecisionCard,
    FitClass,
    MaterialId,
    ProjectPhase,
    ReviewVerdict,
    TrackType,
)
from harness.memory import (
    DesignCompileError,
    PostmortemMeasurement,
    PrintPostmortemRecord,
    compile_design_log,
    compile_design_log_text,
    harvest_retro,
    search_memory,
    verify_design_active_sync,
)
from harness.project import (
    ProjectError,
    append_decision,
    create_project,
    get_project_snapshot,
    list_projects,
    load_project_state,
    lock_iteration,
    next_iteration,
    read_decisions,
    read_ledger,
    save_project_state,
    set_project_phase,
)


def test_linked_iteration_tree_is_never_created_or_frozen(tmp_path: Path) -> None:
    project = create_project(slug="linked", goal="Keep files", repo_root=tmp_path)
    iterations = project / ProjectFiles.ITERATIONS_DIR
    iterations.rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    iterations.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ProjectError, match="Linked iteration"):
        next_iteration(project)
    assert not list(outside.iterdir())
    external = outside / "v001"
    external.mkdir()
    mode = external.stat().st_mode
    with pytest.raises(ProjectError, match="Linked iteration"):
        lock_iteration(project, "v001")
    assert external.stat().st_mode == mode
    assert load_project_state(project).active_version is None


def test_snapshot_isolates_bad_ticket_and_incomplete_build(tmp_path: Path) -> None:
    project = create_project(slug="draft", goal="Unfinished build", repo_root=tmp_path)
    draft = next_iteration(project)
    ticket = project / ProjectFiles.PRINTS_DIR / "p001"
    ticket.mkdir()
    (ticket / PrintFiles.STAGED_JSON).write_text("{")
    (draft / ".build-incomplete").touch()
    (draft / IterationFiles.QA_SLICE).write_text('{"ok":true,"status":"pass"}')
    (draft / IterationFiles.PLATE_GCODE_3MF).write_bytes(b"old")
    snapshot = get_project_snapshot(project)
    assert not snapshot.available_artifacts and not snapshot.staged_prints
    assert snapshot.latest_slicer_qa is None


def _setup_workspace(tmp_path: Path) -> Path:
    """Create a mini workspace with workshop files copied from the real repo."""
    repo_root = tmp_path / "repo"
    (repo_root / "projects").mkdir(parents=True)
    ws_dst = repo_root / "workshop"
    ws_dst.mkdir(parents=True)

    real_ws = Path(__file__).resolve().parents[1] / "workshop"
    for fname in ("maker.md", "printer-profile.md", "printer-calibration.json", "evolution-log.md"):
        (ws_dst / fname).write_text((real_ws / fname).read_text(encoding="utf-8"), encoding="utf-8")
    return repo_root


# ---------------------------------------------------------------------------
# Durable Project Ledger & State Machine
# ---------------------------------------------------------------------------
def test_project_full_lifecycle_iterations_locking_and_snapshot(tmp_path: Path) -> None:
    repo = _setup_workspace(tmp_path)
    proj_dir = create_project(
        slug="Desk Cable Clip!",
        goal="Hold 3 USB-C cables cleanly on a 24 mm desk edge.",
        track=TrackType.PARAMETRIC_CAD,
        tier=CeremonyTier.T1_EXPRESS,
        repo_root=repo,
        date_str="2026-12-09",
    )

    assert proj_dir.name == "2026-12-09-desk-cable-clip"
    for expected_file in (
        ProjectFiles.BRIEF,
        ProjectFiles.STATE,
        ProjectFiles.DESIGN_LOG,
        ProjectFiles.DESIGN_ACTIVE,
        ProjectFiles.DECISIONS,
        ProjectFiles.LEDGER,
    ):
        assert (proj_dir / expected_file).is_file()
    for expected_dir in (
        ProjectFiles.CONCEPTS_DIR,
        ProjectFiles.INTERVENTIONS_DIR,
        ProjectFiles.ITERATIONS_DIR,
        ProjectFiles.PRINTS_DIR,
    ):
        assert (proj_dir / expected_dir).is_dir()

    # Duplicate project creation rejected
    with pytest.raises(FileExistsError):
        create_project(
            slug="desk-cable-clip",
            goal="Duplicate",
            repo_root=repo,
            date_str="2026-12-09",
        )

    # Path traversal slug rejected
    with pytest.raises(ProjectError):
        create_project(slug="../escape", goal="Bad slug", repo_root=repo)

    # Allocate immutable v001 and v002
    v1 = next_iteration(
        proj_dir,
        summary="Initial parametric bracket",
        material=MaterialId.PLA_BASIC,
        parameters={"desk_mm": 24.0, "slots": 3},
        repo_root=repo,
    )
    assert v1.name == "v001"
    assert (v1 / IterationFiles.PARAMS_JSON).is_file()
    assert (v1 / IterationFiles.RENDERS_DIR).is_dir()
    (v1 / IterationFiles.MODEL_PY).write_text("# v1 model\n", encoding="utf-8")

    # Lock v001 (idempotent, NO unlock API)
    lock1 = lock_iteration(proj_dir, "v001", reason="User approved dimensions")
    assert lock1.target == "v001"
    assert lock1.rel_path == "iterations/v001"
    assert lock1.artifact_sha256 is not None
    lock1_again = lock_iteration(proj_dir, "v001", reason="Repeat")
    assert lock1_again == lock1

    # Bump to v002 — v001 stays completely intact
    v2 = next_iteration(proj_dir, summary="Add 1 mm chamfer", repo_root=repo)
    assert v2.name == "v002"
    assert (v1 / IterationFiles.MODEL_PY).read_text(encoding="utf-8") == "# v1 model\n"

    # Phase update + decisions + ledger
    state_after = set_project_phase(proj_dir, ProjectPhase.MODEL)
    assert state_after.phase is ProjectPhase.MODEL
    assert state_after.active_version == "v002"

    card = DecisionCard(
        id="DC-001",
        iteration="v002",
        category="tolerance",
        title="Use 0.18 mm snug fit for desk clamp",
        rationale="Matches P2S PLA Basic baseline with zero slicer XY hole compensation.",
    )
    append_decision(proj_dir, card)

    summaries = list_projects(repo_root=repo)
    assert len(summaries) == 1
    assert summaries[0].project_id == "2026-12-09-desk-cable-clip"
    assert summaries[0].iteration_count == 2
    assert summaries[0].locked_count == 1

    snapshot = get_project_snapshot(proj_dir)
    assert snapshot.state.active_version == "v002"
    assert snapshot.design_active_in_sync is True
    assert len(snapshot.decisions) == 1
    assert snapshot.decisions[0].id == "DC-001"
    assert any(e.event_type == "iteration_locked" for e in snapshot.recent_ledger)

    # Verify there is NO unlock function exported anywhere in harness.project
    import harness.project as project_mod

    assert not any("unlock" in name.lower() for name in dir(project_mod))

    # B7: save_project_state() MUST reject wiping/unlocking an existing lock!
    cur_state = load_project_state(proj_dir)
    with pytest.raises(ProjectError, match="Cannot remove existing lock"):
        save_project_state(proj_dir, cur_state.model_copy(update={"locked": []}))

    unlocked_iters = [
        ref.model_copy(update={"is_locked": False}) if ref.version == "v001" else ref
        for ref in cur_state.iterations
    ]
    with pytest.raises(ProjectError, match="Cannot unlock"):
        save_project_state(proj_dir, cur_state.model_copy(update={"iterations": unlocked_iters}))

    # N6: next_iteration() rejects v1000 cleanly without leaving an orphan directory
    (proj_dir / ProjectFiles.ITERATIONS_DIR / "v999").mkdir()
    with pytest.raises(ProjectError, match="999"):
        next_iteration(proj_dir, summary="overflow", repo_root=repo)
    assert not (proj_dir / ProjectFiles.ITERATIONS_DIR / "v1000").exists()


def test_concurrent_flock_ledger_decisions_and_iterations(tmp_path: Path) -> None:
    repo = _setup_workspace(tmp_path)
    proj_dir = create_project(
        slug="flock-stress",
        goal="Stress test concurrent flock writes",
        repo_root=repo,
        date_str="2026-12-09",
    )

    # 1. Multi-process concurrent appends to ledger.jsonl and decisions.jsonl
    worker_script = """
import sys
from pathlib import Path
from harness.contracts import DecisionCard, LedgerEntry
from harness.project import append_decision, append_ledger

proj = Path(sys.argv[1])
wid = int(sys.argv[2])
count = int(sys.argv[3])
for i in range(count):
    append_ledger(
        proj,
        LedgerEntry(
            event_type="cad_built",
            project_id="2026-12-09-flock-stress",
            actor=f"worker-{wid}",
            summary=f"worker {wid} entry {i}",
        ),
    )
    append_decision(
        proj,
        DecisionCard(
            id=f"DC-{wid}-{i}",
            category="dfam",
            title=f"Worker {wid} decision {i}",
            rationale="Concurrent flock serialization test",
        ),
        record_ledger=False,
    )
"""
    procs = [
        subprocess.Popen([sys.executable, "-c", worker_script, str(proj_dir), str(w), "15"])
        for w in range(4)
    ]
    for p in procs:
        assert p.wait(timeout=30) == 0

    ledger_entries = read_ledger(proj_dir)
    # 1 initial project_created + 4 * 15 worker entries = 61
    assert len(ledger_entries) == 61
    decisions = read_decisions(proj_dir)
    assert len(decisions) == 60
    assert len({d.id for d in decisions}) == 60

    # 2. Concurrent next_iteration calls must allocate distinct sequential v001..v008
    with ThreadPoolExecutor(max_workers=4) as pool:
        dirs = list(
            pool.map(
                lambda idx: next_iteration(proj_dir, summary=f"iter {idx}", repo_root=repo),
                range(8),
            )
        )
    names = sorted(d.name for d in dirs)
    assert names == [f"v{i:03d}" for i in range(1, 9)]
    final_state = load_project_state(proj_dir)
    assert len(final_state.iterations) == 8


# ---------------------------------------------------------------------------
# 5-Layer Memory: design_compile.py, fts_search.py, retro_harvest.py
# ---------------------------------------------------------------------------
def test_design_compile_supersedes_chain_sync_and_error_detection(tmp_path: Path) -> None:
    repo = _setup_workspace(tmp_path)
    proj_dir = create_project(
        slug="memory-test",
        goal="Verify Supersedes compiler",
        repo_root=repo,
        date_str="2026-12-09",
    )

    design_log = """# Design Log — Memory Test

## [DL-01] Initial wall thickness
Category: Constraint
Date: 2026-12-09
- Use 1.2 mm walls for PLA prototype.

## [DL-02] Switch to thicker walls
Category: Change / Steer
Date: 2026-12-09
Supersedes: DL-01[Constraint]
- Increase wall thickness to 1.6 mm for rigidity.

## [DL-03] Final structural wall spec
Category: Approved / LOCKED
Date: 2026-12-10
Supersedes: DL-02
- Lock structural walls at 2.0 mm in black PETG-CF.

## [DL-04] Never use bottom fillets
Category: Never
- Always use 45 degree bottom chamfers instead of fillets.
"""
    (proj_dir / ProjectFiles.DESIGN_LOG).write_text(design_log, encoding="utf-8")

    # Before compiling, design-active.md must be flagged stale!
    synced_before, reason_before = verify_design_active_sync(proj_dir)
    assert synced_before is False
    assert "Stale" in reason_before

    compiled = compile_design_log(proj_dir)
    assert [e.entry_id for e in compiled.active_entries] == ["DL-03", "DL-04"]
    assert compiled.superseded_ids == ["DL-01", "DL-02"]
    assert f"source_hash: sha256:{compiled.source_hash}" in compiled.markdown
    assert "Lock structural walls at 2.0 mm" in compiled.markdown
    assert "Use 1.2 mm walls" not in compiled.markdown

    synced_after, _ = verify_design_active_sync(proj_dir)
    assert synced_after is True
    assert load_project_state(proj_dir).design_active_source_hash == compiled.source_hash

    # Editing design-log.md again immediately triggers hash drift detection
    with (proj_dir / ProjectFiles.DESIGN_LOG).open("a", encoding="utf-8") as fh:
        fh.write("\n## [DL-05] Extra steer\n- Add lanyard hole.\n")
    synced_drift, _ = verify_design_active_sync(proj_dir)
    assert synced_drift is False

    # Cycle detection (2-node and self-cycle)
    with pytest.raises(DesignCompileError, match="cycle"):
        compile_design_log_text(
            "## [DL-01] A\nSupersedes: DL-02\n- A\n\n## [DL-02] B\nSupersedes: DL-01\n- B\n"
        )
    with pytest.raises(DesignCompileError, match="Self-superseding"):
        compile_design_log_text("## [DL-01] Self\nSupersedes: DL-01\n- loop\n")

    # Orphan Supersedes reference detection
    with pytest.raises(DesignCompileError, match="Orphan"):
        compile_design_log_text("## [DL-02] B\nSupersedes: DL-99\n- missing target\n")

    # Duplicate ID detection
    with pytest.raises(DesignCompileError, match="Duplicate"):
        compile_design_log_text("## [DL-01] First\n- a\n\n## [DL-01] Second\n- b\n")

    # N7: Body bullets starting with "- Date:" or "- Category:" after body begins stay in body
    body_meta_res = compile_design_log_text(
        "## [DL-01] Label spec\nCategory: Constraint\n- Engrave serial plate.\n"
        "- Date: 2026-12-09 embossed on underside.\n- Category: Prototype batch A.\n"
    )
    assert body_meta_res.active_entries[0].category == "Constraint"
    assert "Date: 2026-12-09 embossed" in body_meta_res.active_entries[0].body
    assert "Category: Prototype batch A" in body_meta_res.active_entries[0].body


def test_fts5_bm25_search_across_all_memory_layers(tmp_path: Path) -> None:
    repo = _setup_workspace(tmp_path)
    proj_dir = create_project(
        slug="charger-mount",
        goal="Under-desk MacBook charger mount in black PETG-CF with snap rails.",
        repo_root=repo,
        date_str="2026-12-09",
    )
    (proj_dir / ProjectFiles.DESIGN_LOG).write_text(
        "## [DL-01] Cable routing slot\nCategory: Approved / LOCKED\n"
        "- Include a 14 mm strain-relief notch on the rear bezel.\n",
        encoding="utf-8",
    )
    compile_design_log(proj_dir)
    append_decision(
        proj_dir,
        DecisionCard(
            id="DC-007",
            category="material",
            title="Choose PETG-CF for thermal stiffness near power brick",
            rationale="Power adapter warms to 52 C, close to PLA Vicat softening point.",
        ),
    )

    # Search with hyphenated material token (PETG-CF) — must not crash FTS5 syntax!
    petg_hits = search_memory("PETG-CF", repo_root=repo, db_path=":memory:")
    assert len(petg_hits) >= 2
    assert any(h.source_type == "workshop" for h in petg_hits)
    assert any(h.source_type == "decision" for h in petg_hits)

    # Filter to design_active only
    active_hits = search_memory(
        "strain-relief bezel",
        repo_root=repo,
        db_path=":memory:",
        source_types=["design_active"],
    )
    assert len(active_hits) == 1
    assert active_hits[0].project_id == "2026-12-09-charger-mount"

    # Search brief specifically
    brief_hits = search_memory(
        "MacBook charger",
        repo_root=repo,
        db_path=":memory:",
        source_types=["brief"],
    )
    assert len(brief_hits) == 1
    assert brief_hits[0].source_type == "brief"

    # W3: Standalone punctuation tokens ("PLA + PETG-CF") must NOT cause 0 hits
    plus_hits = search_memory("PLA + PETG-CF", repo_root=repo, db_path=":memory:")
    assert len(plus_hits) >= 1

    # W3: BM25 weights title (2.0) higher than body (1.0) on aligned column indices
    (repo / "workshop" / "z_title_hit.md").write_text(
        "# ZorbFlux Calibration Guide\nGeneral P2S notes.\n", encoding="utf-8"
    )
    (repo / "workshop" / "a_body_hit.md").write_text(
        "# General Workshop Notes\nMentions zorbflux once inside the paragraph body.\n",
        encoding="utf-8",
    )
    ranked = search_memory("ZorbFlux", repo_root=repo, db_path=":memory:")
    assert len(ranked) == 2
    assert ranked[0].path.endswith("z_title_hit.md")
    assert ranked[0].bm25_score < ranked[1].bm25_score

    # Empty/punctuation-only query returns empty safely
    assert search_memory("   ---   ", repo_root=repo, db_path=":memory:") == []


def test_retro_harvest_proposes_calibration_and_ace_patches_readonly(tmp_path: Path) -> None:
    repo = _setup_workspace(tmp_path)
    cal_before = (repo / "workshop" / "printer-calibration.json").read_text(encoding="utf-8")
    prof_before = (repo / "workshop" / "printer-profile.md").read_text(encoding="utf-8")

    proj_dir = create_project(
        slug="usb-dock",
        goal="Snug USB-C hub cradle",
        repo_root=repo,
        date_str="2026-12-09",
    )
    v1 = next_iteration(proj_dir, summary="First prototype", repo_root=repo)

    # Write a FAIL review on v001 with overhang_droop
    review = CriticReviewRecord(
        iteration="v001",
        verdict=ReviewVerdict.FAIL,
        summary="Bridge edge drooped slightly on underside.",
        defect_classes=["overhang_droop"],
    )
    (v1 / IterationFiles.REVIEW_JSON).write_text(review.model_dump_json(indent=2), encoding="utf-8")

    # Write physical postmortem record with too_tight snug measurement & novel defect
    pm_dir = proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.POSTMORTEM_DIR
    pm_dir.mkdir(parents=True)
    pm = PrintPostmortemRecord(
        print_id="p001",
        iteration="v001",
        material_id=MaterialId.PLA_BASIC,
        outcome="partial",
        defects=["warping", "seam_zits"],
        measurements=[
            PostmortemMeasurement(
                feature="usb_c_slot_width",
                expected_mm=12.40,
                measured_mm=12.24,
                fit_class=FitClass.SNUG,
                fit_result="too_tight",
            )
        ],
        notes="Corner lifted slightly and USB-C plug required strong force.",
    )
    (pm_dir / "postmortem.json").write_text(pm.model_dump_json(indent=2), encoding="utf-8")

    packet = harvest_retro(proj_dir, repo_root=repo, verified_date="2026-12-10")
    assert packet.postmortems_analyzed == 1
    assert packet.review_verdict_counts == {"FAIL": 1}
    assert packet.recurring_defects["overhang_droop"] == 1
    assert packet.recurring_defects["warping"] == 1
    assert packet.recurring_defects["fit_too_tight"] == 1

    # Should propose increasing pla_basic snug clearance above 0.18 mm
    assert len(packet.calibration_proposals) == 1
    patch = packet.calibration_proposals[0]
    assert patch.field_path == "materials.pla_basic.clearances.snug_mm"
    assert patch.proposed_value_mm > patch.current_value_mm
    assert "xy_hole_compensation_mm=0.0" in patch.rationale

    # Should propose ACE BUMP_HELPFUL on CAL-04, CAL-05, CAL-08 and ADD for seam_zits
    rule_ids = {p.rule_id for p in packet.ace_proposals if p.rule_id is not None}
    assert {"CAL-04", "CAL-05", "CAL-08"}.issubset(rule_ids)
    assert any(p.action == "ADD" and "seam_zits" in p.title for p in packet.ace_proposals)
    assert all(p.verified_date == "2026-12-10" for p in packet.ace_proposals)

    # Read-only guarantee: workshop/ files MUST remain untouched
    cal_after = (repo / "workshop" / "printer-calibration.json").read_text(encoding="utf-8")
    prof_after = (repo / "workshop" / "printer-profile.md").read_text(encoding="utf-8")
    assert cal_after == cal_before
    assert prof_after == prof_before


# ---------------------------------------------------------------------------
# CLI Smoke & Exit-Code Tests
# ---------------------------------------------------------------------------
def test_cli_project_memory_and_check_lock_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _setup_workspace(tmp_path)

    # Create project via CLI
    rc = cli_main(
        [
            "--repo-root",
            str(repo),
            "project",
            "create",
            "cli-bracket",
            "--goal",
            "Test CLI project lifecycle",
            "--date",
            "2026-12-09",
            "--json",
        ]
    )
    assert rc == 0
    created_out = json.loads(capsys.readouterr().out)
    proj_dir = Path(created_out["project_dir"])
    assert proj_dir.is_dir()

    # List & status
    assert cli_main(["--repo-root", str(repo), "project", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 1 and listed[0]["slug"] == "cli-bracket"

    assert cli_main(["--repo-root", str(repo), "project", "status", "2026-12-09-cli-bracket"]) == 0
    assert "2026-12-09-cli-bracket" in capsys.readouterr().out

    # Allocate & lock v001 via CLI
    assert (
        cli_main(["--repo-root", str(repo), "project", "next-iteration", "2026-12-09-cli-bracket"])
        == 0
    )
    capsys.readouterr()
    assert (
        cli_main(["--repo-root", str(repo), "project", "lock", "2026-12-09-cli-bracket", "v001"])
        == 0
    )
    capsys.readouterr()

    # check-lock returns exit code 2 (non-zero) for LOCKED iteration, 0 for unlocked path
    locked_target = proj_dir / "iterations" / "v001" / "model.py"
    rc_locked = cli_main(["check-lock", str(locked_target), "--json"])
    assert rc_locked == 2
    check_payload = json.loads(capsys.readouterr().out)
    assert check_payload["allowed"] is False and check_payload["locked"] is True

    unlocked_target = proj_dir / "iterations" / "v002" / "model.py"
    rc_unlocked = cli_main(["check-lock", str(unlocked_target)])
    assert rc_unlocked == 0
    capsys.readouterr()

    # Memory compile + verify + search
    (proj_dir / ProjectFiles.DESIGN_LOG).write_text(
        "## [DL-01] Matte finish\n- Keep front face smooth.\n", encoding="utf-8"
    )
    assert cli_main(["--repo-root", str(repo), "memory", "compile", str(proj_dir), "--verify"]) == 2
    capsys.readouterr()
    assert cli_main(["--repo-root", str(repo), "memory", "compile", str(proj_dir)]) == 0
    capsys.readouterr()
    assert cli_main(["--repo-root", str(repo), "memory", "compile", str(proj_dir), "--verify"]) == 0
    capsys.readouterr()
    assert cli_main(["--repo-root", str(repo), "memory", "search", "Gyroid", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert len(hits) >= 1

    # Confirm CLI has NO --force-unlock flag
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["project", "lock", "--force-unlock", str(proj_dir), "v001"])
    assert exc_info.value.code == 2
