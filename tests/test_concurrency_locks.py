"""Concurrency, lock-immutability, FTS5 Porter stemming, and LAN adapter stress tests."""

from __future__ import annotations

import contextlib
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import paho.mqtt.client as mqtt
import pytest

from harness.config import STAGED_AMS_DRY_FILENAME, IterationFiles, ProjectFiles
from harness.contracts import (
    PrintChecklistAck,
    PrinterRunState,
    ProjectPhase,
    ReviewVerdict,
    StagedAmsDryTicket,
    StagedPrintTicket,
)
from harness.io_atomic import flock_directory
from harness.mcp import tools_printer, tools_project, tools_studio_app
from harness.mcp.runtime import update_iteration_ref
from harness.mcp_server import create_mcp_server
from harness.memory import compile_design_log, search_memory, verify_design_active_sync
from harness.printer.keychain import InMemoryCredentialStore, PrinterCredentials
from harness.printer.lan_adapter import BambuP2SLanAdapter
from harness.printer.mock_adapter import MockP2SAdapter
from harness.project import (
    ProjectError,
    create_project,
    load_project_state,
    lock_iteration,
    next_iteration,
    read_decisions,
    save_project_state,
    sha256_file,
)
from harness.selection import view_revision
from harness.studio_state import read_feedback_pins
from tests.factories import (
    full_checklist_ack_dict,
    log_valid_pass_review,
    setup_isolated_workspace,
    setup_staged_print_project,
    write_dummy_studio_html,
)


def test_flock_directory_mutual_exclusion_and_exception_release(tmp_path: Path) -> None:
    lock_dir = tmp_path / "lock_target"
    lock_dir.mkdir()

    # Exception inside flock_directory must release lock cleanly
    with pytest.raises(RuntimeError, match="boom"), flock_directory(lock_dir):
        raise RuntimeError("boom")

    active_inside = 0
    max_concurrent = 0
    guard = threading.Lock()

    def _worker() -> None:
        nonlocal active_inside, max_concurrent
        with flock_directory(lock_dir):
            with guard:
                active_inside += 1
                max_concurrent = max(max_concurrent, active_inside)
            time.sleep(0.015)
            with guard:
                active_inside -= 1

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_worker) for _ in range(12)]
        for fut in futs:
            fut.result()

    assert max_concurrent == 1
    assert active_inside == 0


def test_locked_iteration_fields_immutable_under_state_updates_and_concurrency(
    tmp_path: Path,
) -> None:
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="lock-immut", goal="Lock immutability", repo_root=repo, date_str="2026-12-09"
    )
    v1 = next_iteration(proj_dir, summary="Initial", repo_root=repo)
    (v1 / IterationFiles.MODEL_PY).write_text("# v1\n", encoding="utf-8")
    lock_iteration(proj_dir, "v001", reason="Freeze")

    # Mutating model_sha256, qa_geometry_ok, qa_slice_ok, review_verdict, or summary MUST fail!
    for field_update in (
        {"model_sha256": "a" * 64},
        {"qa_geometry_ok": True},
        {"qa_slice_ok": False},
        {"review_verdict": ReviewVerdict.PASS},
        {"summary": "Tampered"},
    ):
        with pytest.raises(ProjectError, match="Cannot modify locked iteration"):
            update_iteration_ref(proj_dir, "v001", field_update)

    # Tampering LockedItem reason/locked_by also rejected
    st = load_project_state(proj_dir)
    tampered_lock = st.locked[0].model_copy(update={"reason": "Edited reason"})
    with pytest.raises(ProjectError, match="Cannot modify existing lock metadata"):
        save_project_state(proj_dir, st.model_copy(update={"locked": [tampered_lock]}))

    # Concurrent lock_iteration vs update_iteration_ref on v002: once locked, no further edits land
    v2 = next_iteration(proj_dir, summary="Race target", repo_root=repo)
    (v2 / IterationFiles.MODEL_PY).write_text("# v2\n", encoding="utf-8")

    barrier = threading.Barrier(4)
    results: list[str] = []

    def _locker() -> None:
        barrier.wait()
        lock_iteration(proj_dir, "v002", reason="Concurrent freeze")
        results.append("locked")

    def _updater(idx: int) -> None:
        barrier.wait()
        try:
            update_iteration_ref(proj_dir, "v002", {"summary": f"update-{idx}"})
            results.append("updated")
        except ProjectError:
            results.append("blocked")

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_locker), *(pool.submit(_updater, i) for i in range(3))]
        for f in futs:
            f.result()

    assert "locked" in results
    final_v2 = next(r for r in load_project_state(proj_dir).iterations if r.version == "v002")
    assert final_v2.is_locked is True
    # Subsequent update after race MUST always fail
    with pytest.raises(ProjectError, match="Cannot modify locked iteration"):
        update_iteration_ref(proj_dir, "v002", {"qa_geometry_ok": True})


def test_concurrent_print_double_start_and_stage_phase_race(tmp_path: Path) -> None:
    repo = setup_isolated_workspace(tmp_path)
    html = write_dummy_studio_html(repo / "studio" / "dist" / "index.html")
    adapter = MockP2SAdapter()

    with create_mcp_server(repo_root=repo, adapter=adapter, studio_html_path=html) as srv:
        pid, proj_dir, iter_dir = setup_staged_print_project(repo)
        log_valid_pass_review(proj_dir, iter_dir)
        st = tools_printer.handle_stage_print_job(srv, pid, "v001")
        assert not st.isError and st.structuredContent is not None
        print_id = st.structuredContent["ticket"]["ticket_id"]
        ticket = st.structuredContent["ticket"]

        # 4 concurrent double-click app_start_print + 2 concurrent stage_print_job calls
        barrier = threading.Barrier(6)

        def _start() -> bool:
            barrier.wait()
            res = tools_printer.handle_app_start_print(
                srv, pid, print_id, full_checklist_ack_dict(),
                iteration=ticket["iteration"], view_id=ticket["view_id"],
                view_revision=ticket["view_revision"], plate_sha256=ticket["plate_sha256"],
            )
            return bool(
                res.structuredContent
                and res.structuredContent.get("submission_status") == "simulated"
            )

        def _stage() -> None:
            barrier.wait()
            tools_printer.handle_stage_print_job(srv, pid, "v001")

        with ThreadPoolExecutor(max_workers=6) as pool:
            start_futs = [pool.submit(_start) for _ in range(4)]
            stage_futs = [pool.submit(_stage) for _ in range(2)]
            started_flags = [f.result() for f in start_futs]
            for f in stage_futs:
                f.result()

        # Exactly one call was delivered to the mock.
        assert sum(1 for flag in started_flags if flag) == 1
        start_cmds = [c for c in adapter.command_log if c["action"] == "start_print"]
        assert len(start_cmds) == 1
        assert load_project_state(proj_dir).phase is ProjectPhase.PREFLIGHT


def test_concurrent_ams_dry_staging_start_and_cross_project_isolation(tmp_path: Path) -> None:
    repo = setup_isolated_workspace(tmp_path)
    html = write_dummy_studio_html(repo / "studio" / "dist" / "index.html")
    adapter = MockP2SAdapter()

    with create_mcp_server(repo_root=repo, adapter=adapter, studio_html_path=html) as srv:
        proj_a = create_project(slug="conc-a", goal="A", repo_root=repo, date_str="2026-12-09")
        proj_b = create_project(slug="conc-b", goal="B", repo_root=repo, date_str="2026-12-09")

        # Pre-stage Project A at 65 C / 8 h
        tools_printer.handle_stage_ams_dry(
            srv, target_material="petg_cf", temp_c=65.0, duration_h=8.0, project_id=proj_a.name
        )

        # Concurrently stage/start 45 C dry on Project B across threads
        def _worker_b(i: int) -> None:
            staged = tools_printer.handle_stage_ams_dry(
                srv,
                target_material="pla_basic",
                temp_c=45.0,
                duration_h=4.0,
                project_id=proj_b.name,
            )
            assert staged.structuredContent is not None
            tools_printer.handle_app_start_ams_drying(
                srv, temp_c=45.0, duration_h=4.0, project_id=proj_b.name,
                ticket_id=staged.structuredContent["ticket"]["ticket_id"],
            )
            _ = i

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(_worker_b, range(8)))

        # Project A ticket on disk and in memory must remain untouched ("staged", 65 C)
        disk_a = StagedAmsDryTicket.model_validate_json(
            (proj_a / ProjectFiles.PRINTS_DIR / STAGED_AMS_DRY_FILENAME).read_text(encoding="utf-8")
        )
        assert disk_a.status == "staged" and disk_a.temp_c == 65.0
        mem_a = srv.get_staged_ams_dry(proj_a.name)
        assert mem_a is not None and mem_a.status == "staged" and mem_a.temp_c == 65.0

        # Project B disk and memory must agree and be valid JSON
        disk_b = StagedAmsDryTicket.model_validate_json(
            (proj_b / ProjectFiles.PRINTS_DIR / STAGED_AMS_DRY_FILENAME).read_text(encoding="utf-8")
        )
        assert disk_b.project_id == proj_b.name and disk_b.temp_c == 45.0


def test_concurrent_decisions_pins_design_compile_and_concept_select(tmp_path: Path) -> None:
    repo = setup_isolated_workspace(tmp_path)
    html = write_dummy_studio_html(repo / "studio" / "dist" / "index.html")

    with create_mcp_server(repo_root=repo, adapter=MockP2SAdapter(), studio_html_path=html) as srv:
        proj_dir = create_project(
            slug="conc-meta", goal="Concurrent meta", repo_root=repo, date_str="2026-12-09"
        )
        iteration = next_iteration(proj_dir, summary="v1", repo_root=repo)
        for plate in ("a", "b"):
            directory = iteration / "plates" / plate
            directory.mkdir(parents=True)
            (directory / "preview.glb").write_bytes(plate.encode())

        # Concurrent log_decision auto-numbering (D-001..D-008) & feedback pin numbering (1..8)
        with ThreadPoolExecutor(max_workers=4) as pool:
            dec_futs = [
                pool.submit(
                    tools_project.handle_log_decision,
                    srv,
                    proj_dir.name,
                    f"Decision {i}",
                    "Concurrent rationale",
                )
                for i in range(8)
            ]
            pin_futs = [
                pool.submit(
                    tools_studio_app.handle_app_save_feedback_pin,
                    srv,
                    proj_dir.name,
                    "v001",
                    {
                        "pin_number": 1,
                        "view_id": ("plate:a", "plate:b")[i % 2],
                        "view_revision": view_revision(iteration, ("plate:a", "plate:b")[i % 2]),
                        "cad_mm": [float(i), 0.0, 1.0],
                        "normal_cad": [0.0, 0.0, 1.0],
                        "comment": f"Pin {i}",
                    },
                )
                for i in range(8)
            ]
            for f in (*dec_futs, *pin_futs):
                assert not f.result().isError

        decisions = read_decisions(proj_dir)
        assert len(decisions) == 8
        assert sorted(d.id for d in decisions) == [f"D-{i:03d}" for i in range(1, 9)]

        pins = read_feedback_pins(proj_dir, "v001")
        assert len(pins) == 8
        assert sorted(p["pin_number"] for p in pins) == list(range(1, 9))
        assert {p["view_id"] for p in pins} == {"plate:a", "plate:b"}
        assert all(p["view_revision"] == view_revision(iteration, p["view_id"]) for p in pins)

        # Concurrent compile_design_log & app_select_concept stay in sync
        (proj_dir / ProjectFiles.DESIGN_LOG).write_text(
            "## [DL-01] Lock walls\nCategory: Constraint\n- 1.6 mm walls.\n",
            encoding="utf-8",
        )
        with ThreadPoolExecutor(max_workers=4) as pool:
            comp_futs = [pool.submit(compile_design_log, proj_dir) for _ in range(4)]
            sel_futs = [
                pool.submit(
                    tools_studio_app.handle_app_select_concept,
                    srv,
                    proj_dir.name,
                    f"concept_{i}",
                )
                for i in range(4)
            ]
            for cf in comp_futs:
                cf.result()
            for sf in sel_futs:
                assert not sf.result().isError

        in_sync, _ = verify_design_active_sync(proj_dir)
        assert in_sync is True
        sel_json = (
            proj_dir / ProjectFiles.CONCEPTS_DIR / ProjectFiles.CONCEPT_SELECTION
        ).read_text(encoding="utf-8")
        final_state = load_project_state(proj_dir)
        assert final_state.selected_concept_id is not None
        assert final_state.selected_concept_id in sel_json


def test_lan_adapter_actuation_lock_serializes_print_and_drying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50", serial="01P00A000000001", access_code="12345678"
            )
        }
    )
    adapter = BambuP2SLanAdapter(store, has_external_24v_adapter=False)
    adapter.ingest_mqtt_message(
        {
            "print": {
                "gcode_state": "IDLE",
                "nozzle_diameter": 0.4,
                "plate_type": "textured_pei",
                "ams": {"ams": [{"id": "0", "tray": [{"id": "0", "tray_type": "PLA"}]}]},
            }
        }
    )

    published: list[str] = []

    class _FakeInfo:
        rc = mqtt.MQTT_ERR_SUCCESS

        def wait_for_publish(self, timeout: float | None = None) -> None:
            _ = timeout

        def is_published(self) -> bool:
            return True

    class _FakeClient:
        def publish(self, _topic: str, payload: str) -> _FakeInfo:
            time.sleep(0.02)
            published.append(payload)
            return _FakeInfo()

        def disconnect(self) -> None:
            return None

        def loop_stop(self) -> None:
            return None

    adapter._client = _FakeClient()  # type: ignore[assignment]
    monkeypatch.setattr(adapter, "_upload_plate_bytes", lambda _d, name: f"ftp:///cache/{name}")

    plate = tmp_path / "plate.gcode.3mf"
    plate.write_bytes(b"PK\x03\x04lan-race-plate")
    sha = sha256_file(plate)
    ticket = StagedPrintTicket(
        ticket_id="p001",
        project_id="2026-12-09-lan",
        iteration="v001",
        plate_rel_path="iterations/v001/plate.gcode.3mf",
        plate_sha256=sha,
        model_sha256=sha,
        required_ams_slots=[1],
        tier1_qa_ok=True,
        tier2_slice_ok=True,
        tier3_review_verdict=ReviewVerdict.PASS,
        air_quality_advisory="PLA Basic in 15 m² study.",
    )
    ack = PrintChecklistAck(
        bed_clear_confirmed=True,
        plate_clean_and_correct=True,
        material_and_ventilation_ok=True,
        nozzle_and_preview_verified=True,
    )

    # A pending submission prevents replay without inventing a device state.
    barrier = threading.Barrier(2)

    def _run_print() -> bool:
        barrier.wait()
        return adapter.start_print(ticket, plate, ack).allowed

    with ThreadPoolExecutor(max_workers=2) as pool:
        p1, p2 = [pool.submit(_run_print) for _ in range(2)]
        outcomes = [p1.result(), p2.result()]

    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 1
    assert adapter.get_telemetry().state is PrinterRunState.IDLE

    # Until fresh telemetry arrives IDLE cannot authorize another action.
    dry_res = adapter.start_ams_drying(temp_c=45.0, duration_h=4.0)
    assert dry_res.allowed is False
    assert any("24V/4A" in r for r in dry_res.reasons)

    # Simultaneous start_print + start_ams_drying race on a fresh IDLE adapter:
    # Both actions use the same lock.
    adapter2 = BambuP2SLanAdapter(store, has_external_24v_adapter=False)
    adapter2.ingest_mqtt_message(
        {
            "print": {
                "gcode_state": "IDLE",
                "nozzle_diameter": 0.4,
                "plate_type": "textured_pei",
                "ams": {"ams": [{"id": "0", "tray": [{"id": "0", "tray_type": "PLA"}]}]},
            }
        }
    )
    order: list[str] = []

    class _SlowClient(_FakeClient):
        def publish(self, _topic: str, payload: str) -> _FakeInfo:
            order.append("start")
            time.sleep(0.02)
            order.append("end")
            return super().publish(_topic, payload)

    adapter2._client = _SlowClient()  # type: ignore[assignment]
    monkeypatch.setattr(adapter2, "_upload_plate_bytes", lambda _d, name: f"ftp:///cache/{name}")

    race_barrier = threading.Barrier(2)

    def _r_print() -> bool:
        race_barrier.wait()
        return adapter2.start_print(ticket, plate, ack).allowed

    def _r_dry() -> bool:
        race_barrier.wait()
        return adapter2.start_ams_drying(temp_c=45.0, duration_h=4.0).allowed

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_p = pool.submit(_r_print)
        f_d = pool.submit(_r_dry)
        _ = (f_p.result(), f_d.result())

    # No overlapping publish calls occurred inside _actuation_lock!
    for idx in range(0, len(order), 2):
        assert order[idx : idx + 2] == ["start", "end"]

    # Concurrent disconnect() + _publish() never raises AttributeError on None client
    for _ in range(10):
        adapter2.ingest_mqtt_message({"print": {"gcode_state": "RUNNING"}})
        adapter2._client = _FakeClient()  # type: ignore[assignment]
        pub_barrier = threading.Barrier(2)

        def _disc(bar: threading.Barrier = pub_barrier) -> None:
            bar.wait()
            adapter2.disconnect()

        def _pub(bar: threading.Barrier = pub_barrier) -> None:
            bar.wait()
            with contextlib.suppress(RuntimeError):
                adapter2.pause_print()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_disc)
            f2 = pool.submit(_pub)
            f1.result()
            f2.result()


def test_geometry_qa_toctou_lock_race_refuses_writing_locked_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from harness.contracts import GeometryQAReport
    from harness.mcp import tools_cad_qa

    repo = setup_isolated_workspace(tmp_path)
    html = write_dummy_studio_html(repo / "studio" / "dist" / "index.html")

    with create_mcp_server(repo_root=repo, adapter=MockP2SAdapter(), studio_html_path=html) as srv:
        proj_dir = create_project(
            slug="qa-lock-race", goal="QA lock TOCTOU", repo_root=repo, date_str="2026-12-09"
        )
        v1 = next_iteration(proj_dir, summary="v1", repo_root=repo)
        model_path = v1 / IterationFiles.MODEL_3MF
        model_path.write_bytes(b"PK\x03\x04fake-3mf")
        model_sha = sha256_file(model_path)

        # Simulate another thread locking v001 while Tier 1 geometry QA is computing!
        def _fake_geom_qa(
            _m_path: Path,
            *,
            footprint_out_path: Path | None = None,
            **_kw: Any,
        ) -> GeometryQAReport:
            if footprint_out_path is not None:
                footprint_out_path.write_bytes(b"fake-footprint")
            lock_iteration(proj_dir, "v001", reason="Locked mid-QA")
            return GeometryQAReport(
                ok=True,
                status="pass",
                model_path=str(model_path),
                model_sha256=model_sha,
                bbox_mm=(20.0, 20.0, 10.0),
                footprint_image_path=str(footprint_out_path) if footprint_out_path else None,
            )

        monkeypatch.setattr(tools_cad_qa, "run_tier1_geometry_qa", _fake_geom_qa)
        res = tools_cad_qa.handle_run_geometry_qa(srv, proj_dir.name, "v001")
        assert res.isError and res.structuredContent is not None
        assert res.structuredContent["error"] == "geometry_qa_blocked"
        # Neither qa-geometry.json nor sheet4_footprint.png may be written into locked v001!
        assert not (v1 / IterationFiles.QA_GEOMETRY).exists()
        assert not (v1 / IterationFiles.RENDERS_DIR / IterationFiles.SHEET4_FOOTPRINT).exists()


def test_fts5_porter_stemming_matches_singular_clearance_and_upgrades_legacy_db(
    tmp_path: Path,
) -> None:
    repo = setup_isolated_workspace(tmp_path)
    db_file = tmp_path / "legacy_fts.sqlite"

    # Pre-create a legacy unicode61 FTS5 table on disk to verify automatic upgrade
    conn = sqlite3.connect(db_file)
    conn.execute(
        """
        CREATE VIRTUAL TABLE docs_fts USING fts5(
            doc_id UNINDEXED, source_type UNINDEXED, project_id UNINDEXED,
            path UNINDEXED, title, body, tokenize = 'unicode61'
        )
        """
    )
    conn.commit()
    conn.close()

    # Searching singular "clearance" must now match "clearances" in workshop/printer-profile.md!
    hits = search_memory("clearance", repo_root=repo, db_path=db_file)
    assert len(hits) >= 1
    assert any(h.source_type == "workshop" for h in hits)
