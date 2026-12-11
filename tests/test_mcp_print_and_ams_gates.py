"""Wire-level MCP physical safety gate tests (app_start_print & app_start_ams_drying)."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.config import IterationFiles
from harness.contracts import PrinterRunState
from harness.mcp_server import create_mcp_server
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import create_project, read_ledger, sha256_file
from harness.selection import view_revision
from tests.factories import full_checklist_ack_dict, mcp_session, setup_staged_print_project


async def test_app_start_print_blocks_tampered_sha256_and_allows_verified(
    tmp_path: Path,
    dummy_studio_html: Path,
) -> None:
    pid, proj_dir, iter_dir = setup_staged_print_project(tmp_path)
    adapter = MockP2SAdapter()

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=MockP2SAdapter(),
        server_role="critic",
        studio_html_path=dummy_studio_html,
    ) as server:
        async with mcp_session(server) as session:
            # First log a valid Tier 3 PASS critic review via MCP (fail-closed)
            renders_dir = iter_dir / IterationFiles.RENDERS_DIR
            evidence = {
                "view_revision": view_revision(iter_dir, "default"),
                "model_sha256": sha256_file(iter_dir / IterationFiles.MODEL_3MF),
                "qa_geometry_sha256": sha256_file(iter_dir / IterationFiles.QA_GEOMETRY),
                "qa_slice_sha256": sha256_file(iter_dir / IterationFiles.QA_SLICE),
                "plate_sha256": sha256_file(iter_dir / IterationFiles.PLATE_GCODE_3MF),
                "render_sha256": {
                    p.name: sha256_file(p) for p in sorted(renders_dir.glob("sheet*.png"))
                },
            }
            # Adversarial: bogus hash in log_critic_review MUST be blocked
            bad_rev = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "PASS",
                    "summary": "Tampered evidence test",
                    "evidence": {**evidence, "model_sha256": "0" * 64},
                },
            )
            assert bad_rev.isError

            good_rev = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "PASS",
                    "summary": "All 4 diagnostic sheets verified clean",
                    "blind_read_description": (
                        "PLA Basic P2S calibration coupon resting flat on the textured PEI build "
                        "plate with clean bores, uniform walls, and crisp top geometry."
                    ),
                    "vqa_checks": [
                        {
                            "question": "Are all 4 sheets free of overhangs and thin-wall defects?",
                            "expected": "0 hard-fail findings and clean bed contact",
                            "observed": "Verified clean across sheets 1-4.",
                            "status": "PASS",
                        }
                    ],
                    "evidence": evidence,
                },
            )
            assert not good_rev.isError

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
    ) as server:
        async with mcp_session(server) as session:
            # Stage print job (stage-only, printer must stay IDLE)
            staged_res = await session.call_tool(
                "stage_print_job",
                {"project_id": pid, "iteration": "v001"},
            )
            assert not staged_res.isError
            assert staged_res.structuredContent is not None
            print_id = staged_res.structuredContent["ticket"]["ticket_id"]
            selection = {
                key: staged_res.structuredContent["ticket"][key]
                for key in ("iteration", "view_id", "view_revision", "plate_sha256")
            }
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            full_ack = full_checklist_ack_dict()
            old_client = await session.call_tool(
                "app_start_print",
                {"project_id": pid, "print_id": print_id, "checklist_ack": full_ack},
            )
            assert old_client.isError
            for change in (
                {"iteration": "v011"},
                {"view_id": "assembly"},
                {"view_id": "plate:plate_b"},
                {"view_revision": "a" * 64},
                {"plate_sha256": "0" * 64},
            ):
                mismatch = await session.call_tool(
                    "app_start_print",
                    {
                        "project_id": pid,
                        "print_id": print_id,
                        "checklist_ack": full_ack,
                        **selection,
                        **change,
                    },
                )
                assert mismatch.isError and mismatch.structuredContent
                assert mismatch.structuredContent["error"] == "ticket_mismatch"
            assert not any(c["action"].startswith("start_print") for c in adapter.command_log)

            # Adversarial A: incomplete checklist blocked
            inc_res = await session.call_tool(
                "app_start_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    **selection,
                    "checklist_ack": {**full_ack, "bed_clear_confirmed": False},
                },
            )
            assert inc_res.isError
            assert inc_res.structuredContent is not None
            assert inc_res.structuredContent["allowed"] is False
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            # Adversarial B: brief #22 alias checklist with confirmed_by_human=False blocked
            alias_bad = await session.call_tool(
                "app_start_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    **selection,
                    "checklist_ack": {
                        "bed_clear_confirmed": True,
                        "plate_verified": True,
                        "nozzle_verified": True,
                        "ventilation_noted": True,
                        "confirmed_by_human": False,
                    },
                },
            )
            assert alias_bad.isError
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            # Adversarial C: stage_print_job auto-locked v001 read-only; even if an external
            # process chmods +w and tampers 1 byte of plate.gcode.3mf, SHA-256 MUST hard-block!
            plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
            original_bytes = plate_path.read_bytes()
            tampered_bytes = bytearray(original_bytes)
            tampered_bytes[-1] ^= 0x01
            plate_path.chmod(0o644)
            plate_path.write_bytes(bytes(tampered_bytes))

            tamper_res = await session.call_tool(
                "app_start_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    **selection,
                    "checklist_ack": full_ack,
                },
            )
            assert tamper_res.isError
            assert tamper_res.structuredContent is not None
            assert tamper_res.structuredContent["allowed"] is False
            assert any("SHA-256" in r for r in tamper_res.structuredContent["reasons"])
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            # Restore untampered plate -> verified human print start succeeds!
            plate_path.write_bytes(original_bytes)
            plate_path.chmod(0o444)
            start_res = await session.call_tool(
                "app_start_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    **selection,
                    "checklist_ack": full_ack,
                },
            )
            assert not start_res.isError
            assert start_res.structuredContent is not None
            assert start_res.structuredContent["allowed"] is True
            assert start_res.structuredContent["started"] is False
            assert start_res.structuredContent["submission_status"] == "simulated"
            for key, value in selection.items():
                assert start_res.structuredContent[key] == value
            assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            # Mock execution must not be logged as a physical start.
            events = [entry.event_type for entry in read_ledger(proj_dir)]
            assert "print_blocked" in events
            assert "print_submission" in events and "print_started" not in events

            # Pause active print via human-only app_pause_print (UI session token verified)
            pause_res = await session.call_tool(
                "app_pause_print", {"project_id": pid, "reason": "Human pause via 3D Studio"}
            )
            assert not pause_res.isError
            assert pause_res.structuredContent is not None
            assert pause_res.structuredContent["paused"] is True
            assert adapter.get_telemetry().state is PrinterRunState.PAUSE


async def test_app_start_ams_drying_hard_blocks_pla_and_allows_verified_petg_cf(
    tmp_path: Path,
    dummy_studio_html: Path,
) -> None:
    proj_dir = create_project(
        slug="ams-dry-test",
        goal="Verify >48 C AMS 2 Pro PLA-melt hardware interlock",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    adapter = MockP2SAdapter()  # Default: slots 1-3 PLA Basic + slot 4 PETG-CF, no 24V adapter

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
    ) as server:
        async with mcp_session(server) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
            for name in ("stage_ams_dry", "app_start_ams_drying"):
                fields = tools[name].inputSchema["properties"]
                assert fields["temp_c"]["maximum"] == 65.0
                assert fields["duration_h"]["minimum"] == 1
                assert fields["temp_c"]["multipleOf"] == fields["duration_h"]["multipleOf"] == 1
            assert "ticket_id" in tools["app_start_ams_drying"].inputSchema["required"]
            for temperature, duration in ((65.01, 8), (85, 8), (45.5, 6), (45, 0.5), (45, 6.5)):
                over_limit = await session.call_tool(
                    "stage_ams_dry",
                    {"target_material": "petg_cf", "temp_c": temperature, "duration_h": duration},
                )
                assert over_limit.isError
                bad_start = await session.call_tool(
                    "app_start_ams_drying",
                    {"ticket_id": "test", "temp_c": temperature, "duration_h": duration},
                )
                assert bad_start.isError

            # Stage 65 C PETG-CF drying ticket (stage-only)
            stage_res = await session.call_tool(
                "stage_ams_dry",
                {
                    "target_material": "petg_cf",
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "project_id": proj_dir.name,
                },
            )
            assert not stage_res.isError
            assert stage_res.structuredContent is not None
            assert stage_res.structuredContent["ticket"]["requires_pla_removal"] is True
            dry_id = stage_res.structuredContent["ticket"]["ticket_id"]

            # Adversarial 1: 65 C while PLA Basic is still loaded in slots 1-3 -> HARD BLOCK
            blk1 = await session.call_tool(
                "app_start_ams_drying",
                {
                    "ticket_id": dry_id,
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "human_pla_removed_confirmed": True,
                    "project_id": proj_dir.name,
                },
            )
            assert blk1.isError
            assert blk1.structuredContent is not None
            assert blk1.structuredContent["allowed"] is False
            assert any("PLA" in r for r in blk1.structuredContent["reasons"])

            # Adversarial 2: PLA physically removed, but human_pla_removed_confirmed=False -> BLOCK
            adapter.remove_pla_spools()
            blk2 = await session.call_tool(
                "app_start_ams_drying",
                {
                    "ticket_id": dry_id,
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "human_pla_removed_confirmed": False,
                    "project_id": proj_dir.name,
                },
            )
            assert blk2.isError
            assert blk2.structuredContent is not None
            assert blk2.structuredContent["allowed"] is False
            assert any(
                "human_pla_removed_confirmed" in r for r in blk2.structuredContent["reasons"]
            )

            # Adversarial 3: Printer RUNNING without external 24V adapter -> HARD BLOCK even at 45 C
            adapter.set_state(PrinterRunState.RUNNING)
            low_stage = await session.call_tool(
                "stage_ams_dry",
                {"target_material": "pla_basic", "temp_c": 45.0, "duration_h": 4.0},
            )
            assert low_stage.structuredContent
            blk3 = await session.call_tool(
                "app_start_ams_drying",
                {
                    "ticket_id": low_stage.structuredContent["ticket"]["ticket_id"],
                    "temp_c": 45.0,
                    "duration_h": 4.0,
                    "has_external_24v_adapter": True,  # Spoofed caller flag vs False hardware!
                },
            )
            assert blk3.isError
            assert blk3.structuredContent is not None
            assert blk3.structuredContent["allowed"] is False
            assert any("24V" in r for r in blk3.structuredContent["reasons"])

            # Adversarial 4 (M6): negative ams_id MUST fail closed
            adapter.set_state(PrinterRunState.IDLE)
            blk_neg_ams = await session.call_tool(
                "app_start_ams_drying",
                {
                    "ticket_id": dry_id,
                    "temp_c": 45.0,
                    "duration_h": 2.0,
                    "ams_id": -5,
                    "project_id": proj_dir.name,
                },
            )
            assert blk_neg_ams.isError
            assert blk_neg_ams.structuredContent is not None
            assert blk_neg_ams.structuredContent["allowed"] is False
            assert adapter.get_telemetry().ams_dry_time_remaining_min == 0

            # Happy path: IDLE + PLA removed + human confirmed -> 65 C PETG-CF dry starts!
            ok_dry = await session.call_tool(
                "app_start_ams_drying",
                {
                    "ticket_id": dry_id,
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "human_pla_removed_confirmed": True,
                    "project_id": proj_dir.name,
                },
            )
            assert not ok_dry.isError
            assert ok_dry.structuredContent is not None
            assert ok_dry.structuredContent["allowed"] is True
            assert ok_dry.structuredContent["started"] is False
            assert ok_dry.structuredContent["submission_status"] == "simulated"
            assert ok_dry.structuredContent["ticket_id"] == dry_id
            tel = adapter.get_telemetry()
            assert tel.ams_temp_c == 65.0
            assert tel.ams_dry_time_remaining_min == 480

            events = [e.event_type for e in read_ledger(proj_dir)]
            assert "ams_dry_staged" in events
            assert "ams_dry_blocked" in events
            assert "ams_dry_submission" in events and "ams_dry_started" not in events


def test_ams_dry_interrupted_save_cannot_replay(
    tmp_path: Path, dummy_studio_html: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from harness.mcp import tools_printer

    project = create_project(slug="dry", goal="Dry", repo_root=tmp_path)
    adapter = MockP2SAdapter()
    with create_mcp_server(
        repo_root=tmp_path, adapter=adapter, studio_html_path=dummy_studio_html
    ) as server:
        stage = tools_printer.handle_stage_ams_dry(
            server, "pla_basic", 45.0, 4.0, project_id=project.name
        )
        assert stage.structuredContent
        dry_id = stage.structuredContent["ticket"]["ticket_id"]
        write = tools_printer.atomic_write_text

        def interrupted(path: Path, content: str) -> None:
            if '"simulated"' in content:
                raise OSError("disk full")
            write(path, content)

        monkeypatch.setattr(tools_printer, "atomic_write_text", interrupted)
        for error in ("submission_unrecorded", "ticket_not_staged"):
            result = tools_printer.handle_app_start_ams_drying(
                server, 45.0, 4.0, project_id=project.name, ticket_id=dry_id
            )
            assert result.isError and result.structuredContent
            assert result.structuredContent["error"] == error
        assert sum(c["action"] == "start_ams_drying" for c in adapter.command_log) == 1
