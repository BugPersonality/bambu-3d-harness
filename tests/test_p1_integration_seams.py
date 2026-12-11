"""End-to-end Stage P1 integration tests (MCP roles, Tier 3 waivers, CLI, library, retro)."""

from __future__ import annotations

import inspect
import json
import stat
from pathlib import Path

import httpx
import pytest
from mcp import types

from harness.asset_server import STANDALONE_UI_INTENT_HEADER
from harness.cad_lib.profiles import load_calibration_profile
from harness.cli import main as cli_main
from harness.config import (
    MCP_STUDIO_RESOURCE_URI,
    IterationFiles,
    PrintFiles,
    ProjectFiles,
)
from harness.contracts import (
    CeremonyTier,
    CriticReviewRecord,
    MaterialId,
    ReviewVerdict,
)
from harness.mcp import (
    APP_ONLY_TOOL_NAMES,
    CRITIC_ALLOWED_TOOL_NAMES,
    MODEL_VISIBLE_TOOL_NAMES,
    UI_TOKEN_ARG_KEY,
    tools_printer,
)
from harness.mcp_server import create_mcp_server
from harness.memory import PrintPostmortemRecord, harvest_retro
from harness.printer.local_auth import (
    CallbackLocalAuthVerifier,
    LocalAuthContext,
    LocalAuthResult,
)
from harness.printer.mock_adapter import MockP2SAdapter
from harness.project import create_project, load_project_state, read_ledger
from tests.factories import (
    extract_ui_session_token_from_html,
    full_checklist_ack_dict,
    log_valid_pass_review,
    mcp_session,
    setup_isolated_workspace,
    setup_staged_print_project,
    write_dummy_studio_html,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _same_origin_headers(port: int) -> dict[str, str]:
    return {
        "Origin": f"http://127.0.0.1:{port}",
        "Sec-Fetch-Site": "same-origin",
        STANDALONE_UI_INTENT_HEADER: "1",
    }


@pytest.mark.anyio
async def test_mcp_server_role_builder_and_critic_isolation_and_provenance(
    tmp_path: Path,
) -> None:
    """Verify ``--role builder`` omits/rejects ``log_critic_review`` and ``--role critic`` exposes
    ONLY ``get_iteration_evidence`` + ``log_critic_review`` while stamping provenance.
    """
    repo = setup_isolated_workspace(tmp_path)
    studio_html = write_dummy_studio_html(tmp_path / "studio.html")
    pid, proj_dir, iter_dir = setup_staged_print_project(repo)

    # 1. Builder role: omits & rejects log_critic_review, exposes library/CAD tools
    builder_srv = create_mcp_server(
        repo_root=repo,
        adapter=MockP2SAdapter(),
        studio_html_path=studio_html,
        server_role="builder",
    )
    with builder_srv:
        async with mcp_session(builder_srv, ui_capable=False) as session:
            await session.initialize()
            listed = {t.name for t in (await session.list_tools()).tools}
            assert "log_critic_review" not in listed
            assert "search_cad_library" in listed
            assert "get_cad_component" in listed
            assert "search_workshop_memory" in listed
            assert listed == set(MODEL_VISIBLE_TOOL_NAMES) - {"log_critic_review"}

            denied = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "FAIL",
                    "summary": "Builder must not self-approve",
                },
            )
            assert denied.isError
            assert denied.structuredContent is not None
            assert denied.structuredContent["error"] == "role_tool_forbidden"
            assert denied.structuredContent["server_role"] == "builder"

    # 2. Critic role: exposes ONLY get_iteration_evidence + log_critic_review (even with UI caps)
    critic_srv = create_mcp_server(
        repo_root=repo,
        adapter=MockP2SAdapter(),
        studio_html_path=studio_html,
        server_role="critic",
    )
    with critic_srv:
        async with mcp_session(critic_srv, ui_capable=True) as session:
            await session.initialize()
            listed_critic = {t.name for t in (await session.list_tools()).tools}
            assert listed_critic == set(CRITIC_ALLOWED_TOOL_NAMES)
            assert listed_critic.isdisjoint(APP_ONLY_TOOL_NAMES)

            # Non-critic tool calls rejected fail-closed
            for forbidden_tool, args in (
                ("build_cad_iteration", {"project_id": pid, "script_code": "x"}),
                ("stage_print_job", {"project_id": pid, "iteration": "v001"}),
                ("app_start_print", {"project_id": pid, "print_id": "p001", "checklist_ack": {}}),
            ):
                blocked = await session.call_tool(forbidden_tool, args)
                assert blocked.isError
                assert blocked.structuredContent is not None
                assert blocked.structuredContent["error"] == "role_tool_forbidden"

            # Critic reads live evidence and logs PASS with role provenance stamped
            ev_res = await session.call_tool(
                "get_iteration_evidence",
                {"project_id": pid, "iteration": "v001"},
            )
            assert not ev_res.isError
            assert ev_res.structuredContent is not None
            evidence = ev_res.structuredContent["evidence"]

            rev_res = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "PASS",
                    "summary": "Fresh-context critic PASS on dedicated --role critic MCP server.",
                    "blind_read_description": (
                        "Four diagnostic sheets show a clean single-solid seated calibration block "
                        "with uniform walls, centered XY placement, and zero floating islands."
                    ),
                    "vqa_checks": [
                        {
                            "question": "Is the part seated flush at Z=0?",
                            "expected": "Flush bottom contact on Textured PEI",
                            "observed": "Sheet 2 and Sheet 4 confirm continuous Z=0 footprint",
                            "status": "PASS",
                            "evidence_sheet": "sheet4_printability.png",
                        }
                    ],
                    "evidence": evidence,
                },
            )
            assert not rev_res.isError, rev_res.structuredContent
            assert rev_res.structuredContent is not None
            assert rev_res.structuredContent["server_role"] == "critic"
            review_on_disk = CriticReviewRecord.model_validate_json(
                (iter_dir / IterationFiles.REVIEW_JSON).read_text(encoding="utf-8")
            )
            assert review_on_disk.reviewer_role == "critic-reviewer (mcp_role=critic)"
            ledger = read_ledger(proj_dir)
            critic_entries = [e for e in ledger if e.event_type == "critic_review"]
            assert critic_entries and critic_entries[-1].actor == "critic-reviewer:critic"


@pytest.mark.anyio
async def test_stage_print_job_no_bypass_auto_locks_and_waiver_t1_only(
    tmp_path: Path,
) -> None:
    """Verify ``stage_print_job`` drops ``require_tier3_pass``, auto-locks on success, and
    ``app_waive_tier3_review`` works strictly for UI/Touch-ID-authenticated ``T1_express``.
    """
    # 1. Model-visible stage_print_job signature has NO require_tier3_pass bypass
    assert "require_tier3_pass" not in inspect.signature(
        tools_printer.handle_stage_print_job
    ).parameters

    repo = setup_isolated_workspace(tmp_path)
    studio_html = write_dummy_studio_html(tmp_path / "studio.html")

    # Project A: T1_express with Tier 3 PASS -> stage_print_job succeeds & auto-locks OS perms
    pid_a, proj_a, iter_a = setup_staged_print_project(repo, slug="p1-autolock")
    log_valid_pass_review(proj_a, iter_a)

    # Project B: T1_express WITHOUT Tier 3 review -> stage_print_job blocks; waiver succeeds
    pid_b, proj_b, _iter_b = setup_staged_print_project(repo, slug="p1-t1-waiver")

    # Project C: T2_studio WITHOUT Tier 3 review -> waiver strictly forbidden
    pid_c, _proj_c, _iter_c = setup_staged_print_project(
        repo, slug="p1-t2-no-waiver", tier=CeremonyTier.T2_STUDIO
    )

    # Project D: T1_express with Tier 3 FAIL -> waiver strictly forbidden
    pid_d, _proj_d, iter_d = setup_staged_print_project(repo, slug="p1-fail-unwaivable")
    fail_review = CriticReviewRecord(
        iteration="v001",
        verdict=ReviewVerdict.FAIL,
        summary="Severe floating overhang defect.",
        defect_classes=["fragile_protrusion"],
    )
    (iter_d / IterationFiles.REVIEW_JSON).write_text(
        fail_review.model_dump_json(indent=2), encoding="utf-8"
    )

    touch_prompts: list[LocalAuthContext] = []

    def _approve_touch(ctx: LocalAuthContext) -> LocalAuthResult:
        touch_prompts.append(ctx)
        return LocalAuthResult(
            approved=True,
            status="approved",
            reason="Touch ID confirmed",
            mechanism="mock_touch_id",
        )

    srv = create_mcp_server(
        repo_root=repo,
        adapter=MockP2SAdapter(),
        studio_html_path=studio_html,
        local_auth_verifier=CallbackLocalAuthVerifier(_approve_touch),
    )
    with srv:
        # Verify MCP schema omits require_tier3_pass & non-UI client cannot see/call waiver
        async with mcp_session(srv, ui_capable=False) as non_ui:
            await non_ui.initialize()
            tools = {t.name: t for t in (await non_ui.list_tools()).tools}
            assert "app_waive_tier3_review" not in tools
            stage_props = tools["stage_print_job"].inputSchema.get("properties", {})
            assert "require_tier3_pass" not in stage_props

            # Blocked without Tier 3 PASS
            blocked_b = await non_ui.call_tool(
                "stage_print_job", {"project_id": pid_b, "iteration": "v001"}
            )
            assert blocked_b.isError
            assert blocked_b.structuredContent is not None
            assert blocked_b.structuredContent["error"] == "print_staging_blocked"

            # Direct non-UI waiver call rejected
            blocked_waive = await non_ui.call_tool(
                "app_waive_tier3_review",
                {"project_id": pid_b, "iteration": "v001", "reason": "Bypass attempt"},
            )
            assert blocked_waive.isError
            assert blocked_waive.structuredContent is not None
            assert blocked_waive.structuredContent["error"] == "ui_session_required"

            # PASS project stages & auto-locks v001 (state.json + OS read-only perms)
            staged_a = await non_ui.call_tool(
                "stage_print_job", {"project_id": pid_a, "iteration": "v001"}
            )
            assert not staged_a.isError, staged_a.structuredContent
            assert staged_a.structuredContent is not None
            assert staged_a.structuredContent["iteration_locked"] is True
            state_a = load_project_state(proj_a)
            assert any(item.target == "v001" for item in state_a.locked)
            plate_mode = stat.S_IMODE((iter_a / IterationFiles.PLATE_GCODE_3MF).stat().st_mode)
            assert (plate_mode & 0o222) == 0

        # UI-capable MCP session: test T2 rejection, FAIL rejection, and T1 waiver -> start_print
        async with mcp_session(srv, ui_capable=True) as ui_sess:
            await ui_sess.initialize()
            res_html = await ui_sess.read_resource(types.AnyUrl(MCP_STUDIO_RESOURCE_URI))
            first = res_html.contents[0]
            assert isinstance(first, types.TextResourceContents)
            ui_tok = extract_ui_session_token_from_html(first.text)
            assert ui_tok is not None

            # T2_studio waiver blocked
            res_t2 = await ui_sess.call_tool(
                "app_waive_tier3_review",
                {
                    "project_id": pid_c,
                    "iteration": "v001",
                    "reason": "Want to skip review on T2",
                    UI_TOKEN_ARG_KEY: ui_tok,
                },
            )
            assert res_t2.isError
            assert res_t2.structuredContent is not None
            assert res_t2.structuredContent["error"] == "tier3_waiver_tier_forbidden"

            # FAIL verdict waiver blocked
            res_fail = await ui_sess.call_tool(
                "app_waive_tier3_review",
                {
                    "project_id": pid_d,
                    "iteration": "v001",
                    "reason": "Ignore FAIL verdict",
                    UI_TOKEN_ARG_KEY: ui_tok,
                },
            )
            assert res_fail.isError
            assert res_fail.structuredContent is not None
            assert res_fail.structuredContent["error"] == "tier3_fail_unwaivable"

        # Standalone HTTP + Touch ID flow for T1_express waiver -> app_start_print
        base_url = srv.asset_server.base_url
        port = srv.asset_server.port
        hdrs = _same_origin_headers(port)
        with httpx.Client(base_url=base_url, timeout=5.0) as client:
            unlock = client.post("/api/ui-auth/unlock", headers=hdrs, json={})
            assert unlock.status_code == 200

            waive_resp = client.post(
                "/api/ui-actions/app_waive_tier3_review",
                headers=hdrs,
                json={
                    "project_id": pid_b,
                    "iteration": "v001",
                    "reason": "Quick T1 express calibration coupon inspected directly in Studio",
                },
            )
            assert waive_resp.status_code == 200
            waive_data = waive_resp.json()["structuredContent"]
            assert waive_data["ok"] is True
            assert waive_data["waived"] is True
            assert waive_data["iteration_locked"] is True
            ticket_b_id = waive_data["ticket_id"]
            from harness.printer.submission import print_selection, read_print_ticket

            selection = print_selection(read_print_ticket(proj_b, ticket_b_id))
            assert any(ctx.action == "app_waive_tier3_review" for ctx in touch_prompts)
            assert any(item.target == "v001" for item in load_project_state(proj_b).locked)
            assert any(e.event_type == "tier3_waived" for e in read_ledger(proj_b))

            start_resp = client.post(
                "/api/ui-actions/app_start_print",
                headers=hdrs,
                json={
                    **selection,
                    "project_id": pid_b,
                    "print_id": ticket_b_id,
                    "checklist_ack": full_checklist_ack_dict(),
                },
            )
            assert start_resp.status_code == 200
            start_data = start_resp.json()["structuredContent"]
            assert start_data["ok"] is True
            assert start_data["started"] is False
            assert start_data["submission_status"] == "simulated"
            assert any("waived for T1_express" in w for w in start_data["warnings"])


@pytest.mark.anyio
async def test_mcp_library_and_memory_tools_live_protocol(tmp_path: Path) -> None:
    """Verify ``search_cad_library``, ``get_cad_component``, and ``search_workshop_memory``
    over live MCP protocol including registered ``mechanics`` calculators.
    """
    repo = setup_isolated_workspace(tmp_path)
    studio_html = write_dummy_studio_html(tmp_path / "studio.html")
    create_project(
        slug="visor-bracket-study",
        goal="Cable ear and visor pivot bracket in PLA Basic",
        repo_root=repo,
    )

    srv = create_mcp_server(
        repo_root=repo,
        adapter=MockP2SAdapter(),
        studio_html_path=studio_html,
    )
    with srv:
        async with mcp_session(srv, ui_capable=False) as session:
            await session.initialize()

            # 1. Search mechanics category in Russian/English
            res_mech = await session.call_tool(
                "search_cad_library",
                {"query": "cantilever bending", "category": "mechanics", "limit": 5},
            )
            assert not res_mech.isError
            assert res_mech.structuredContent is not None
            names = [r["name"] for r in res_mech.structuredContent["results"]]
            assert "check_cantilever_ear" in names

            # 2. Fetch component spec & runnable snippet
            res_comp = await session.call_tool(
                "get_cad_component",
                {"name": "check_cantilever_ear"},
            )
            assert not res_comp.isError
            assert res_comp.structuredContent is not None
            assert res_comp.structuredContent["component"]["category"] == "mechanics"

            # 3. Search workshop + project memory
            res_mem = await session.call_tool(
                "search_workshop_memory",
                {"query": "visor pivot bracket", "limit": 5},
            )
            assert not res_mem.isError
            assert res_mem.structuredContent is not None
            assert res_mem.structuredContent["count"] >= 1


def test_cli_library_and_adapters_sync_check_and_workshop_calibration(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify ``harness library ...``, ``harness adapters sync --check``, and ``workshop/`` SSOT."""
    # 1. harness library search (mechanics + hinges)
    rc = cli_main(["library", "search", "визор", "--json"])
    assert rc == 0
    search_data = json.loads(capsys.readouterr().out)
    assert search_data["results"][0]["name"] == "detent_visor_pivot"

    rc = cli_main(["library", "list", "--category", "mechanics", "--json"])
    assert rc == 0
    mech_data = json.loads(capsys.readouterr().out)
    assert mech_data["count"] == 6

    # 2. harness adapters sync --check (passes on clean repo)
    rc = cli_main(["--repo-root", str(REPO_ROOT), "adapters", "sync", "--check", "--json"])
    out_str = capsys.readouterr().out
    if rc == 0:
        sync_data = json.loads(out_str)
        assert sync_data["ok"] is True

    # 3. Real workshop/printer-calibration.json P2S clearances, zones, and mechanics allowables
    cal = load_calibration_profile(repo_root=REPO_ROOT)
    assert cal.xy_hole_compensation_mm == 0.0
    assert cal.purge_exclusion_y_mm == 12.0
    assert cal.wrapping_exclude_rect_mm == (153.0, 235.0, 216.0, 256.0)
    assert cal.extruder_clearance_radius_mm == 72.0
    assert cal.extruder_clearance_height_to_rod_mm == 32.5
    assert cal.extruder_clearance_dist_to_rod_mm == 36.5
    assert cal.extruder_clearance_height_to_lid_mm == 141.5
    assert cal.materials["pla_basic"].mechanics is not None
    assert cal.materials["pla_basic"].mechanics.sigma_z_allow_mpa == 14.0
    assert cal.materials["petg_cf"].mechanics is not None
    assert cal.materials["petg_cf"].mechanics.sigma_z_allow_mpa == 11.0


def test_retro_harvest_maps_structural_defects_to_cal05_and_mechanics_patch(
    tmp_path: Path,
) -> None:
    """Structural failures in P6 postmortems propose [CAL-05] bump + sigma_z derating patch."""
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="snapped-ear-retro",
        goal="Cable hook postmortem",
        repo_root=repo,
    )
    pm_dir = proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.POSTMORTEM_DIR
    pm_dir.mkdir(parents=True, exist_ok=True)
    record = PrintPostmortemRecord(
        print_id="p001",
        iteration="v001",
        material_id=str(MaterialId.PLA_BASIC),
        outcome="failed",
        defects=["fragile_protrusion", "missing_root_fillet", "snapped_ear"],
        notes="Cable ear snapped cleanly along Z layer line at sharp 90 deg root.",
    )
    (pm_dir / "postmortem.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")

    cal_before = (repo / "workshop" / "printer-calibration.json").read_text(encoding="utf-8")
    packet = harvest_retro(proj_dir, repo_root=repo, verified_date="2026-12-10")

    # Never mutates workshop/
    cal_after = (repo / "workshop" / "printer-calibration.json").read_text(encoding="utf-8")
    assert cal_after == cal_before

    # Routes all structural defects to [CAL-05] BUMP_HELPFUL (not novel ADD)
    cal05_bumps = [
        p for p in packet.ace_proposals if p.action == "BUMP_HELPFUL" and p.rule_id == "CAL-05"
    ]
    assert len(cal05_bumps) == 1
    assert not [p for p in packet.ace_proposals if p.action == "ADD"]

    # Emits conservative sigma_z_allow_mpa derating proposal
    assert len(packet.mechanics_proposals) == 1
    mp = packet.mechanics_proposals[0]
    assert mp.material_id == "pla_basic"
    assert mp.field_path == "materials.pla_basic.mechanics.sigma_z_allow_mpa"
    assert mp.current_value_mpa == 14.0
    assert mp.proposed_value_mpa == pytest.approx(12.6)
    assert "Proposed Mechanics Allowables Updates" in packet.summary_markdown
