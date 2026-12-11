"""Instruction QA, adapter parity, installed plugin bundle, and doc-to-code contract tests."""

from __future__ import annotations

import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from harness.cad_lib.coupons import build_fit_test_coupon
from harness.cad_lib.joints import apply_bottom_chamfer
from harness.config import AGENTS_MD_MAX_LINES, SKILL_MD_MAX_LINES
from harness.contracts import VqaCheckItem
from harness.mcp.runtime import APP_ONLY_TOOL_NAMES
from harness.memory.retro_harvest import _DEFECT_TO_CAL_RULE
from harness.validators.instruction_qa import (
    _HUMAN_ONLY_TOOL_MARKERS,
    AGENTS_MD_MAX_BYTES,
    ALLOWED_PLUGIN_JSON_KEYS,
    EXPECTED_ROLES,
    EXPECTED_SKILLS,
    SKILL_DESC_MAX_CHARS,
    run_instruction_qa,
    sync_adapters,
)
from tests.factories import REPO_ROOT


def _copy_instruction_tree(dst: Path) -> Path:
    """Create a self-contained temp copy of all files inspected by instruction_qa."""
    for rel_file in ("pyproject.toml", "AGENTS.md", "CLAUDE.md", ".mcp.json"):
        src_file = REPO_ROOT / rel_file
        target = dst / rel_file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, target)

    for rel_dir in ("workshop", ".agents", ".claude", ".codex", "plugin"):
        shutil.copytree(REPO_ROOT / rel_dir, dst / rel_dir)
    return dst


def test_instruction_qa_passes_on_repo() -> None:
    report = run_instruction_qa(REPO_ROOT)
    assert report.ok, f"instruction_qa errors: {report.errors}"
    assert report.errors == []
    assert report.line_counts["AGENTS.md"] <= AGENTS_MD_MAX_LINES
    assert AGENTS_MD_MAX_BYTES == 4_800
    assert (REPO_ROOT / "AGENTS.md").stat().st_size <= AGENTS_MD_MAX_BYTES
    assert set(_HUMAN_ONLY_TOOL_MARKERS) == set(APP_ONLY_TOOL_NAMES)
    assert len(_HUMAN_ONLY_TOOL_MARKERS) == 15
    assert report.line_counts["CLAUDE.md"] == 1

    for skill in EXPECTED_SKILLS:
        key = f".agents/skills/{skill}/SKILL.md"
        assert key in report.line_counts
        assert report.line_counts[key] < SKILL_MD_MAX_LINES

    # Verify CLI invocation with --json
    proc = subprocess.run(
        [sys.executable, "-m", "harness.validators.instruction_qa", "--json"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_data = json.loads(proc.stdout)
    assert cli_data["ok"] is True
    assert cli_data["errors"] == []


def test_sync_adapters_check_mode_and_drift_recovery(tmp_path: Path) -> None:
    # Live repo must pass sync_adapters.py --check
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "sync_adapters.py"), "--check"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Simulate drift & stale extra file on an isolated temp copy
    repo_copy = _copy_instruction_tree(tmp_path / "repo")
    claude_skill = repo_copy / ".claude" / "skills" / "dfam-bambu-p2s" / "SKILL.md"
    claude_skill.write_text("# drifted\n", encoding="utf-8")
    stale_file = repo_copy / ".claude" / "skills" / "stale-orphan.md"
    stale_file.write_text("stale\n", encoding="utf-8")
    codex_critic = repo_copy / ".codex" / "generated-agents" / "critic-reviewer.toml"
    codex_critic.unlink()

    check_res = sync_adapters(repo_copy, check=True)
    assert not check_res.ok
    assert any("dfam-bambu-p2s/SKILL.md" in d for d in check_res.drifted)
    assert any("stale-orphan.md" in d for d in check_res.drifted)
    assert ".codex/generated-agents/critic-reviewer.toml" in check_res.drifted

    qa_drifted = run_instruction_qa(repo_copy)
    assert not qa_drifted.ok
    assert any("Adapter parity drift" in e for e in qa_drifted.errors)

    # Re-sync restores exact parity and removes stale files
    fix_res = sync_adapters(repo_copy, check=False)
    assert fix_res.ok
    assert not stale_file.exists()
    assert codex_critic.is_file()
    assert run_instruction_qa(repo_copy).ok


@pytest.mark.parametrize(
    ("role", "before", "after", "error"),
    [
        (
            "design-architect",
            "mcp__3d-harness__get_project_state",
            "mcp__3d-harness__log_decision",
            "invalid Harness MCP grants",
        ),
        (
            "cad-worker",
            "mcp__3d-harness__get_project_state",
            "mcp__3d-harness__open_studio",
            "invalid Harness MCP grants",
        ),
        (
            "cad-worker",
            "mcp__3d-harness__get_project_state",
            "mcp__3d-harness__log_critic_review",
            "invalid Harness MCP grants",
        ),
        (
            "research-scout",
            '"Read",',
            '"Bash",',
            "non-read-only Claude tools",
        ),
        (
            "critic-reviewer",
            'fork_turns = "none"',
            'fork_turns = "inherit"',
            "clean context",
        ),
        (
            "critic-reviewer",
            '  "mcp__3d-harness__get_iteration_evidence",\n',
            "",
            "missing required MCP tools",
        ),
    ],
)
def test_instruction_qa_checks_role_boundaries_even_when_mirrors_are_in_sync(
    tmp_path: Path, role: str, before: str, after: str, error: str
) -> None:
    repo_copy = _copy_instruction_tree(tmp_path / "repo")
    definition = repo_copy / ".agents" / "roles" / f"{role}.toml"
    source = definition.read_text(encoding="utf-8")
    assert source.count(before) == 1
    definition.write_text(source.replace(before, after), encoding="utf-8")
    assert sync_adapters(repo_copy).ok
    assert sync_adapters(repo_copy, check=True).ok
    report = run_instruction_qa(repo_copy)
    assert not report.ok
    assert any(role in message and error in message for message in report.errors)


def test_instruction_qa_rejects_orphan_reference_and_agents_violations(tmp_path: Path) -> None:
    repo_copy = _copy_instruction_tree(tmp_path / "repo_orphan")

    # 1. Drop an unreferenced orphan file in references/ (even if bare filename appears in prose)
    orphan = repo_copy / ".agents" / "skills" / "dfam-bambu-p2s" / "references" / "orphan.md"
    orphan.write_text("# Unlinked reference\n", encoding="utf-8")
    skill_md = repo_copy / ".agents" / "skills" / "dfam-bambu-p2s" / "SKILL.md"
    orig_skill = skill_md.read_text(encoding="utf-8")
    skill_md.write_text(
        orig_skill + "\nNote: mentions bare orphan.md without path.\n", encoding="utf-8"
    )
    sync_adapters(repo_copy, check=False)

    res_orphan = run_instruction_qa(repo_copy)
    assert not res_orphan.ok
    assert any("Orphan reference file" in e for e in res_orphan.errors)
    orphan.unlink()
    skill_md.write_text(orig_skill, encoding="utf-8")
    sync_adapters(repo_copy, check=False)
    assert run_instruction_qa(repo_copy).ok

    # 1a. Buried reference pointer (below top-of-file window) must fail
    buried_skill = orig_skill.replace(
        "read [p2s-hardware-specs.md](./references/p2s-hardware-specs.md).",
        "read hardware specs below.",
    ) + "\nSee [p2s-hardware-specs.md](./references/p2s-hardware-specs.md).\n"
    skill_md.write_text(buried_skill, encoding="utf-8")
    sync_adapters(repo_copy, check=False)
    res_buried = run_instruction_qa(repo_copy)
    assert not res_buried.ok
    assert any("top 15 body lines" in e for e in res_buried.errors)

    # 1a2. Over-budget skill description (> 180 chars) must fail
    long_desc = "x" * (SKILL_DESC_MAX_CHARS + 12)
    bloated_skill = re.sub(
        r"(?ms)^description: >-\n(?:  [^\n]+\n)+",
        f"description: >-\n  {long_desc}\n",
        orig_skill,
        count=1,
    )
    assert bloated_skill != orig_skill
    skill_md.write_text(bloated_skill, encoding="utf-8")
    sync_adapters(repo_copy, check=False)
    res_desc = run_instruction_qa(repo_copy)
    assert not res_desc.ok
    assert any(f"{SKILL_DESC_MAX_CHARS}-char budget" in e for e in res_desc.errors)
    skill_md.write_text(orig_skill, encoding="utf-8")
    sync_adapters(repo_copy, check=False)
    assert run_instruction_qa(repo_copy).ok

    # 1b. Invalid regex matcher in plugin/hooks.json must fail instruction_qa
    hooks_file = repo_copy / "plugin" / "hooks.json"
    orig_hooks = hooks_file.read_text(encoding="utf-8")
    bad_hooks = json.loads(orig_hooks)
    bad_hooks["3d-harness-safety-guard"]["PreToolUse"][0]["matcher"] = "[unclosed"
    hooks_file.write_text(json.dumps(bad_hooks, indent=2) + "\n", encoding="utf-8")
    res_regex = run_instruction_qa(repo_copy)
    assert not res_regex.ok
    assert any("invalid regex matcher" in e for e in res_regex.errors)
    hooks_file.write_text(orig_hooks, encoding="utf-8")
    assert run_instruction_qa(repo_copy).ok

    # 2. Direct link into references/ inside AGENTS.md must fail
    agents_file = repo_copy / "AGENTS.md"
    original_agents = agents_file.read_text(encoding="utf-8")
    agents_file.write_text(
        original_agents
        + "\nSee `.agents/skills/dfam-bambu-p2s/references/p2s-hardware-specs.md`\n",
        encoding="utf-8",
    )
    sync_adapters(repo_copy, check=False)
    res_ref = run_instruction_qa(repo_copy)
    assert not res_ref.ok
    assert any("references/" in e for e in res_ref.errors)

    # 2b. Hardcoded .agents/skills/<name>/SKILL.md path in AGENTS.md must fail
    agents_file.write_text(
        original_agents + "\nLoad `.agents/skills/dfam-bambu-p2s/SKILL.md`.\n",
        encoding="utf-8",
    )
    sync_adapters(repo_copy, check=False)
    res_hardcoded = run_instruction_qa(repo_copy)
    assert not res_hardcoded.ok
    assert any("portable kebab-case" in e for e in res_hardcoded.errors)

    # 3. Over-budget AGENTS.md (> 100 lines / > 4,800 bytes) must fail
    agents_file.write_text(original_agents + ("\n- extra line" * 80) + "\n", encoding="utf-8")
    sync_adapters(repo_copy, check=False)
    res_len = run_instruction_qa(repo_copy)
    assert not res_len.ok
    assert any("100-line budget" in e for e in res_len.errors)
    assert any("4800-byte size cap" in e for e in res_len.errors)


def test_instruction_qa_rejects_unknown_plugin_key_calibration_ssot_and_personal_paths(
    tmp_path: Path,
) -> None:
    repo_copy = _copy_instruction_tree(tmp_path / "repo_cal")

    # 1. Unknown top-level key in plugin/plugin.json must fail
    pjson = repo_copy / "plugin" / "plugin.json"
    manifest = json.loads(pjson.read_text(encoding="utf-8"))
    manifest["keywords"] = ["3d", "cad"]
    pjson.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    res_key = run_instruction_qa(repo_copy)
    assert not res_key.ok
    assert any("disallowed top-level key" in e for e in res_key.errors)

    # Restore valid plugin.json
    del manifest["keywords"]
    pjson.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    assert run_instruction_qa(repo_copy).ok

    # 2. SSOT JSON checks: recalibrating PLA clearance passes, but breaking xy_hole_compensation
    #    or ams_pla_max_dry_temp_c > 50 C fails structurally!
    cal_path = repo_copy / "workshop" / "printer-calibration.json"
    orig_cal_text = cal_path.read_text(encoding="utf-8")
    cal_data = json.loads(orig_cal_text)
    cal_data["materials"]["pla_basic"]["clearances"]["snug_mm"] = 0.24
    cal_path.write_text(json.dumps(cal_data, indent=2) + "\n", encoding="utf-8")
    assert run_instruction_qa(repo_copy).ok

    cal_data["xy_hole_compensation_mm"] = 0.15
    cal_path.write_text(json.dumps(cal_data, indent=2) + "\n", encoding="utf-8")
    res_cal = run_instruction_qa(repo_copy)
    assert not res_cal.ok
    assert any("xy_hole_compensation_mm must be 0.0" in e for e in res_cal.errors)

    cal_data["xy_hole_compensation_mm"] = 0.0
    cal_data["ams_pla_max_dry_temp_c"] = 55.0
    cal_path.write_text(json.dumps(cal_data, indent=2) + "\n", encoding="utf-8")
    res_dry = run_instruction_qa(repo_copy)
    assert not res_dry.ok
    assert any("ams_pla_max_dry_temp_c" in e for e in res_dry.errors)
    cal_path.write_text(orig_cal_text, encoding="utf-8")
    assert run_instruction_qa(repo_copy).ok

    # 3. Hardcoded personal home path in tracked client config must fail
    mcp_path = repo_copy / ".mcp.json"
    orig_mcp = mcp_path.read_text(encoding="utf-8")
    mcp_path.write_text(
        orig_mcp.replace('"uv"', '"/Users/alice/.local/bin/uv"'),
        encoding="utf-8",
    )
    sync_adapters(repo_copy, check=False)
    res_path = run_instruction_qa(repo_copy)
    assert not res_path.ok
    assert any("hardcoded personal home path" in e for e in res_path.errors)
    mcp_path.write_text(orig_mcp, encoding="utf-8")
    sync_adapters(repo_copy, check=False)
    assert run_instruction_qa(repo_copy).ok

    # 4. Role security checks (least-privilege MCP & zero human-only app_* tools)
    scout_toml = repo_copy / ".agents" / "roles" / "research-scout.toml"
    orig_scout = scout_toml.read_text(encoding="utf-8")
    scout_toml.write_text(
        orig_scout.replace(
            '"mcp__3d-harness__get_project_state",',
            '"mcp__3d-harness__app_pause_print",',
        ),
        encoding="utf-8",
    )
    sync_adapters(repo_copy, check=False)
    res_role = run_instruction_qa(repo_copy)
    assert not res_role.ok
    assert any("human-only tool" in e for e in res_role.errors)


def test_installed_antigravity_plugin_bundle_is_valid() -> None:
    installed_dir = Path.home() / ".gemini" / "config" / "plugins" / "3d-harness"
    if not installed_dir.is_dir():
        pytest.skip("Antigravity plugin not installed on this host")

    manifest_path = installed_dir / "plugin.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest.keys()) <= ALLOWED_PLUGIN_JSON_KEYS
    assert manifest["name"] == "3d-harness"
    assert manifest["displayName"] == "3D Harness"
    assert manifest.get("disabled", False) is False
    assert (installed_dir / manifest["logo"]).is_file()
    assert len(manifest["suggestedPrompts"]) == 3

    # Enforce cross-checkout byte parity only when installed from this primary checkout
    linked_root_file = installed_dir / ".repo_root"
    is_same_checkout = (
        Path(linked_root_file.read_text(encoding="utf-8").strip()).resolve() == REPO_ROOT.resolve()
        if linked_root_file.is_file()
        else (REPO_ROOT / ".git").is_dir()
    )
    if not is_same_checkout:
        assert (installed_dir / "hooks.json").is_file()
        assert (installed_dir / "hooks" / "pre_tool_guard.py").is_file()
        assert (installed_dir / "mcp_config.json").is_file()
        assert (installed_dir / "rules" / "AGENTS.md").is_file()
        return

    assert (installed_dir / "hooks.json").read_bytes() == (
        REPO_ROOT / "plugin" / "hooks.json"
    ).read_bytes()
    assert (installed_dir / "hooks" / "pre_tool_guard.py").read_bytes() == (
        REPO_ROOT / "plugin" / "hooks" / "pre_tool_guard.py"
    ).read_bytes()
    assert (installed_dir / "mcp_config.json").read_bytes() == (
        REPO_ROOT / "plugin" / "mcp_config.json"
    ).read_bytes()
    assert (installed_dir / "assets" / "logo.svg").read_bytes() == (
        REPO_ROOT / "plugin" / "assets" / "logo.svg"
    ).read_bytes()
    assert (installed_dir / "rules" / "AGENTS.md").read_bytes() == (
        REPO_ROOT / "AGENTS.md"
    ).read_bytes()

    for skill in EXPECTED_SKILLS:
        assert (installed_dir / "skills" / skill / "SKILL.md").read_bytes() == (
            REPO_ROOT / ".agents" / "skills" / skill / "SKILL.md"
        ).read_bytes()
        repo_refs = REPO_ROOT / ".agents" / "skills" / skill / "references"
        if repo_refs.is_dir():
            for ref_file in sorted(repo_refs.rglob("*")):
                if ref_file.is_file():
                    rel = ref_file.relative_to(repo_refs)
                    assert (installed_dir / "skills" / skill / "references" / rel).read_bytes() == (
                        ref_file.read_bytes()
                    )

    for role in EXPECTED_ROLES:
        assert (installed_dir / "agents" / f"{role}.md").read_bytes() == (
            REPO_ROOT / "plugin" / "agents" / f"{role}.md"
        ).read_bytes()


def test_documented_cad_vqa_and_defect_contracts_match_live_code() -> None:
    """Prevent doc/code drift for VqaCheckItem, cad_lib signatures, and retro defect tags."""
    vqa_doc = (
        REPO_ROOT / ".agents" / "skills" / "visual-critic-review" / "references" / "vqa-rubric.md"
    ).read_text(encoding="utf-8")
    for required_field in (
        '"question"',
        '"expected"',
        '"observed"',
        '"status"',
        '"evidence_sheet"',
        "`blind_read_description`",
        "`recommended_actions`",
    ):
        assert required_field in vqa_doc

    # Verify documented VqaCheckItem shape passes strict extra="forbid" validation
    sample = VqaCheckItem.model_validate(
        {
            "question": "Does cutout pass through front wall?",
            "expected": "Through-slot 12.6 mm wide",
            "observed": "Through-slot visible on sheet2 and sheet3",
            "status": "PASS",
            "evidence_sheet": "sheet2_ortho_dims.png",
        }
    )
    assert sample.status == "PASS"

    cad_doc = (
        REPO_ROOT
        / ".agents"
        / "skills"
        / "parametric-cad-build123d"
        / "references"
        / "cad-lib-api.md"
    ).read_text(encoding="utf-8")
    cad_skill = (
        REPO_ROOT / ".agents" / "skills" / "parametric-cad-build123d" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert "chamfer_mm" in inspect.signature(apply_bottom_chamfer).parameters
    assert "chamfer_mm=" in cad_doc and "chamfer_mm=" in cad_skill
    assert "size_mm=" not in cad_doc and "size_mm=" not in cad_skill
    assert "crop_bbox_mm" in inspect.signature(build_fit_test_coupon).parameters
    assert "crop_bbox_mm" in cad_doc and "crop_bbox_mm" in cad_skill

    # Every canonical _DEFECT_TO_CAL_RULE key in retro_harvest.py must exist in defect-triage.md
    triage_doc = (
        REPO_ROOT
        / ".agents"
        / "skills"
        / "print-postmortem-retro"
        / "references"
        / "defect-triage.md"
    ).read_text(encoding="utf-8")
    for defect_tag, (cal_id, _) in _DEFECT_TO_CAL_RULE.items():
        assert f"`{defect_tag}`" in triage_doc, f"Missing {defect_tag!r} in defect-triage.md"
        assert f"[{cal_id}]" in triage_doc, f"Missing [{cal_id}] in defect-triage.md"


def test_instruction_qa_no_shell_role_guard(tmp_path: Path) -> None:
    """Roles with antigravity_command_policy = 'off' cannot instruct themselves to run `uv run`."""
    repo_copy = _copy_instruction_tree(tmp_path / "repo_ssot_roles")

    scout_toml = repo_copy / ".agents" / "roles" / "research-scout.toml"
    orig_scout = scout_toml.read_text(encoding="utf-8")
    scout_toml.write_text(
        orig_scout.replace("## Done when", "- Run `uv run harness memory search`.\n\n## Done when"),
        encoding="utf-8",
    )
    sync_adapters(repo_copy, check=False)
    res_uv = run_instruction_qa(repo_copy)
    assert not res_uv.ok
    assert any("antigravity_command_policy = 'off'" in e and "uv run" in e for e in res_uv.errors)
    scout_toml.write_text(orig_scout, encoding="utf-8")
    sync_adapters(repo_copy, check=False)
    assert run_instruction_qa(repo_copy).ok
