"""Tests for Stage M4: AGENTS.md, 6 skills, 4 roles, adapter parity, hooks, and plugin."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from harness.cad_lib.coupons import build_fit_test_coupon
from harness.cad_lib.joints import apply_bottom_chamfer
from harness.config import AGENTS_MD_MAX_LINES, SKILL_MD_MAX_LINES, resolve_repo_root
from harness.contracts import VqaCheckItem
from harness.project import create_project, lock_iteration, next_iteration
from harness.validators.instruction_qa import (
    ALLOWED_PLUGIN_JSON_KEYS,
    EXPECTED_ROLES,
    EXPECTED_SKILLS,
    run_instruction_qa,
    sync_adapters,
)

REPO_ROOT = resolve_repo_root()
HOOK_SCRIPT = REPO_ROOT / "plugin" / "hooks" / "pre_tool_guard.py"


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


def _invoke_hook(
    payload: dict[str, Any] | str,
    *,
    process_cwd: Path | None = None,
) -> dict[str, Any]:
    """Run ``plugin/hooks/pre_tool_guard.py`` over stdin/stdout with strict JSON check."""
    stdin_text = payload if isinstance(payload, str) else json.dumps(payload)
    proc = subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=stdin_text,
        text=True,
        capture_output=True,
        cwd=str(process_cwd or (REPO_ROOT / "plugin")),
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Hook exited {proc.returncode}: stderr={proc.stderr!r}"
    data = json.loads(proc.stdout)
    assert isinstance(data, dict)
    assert data.get("decision") in {"allow", "deny", "ask", "force_ask"}
    return data


# ---------------------------------------------------------------------------
# 1. Instruction QA & Adapter Parity
# ---------------------------------------------------------------------------
def test_instruction_qa_passes_on_repo() -> None:
    report = run_instruction_qa(REPO_ROOT)
    assert report.ok, f"instruction_qa errors: {report.errors}"
    assert report.errors == []
    assert report.line_counts["AGENTS.md"] <= AGENTS_MD_MAX_LINES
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

    check_res = sync_adapters(repo_copy, check=True)
    assert not check_res.ok
    assert any("dfam-bambu-p2s/SKILL.md" in d for d in check_res.drifted)
    assert any("stale-orphan.md" in d for d in check_res.drifted)

    qa_drifted = run_instruction_qa(repo_copy)
    assert not qa_drifted.ok
    assert any("Adapter parity drift" in e for e in qa_drifted.errors)

    # Re-sync restores exact parity and removes stale files
    fix_res = sync_adapters(repo_copy, check=False)
    assert fix_res.ok
    assert not stale_file.exists()
    assert run_instruction_qa(repo_copy).ok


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

    # 3. Over-budget AGENTS.md (> 100 lines) must fail
    agents_file.write_text(original_agents + ("\n- extra line" * 60) + "\n", encoding="utf-8")
    sync_adapters(repo_copy, check=False)
    res_len = run_instruction_qa(repo_copy)
    assert not res_len.ok
    assert any("100-line budget" in e for e in res_len.errors)


def test_instruction_qa_rejects_unknown_plugin_key_and_calibration_drift(tmp_path: Path) -> None:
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

    # 2. Numeric drift in workshop/printer-calibration.json must be caught dynamically
    cal_path = repo_copy / "workshop" / "printer-calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
    cal_data["ams_pla_max_dry_temp_c"] = 46.0
    cal_data["materials"]["pla_basic"]["clearances"]["snug_mm"] = 0.24
    cal_path.write_text(json.dumps(cal_data, indent=2) + "\n", encoding="utf-8")

    res_drift = run_instruction_qa(repo_copy)
    assert not res_drift.ok
    assert any("46 °C" in e for e in res_drift.errors)
    assert any("0.24 mm" in e for e in res_drift.errors)


# ---------------------------------------------------------------------------
# 2. PreToolUse Hook Tests (LOCKED Iterations, Symlinks, MQTT/FTPS Bypass)
# ---------------------------------------------------------------------------
def test_pre_tool_guard_locked_iterations_and_symlinks(tmp_path: Path) -> None:
    proj_dir = create_project(
        slug="hook-guard-demo",
        goal="Verify lock guard hook on locked iteration",
        repo_root=tmp_path,
    )
    v1 = next_iteration(proj_dir, summary="initial", repo_root=tmp_path)
    (v1 / "model.py").write_text("# v1\n", encoding="utf-8")
    lock_iteration(proj_dir, "v001", reason="approved baseline")

    v2 = next_iteration(proj_dir, summary="revision", repo_root=tmp_path)
    v2_model = v2 / "model.py"
    v2_model.write_text("# v2\n", encoding="utf-8")

    # External symlink pointing into LOCKED v001/model.py
    ext_symlink = tmp_path / "sneaky_link.py"
    ext_symlink.symlink_to(v1 / "model.py")

    # Symlink placed inside LOCKED v001 pointing outside
    outside_target = tmp_path / "outside.py"
    outside_target.write_text("# outside\n", encoding="utf-8")
    inner_symlink = v1 / "escape.py"
    inner_symlink.symlink_to(outside_target)

    # 1. Normal write to unlocked v002 -> allow
    res_ok = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(proj_dir),
            "toolCall": {
                "id": "call_1",
                "name": "write_file",
                "args": {"Path": str(v2_model), "Content": "# ok"},
            },
        }
    )
    assert res_ok["decision"] == "allow"

    # 2. Direct write into LOCKED v001 -> deny
    res_locked = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(proj_dir),
            "toolCall": {
                "id": "call_2",
                "name": "edit_file",
                "args": {"Path": str(v1 / "model.py")},
            },
        }
    )
    assert res_locked["decision"] == "deny"
    assert "LOCKED" in res_locked["reason"]

    # 3. Relative path resolved against payload.cwd (NOT plugin root!) -> deny
    res_rel = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(proj_dir),
            "toolCall": {
                "id": "call_3",
                "name": "write_file",
                "args": {"Path": "iterations/v001/model.py"},
            },
        },
        process_cwd=REPO_ROOT / "plugin",
    )
    assert res_rel["decision"] == "deny"

    # 4. Path traversal iterations/v002/../v001/model.py -> deny
    res_trav = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(proj_dir),
            "toolCall": {
                "id": "call_4",
                "name": "write_file",
                "args": {"Path": str(v2 / ".." / "v001" / "model.py")},
            },
        }
    )
    assert res_trav["decision"] == "deny"

    # 5. External symlink pointing into LOCKED v001 -> deny
    res_ext_sym = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(proj_dir),
            "toolCall": {
                "id": "call_5",
                "name": "write_file",
                "args": {"Path": str(ext_symlink)},
            },
        }
    )
    assert res_ext_sym["decision"] == "deny"

    # 6. Symlink stored inside LOCKED v001 -> deny
    res_in_sym = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(proj_dir),
            "toolCall": {
                "id": "call_6",
                "name": "write_file",
                "args": {"Path": str(inner_symlink)},
            },
        }
    )
    assert res_in_sym["decision"] == "deny"

    # 7. Deleting parent directory containing LOCKED iteration -> deny
    res_del_parent = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(proj_dir),
            "toolCall": {
                "id": "call_7",
                "name": "delete_file",
                "args": {"Path": str(proj_dir / "iterations")},
            },
        }
    )
    assert res_del_parent["decision"] == "deny"

    # 8. Shell rm / redirect / noclobber / sed -Ei / find -delete / sh -c / python -c bypasses
    for bad_shell in (
        "rm -rf iterations/v001",
        "echo hacked > iterations/v001/model.py",
        "echo hacked >| iterations/v001/model.py",
        "mv iterations/v001/model.py iterations/v002/model.py",
        "sed -Ei 's/v1/x/' iterations/v001/model.py",
        "sed --in-place 's/v1/x/' iterations/v001/model.py",
        "find iterations/v001 -delete",
        "find iterations/v001 -exec rm -f {} +",
        "sh -c 'rm -rf iterations/v001'",
        "bash -lc 'rm -rf iterations/v001'",
        "zsh -c 'echo x > iterations/v001/model.py'",
        "python -c \"open('iterations/v001/model.py','w').write('x')\"",
        (
            "python3.12 -c \"from pathlib import Path; "
            "Path('iterations/v001/model.py').write_text('x')\""
        ),
        (
            "uv run python -c \"from pathlib import Path; "
            "Path('iterations/v001/model.py').write_text('x')\""
        ),
        "uv run python -c \"open('~/.gemini/config/config.json','w').write('{}')\"",
        "python3 -c \"import os; os.system('rm -rf iterations/v001')\"",
        "echo \"rm -rf iterations/v001\" | sh",
    ):
        res_sh = _invoke_hook(
            {
                "hookEventName": "PreToolUse",
                "cwd": str(proj_dir),
                "toolCall": {
                    "id": "call_sh",
                    "name": "run_command",
                    "args": {"CommandLine": bad_shell},
                },
            }
        )
        assert res_sh["decision"] == "deny", f"Expected deny for {bad_shell!r}"

    # 9. CWD bypass probes: toolCall.args.Cwd, cd across segments, workspacePaths fallback
    res_arg_cwd = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(tmp_path),
            "toolCall": {
                "id": "call_cwd",
                "name": "run_command",
                "args": {"CommandLine": "rm -rf iterations/v001", "Cwd": str(proj_dir)},
            },
        }
    )
    assert res_arg_cwd["decision"] == "deny"

    rel_proj = proj_dir.relative_to(tmp_path).as_posix()
    res_cd = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(tmp_path),
            "toolCall": {
                "id": "call_cd",
                "name": "run_command",
                "args": {"CommandLine": f"cd {rel_proj} && rm -rf iterations/v001"},
            },
        }
    )
    assert res_cd["decision"] == "deny"

    res_ws_fallback = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "workspacePaths": [str(proj_dir)],
            "toolCall": {
                "id": "call_ws",
                "name": "write_file",
                "args": {"Path": "iterations/v001/model.py", "Content": "# bypass"},
            },
        },
        process_cwd=REPO_ROOT / "plugin",
    )
    assert res_ws_fallback["decision"] == "deny"

    # Benign read-only python -c inspecting locked file must still be allowed
    res_read_py = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(proj_dir),
            "toolCall": {
                "id": "call_read_py",
                "name": "run_command",
                "args": {
                    "CommandLine": (
                        "python3 -c \"print(open('iterations/v001/model.py').read())\""
                    )
                },
            },
        }
    )
    assert res_read_py["decision"] == "allow"

    # 10. H1 regression probes: subshells, command substitutions, backticks, brace groups,
    # heredocs, rsync, dd, xargs, find -L/-delete/-exec, Path.open("w"), os.open(O_WRONLY),
    # and NUL-byte fail-closed paths.
    v1_str = str(v1)
    for h1_locked_probe in (
        f"echo $(rm -rf {v1_str})",
        f"echo `rm -rf {v1_str}`",
        f"(rm -rf {v1_str})",
        f"{{ rm -rf {v1_str}; }}",
        f"(echo x)>{v1_str}/model.py",
        f"sh -c 'rm -rf {v1_str}'",
        f"bash -c 'rm -rf {v1_str}'",
        f"zsh -c 'rm -rf {v1_str}'",
        f"printf '%s\\n' {v1_str} | xargs rm -rf",
        f"printf '%s\\n' {v1_str} | xargs -I {{}} rm -rf {{}}",
        f"find {v1_str} -delete",
        f"find -L {v1_str} -delete",
        f"find /tmp -exec rsync -a {{}} {v1_str}/model.py \\;",
        f"rsync -a /tmp/x {v1_str}/model.py",
        f"dd if=/dev/zero of={v1_str}/model.py",
        f'python3 -c \'from pathlib import Path; Path("{v1_str}/model.py").open("w").write("x")\'',
        f'python3 -c \'import os; os.open("{v1_str}/model.py", os.O_WRONLY)\'',
        f'python3 -c \'import os; os.open("{v1_str}/model.py", os.O_RDWR | os.O_CREAT)\'',
        (
            "python3 << EOF\n"
            "from pathlib import Path\n"
            f'Path("{v1_str}/model.py").write_text("x")\n'
            "EOF"
        ),
        (
            "python3 <<'EOF'\n"
            "from pathlib import Path\n"
            f'Path("{v1_str}/model.py").open("w").write("x")\n'
            "EOF"
        ),
    ):
        res_h1 = _invoke_hook(
            {
                "hookEventName": "PreToolUse",
                "cwd": str(proj_dir),
                "toolCall": {
                    "id": "call_h1_lock",
                    "name": "run_command",
                    "args": {"CommandLine": h1_locked_probe},
                },
            }
        )
        assert res_h1["decision"] == "deny", f"H1 locked bypass allowed: {h1_locked_probe!r}"

    # NUL byte in file path -> fail-closed deny
    res_nul = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(proj_dir),
            "toolCall": {
                "id": "call_nul",
                "name": "write_file",
                "args": {"Path": "iterations/v001/model.py\x00.txt", "Content": "x"},
            },
        }
    )
    assert res_nul["decision"] == "deny"
    assert "NUL" in res_nul["reason"]

    # Unexpected runtime exception inside main() -> fail-closed deny
    import importlib.util
    import io

    spec = importlib.util.spec_from_file_location("pre_tool_guard_mod", HOOK_SCRIPT)
    assert spec is not None and spec.loader is not None
    guard_mod: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard_mod)

    orig_eval = guard_mod.evaluate_hook_payload
    orig_stdin, orig_stdout = sys.stdin, sys.stdout
    try:

        def _boom(_payload: Any) -> dict[str, str]:
            raise RuntimeError("simulated guard failure")

        guard_mod.evaluate_hook_payload = _boom
        sys.stdin = io.StringIO('{"toolCall": {"name": "write_file", "args": {"Path": "x"}}}')
        buf = io.StringIO()
        sys.stdout = buf
        rc = guard_mod.main()
        assert rc == 0
        fail_closed = json.loads(buf.getvalue())
        assert fail_closed["decision"] == "deny"
        assert "failed closed" in fail_closed["reason"].lower()
    finally:
        guard_mod.evaluate_hook_payload = orig_eval
        sys.stdin, sys.stdout = orig_stdin, orig_stdout


@pytest.mark.parametrize(
    "blocked_cmd",
    [
        "mosquitto_pub -h 192.168.1.50 -p 8883 -u bblp -P 12345678 -t device/SN/request -m '{}'",
        "curl -k --ssl-reqd -T plate.gcode.3mf ftps://bblp:12345678@192.168.1.50:990/cache/p.3mf",
        "curl -k ftp://192.168.1.50:990/cache/plate.gcode.3mf -T plate.gcode.3mf",
        "lftp -u bblp,12345678 ftps://192.168.1.50:990 -e 'put plate.gcode.3mf; bye'",
        "openssl s_client -connect 192.168.1.50:8883",
        "nc 192.168.1.50 8883",
        "ncat --ssl 192.168.1.50 990",
        (
            "python3 -c \"import paho.mqtt.client as m; "
            "c=m.Client(); c.connect('192.168.1.50', 8883)\""
        ),
        "sh -c \"mosquitto_pub -h 192.168.1.50 -p 8883 -t device/SN/request -m '{}'\"",
        "bash -c \"curl -k -T plate.gcode.3mf ftps://192.168.1.50:990/cache/p.3mf\"",
        "python3.12 -c \"import paho.mqtt.client as m; m.Client().connect('192.168.1.50', 8883)\"",
        "python3 -c\"import paho.mqtt.client as m; m.Client().connect('192.168.1.50', 8883)\"",
        "python3 <<EOF\nimport ftplib\nf = ftplib.FTP_TLS()\nf.connect('192.168.1.50', 990)\nEOF",
        "echo \"import paho.mqtt.client; connect('192.168.1.50', 8883)\" | python3",
        (
            "uv run python -c \"from harness.printer.p2s_adapter import BambuP2SLanAdapter; "
            "BambuP2SLanAdapter().start_print('a')\""
        ),
        "uv run python -c \"import ftplib; f=ftplib.FTP_TLS(); f.connect('192.168.1.50', 990)\"",
        "echo '{}' > ~/.gemini/config/config.json",
        # H1 regression probes: command substitutions, backticks, subshells, brace groups, heredocs
        "echo $(mosquitto_pub -h 192.168.1.50 -p 8883 -t device/SN/request -m '{}')",
        "echo `mosquitto_pub -h 192.168.1.50 -p 8883 -t device/SN/request -m '{}'`",
        "(mosquitto_pub -h 192.168.1.50 -p 8883 -t device/SN/request -m '{}')",
        "{ mosquitto_pub -h 192.168.1.50 -p 8883 -t device/SN/request -m '{}'; }",
        "echo $(curl -T plate.3mf ftps://192.168.1.50:990/cache/plate.3mf)",
        "python3 << EOF\nimport paho.mqtt.client as mqtt\nEOF",
        "python3 <<'EOF'\nfrom harness.printer.p2s_adapter import ImplicitFTP_TLS\nEOF",
        "echo $(python3 -c 'from harness.printer.p2s_adapter import BambuP2SLanAdapter')",
    ],
)
def test_pre_tool_guard_blocks_printer_bypass_and_gemini_config(blocked_cmd: str) -> None:
    res = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(REPO_ROOT),
            "toolCall": {
                "id": "call_net",
                "name": "run_command",
                "args": {"CommandLine": blocked_cmd},
            },
        }
    )
    assert res["decision"] == "deny", f"Command should be denied: {blocked_cmd!r}"


@pytest.mark.parametrize(
    "safe_cmd",
    [
        "uv run pytest",
        "uv run pytest -k mosquitto_pub",
        "uv run python -m pytest -k BambuP2SLanAdapter",
        "uv run ruff check src tests",
        "rg 8883 src/harness/",
        "rg :8883 src/harness/",
        "grep -rn paho.mqtt src/",
        'python3 -c "print(8883)"',
        "git status -sb",
        "make check",
        "uv run harness project list",
    ],
)
def test_pre_tool_guard_allows_safe_commands(safe_cmd: str) -> None:
    res = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(REPO_ROOT),
            "toolCall": {
                "id": "call_safe",
                "name": "run_command",
                "args": {"CommandLine": safe_cmd},
            },
        }
    )
    assert res["decision"] == "allow", f"Safe command unexpectedly denied: {safe_cmd!r} -> {res}"


def test_pre_tool_guard_blocks_gemini_config_write_and_handles_malformed_json() -> None:
    # Direct write to ~/.gemini/config/config.json via write_file is denied
    res_cfg = _invoke_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(REPO_ROOT),
            "toolCall": {
                "id": "call_cfg",
                "name": "write_file",
                "args": {"Path": "~/.gemini/config/config.json", "Content": "{}"},
            },
        }
    )
    assert res_cfg["decision"] == "deny"

    # Malformed / empty stdin fails safely without crashing
    assert _invoke_hook("{not valid json")["decision"] == "allow"
    assert _invoke_hook("")["decision"] == "allow"
    assert _invoke_hook("[]")["decision"] == "allow"


def test_hooks_json_command_runs_cleanly_from_plugin_root() -> None:
    """Verify the exact shell command in plugin/hooks.json runs cleanly via sh -c."""
    hooks_cfg = json.loads((REPO_ROOT / "plugin" / "hooks.json").read_text(encoding="utf-8"))
    cmd = hooks_cfg["3d-harness-safety-guard"]["PreToolUse"][0]["hooks"][0]["command"]
    env = dict(os.environ)
    env["PLUGIN_ROOT"] = str(REPO_ROOT / "plugin")
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(REPO_ROOT),
        "toolCall": {
            "id": "call_cmd",
            "name": "run_command",
            "args": {"CommandLine": "mosquitto_pub -h 192.168.1.50 -p 8883 -t x -m y"},
        },
    }
    proc = subprocess.run(
        ["sh", "-c", cmd],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT / "plugin"),
        env=env,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"hooks.json command failed: {proc.stderr!r}"
    out = json.loads(proc.stdout)
    assert out["decision"] == "deny"


# ---------------------------------------------------------------------------
# 3. Installed Plugin Bundle Parity Check
# ---------------------------------------------------------------------------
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


def test_documented_cad_and_vqa_contracts_match_live_code() -> None:
    """Prevent doc/code drift for VqaCheckItem and key harness.cad_lib signatures."""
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
