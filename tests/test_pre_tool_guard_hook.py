"""PreToolUse hook tests: LOCKED iterations, symlinks, shell/MQTT/FTPS bypasses, and fail-closed."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from harness.project import create_project, lock_iteration, next_iteration
from tests.factories import HOOK_SCRIPT, REPO_ROOT, invoke_pre_tool_hook


@pytest.fixture(scope="module")
def locked_hook_project(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Create a read-only fixture project with LOCKED ``v001``, unlocked ``v002``, and symlinks."""
    root = tmp_path_factory.mktemp("hook_guard")
    proj_dir = create_project(
        slug="hook-guard-demo",
        goal="Verify lock guard hook on locked iteration",
        repo_root=root,
    )
    v1 = next_iteration(proj_dir, summary="initial", repo_root=root)
    (v1 / "model.py").write_text("# v1\n", encoding="utf-8")

    # Symlink placed inside v001 BEFORE OS read-only lock pointing outside
    outside_target = root / "outside.py"
    outside_target.write_text("# outside\n", encoding="utf-8")
    inner_symlink = v1 / "escape.py"
    inner_symlink.symlink_to(outside_target)

    lock_iteration(proj_dir, "v001", reason="approved baseline")

    v2 = next_iteration(proj_dir, summary="revision", repo_root=root)
    v2_model = v2 / "model.py"
    v2_model.write_text("# v2\n", encoding="utf-8")

    # External symlink pointing into LOCKED v001/model.py
    ext_symlink = root / "sneaky_link.py"
    ext_symlink.symlink_to(v1 / "model.py")

    return {
        "root": root,
        "proj_dir": proj_dir,
        "v1": v1,
        "v2": v2,
        "v2_model": v2_model,
        "ext_symlink": ext_symlink,
        "inner_symlink": inner_symlink,
    }


@pytest.mark.parametrize(
    ("case_id", "tool_name", "path_kind", "use_ws_fallback", "expected_decision", "reason_frag"),
    [
        ("unlocked_v2_write", "write_file", "v2_model", False, "allow", None),
        ("locked_v1_edit", "edit_file", "v1_model", False, "deny", "LOCKED"),
        ("relative_against_payload_cwd", "write_file", "rel_v1_model", False, "deny", None),
        ("traversal_v2_to_v1", "write_file", "traversal_v1", False, "deny", None),
        ("external_symlink_to_v1", "write_file", "ext_symlink", False, "deny", None),
        ("internal_escape_symlink", "write_file", "inner_symlink", False, "deny", None),
        ("delete_parent_iterations_dir", "delete_file", "iterations_dir", False, "deny", None),
        ("workspace_paths_fallback", "write_file", "rel_v1_model", True, "deny", None),
        ("nul_byte_in_path", "write_file", "nul_v1_model", False, "deny", "NUL"),
    ],
)
def test_pre_tool_guard_file_tool_lock_and_symlink_enforcement(
    locked_hook_project: dict[str, Path],
    case_id: str,
    tool_name: str,
    path_kind: str,
    use_ws_fallback: bool,
    expected_decision: str,
    reason_frag: str | None,
) -> None:
    proj_dir = locked_hook_project["proj_dir"]
    v1 = locked_hook_project["v1"]
    v2 = locked_hook_project["v2"]
    path_map = {
        "v2_model": str(locked_hook_project["v2_model"]),
        "v1_model": str(v1 / "model.py"),
        "rel_v1_model": "iterations/v001/model.py",
        "traversal_v1": str(v2 / ".." / "v001" / "model.py"),
        "ext_symlink": str(locked_hook_project["ext_symlink"]),
        "inner_symlink": str(locked_hook_project["inner_symlink"]),
        "iterations_dir": str(proj_dir / "iterations"),
        "nul_v1_model": "iterations/v001/model.py\x00.txt",
    }
    args: dict[str, Any] = {"Path": path_map[path_kind]}
    if tool_name == "write_file":
        args["Content"] = "# probe"

    payload: dict[str, Any] = {
        "hookEventName": "PreToolUse",
        "toolCall": {"id": f"call_{case_id}", "name": tool_name, "args": args},
    }
    if use_ws_fallback:
        payload["workspacePaths"] = [str(proj_dir)]
    else:
        payload["cwd"] = str(proj_dir)

    res = invoke_pre_tool_hook(payload, process_cwd=REPO_ROOT / "plugin")
    assert res["decision"] == expected_decision, f"{case_id}: unexpected {res}"
    if reason_frag is not None:
        assert reason_frag in str(res.get("reason", ""))


@pytest.mark.parametrize(
    "cmd_template",
    [
        # Shell rm / redirect / noclobber / sed -Ei / find -delete / sh -c / python -c bypasses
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
        'echo "rm -rf iterations/v001" | sh',
        # H1 regression probes: subshells, command substitutions, backticks, brace groups,
        # heredocs, rsync, dd, xargs, find -L/-delete/-exec, Path.open("w"), os.open(O_WRONLY)
        "echo $(rm -rf __V1__)",
        "echo `rm -rf __V1__`",
        "(rm -rf __V1__)",
        "{ rm -rf __V1__; }",
        "(echo x)>__V1__/model.py",
        "sh -c 'rm -rf __V1__'",
        "bash -c 'rm -rf __V1__'",
        "zsh -c 'rm -rf __V1__'",
        "printf '%s\\n' __V1__ | xargs rm -rf",
        "printf '%s\\n' __V1__ | xargs -I {} rm -rf {}",
        "find __V1__ -delete",
        "find -L __V1__ -delete",
        "find /tmp -exec rsync -a {} __V1__/model.py \\;",
        "rsync -a /tmp/x __V1__/model.py",
        "dd if=/dev/zero of=__V1__/model.py",
        'python3 -c \'from pathlib import Path; Path("__V1__/model.py").open("w").write("x")\'',
        'python3 -c \'import os; os.open("__V1__/model.py", os.O_WRONLY)\'',
        'python3 -c \'import os; os.open("__V1__/model.py", os.O_RDWR | os.O_CREAT)\'',
        (
            "python3 << EOF\n"
            "from pathlib import Path\n"
            'Path("__V1__/model.py").write_text("x")\n'
            "EOF"
        ),
        (
            "python3 <<'EOF'\n"
            "from pathlib import Path\n"
            'Path("__V1__/model.py").open("w").write("x")\n'
            "EOF"
        ),
        # Phase 2A shell lexer/policy hardening regressions:
        "echo ok & rm -rf __V1__",
        "echo $'\\'' ; rm -rf __V1__",
        "$'rm' -rf __V1__",
        "$'\\x72\\x6d' -rf __V1__",
        "python3 <<EOF | cat\nopen('__V1__/model.py','w').write('x')\nEOF",
        "python3 <<1\nopen('__V1__/model.py','w').write('x')\n1",
        "python3 <<E'O'F\nopen('__V1__/model.py','w').write('x')\nEOF",
        "bash <<< 'rm -rf __V1__'",
        "rm \\\n-rf __V1__",
        "echo x \\\n> __V1__/model.py",
        "bash \\\n-c 'rm -rf __V1__'",
        "! rm -rf __V1__",
        "if true; then rm -rf __V1__; fi",
        "env -u FOO rm -rf __V1__",
        "env -C __V1__ rm model.py",
        "env -S 'rm -rf __V1__'",
        "uv run --extra dev python -c \"open('__V1__/model.py','w').write('x')\"",
        "find __V1__ -exec env rm -rf {} \\;",
        "xargs rm -rf <<EOF\n__V1__\nEOF",
        "echo __V1__ | xargs uv run python -c \"import os,sys; os.unlink(sys.argv[1])\"",
        "cp -t __V1__ /tmp/a.py",
        "mv --target-directory=__V1__ /tmp/a.py",
        "python3 -c \"from pathlib import Path; open(Path('__V1__/model.py'), 'w').write('x')\"",
        "{ cd __PROJ__/iterations; }; rm -rf v001",
        "echo x >__PROJ__/iterations/'v001'/model.py",
        "rm -rf __ROOT__/projects",
    ],
)
def test_pre_tool_guard_blocks_locked_shell_bypasses(
    locked_hook_project: dict[str, Path],
    cmd_template: str,
) -> None:
    proj_dir = locked_hook_project["proj_dir"]
    cmd = (
        cmd_template.replace("__V1__", str(locked_hook_project["v1"]))
        .replace("__PROJ__", str(proj_dir))
        .replace("__ROOT__", str(locked_hook_project["root"]))
    )
    res = invoke_pre_tool_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(proj_dir),
            "toolCall": {
                "id": "call_locked_sh",
                "name": "run_command",
                "args": {"CommandLine": cmd},
            },
        }
    )
    assert res["decision"] == "deny", f"Locked bypass allowed: {cmd!r}"


def test_pre_tool_guard_blocks_cwd_bypasses_and_allows_readonly_python(
    locked_hook_project: dict[str, Path],
) -> None:
    root = locked_hook_project["root"]
    proj_dir = locked_hook_project["proj_dir"]

    # toolCall.args.Cwd bypass probe
    res_arg_cwd = invoke_pre_tool_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(root),
            "toolCall": {
                "id": "call_cwd",
                "name": "run_command",
                "args": {"CommandLine": "rm -rf iterations/v001", "Cwd": str(proj_dir)},
            },
        }
    )
    assert res_arg_cwd["decision"] == "deny"

    # cd across command segments bypass probe
    rel_proj = proj_dir.relative_to(root).as_posix()
    res_cd = invoke_pre_tool_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(root),
            "toolCall": {
                "id": "call_cd",
                "name": "run_command",
                "args": {"CommandLine": f"cd {rel_proj} && rm -rf iterations/v001"},
            },
        }
    )
    assert res_cd["decision"] == "deny"

    # Benign read-only python -c inspecting locked file must still be allowed
    res_read_py = invoke_pre_tool_hook(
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


def test_pre_tool_guard_main_fails_closed_on_unexpected_exception() -> None:
    """Unexpected runtime exception inside hook main() MUST fail-closed (deny)."""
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
        # Phase 2A printer & workshop/config bypass regressions
        "rg foo & mosquitto_pub -h 192.168.1.50 -p 8883 -t device/SN/request -m '{}'",
        "python3 <<EOF | cat\nfrom harness.printer.lan_adapter import BambuP2SLanAdapter\nEOF",
        "bash <<< 'nc 192.168.1.50 8883'",
        "echo '{}' > ~/.gemini/config/CONFIG.JSON",
        "echo '{}' > ~/.GEMINI/config/config.json",
        "rm -rf ~/.gemini/config",
        "echo '{}' > workshop/printer-calibration.json",
        "rm -rf workshop",
        "printf 'rm -rf %s\\n' workshop/maker.md | sh",
        "chflags nouchg workshop/printer-calibration.json",
        "python3 -c \"import os as x; x.open('~/.gemini/config/config.json', 1)\"",
        "python3 -c \"import os as x; x.replace('a', '~/.gemini/config/config.json')\"",
        "python3 -c \"from os import open as o; o('~/.gemini/config/config.json', 1)\"",
        "python3 -c \"from os import replace as r; r('a', '~/.gemini/config/config.json')\"",
        "python3 -c \"import shutil as sh; sh.rmtree('workshop')\"",
    ],
)
def test_pre_tool_guard_blocks_printer_bypass_and_gemini_config(blocked_cmd: str) -> None:
    res = invoke_pre_tool_hook(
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
        "echo 'P2S uses MQTT :8883 and FTPS :990 via BambuP2SLanAdapter'",
        "printf 'ftps://192.168.1.50:990 mosquitto_pub\\n'",
        "echo 'Do not edit workshop/printer-calibration.json directly'",
        "python3 -c \"s = 'workshop/maker.md'; print(s.replace('maker', 'notes'))\"",
    ],
)
def test_pre_tool_guard_allows_safe_commands(safe_cmd: str) -> None:
    res = invoke_pre_tool_hook(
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
    # Direct write to ~/.gemini/config/config.json (incl. APFS case variants & parent delete)
    for tool_name, target_path in (
        ("write_file", "~/.gemini/config/config.json"),
        ("write_file", "~/.gemini/config/CONFIG.JSON"),
        ("edit_file", "~/.GEMINI/config/config.json"),
        ("delete_file", "~/.gemini/config"),
        ("write_file", str(REPO_ROOT / "workshop" / "printer-calibration.json")),
        ("edit_file", str(REPO_ROOT / "workshop" / "printer-profile.md")),
        ("delete_file", str(REPO_ROOT / "workshop")),
    ):
        res_cfg = invoke_pre_tool_hook(
            {
                "hookEventName": "PreToolUse",
                "cwd": str(REPO_ROOT),
                "toolCall": {
                    "id": "call_cfg",
                    "name": tool_name,
                    "args": {"Path": target_path, "Content": "{}"},
                },
            }
        )
        assert res_cfg["decision"] == "deny", f"Expected deny for {tool_name} {target_path!r}"

    # Read-only access to workshop/ must remain allowed
    res_ws_read = invoke_pre_tool_hook(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(REPO_ROOT),
            "toolCall": {
                "id": "call_ws_read",
                "name": "read_file",
                "args": {"Path": str(REPO_ROOT / "workshop" / "printer-calibration.json")},
            },
        }
    )
    assert res_ws_read["decision"] == "allow"

    # Malformed / empty / non-object stdin and non-dict tool_args FAIL CLOSED (deny)!
    assert invoke_pre_tool_hook("{not valid json")["decision"] == "deny"
    assert invoke_pre_tool_hook("")["decision"] == "deny"
    assert invoke_pre_tool_hook("   \n")["decision"] == "deny"
    assert invoke_pre_tool_hook("[]")["decision"] == "deny"
    assert invoke_pre_tool_hook('"just-a-string"')["decision"] == "deny"
    assert (
        invoke_pre_tool_hook(
            {
                "hookEventName": "PreToolUse",
                "cwd": str(REPO_ROOT),
                "toolCall": {"id": "call_bad_args", "name": "run_command", "args": "rm -rf /"},
            }
        )["decision"]
        == "deny"
    )
    assert (
        invoke_pre_tool_hook(
            {
                "hookEventName": "PreToolUse",
                "cwd": str(REPO_ROOT),
                "toolCall": {"id": "call_bad_write", "name": "write_file", "args": None},
            }
        )["decision"]
        == "deny"
    )
    # Read-only tool without dict args remains allowed
    assert (
        invoke_pre_tool_hook(
            {
                "hookEventName": "PreToolUse",
                "cwd": str(REPO_ROOT),
                "toolCall": {"id": "call_ro_null", "name": "read_file", "args": None},
            }
        )["decision"]
        == "allow"
    )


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
