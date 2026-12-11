"""Direct unit tests for deterministic adapter codegen and mirror sync (adapter_sync.py)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

from harness.adapter_sync import (
    CODEX_ROLE_DIR,
    CanonicalRole,
    load_canonical_mcp_server,
    load_canonical_roles,
    render_antigravity_agent,
    render_claude_agent,
    render_codex_config_toml,
    render_plugin_mcp_config,
    sync_adapters,
)
from tests.factories import REPO_ROOT


def _write_minimal_canonical_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")
    skill_dir = root / ".agents" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: demo\n---\nBody\n",
        encoding="utf-8",
    )
    roles_dir = root / ".agents" / "roles"
    roles_dir.mkdir(parents=True)
    (roles_dir / "critic-reviewer.toml").write_text(
        "\n".join(
            [
                'name = "critic-reviewer"',
                'description = "Independent read-only critic"',
                'access = "read-only"',
                'fork_turns = "none"',
                'antigravity_tools = ["read_file"]',
                'antigravity_command_policy = "off"',
                'claude_tools = ["Read"]',
                'claude_disallowed_tools = ["Write", "Bash"]',
                'instructions = "Verify renders strictly."',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (root / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "3d-harness": {
                        "command": "uv",
                        "args": ["run", "harness-mcp"],
                        "env": {"PYTHONUNBUFFERED": "1"},
                    }
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def test_load_canonical_roles_validates_all_error_paths(tmp_path: Path) -> None:
    """Missing roles dir, invalid TOML, and every schema field error are reported cleanly."""
    roles, errs = load_canonical_roles(tmp_path)
    assert roles == [] and any("Missing canonical roles directory" in e for e in errs)

    roles_dir = tmp_path / ".agents" / "roles"
    roles_dir.mkdir(parents=True)

    # Invalid TOML syntax
    (roles_dir / "broken.toml").write_text("name = [unclosed", encoding="utf-8")

    # Mismatched stem
    (roles_dir / "wrong-stem.toml").write_text('name = "other"\n', encoding="utf-8")

    # Non-kebab-case stem/name
    (roles_dir / "Bad_Name.toml").write_text('name = "Bad_Name"\n', encoding="utf-8")

    # Missing description
    (roles_dir / "no-desc.toml").write_text(
        'name = "no-desc"\ndescription = "  "\n', encoding="utf-8"
    )

    # Invalid access
    (roles_dir / "bad-access.toml").write_text(
        'name = "bad-access"\ndescription = "d"\naccess = "admin"\n', encoding="utf-8"
    )

    # Empty fork_turns
    (roles_dir / "bad-fork.toml").write_text(
        'name = "bad-fork"\ndescription = "d"\naccess = "read-only"\nfork_turns = ""\n',
        encoding="utf-8",
    )

    # Empty antigravity_tools
    (roles_dir / "bad-agy-tools.toml").write_text(
        'name = "bad-agy-tools"\ndescription = "d"\naccess = "read-only"\nantigravity_tools = []\n',
        encoding="utf-8",
    )

    # Bad antigravity_command_policy
    (roles_dir / "bad-policy.toml").write_text(
        'name = "bad-policy"\ndescription = "d"\naccess = "read-only"\n'
        'antigravity_tools = ["read_file"]\nantigravity_command_policy = "always"\n',
        encoding="utf-8",
    )

    # Empty claude_tools
    (roles_dir / "bad-claude-tools.toml").write_text(
        'name = "bad-claude-tools"\ndescription = "d"\naccess = "read-only"\n'
        'antigravity_tools = ["read_file"]\nclaude_tools = []\n',
        encoding="utf-8",
    )

    # Bad claude_disallowed_tools
    (roles_dir / "bad-disallowed.toml").write_text(
        'name = "bad-disallowed"\ndescription = "d"\naccess = "read-only"\n'
        'antigravity_tools = ["read_file"]\nclaude_tools = ["Read"]\n'
        'claude_disallowed_tools = [123]\n',
        encoding="utf-8",
    )

    # Empty instructions
    (roles_dir / "no-instr.toml").write_text(
        'name = "no-instr"\ndescription = "d"\naccess = "read-only"\n'
        'antigravity_tools = ["read_file"]\nclaude_tools = ["Read"]\ninstructions = " "\n',
        encoding="utf-8",
    )

    roles, errs = load_canonical_roles(tmp_path)
    assert roles == []
    assert len(errs) == 11
    joined = "\n".join(errs)
    for expected in (
        "Invalid TOML",
        "must match filename stem",
        "kebab-case",
        "missing non-empty 'description'",
        "'access' must be",
        "'fork_turns'",
        "'antigravity_tools'",
        "'antigravity_command_policy'",
        "'claude_tools'",
        "'claude_disallowed_tools'",
        "missing non-empty 'instructions'",
    ):
        assert expected in joined


def test_load_canonical_mcp_server_error_paths_and_normalization(tmp_path: Path) -> None:
    """Validate missing/malformed .mcp.json error reporting and sorted env normalization."""
    spec, errs = load_canonical_mcp_server(tmp_path)
    assert spec is None and any("Missing canonical MCP config" in e for e in errs)

    mcp = tmp_path / ".mcp.json"
    mcp.write_text("{bad json", encoding="utf-8")
    assert load_canonical_mcp_server(tmp_path)[0] is None

    mcp.write_text(json.dumps({"mcpServers": {}}), encoding="utf-8")
    assert any("3d-harness" in e for e in load_canonical_mcp_server(tmp_path)[1])

    mcp.write_text(json.dumps({"mcpServers": {"3d-harness": "not-an-obj"}}), encoding="utf-8")
    assert any("must be an object" in e for e in load_canonical_mcp_server(tmp_path)[1])

    mcp.write_text(json.dumps({"mcpServers": {"3d-harness": {"command": ""}}}), encoding="utf-8")
    assert any("'command'" in e for e in load_canonical_mcp_server(tmp_path)[1])

    mcp.write_text(
        json.dumps({"mcpServers": {"3d-harness": {"command": "uv", "args": [1]}}}),
        encoding="utf-8",
    )
    assert any("'args'" in e for e in load_canonical_mcp_server(tmp_path)[1])

    mcp.write_text(
        json.dumps({"mcpServers": {"3d-harness": {"command": "uv", "env": {"A": 1}}}}),
        encoding="utf-8",
    )
    assert any("'env'" in e for e in load_canonical_mcp_server(tmp_path)[1])

    mcp.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "3d-harness": {
                        "command": "uv",
                        "args": ["run", "harness-mcp"],
                        "env": {"Z_VAR": "2", "A_VAR": "1"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    norm, ok_errs = load_canonical_mcp_server(tmp_path)
    assert ok_errs == [] and norm is not None
    assert list(norm["env"].keys()) == ["A_VAR", "Z_VAR"]


def test_render_agents_and_codex_toml_quotes_non_bare_env_keys() -> None:
    """Agent renders include policy/disallowedTools; Codex TOML quotes special env keys."""
    role_ro = CanonicalRole(
        name="critic-reviewer",
        description='Read-only "critic"',
        access="read-only",
        fork_turns="none",
        antigravity_tools=("read_file",),
        antigravity_command_policy="off",
        claude_tools=("Read", "Grep"),
        claude_disallowed_tools=("Write", "Bash"),
        instructions="Check all four sheets.",
    )
    role_rw = CanonicalRole(
        name="cad-worker",
        description="Builder",
        access="read-write",
        fork_turns="inherit",
        antigravity_tools=("read_file", "write_file"),
        antigravity_command_policy="default",
        claude_tools=("Read", "Write"),
        claude_disallowed_tools=(),
        instructions="Build geometry.",
    )

    agy_ro = render_antigravity_agent(role_ro)
    assert "commandExecutionPolicy: off" in agy_ro
    assert 'description: "Read-only \\"critic\\""' in agy_ro
    assert "commandExecutionPolicy: off" not in render_antigravity_agent(role_rw)

    cl_ro = render_claude_agent(role_ro)
    assert "disallowedTools: Write, Bash" in cl_ro
    assert "disallowedTools:" not in render_claude_agent(role_rw)

    mcp_spec = {
        "command": "uv",
        "args": ["run", "harness-mcp"],
        "env": {
            "PLAIN_KEY": "ok",
            "dotted.key": "v1",
            "key with space": 'val "quoted"',
        },
    }
    plugin_json = json.loads(render_plugin_mcp_config(mcp_spec))
    srv = plugin_json["mcpServers"]["harness"]
    assert srv["command"] == "/bin/sh"
    assert "${PLUGIN_ROOT}" in srv["args"]
    assert srv["args"][-2:] == ["run", "harness-mcp"]
    assert srv["env"] == mcp_spec["env"]

    # Non-uv custom command passes through directly
    custom_spec = {"command": "/usr/bin/custom-mcp", "args": ["--stdio"], "env": {}}
    custom_plugin = json.loads(render_plugin_mcp_config(custom_spec))
    assert custom_plugin["mcpServers"]["harness"] == custom_spec

    # Empty env omits [mcp_servers."3d-harness".env] table cleanly
    empty_env_toml = render_codex_config_toml(
        {"command": "uv", "args": ["run", "harness-mcp"], "env": {}}, [role_ro]
    )
    assert '[mcp_servers."3d-harness".env]' not in empty_env_toml
    parsed_empty = tomllib.loads(empty_env_toml)
    assert parsed_empty["mcp_servers"]["3d-harness"]["command"] == "uv"

    toml_text = render_codex_config_toml(mcp_spec, [role_ro, role_rw])
    parsed = tomllib.loads(toml_text)
    env_tbl = parsed["mcp_servers"]["3d-harness"]["env"]
    assert env_tbl == mcp_spec["env"]
    assert "PLAIN_KEY = " in toml_text
    assert '"dotted.key" = ' in toml_text
    assert '"key with space" = ' in toml_text
    assert parsed["agents"]["critic-reviewer"]["config_file"] == (
        "generated-agents/critic-reviewer.toml"
    )


def test_codex_role_never_generates_half_a_model_selection(tmp_path: Path) -> None:
    _write_minimal_canonical_repo(tmp_path)
    role = tmp_path / ".agents" / "roles" / "critic-reviewer.toml"
    original = role.read_text(encoding="utf-8")
    for pair in (
        'codex_model = "gpt-6.2-sol"',
        'codex_reasoning_effort = "high"',
        'codex_model = "gpt-6.3-astra"\ncodex_reasoning_effort = "max"',
    ):
        role.write_text(original + pair + "\n", encoding="utf-8")
        roles, errors = load_canonical_roles(tmp_path)
        assert not roles and any("codex_reasoning_effort" in error for error in errors)


def test_codex_role_files_match_canonical_instructions_and_tool_boundaries() -> None:
    roles, errors = load_canonical_roles(REPO_ROOT)
    assert not errors
    codex = REPO_ROOT / ".codex"
    config = tomllib.loads((codex / "config.toml").read_text(encoding="utf-8"))
    assert set(config["agents"]) == {"max_threads", *(r.name for r in roles)}

    for role in roles:
        path = codex / config["agents"][role.name]["config_file"]
        assert path.parent == REPO_ROOT / CODEX_ROLE_DIR
        generated = tomllib.loads(path.read_text(encoding="utf-8"))
        assert generated["name"] == role.name
        assert generated["model"] == role.codex_model
        assert generated["model_reasoning_effort"] == role.codex_reasoning_effort
        assert role.codex_model in {"gpt-6.2-sol", "gpt-6.3-astra"}
        assert role.codex_reasoning_effort in {"medium", "high", "xhigh"}
        assert generated["developer_instructions"] == role.instructions
        server = generated["mcp_servers"]["3d-harness"]
        assert tuple(server["enabled_tools"]) == role.mcp_tools
        assert role.fork_turns == "none"
        if role.name == "critic-reviewer":
            assert server["args"][-2:] == ["--role", "critic"]
            assert set(server["enabled_tools"]) == {"get_iteration_evidence", "log_critic_review"}
        else:
            assert server["args"][-2:] == ["--role", "builder"]
            assert "log_critic_review" not in server["enabled_tools"]
        sandbox = "workspace-write" if role.name == "cad-worker" else "read-only"
        assert generated["sandbox_mode"] == sandbox


def test_sync_adapters_writes_prunes_empty_dirs_and_reports_missing_sources(tmp_path: Path) -> None:
    """sync_adapters syncs, prunes stale files + empty subdirs, and reports missing canonicals."""
    # Missing canonical files returns ok=False with errors
    empty_rep = sync_adapters(tmp_path / "empty", check=True)
    assert empty_rep.ok is False and empty_rep.errors

    repo = tmp_path / "repo"
    _write_minimal_canonical_repo(repo)

    # First check detects missing mirrors
    pre = sync_adapters(repo, check=True)
    assert pre.ok is False and pre.drifted

    # Sync writes all mirrors
    res = sync_adapters(repo, check=False)
    assert res.ok is True and res.written
    assert sync_adapters(repo, check=True).ok is True

    # Stale file nested inside an extra subdirectory gets removed along with its empty parent dir
    stale_dir = repo / "plugin" / "skills" / "obsolete-skill" / "nested"
    stale_dir.mkdir(parents=True)
    stale_file = stale_dir / "old.md"
    stale_file.write_text("stale", encoding="utf-8")
    # Local roles outside the dedicated generated directory belong to the operator.
    local_role = repo / ".codex" / "agents" / "my-role.toml"
    local_role.parent.mkdir()
    local_role.write_text('name = "my-role"\n', encoding="utf-8")

    drifted = sync_adapters(repo, check=True)
    assert drifted.ok is False and any("obsolete-skill" in d for d in drifted.drifted)

    pruned = sync_adapters(repo, check=False)
    assert pruned.ok is True
    assert not stale_file.exists()
    assert not (repo / "plugin" / "skills" / "obsolete-skill").exists()
    assert local_role.read_text(encoding="utf-8") == 'name = "my-role"\n'


def test_repo_cross_client_configs_are_portable_and_launch_under_minimal_path(
    tmp_path: Path,
) -> None:
    """Tracked client configs contain zero personal paths and run with minimal GUI PATH."""
    personal_path_re = re.compile(r"(?:/Users/|/home/|C:\\Users\\)[A-Za-z0-9._-]+")
    for rel in (
        ".mcp.json",
        ".codex/config.toml",
        "plugin/mcp_config.json",
        "plugin/hooks.json",
        "plugin/README.md",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert personal_path_re.search(text) is None, f"Hardcoded personal path in {rel}"

    # Simulate an installed Antigravity plugin dir outside the repo with a stripped launchd PATH
    installed = tmp_path / "installed-plugin"
    (installed / "hooks").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "plugin" / "hooks" / "pre_tool_guard.py",
        installed / "hooks" / "pre_tool_guard.py",
    )
    (installed / ".repo_root").write_text(f"{REPO_ROOT}\n", encoding="utf-8")

    uv_bin = shutil.which("uv")
    assert uv_bin is not None
    standard_uv_paths = (
        Path.home() / ".local" / "bin" / "uv",
        Path("/opt/homebrew/bin/uv"),
        Path("/usr/local/bin/uv"),
    )
    minimal_path = (
        "/usr/bin:/bin:/usr/sbin:/sbin"
        if any(p.is_file() for p in standard_uv_paths)
        else f"{Path(uv_bin).parent}:/usr/bin:/bin"
    )
    minimal_env = {
        "HOME": str(Path.home()),
        "PATH": minimal_path,
        "PLUGIN_ROOT": str(installed),
        "UV_NO_SYNC": "1",
        "UV_OFFLINE": "1",
    }
    for name in ("UV_PROJECT_ENVIRONMENT", "PYTHONPATH", "PYTHON_KEYRING_BACKEND"):
        if value := os.environ.get(name):
            minimal_env[name] = value

    # 1. Portable plugin/mcp_config.json launcher finds uv + repo and runs harness-mcp --help
    #    both when ${PLUGIN_ROOT} is expanded in args AND when passed unexpanded via env from an
    #    unrelated working directory (Antigravity GUI/launchd behavior).
    mcp_cfg = json.loads((REPO_ROOT / "plugin" / "mcp_config.json").read_text(encoding="utf-8"))
    srv = mcp_cfg["mcpServers"]["harness"]
    expanded_args = [
        str(installed) if a == "${PLUGIN_ROOT}" else a for a in srv["args"]
    ] + ["--help"]
    proc_mcp = subprocess.run(
        [srv["command"], *expanded_args],
        cwd=str(installed),
        env=minimal_env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert proc_mcp.returncode == 0, proc_mcp.stderr
    assert "harness-mcp" in proc_mcp.stdout or "usage:" in proc_mcp.stdout.lower()

    unrelated_cwd = tmp_path / "unrelated-cwd"
    unrelated_cwd.mkdir()
    proc_mcp_unexpanded = subprocess.run(
        [srv["command"], *srv["args"], "--help"],
        cwd=str(unrelated_cwd),
        env=minimal_env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert proc_mcp_unexpanded.returncode == 0, proc_mcp_unexpanded.stderr
    assert (
        "harness-mcp" in proc_mcp_unexpanded.stdout
        or "usage:" in proc_mcp_unexpanded.stdout.lower()
    )

    # 2. Portable plugin/hooks.json launcher finds uv + repo and denies raw MQTT :8883
    hooks_cfg = json.loads((REPO_ROOT / "plugin" / "hooks.json").read_text(encoding="utf-8"))
    hook_cmd = hooks_cfg["3d-harness-safety-guard"]["PreToolUse"][0]["hooks"][0]["command"]
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(REPO_ROOT),
        "toolCall": {
            "id": "call_portable",
            "name": "run_command",
            "args": {"CommandLine": "mosquitto_pub -h 192.168.1.50 -p 8883 -t x -m y"},
        },
    }
    proc_hook = subprocess.run(
        ["/bin/sh", "-c", hook_cmd],
        input=json.dumps(payload),
        cwd=str(installed),
        env=minimal_env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert proc_hook.returncode == 0, proc_hook.stderr
    assert json.loads(proc_hook.stdout)["decision"] == "deny"
    assert os.environ.get("HARNESS_REPO_ROOT") != str(installed)
