"""Direct unit tests for deterministic adapter codegen and mirror sync (adapter_sync.py)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from harness.adapter_sync import (
    CanonicalRole,
    load_canonical_mcp_server,
    load_canonical_roles,
    render_antigravity_agent,
    render_claude_agent,
    render_codex_config_toml,
    render_plugin_mcp_config,
    sync_adapters,
)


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
    assert "harness" in plugin_json["mcpServers"]

    toml_text = render_codex_config_toml(mcp_spec, [role_ro, role_rw])
    parsed = tomllib.loads(toml_text)
    env_tbl = parsed["mcp_servers"]["3d-harness"]["env"]
    assert env_tbl == mcp_spec["env"]
    assert "PLAIN_KEY = " in toml_text
    assert '"dotted.key" = ' in toml_text
    assert '"key with space" = ' in toml_text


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

    drifted = sync_adapters(repo, check=True)
    assert drifted.ok is False and any("obsolete-skill" in d for d in drifted.drifted)

    pruned = sync_adapters(repo, check=False)
    assert pruned.ok is True
    assert not stale_file.exists()
    assert not (repo / "plugin" / "skills" / "obsolete-skill").exists()
