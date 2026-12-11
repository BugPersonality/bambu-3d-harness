"""Deterministic adapter codegen and filesystem mirror synchronizer.

Synchronizes canonical agent assets across Antigravity (``plugin/``), Claude Code
(``.claude/`` + ``CLAUDE.md``), and Codex (``.codex/config.toml``):
- ``AGENTS.md`` -> ``plugin/rules/AGENTS.md`` and ``CLAUDE.md`` (``@AGENTS.md``)
- ``.agents/skills/**`` -> ``.claude/skills/**`` and ``plugin/skills/**``
- ``.agents/roles/*.toml`` -> ``plugin/agents/*.md``, ``.claude/agents/*.md``
  and ``.codex/generated-agents/*.toml``
- ``.mcp.json`` -> ``plugin/mcp_config.json`` and ``.codex/config.toml``
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from harness.config import resolve_repo_root

PLUGIN_MCP_SERVER_KEY: Final[str] = "harness"
ROOT_MCP_SERVER_KEY: Final[str] = "3d-harness"
MCP_TOOL_PREFIX: Final[str] = f"mcp__{ROOT_MCP_SERVER_KEY}__"
CODEX_ROLE_DIR: Final[str] = ".codex/generated-agents"
IGNORED_MIRROR_NAMES: Final[frozenset[str]] = frozenset({".DS_Store", "__pycache__"})
KEBAB_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_TOML_BARE_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]+$")
_PORTABLE_UV_MCP_LAUNCHER_SH: Final[str] = (
    'ROOT="$1"; shift; '
    'case "$ROOT" in ""|\\$*) ROOT="$PLUGIN_ROOT"; [ -n "$ROOT" ] || ROOT="$PWD" ;; esac; '
    'REPO="$HARNESS_REPO_ROOT"; '
    'if [ -z "$REPO" ] && [ -f "$ROOT/.repo_root" ]; then REPO=$(cat "$ROOT/.repo_root"); fi; '
    'if [ -z "$REPO" ] && [ -f "$ROOT/../pyproject.toml" ]; then REPO="$ROOT/.."; fi; '
    '[ -n "$REPO" ] || REPO="$PWD"; '
    'export HARNESS_REPO_ROOT="$REPO"; '
    'UV=$(command -v uv 2>/dev/null || true); '
    'for p in "$HOME/.local/bin/uv" /opt/homebrew/bin/uv /usr/local/bin/uv; do '
    '[ -z "$UV" ] && [ -x "$p" ] && UV="$p"; '
    'done; '
    '[ -n "$UV" ] || { echo "3d-harness: uv not found on PATH or ~/.local/bin" >&2; exit 127; }; '
    'exec "$UV" --directory "$REPO" "$@"'
)


@dataclass(frozen=True)
class CanonicalRole:
    """Typed representation of a canonical role in ``.agents/roles/<name>.toml``."""

    name: str
    description: str
    access: str
    fork_turns: str
    antigravity_tools: tuple[str, ...]
    antigravity_command_policy: str
    claude_tools: tuple[str, ...]
    claude_disallowed_tools: tuple[str, ...]
    instructions: str
    codex_model: str | None = None
    codex_reasoning_effort: str | None = None

    @property
    def mcp_tools(self) -> tuple[str, ...]:
        """Share the canonical Harness allowlist between client adapters."""
        return tuple(
            name.removeprefix(MCP_TOOL_PREFIX)
            for name in self.claude_tools
            if name.startswith(MCP_TOOL_PREFIX)
        )


@dataclass
class SyncReport:
    """Result returned by :func:`sync_adapters`."""

    ok: bool
    written: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    drifted: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _yaml_quote_scalar(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_key(key: str) -> str:
    """Format a TOML key, quoting whenever non-bare characters are present."""
    return key if _TOML_BARE_KEY_RE.fullmatch(key) else _toml_quote(key)


def load_canonical_roles(repo_root: Path) -> tuple[list[CanonicalRole], list[str]]:
    """Load and validate all ``.agents/roles/*.toml`` definitions."""
    roles_dir = repo_root / ".agents" / "roles"
    roles: list[CanonicalRole] = []
    errors: list[str] = []

    if not roles_dir.is_dir():
        return [], [f"Missing canonical roles directory: {roles_dir}"]

    for toml_path in sorted(roles_dir.glob("*.toml")):
        try:
            raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            errors.append(f"Invalid TOML in {toml_path.relative_to(repo_root)}: {exc}")
            continue

        rel = str(toml_path.relative_to(repo_root))
        name = raw.get("name")
        desc = raw.get("description")
        access = raw.get("access")
        fork_turns = raw.get("fork_turns", "inherit")
        agy_tools = raw.get("antigravity_tools")
        agy_policy = raw.get("antigravity_command_policy", "default")
        claude_tools = raw.get("claude_tools")
        claude_disallowed = raw.get("claude_disallowed_tools", [])
        instructions = raw.get("instructions")
        model = raw.get("codex_model")
        effort = raw.get("codex_reasoning_effort")

        if not isinstance(name, str) or name != toml_path.stem:
            errors.append(f"{rel}: 'name' ({name!r}) must match filename stem {toml_path.stem!r}")
            continue
        if not KEBAB_RE.fullmatch(name):
            errors.append(f"{rel}: 'name' ({name!r}) must be lowercase kebab-case")
            continue
        if not isinstance(desc, str) or not desc.strip():
            errors.append(f"{rel}: missing non-empty 'description'")
            continue
        if access not in {"read-only", "read-write"}:
            errors.append(f"{rel}: 'access' must be 'read-only' or 'read-write', got {access!r}")
            continue
        if not isinstance(fork_turns, str) or not fork_turns.strip():
            errors.append(f"{rel}: 'fork_turns' must be a non-empty string")
            continue
        if not isinstance(agy_tools, list) or not agy_tools or not all(
            isinstance(t, str) and t.strip() for t in agy_tools
        ):
            errors.append(f"{rel}: 'antigravity_tools' must be a non-empty list of strings")
            continue
        if agy_policy not in {"off", "default"}:
            errors.append(
                f"{rel}: 'antigravity_command_policy' must be 'off' or 'default', "
                f"got {agy_policy!r}"
            )
            continue
        if not isinstance(claude_tools, list) or not claude_tools or not all(
            isinstance(t, str) and t.strip() for t in claude_tools
        ):
            errors.append(f"{rel}: 'claude_tools' must be a non-empty list of strings")
            continue
        if not isinstance(claude_disallowed, list) or not all(
            isinstance(t, str) and t.strip() for t in claude_disallowed
        ):
            errors.append(f"{rel}: 'claude_disallowed_tools' must be a list of strings")
            continue
        if not isinstance(instructions, str) or not instructions.strip():
            errors.append(f"{rel}: missing non-empty 'instructions'")
            continue
        if (model is not None or effort is not None) and (
            not isinstance(model, str)
            or not model.strip()
            or effort not in ("medium", "high", "xhigh")
        ):
            errors.append(
                f"{rel}: specify codex_model and codex_reasoning_effort together "
                "(medium, high or xhigh)"
            )
            continue

        roles.append(
            CanonicalRole(
                name=name,
                description=desc.strip(),
                access=access,
                fork_turns=fork_turns.strip(),
                antigravity_tools=tuple(t.strip() for t in agy_tools),
                antigravity_command_policy=agy_policy,
                claude_tools=tuple(t.strip() for t in claude_tools),
                claude_disallowed_tools=tuple(t.strip() for t in claude_disallowed),
                instructions=instructions.strip(),
                codex_model=model.strip() if model is not None else None,
                codex_reasoning_effort=effort,
            )
        )

    return roles, errors


def render_antigravity_agent(role: CanonicalRole) -> str:
    """Deterministically render ``plugin/agents/<role>.md`` from a canonical role."""
    lines = [
        "---",
        f"name: {role.name}",
        f"description: {_yaml_quote_scalar(role.description)}",
        "subagent: true",
        "mainAgent: false",
        f"tools: [{', '.join(role.antigravity_tools)}]",
    ]
    if role.antigravity_command_policy == "off":
        lines.append("commandExecutionPolicy: off")
    lines.extend(["---", "", role.instructions, ""])
    return "\n".join(lines)


def render_claude_agent(role: CanonicalRole) -> str:
    """Deterministically render ``.claude/agents/<role>.md`` from a canonical role."""
    lines = [
        "---",
        f"name: {role.name}",
        f"description: {_yaml_quote_scalar(role.description)}",
        f"tools: {', '.join(role.claude_tools)}",
    ]
    if role.claude_disallowed_tools:
        lines.append(f"disallowedTools: {', '.join(role.claude_disallowed_tools)}")
    lines.extend(["---", "", role.instructions, ""])
    return "\n".join(lines)


def load_canonical_mcp_server(repo_root: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """Read the canonical MCP server spec from root ``.mcp.json``."""
    mcp_path = repo_root / ".mcp.json"
    if not mcp_path.is_file():
        return None, [f"Missing canonical MCP config: {mcp_path}"]
    try:
        data = json.loads(mcp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"Invalid JSON in .mcp.json: {exc}"]

    servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers, dict) or ROOT_MCP_SERVER_KEY not in servers:
        return None, [f".mcp.json must define mcpServers.{ROOT_MCP_SERVER_KEY!r}"]

    spec = servers[ROOT_MCP_SERVER_KEY]
    if not isinstance(spec, dict):
        return None, [f".mcp.json mcpServers.{ROOT_MCP_SERVER_KEY!r} must be an object"]
    cmd = spec.get("command")
    args = spec.get("args", [])
    env = spec.get("env", {})
    if not isinstance(cmd, str) or not cmd.strip():
        return None, [".mcp.json server 'command' must be a non-empty string"]
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        return None, [".mcp.json server 'args' must be a list of strings"]
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        return None, [".mcp.json server 'env' must be a string-to-string mapping"]

    normalized: dict[str, Any] = {
        "command": cmd,
        "args": list(args),
        "env": dict(sorted(env.items())),
    }
    return normalized, []


def render_plugin_mcp_config(server_spec: dict[str, Any]) -> str:
    """Deterministically render ``plugin/mcp_config.json`` from canonical MCP spec.

    When canonical ``.mcp.json`` uses portable ``command = "uv"`` (without an
    explicit ``--directory``), wraps it in a portable POSIX shell launcher that
    resolves ``uv`` (including GUI launchd sessions without ``~/.local/bin`` on
    ``PATH``) and locates the repository via ``HARNESS_REPO_ROOT``, the
    install-time ``${PLUGIN_ROOT}/.repo_root`` pointer, or ``${PLUGIN_ROOT}/..``.
    """
    cmd = str(server_spec["command"])
    args = list(server_spec["args"])
    env = dict(server_spec["env"])
    if cmd == "uv" and "--directory" not in args:
        entry: dict[str, Any] = {
            "command": "/bin/sh",
            "args": [
                "-c",
                _PORTABLE_UV_MCP_LAUNCHER_SH,
                "harness-mcp-launcher",
                "${PLUGIN_ROOT}",
                *args,
            ],
            "env": env,
        }
    else:
        entry = {
            "command": cmd,
            "args": args,
            "env": env,
        }
    payload = {"mcpServers": {PLUGIN_MCP_SERVER_KEY: entry}}
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _codex_mcp_lines(server_spec: dict[str, Any], role: CanonicalRole | None = None) -> list[str]:
    server_table = f"mcp_servers.{_toml_quote(ROOT_MCP_SERVER_KEY)}"
    args = list(server_spec["args"])
    if role is not None:
        args.extend(["--role", "critic" if role.name == "critic-reviewer" else "builder"])
    lines = [
        f"[{server_table}]",
        f"command = {_toml_quote(server_spec['command'])}",
        f"args = [{', '.join(_toml_quote(arg) for arg in args)}]",
    ]
    if role is not None:
        lines.append(f"enabled_tools = [{', '.join(_toml_quote(t) for t in role.mcp_tools)}]")
    if server_spec["env"]:
        lines.extend(["", f"[{server_table}.env]"])
        for env_key, env_val in sorted(server_spec["env"].items()):
            lines.append(f"{_toml_key(env_key)} = {_toml_quote(env_val)}")
    return lines


def render_codex_config_toml(
    server_spec: dict[str, Any],
    roles: Sequence[CanonicalRole],
) -> str:
    """Render project configuration with role files relative to ``.codex``."""
    lines = [
        "# Generated by scripts/sync_adapters.py. Edit .mcp.json or .agents/roles/.",
        "features.multi_agent_v2 = true",
        "",
        "[agents]",
        "max_threads = 8",
        "",
    ]
    for role in roles:
        config_path = (Path(CODEX_ROLE_DIR) / f"{role.name}.toml").relative_to(".codex")
        lines.extend(
            [
                f"[agents.{_toml_quote(role.name)}]",
                f"description = {_toml_quote(role.description)}",
                f"config_file = {_toml_quote(config_path.as_posix())}",
                "",
            ]
        )
    lines.extend(_codex_mcp_lines(server_spec))
    lines.append("")
    return "\n".join(lines)


def _render_codex_agent(server_spec: dict[str, Any], role: CanonicalRole) -> str:
    sandbox = "read-only" if role.access == "read-only" else "workspace-write"
    lines = [
        "# Generated by scripts/sync_adapters.py. Edit .agents/roles/.",
        f"name = {_toml_quote(role.name)}",
        f"description = {_toml_quote(role.description)}",
        f"sandbox_mode = {_toml_quote(sandbox)}",
    ]
    if role.codex_model and role.codex_reasoning_effort:
        lines += [
            f"model = {_toml_quote(role.codex_model)}",
            f"model_reasoning_effort = {_toml_quote(role.codex_reasoning_effort)}",
        ]
    lines += [
        f"developer_instructions = {_toml_quote(role.instructions)}",
        "",
        *_codex_mcp_lines(server_spec, role),
        "",
    ]
    return "\n".join(lines)


def _collect_tree_bytes(base_dir: Path) -> dict[str, bytes]:
    """Collect relative POSIX file paths -> raw bytes inside ``base_dir``."""
    result: dict[str, bytes] = {}
    if not base_dir.is_dir():
        return result
    for path in sorted(base_dir.rglob("*")):
        if any(part in IGNORED_MIRROR_NAMES for part in path.relative_to(base_dir).parts):
            continue
        if path.is_file():
            rel = path.relative_to(base_dir).as_posix()
            result[rel] = path.read_bytes()
    return result


def compute_expected_adapter_files(
    repo_root: Path,
) -> tuple[dict[str, bytes], tuple[str, ...], list[str]]:
    """Compute exact expected bytes for every adapter-synced file and managed directories.

    Returns ``(expected_files_map, managed_mirror_dirs, errors)``.
    """
    errors: list[str] = []
    expected: dict[str, bytes] = {}

    agents_md_path = repo_root / "AGENTS.md"
    if not agents_md_path.is_file():
        errors.append("Missing canonical root AGENTS.md")
    else:
        expected["plugin/rules/AGENTS.md"] = agents_md_path.read_bytes()

    expected["CLAUDE.md"] = b"@AGENTS.md\n"

    # Canonical skills mirror -> .claude/skills/ and plugin/skills/
    skills_root = repo_root / ".agents" / "skills"
    if not skills_root.is_dir():
        errors.append("Missing canonical .agents/skills directory")
    else:
        skill_files = _collect_tree_bytes(skills_root)
        for rel, content in skill_files.items():
            expected[f".claude/skills/{rel}"] = content
            expected[f"plugin/skills/{rel}"] = content

    # Canonical roles -> plugin/agents/*.md and .claude/agents/*.md
    roles, role_errors = load_canonical_roles(repo_root)
    errors.extend(role_errors)
    for role in roles:
        expected[f"plugin/agents/{role.name}.md"] = render_antigravity_agent(role).encode("utf-8")
        expected[f".claude/agents/{role.name}.md"] = render_claude_agent(role).encode("utf-8")

    # Canonical MCP -> plugin/mcp_config.json and .codex/config.toml
    mcp_spec, mcp_errors = load_canonical_mcp_server(repo_root)
    errors.extend(mcp_errors)
    if mcp_spec is not None:
        expected["plugin/mcp_config.json"] = render_plugin_mcp_config(mcp_spec).encode("utf-8")
        expected[".codex/config.toml"] = render_codex_config_toml(mcp_spec, roles).encode("utf-8")
        for role in roles:
            expected[f"{CODEX_ROLE_DIR}/{role.name}.toml"] = _render_codex_agent(
                mcp_spec, role
            ).encode("utf-8")

    managed_dirs: tuple[str, ...] = (
        CODEX_ROLE_DIR,
        ".claude/skills",
        ".claude/agents",
        "plugin/skills",
        "plugin/agents",
        "plugin/rules",
    )
    return expected, managed_dirs, errors


def sync_adapters(repo_root: Path | None = None, *, check: bool = False) -> SyncReport:
    """Deterministically sync (or ``--check``) adapter mirrors across all 3 runtimes."""
    root = (repo_root or resolve_repo_root()).resolve()
    expected, managed_dirs, errors = compute_expected_adapter_files(root)
    if errors:
        return SyncReport(ok=False, errors=errors)

    written: list[str] = []
    removed: list[str] = []
    drifted: list[str] = []

    # 1. Check/write expected files
    for rel_posix, target_bytes in sorted(expected.items()):
        dest = root / rel_posix
        current = dest.read_bytes() if dest.is_file() else None
        if current != target_bytes:
            if check:
                drifted.append(rel_posix)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(target_bytes)
                written.append(rel_posix)

    # 2. Detect/prune stale files inside managed mirror directories
    expected_set = set(expected.keys())
    for managed in managed_dirs:
        mdir = root / managed
        if not mdir.is_dir():
            continue
        for existing in sorted(mdir.rglob("*")):
            if any(part in IGNORED_MIRROR_NAMES for part in existing.relative_to(mdir).parts):
                continue
            if existing.is_file():
                rel_posix = existing.relative_to(root).as_posix()
                if rel_posix not in expected_set:
                    if check:
                        drifted.append(f"{rel_posix} (stale extra file)")
                    else:
                        existing.unlink()
                        removed.append(rel_posix)
        if not check:
            for sub in sorted(mdir.rglob("*"), reverse=True):
                if sub.is_dir() and not any(sub.iterdir()):
                    sub.rmdir()

    if check:
        return SyncReport(ok=len(drifted) == 0, drifted=drifted)
    return SyncReport(ok=True, written=written, removed=removed)


__all__ = [
    "IGNORED_MIRROR_NAMES",
    "KEBAB_RE",
    "PLUGIN_MCP_SERVER_KEY",
    "ROOT_MCP_SERVER_KEY",
    "CanonicalRole",
    "SyncReport",
    "compute_expected_adapter_files",
    "load_canonical_mcp_server",
    "load_canonical_roles",
    "render_antigravity_agent",
    "render_claude_agent",
    "render_codex_config_toml",
    "render_plugin_mcp_config",
    "sync_adapters",
]
