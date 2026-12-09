"""Instruction, skill, role, plugin manifest, and adapter parity validator.

CLI entry point: ``python -m harness.validators.instruction_qa [--repo-root PATH] [--json]``

Enforces:
- ``AGENTS.md <= 100`` lines (no YAML frontmatter, zero direct ``references/`` links)
- ``CLAUDE.md`` strictly ``@AGENTS.md`` (1 line)
- Workshop markdown budgets (``maker.md <= 60L``, ``printer-profile.md <= 120L``)
- All 6 modular skills (``SKILL.md < 300L``, valid YAML frontmatter, zero orphan ``references/``)
- All 4 canonical roles (``.agents/roles/*.toml``)
- Valid Antigravity ``plugin/plugin.json`` (strictly 10 allowed top-level keys, zero unknowns),
  ``plugin/hooks.json``, ``plugin/mcp_config.json``, ``.mcp.json``, and ``.codex/config.toml``
- Byte-exact parity across ``.agents/``, ``.claude/``, and ``plugin/``
- Dynamic numeric/threshold consistency against ``workshop/printer-calibration.json`` and
  ``src/harness/config.py``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import ValidationError

from harness.config import (
    AGENTS_MD_MAX_LINES,
    MAKER_MD_MAX_LINES,
    PRINTER_PROFILE_MD_MAX_LINES,
    SKILL_MD_MAX_LINES,
    WALL_HARD_FAIL_MM,
    WALL_WARN_MM,
    get_calibration_path,
    get_workshop_dir,
    resolve_repo_root,
)
from harness.contracts import CalibrationProfile

EXPECTED_SKILLS: Final[tuple[str, ...]] = (
    "intake-and-routing",
    "parametric-cad-build123d",
    "organic-and-hybrid-3d",
    "dfam-bambu-p2s",
    "visual-critic-review",
    "print-postmortem-retro",
)

EXPECTED_ROLES: Final[tuple[str, ...]] = (
    "research-scout",
    "design-architect",
    "cad-worker",
    "critic-reviewer",
)

ALLOWED_PLUGIN_JSON_KEYS: Final[frozenset[str]] = frozenset(
    {
        "name",
        "description",
        "logo",
        "suggestedPrompts",
        "displayName",
        "version",
        "author",
        "homepage",
        "repository",
        "disabled",
    }
)

ALLOWED_LOGO_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".png", ".svg", ".jpg", ".jpeg", ".webp"}
)

AGENTS_MD_MAX_BYTES: Final[int] = 24_000
PLUGIN_NAME: Final[str] = "3d-harness"
PLUGIN_MCP_SERVER_KEY: Final[str] = "harness"
ROOT_MCP_SERVER_KEY: Final[str] = "3d-harness"

_IGNORED_MIRROR_NAMES: Final[frozenset[str]] = frozenset({".DS_Store", "__pycache__"})
_KEBAB_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_FRONTMATTER_RE: Final[re.Pattern[str]] = re.compile(
    r"\A---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL
)
_MD_REF_LINK_RE: Final[re.Pattern[str]] = re.compile(
    r"\[[^\]]*\]\((?:\./)?(references/[^)#\s]+)\)"
)
_ANY_REF_PATH_RE: Final[re.Pattern[str]] = re.compile(r"(?:^|[\s(`\"'/])references/[^\s)`\"']+")
_ENV_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(r"\$\{([^}]+)\}")
_ALLOWED_PLUGIN_PLACEHOLDERS: Final[frozenset[str]] = frozenset({"PLUGIN_ROOT", "PLUGIN_DATA"})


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


@dataclass
class SyncReport:
    """Result returned by :func:`sync_adapters`."""

    ok: bool
    written: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    drifted: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class InstructionQAReport:
    """Structured result from running :func:`run_instruction_qa`."""

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    line_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "line_counts": dict(self.line_counts),
        }


def _count_lines(text: str) -> int:
    return len(text.splitlines())


def _parse_frontmatter(text: str) -> tuple[dict[str, Any] | None, str, str | None]:
    """Parse leading YAML frontmatter, returning ``(data, body, error)``."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return None, text, None
    raw_yaml = match.group(1)
    body = text[match.end() :]
    try:
        loaded = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        return None, body, f"Invalid YAML frontmatter: {exc}"
    if not isinstance(loaded, dict):
        return None, body, "YAML frontmatter must be a mapping"
    return loaded, body, None


def _yaml_quote_scalar(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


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

        if not isinstance(name, str) or name != toml_path.stem:
            errors.append(f"{rel}: 'name' ({name!r}) must match filename stem {toml_path.stem!r}")
            continue
        if not _KEBAB_RE.fullmatch(name):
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


def _load_canonical_mcp_server(repo_root: Path) -> tuple[dict[str, Any] | None, list[str]]:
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
    """Deterministically render ``plugin/mcp_config.json`` from canonical MCP spec."""
    payload = {
        "mcpServers": {
            PLUGIN_MCP_SERVER_KEY: {
                "command": server_spec["command"],
                "args": list(server_spec["args"]),
                "env": dict(server_spec["env"]),
            }
        }
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def render_codex_config_toml(
    server_spec: dict[str, Any],
    roles: Sequence[CanonicalRole],
) -> str:
    """Deterministically render ``.codex/config.toml`` synced with ``.mcp.json`` and roles."""
    args_literal = ", ".join(_toml_quote(a) for a in server_spec["args"])
    lines = [
        "# Generated deterministically by scripts/sync_adapters.py — do not hand-edit.",
        "# Synchronized with .mcp.json, .agents/roles/*.toml, and plugin/mcp_config.json.",
        "features.multi_agent_v2 = true",
        "",
        "[agents]",
        "enabled = true",
        "max_concurrent_threads_per_session = 8",
        "",
    ]
    for role in roles:
        lines.extend(
            [
                f'[agents.roles.{_toml_quote(role.name)}]',
                f'description = {_toml_quote(role.description)}',
                f'config_file = {_toml_quote(f".agents/roles/{role.name}.toml")}',
                "",
            ]
        )

    lines.extend(
        [
            f'[mcp_servers.{_toml_quote(ROOT_MCP_SERVER_KEY)}]',
            f'command = {_toml_quote(server_spec["command"])}',
            f"args = [{args_literal}]",
            "",
            f'[mcp_servers.{_toml_quote(ROOT_MCP_SERVER_KEY)}.env]',
        ]
    )
    for env_key, env_val in sorted(server_spec["env"].items()):
        lines.append(f"{env_key} = {_toml_quote(env_val)}")
    lines.append("")
    return "\n".join(lines)


def _collect_tree_bytes(base_dir: Path) -> dict[str, bytes]:
    """Collect relative POSIX file paths -> raw bytes inside ``base_dir``."""
    result: dict[str, bytes] = {}
    if not base_dir.is_dir():
        return result
    for path in sorted(base_dir.rglob("*")):
        if any(part in _IGNORED_MIRROR_NAMES for part in path.relative_to(base_dir).parts):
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
    mcp_spec, mcp_errors = _load_canonical_mcp_server(repo_root)
    errors.extend(mcp_errors)
    if mcp_spec is not None:
        expected["plugin/mcp_config.json"] = render_plugin_mcp_config(mcp_spec).encode("utf-8")
        expected[".codex/config.toml"] = render_codex_config_toml(mcp_spec, roles).encode("utf-8")

    managed_dirs: tuple[str, ...] = (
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
            if any(part in _IGNORED_MIRROR_NAMES for part in existing.relative_to(mdir).parts):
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
            # Remove empty leftover subdirectories bottom-up
            for sub in sorted(mdir.rglob("*"), reverse=True):
                if sub.is_dir() and not any(sub.iterdir()):
                    sub.rmdir()

    if check:
        return SyncReport(ok=len(drifted) == 0, drifted=drifted)
    return SyncReport(ok=True, written=written, removed=removed)


def _find_disallowed_placeholders(obj: Any) -> list[str]:
    """Recursively find ``${VAR}`` placeholders outside ``PLUGIN_ROOT`` / ``PLUGIN_DATA``."""
    found: list[str] = []
    if isinstance(obj, str):
        for match in _ENV_PLACEHOLDER_RE.finditer(obj):
            var_name = match.group(1)
            if var_name not in _ALLOWED_PLUGIN_PLACEHOLDERS:
                found.append(match.group(0))
    elif isinstance(obj, dict):
        for val in obj.values():
            found.extend(_find_disallowed_placeholders(val))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_find_disallowed_placeholders(item))
    return found


def _format_num(val: float) -> str:
    if val == int(val):
        return str(int(val))
    return f"{val:g}"


def _contains_token_number(text: str, val: float, *, suffix_pattern: str = r"") -> bool:
    """Match a calibrated number in prose (supports e.g. ``0.12`` or ``0.12 mm`` or ``48 °C``)."""
    # Format both exact 2-decimal (if needed) and compact forms
    candidates = {f"{val:.2f}", f"{val:.1f}", _format_num(val)}
    for cand in candidates:
        # Only allow candidate if numerically identical to val
        if abs(float(cand) - val) > 1e-6:
            continue
        pat = rf"(?<![0-9.]){re.escape(cand)}{suffix_pattern}(?![0-9])"
        if re.search(pat, text):
            return True
    return False


def _validate_plugin_files(repo_root: Path, errors: list[str]) -> None:
    plugin_dir = repo_root / "plugin"
    manifest_path = plugin_dir / "plugin.json"
    if not manifest_path.is_file():
        errors.append("Missing plugin/plugin.json")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid JSON in plugin/plugin.json: {exc}")
        else:
            if not isinstance(manifest, dict):
                errors.append("plugin/plugin.json root must be a JSON object")
            else:
                unknown = sorted(set(manifest.keys()) - ALLOWED_PLUGIN_JSON_KEYS)
                if unknown:
                    errors.append(
                        f"plugin/plugin.json contains disallowed top-level key(s): {unknown}"
                    )
                if manifest.get("name") != PLUGIN_NAME:
                    errors.append(
                        f"plugin/plugin.json 'name' must be {PLUGIN_NAME!r}, "
                        f"got {manifest.get('name')!r}"
                    )
                if not isinstance(manifest.get("displayName"), str) or not manifest[
                    "displayName"
                ].strip():
                    errors.append("plugin/plugin.json must define non-empty 'displayName'")
                if not isinstance(manifest.get("description"), str) or not manifest[
                    "description"
                ].strip():
                    errors.append("plugin/plugin.json must define non-empty 'description'")
                if manifest.get("disabled") is True:
                    errors.append("plugin/plugin.json must not ship with disabled=true")

                logo = manifest.get("logo")
                if not isinstance(logo, str) or not logo.strip():
                    errors.append("plugin/plugin.json must define relative 'logo' path")
                else:
                    if logo.startswith("/") or "://" in logo or ".." in Path(logo).parts:
                        errors.append(
                            f"plugin/plugin.json 'logo' ({logo!r}) must be a safe relative path"
                        )
                    elif Path(logo).suffix.lower() not in ALLOWED_LOGO_SUFFIXES:
                        errors.append(
                            f"plugin/plugin.json 'logo' ({logo!r}) has unsupported extension"
                        )
                    elif not (plugin_dir / logo).is_file():
                        errors.append(f"plugin/plugin.json 'logo' file missing: plugin/{logo}")

                prompts = manifest.get("suggestedPrompts")
                if (
                    not isinstance(prompts, list)
                    or not (1 <= len(prompts) <= 3)
                    or not all(isinstance(p, str) and p.strip() for p in prompts)
                ):
                    errors.append(
                        "plugin/plugin.json 'suggestedPrompts' must contain 1..3 non-empty strings"
                    )

    # Validate plugin/hooks.json
    hooks_path = plugin_dir / "hooks.json"
    if not hooks_path.is_file():
        errors.append("Missing plugin/hooks.json at plugin root")
    else:
        try:
            hooks_cfg = json.loads(hooks_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid JSON in plugin/hooks.json: {exc}")
        else:
            if not isinstance(hooks_cfg, dict) or not hooks_cfg:
                errors.append("plugin/hooks.json must be a non-empty JSON object of named hooks")
            else:
                has_pre_tool_use = False
                for hook_name, spec in hooks_cfg.items():
                    if not isinstance(spec, dict):
                        errors.append(f"plugin/hooks.json[{hook_name!r}] must be an object")
                        continue
                    pre_list = spec.get("PreToolUse")
                    if pre_list is None:
                        continue
                    if not isinstance(pre_list, list) or not pre_list:
                        errors.append(
                            f"plugin/hooks.json[{hook_name!r}].PreToolUse must be a non-empty list"
                        )
                        continue
                    for idx, group in enumerate(pre_list):
                        if not isinstance(group, dict):
                            errors.append(
                                f"plugin/hooks.json[{hook_name!r}].PreToolUse[{idx}] "
                                "must be an object"
                            )
                            continue
                        matcher = group.get("matcher")
                        handlers = group.get("hooks")
                        if not isinstance(matcher, str):
                            errors.append(
                                f"plugin/hooks.json[{hook_name!r}].PreToolUse[{idx}] "
                                "requires string 'matcher'"
                            )
                        elif matcher != "*":
                            try:
                                re.compile(matcher)
                            except re.error as exc:
                                errors.append(
                                    f"plugin/hooks.json[{hook_name!r}].PreToolUse[{idx}] "
                                    f"has invalid regex matcher {matcher!r}: {exc}"
                                )
                        if not isinstance(handlers, list) or not handlers:
                            errors.append(
                                f"plugin/hooks.json[{hook_name!r}].PreToolUse[{idx}] "
                                "requires non-empty 'hooks' list"
                            )
                            continue
                        for h_idx, handler in enumerate(handlers):
                            if not isinstance(handler, dict):
                                errors.append(
                                    f"plugin/hooks.json[{hook_name!r}].PreToolUse[{idx}]"
                                    f".hooks[{h_idx}] must be an object"
                                )
                                continue
                            h_type = handler.get("type", "command")
                            h_cmd = handler.get("command")
                            if h_type != "command":
                                errors.append(
                                    f"plugin/hooks.json[{hook_name!r}] unsupported hook type "
                                    f"{h_type!r}"
                                )
                            if not isinstance(h_cmd, str) or not h_cmd.strip():
                                errors.append(
                                    f"plugin/hooks.json[{hook_name!r}] hook missing 'command'"
                                )
                            else:
                                has_pre_tool_use = True
                if not has_pre_tool_use:
                    errors.append("plugin/hooks.json must configure at least one PreToolUse guard")

    guard_script = plugin_dir / "hooks" / "pre_tool_guard.py"
    if not guard_script.is_file():
        errors.append("Missing plugin/hooks/pre_tool_guard.py")

    # Validate plugin/mcp_config.json
    plugin_mcp_path = plugin_dir / "mcp_config.json"
    if not plugin_mcp_path.is_file():
        errors.append("Missing plugin/mcp_config.json")
    else:
        try:
            plugin_mcp = json.loads(plugin_mcp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid JSON in plugin/mcp_config.json: {exc}")
        else:
            servers = plugin_mcp.get("mcpServers") if isinstance(plugin_mcp, dict) else None
            if not isinstance(servers, dict) or PLUGIN_MCP_SERVER_KEY not in servers:
                errors.append(
                    f"plugin/mcp_config.json must define mcpServers.{PLUGIN_MCP_SERVER_KEY!r}"
                )
            else:
                srv = servers[PLUGIN_MCP_SERVER_KEY]
                if isinstance(srv, dict) and "variables" in srv:
                    errors.append(
                        "plugin/mcp_config.json must not declare 'variables' "
                        "(causes Antigravity plugin to start disabled)"
                    )
                bad_vars = _find_disallowed_placeholders(srv)
                if bad_vars:
                    errors.append(
                        f"plugin/mcp_config.json has unexpanded placeholders: {bad_vars}"
                    )

    # Validate .codex/config.toml parses cleanly
    codex_cfg_path = repo_root / ".codex" / "config.toml"
    if not codex_cfg_path.is_file():
        errors.append("Missing .codex/config.toml")
    else:
        try:
            codex_cfg = tomllib.loads(codex_cfg_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            errors.append(f"Invalid TOML in .codex/config.toml: {exc}")
        else:
            mcp_tbl = codex_cfg.get("mcp_servers")
            if not isinstance(mcp_tbl, dict) or ROOT_MCP_SERVER_KEY not in mcp_tbl:
                errors.append(
                    f".codex/config.toml must define [mcp_servers.{ROOT_MCP_SERVER_KEY!r}]"
                )


def _validate_calibration_consistency(
    repo_root: Path,
    agents_text: str,
    skill_texts: dict[str, str],
    errors: list[str],
) -> None:
    """Verify instruction prose matches ``workshop/printer-calibration.json`` dynamically."""
    cal_path = get_calibration_path(repo_root)
    if not cal_path.is_file():
        errors.append(f"Missing calibration profile: {cal_path}")
        return
    try:
        cal = CalibrationProfile.model_validate_json(cal_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        errors.append(f"Invalid workshop/printer-calibration.json: {exc}")
        return

    if cal.xy_hole_compensation_mm != 0.0:
        errors.append(
            "workshop/printer-calibration.json xy_hole_compensation_mm must be 0.0 "
            f"(got {cal.xy_hole_compensation_mm})"
        )

    dfam_text = skill_texts.get("dfam-bambu-p2s", "")
    cad_text = skill_texts.get("parametric-cad-build123d", "")
    organic_text = skill_texts.get("organic-and-hybrid-3d", "")
    retro_text = skill_texts.get("print-postmortem-retro", "")

    # 1. xy_hole_compensation_mm == 0.0 consistency across AGENTS.md, dfam, cad, retro
    zero_hole_re = re.compile(r"xy_hole_compensation_mm\s*(?:=|==)\s*0(?:\.0)?\b")
    nonzero_hole_re = re.compile(r"xy_hole_compensation_mm\s*(?:=|==)\s*(?!0(?:\.0)?\b)[0-9.]+")
    for label, txt in (
        ("AGENTS.md", agents_text),
        ("dfam-bambu-p2s/SKILL.md", dfam_text),
        ("parametric-cad-build123d/SKILL.md", cad_text),
        ("print-postmortem-retro/SKILL.md", retro_text),
    ):
        if txt and not zero_hole_re.search(txt):
            errors.append(f"{label} must explicitly state xy_hole_compensation_mm = 0.0")
        if txt and nonzero_hole_re.search(txt):
            errors.append(f"{label} contradicts xy_hole_compensation_mm = 0.0")

    # 2. Core numeric thresholds in AGENTS.md and dfam-bambu-p2s/SKILL.md
    dry_temp = cal.ams_pla_max_dry_temp_c
    plate_x = cal.build_volume_mm[0]
    cutter_x, cutter_y = cal.cutter_exclusion_zone_mm
    flush_pct = round(cal.ams_flush_warn_ratio * 100.0)

    for label, txt in (("AGENTS.md", agents_text), ("dfam-bambu-p2s/SKILL.md", dfam_text)):
        if not txt:
            continue
        if not _contains_token_number(txt, dry_temp, suffix_pattern=r"\s*°C"):
            errors.append(
                f"{label} missing PLA drying interlock limit ({_format_num(dry_temp)} °C)"
            )
        if not _contains_token_number(txt, plate_x):
            errors.append(f"{label} missing P2S build volume dimension ({_format_num(plate_x)} mm)")
        cutter_re = re.compile(
            rf"{re.escape(_format_num(cutter_x))}\s*[×x]\s*{re.escape(_format_num(cutter_y))}\s*mm"
        )
        if not cutter_re.search(txt):
            errors.append(
                f"{label} missing cutter exclusion zone "
                f"({_format_num(cutter_x)} × {_format_num(cutter_y)} mm)"
            )
        if not _contains_token_number(txt, WALL_HARD_FAIL_MM, suffix_pattern=r"\s*mm"):
            errors.append(f"{label} missing thin-wall hard-fail threshold ({WALL_HARD_FAIL_MM} mm)")
        if not _contains_token_number(txt, WALL_WARN_MM, suffix_pattern=r"\s*mm"):
            errors.append(f"{label} missing thin-wall warn threshold ({WALL_WARN_MM} mm)")
        if not _contains_token_number(txt, float(flush_pct), suffix_pattern=r"\s*%"):
            errors.append(f"{label} missing AMS flush warning ratio ({flush_pct}%)")
        if "gyroid" not in txt.lower():
            errors.append(f"{label} must specify Gyroid infill default")

        # Per-material clearances must match workshop/printer-calibration.json dynamically
        for mat_id in ("pla_basic", "petg_cf"):
            mat = cal.materials.get(mat_id)
            if mat is None:
                continue
            for fit_label, val in (
                ("press", mat.clearances.press_mm),
                ("snug", mat.clearances.snug_mm),
                ("sliding", mat.clearances.sliding_mm),
            ):
                if not _contains_token_number(txt, val):
                    errors.append(
                        f"{label} missing calibrated {mat_id} {fit_label} clearance ({val:.2f} mm)"
                    )

    # 3. Organic skill EU legal rule & flush warn consistency
    if organic_text:
        if "hunyuan3d" not in organic_text.lower() or not re.search(
            r"(?:forbidden|never|prohibited|ban)", organic_text, re.IGNORECASE
        ):
            errors.append("organic-and-hybrid-3d/SKILL.md must explicitly forbid Hunyuan3D in EU")
        if not _contains_token_number(organic_text, float(flush_pct), suffix_pattern=r"\s*%"):
            errors.append(
                f"organic-and-hybrid-3d/SKILL.md missing AMS flush warning threshold ({flush_pct}%)"
            )

    # 4. Zero agent self-approval rule in AGENTS.md
    if agents_text:
        for app_tool in ("app_start_print", "app_start_ams_drying"):
            if app_tool not in agents_text:
                errors.append(
                    f"AGENTS.md must explicitly document human-only boundary for {app_tool}"
                )


def run_instruction_qa(repo_root: Path | None = None) -> InstructionQAReport:
    """Run all instruction, skill, role, plugin, parity, and calibration QA checks."""
    root = (repo_root or resolve_repo_root()).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    line_counts: dict[str, int] = {}

    # 1. AGENTS.md checks
    agents_path = root / "AGENTS.md"
    agents_text = ""
    if not agents_path.is_file():
        errors.append("Missing root AGENTS.md")
    else:
        agents_bytes = agents_path.read_bytes()
        agents_text = agents_bytes.decode("utf-8")
        agents_lines = _count_lines(agents_text)
        line_counts["AGENTS.md"] = agents_lines
        if agents_lines > AGENTS_MD_MAX_LINES:
            errors.append(
                f"AGENTS.md exceeds {AGENTS_MD_MAX_LINES}-line budget ({agents_lines} lines)"
            )
        if len(agents_bytes) > AGENTS_MD_MAX_BYTES:
            errors.append(
                f"AGENTS.md exceeds {AGENTS_MD_MAX_BYTES}-byte Antigravity rule cap "
                f"({len(agents_bytes)} bytes)"
            )
        if _FRONTMATTER_RE.match(agents_text):
            errors.append(
                "AGENTS.md must be plain markdown without YAML frontmatter "
                "(required for plugin/rules/AGENTS.md)"
            )
        if _ANY_REF_PATH_RE.search(agents_text):
            errors.append(
                "AGENTS.md must not link directly into references/ directories "
                "(progressive disclosure violation)"
            )
        for skill_name in EXPECTED_SKILLS:
            if skill_name not in agents_text:
                errors.append(f"AGENTS.md missing routing pointer for skill {skill_name!r}")
        for role_name in EXPECTED_ROLES:
            if role_name not in agents_text:
                errors.append(f"AGENTS.md missing routing pointer for role {role_name!r}")

    # 2. CLAUDE.md check
    claude_path = root / "CLAUDE.md"
    if not claude_path.is_file():
        errors.append("Missing root CLAUDE.md")
    else:
        claude_text = claude_path.read_text(encoding="utf-8")
        line_counts["CLAUDE.md"] = _count_lines(claude_text)
        if claude_text.strip() != "@AGENTS.md" or _count_lines(claude_text) != 1:
            errors.append("CLAUDE.md must be exactly 1 line containing '@AGENTS.md'")

    # 3. Workshop markdown budgets
    workshop_dir = get_workshop_dir(root)
    for fname, max_lines in (
        ("maker.md", MAKER_MD_MAX_LINES),
        ("printer-profile.md", PRINTER_PROFILE_MD_MAX_LINES),
    ):
        fpath = workshop_dir / fname
        if fpath.is_file():
            lc = _count_lines(fpath.read_text(encoding="utf-8"))
            line_counts[f"workshop/{fname}"] = lc
            if lc > max_lines:
                errors.append(f"workshop/{fname} exceeds {max_lines}-line budget ({lc} lines)")

    # 4. Canonical skills checks (.agents/skills/<name>/SKILL.md + zero-orphan references/)
    skills_dir = root / ".agents" / "skills"
    skill_texts: dict[str, str] = {}
    if not skills_dir.is_dir():
        errors.append("Missing .agents/skills directory")
    else:
        found_skill_dirs = sorted(
            d.name for d in skills_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
        )
        for expected_skill in EXPECTED_SKILLS:
            if expected_skill not in found_skill_dirs:
                errors.append(f"Missing required skill directory: .agents/skills/{expected_skill}")

        for skill_name in found_skill_dirs:
            sdir = skills_dir / skill_name
            skill_md = sdir / "SKILL.md"
            if not skill_md.is_file():
                errors.append(f"Missing SKILL.md in .agents/skills/{skill_name}/")
                continue

            raw_text = skill_md.read_text(encoding="utf-8")
            skill_texts[skill_name] = raw_text
            lc = _count_lines(raw_text)
            line_counts[f".agents/skills/{skill_name}/SKILL.md"] = lc
            if lc >= SKILL_MD_MAX_LINES:
                errors.append(
                    f".agents/skills/{skill_name}/SKILL.md must be strictly < {SKILL_MD_MAX_LINES} "
                    f"lines (got {lc} lines)"
                )

            fm, body, fm_err = _parse_frontmatter(raw_text)
            if fm_err is not None:
                errors.append(f".agents/skills/{skill_name}/SKILL.md: {fm_err}")
            elif fm is None:
                errors.append(
                    f".agents/skills/{skill_name}/SKILL.md is missing required YAML frontmatter"
                )
            else:
                if fm.get("name") != skill_name:
                    errors.append(
                        f".agents/skills/{skill_name}/SKILL.md frontmatter name "
                        f"({fm.get('name')!r}) must match directory name {skill_name!r}"
                    )
                if not _KEBAB_RE.fullmatch(skill_name):
                    errors.append(f"Skill directory name {skill_name!r} must be kebab-case")
                desc = fm.get("description")
                if not isinstance(desc, str) or not desc.strip():
                    errors.append(
                        f".agents/skills/{skill_name}/SKILL.md requires non-empty 'description'"
                    )

            # Check broken ./references/... links inside SKILL.md
            for linked_rel in _MD_REF_LINK_RE.findall(body):
                target_ref = (sdir / linked_rel).resolve()
                if not target_ref.is_relative_to(sdir.resolve()) or not target_ref.is_file():
                    errors.append(
                        f".agents/skills/{skill_name}/SKILL.md references missing file "
                        f"{linked_rel!r}"
                    )

            # Zero-orphan check for every file inside references/
            refs_dir = sdir / "references"
            if refs_dir.is_dir():
                for ref_file in sorted(refs_dir.rglob("*")):
                    if not ref_file.is_file() or ref_file.name in _IGNORED_MIRROR_NAMES:
                        continue
                    rel_ref = ref_file.relative_to(sdir).as_posix()
                    if rel_ref not in body:
                        errors.append(
                            f"Orphan reference file not linked from "
                            f".agents/skills/{skill_name}/SKILL.md: {rel_ref}"
                        )

    # 5. Canonical 4 roles check
    roles, role_errors = load_canonical_roles(root)
    errors.extend(role_errors)
    role_map = {r.name: r for r in roles}
    for expected_role in EXPECTED_ROLES:
        if expected_role not in role_map:
            errors.append(f"Missing required canonical role: .agents/roles/{expected_role}.toml")
    critic = role_map.get("critic-reviewer")
    if critic is not None:
        if critic.access != "read-only":
            errors.append("critic-reviewer role must have access = 'read-only'")
        if critic.fork_turns != "none":
            errors.append("critic-reviewer role must have fork_turns = 'none' (clean context)")
        if critic.antigravity_command_policy != "off":
            errors.append("critic-reviewer role must have antigravity_command_policy = 'off'")
    for ro_role in ("research-scout", "design-architect", "critic-reviewer"):
        role_obj = role_map.get(ro_role)
        if role_obj is not None and role_obj.access != "read-only":
            errors.append(f"{ro_role} role must be read-only")

    # 6. Plugin manifests, hooks.json, mcp_config.json, .codex/config.toml
    _validate_plugin_files(root, errors)

    # 7. Byte-exact adapter parity check (.agents/ <-> .claude/ <-> plugin/, MCP configs)
    parity = sync_adapters(root, check=True)
    if not parity.ok:
        errors.extend(parity.errors)
        for drift in parity.drifted:
            errors.append(
                f"Adapter parity drift: {drift} (run `make sync-adapters` to synchronize)"
            )

    # 8. Numeric/threshold consistency against workshop/printer-calibration.json
    _validate_calibration_consistency(root, agents_text, skill_texts, errors)

    return InstructionQAReport(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        line_counts=line_counts,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m harness.validators.instruction_qa``."""
    parser = argparse.ArgumentParser(
        prog="instruction_qa",
        description="Validate AGENTS.md, skills, roles, plugin manifests, and adapter parity.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional repository root override.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON report.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_instruction_qa(args.repo_root)

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        if report.ok:
            print("instruction_qa: OK")
            for rel, lc in sorted(report.line_counts.items()):
                print(f"  {rel}: {lc} lines")
        else:
            print(f"instruction_qa: FAILED ({len(report.errors)} error(s))", file=sys.stderr)
            for err in report.errors:
                print(f"  - {err}", file=sys.stderr)
        for warn in report.warnings:
            print(f"  [warn] {warn}", file=sys.stderr)

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
