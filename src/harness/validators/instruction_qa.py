"""Read-only structural validator for instructions, skills, roles, plugin manifests, and parity.

CLI entry point: ``python -m harness.validators.instruction_qa [--repo-root PATH] [--json]``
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
from typing import Any, Final, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    ValidationError,
    field_validator,
    model_validator,
)

from harness.adapter_sync import (
    CODEX_ROLE_DIR,
    MCP_TOOL_PREFIX,
    PLUGIN_MCP_SERVER_KEY,
    ROOT_MCP_SERVER_KEY,
    load_canonical_roles,
    sync_adapters,
)
from harness.adapter_sync import (
    IGNORED_MIRROR_NAMES as _IGNORED_MIRROR_NAMES,
)
from harness.adapter_sync import (
    KEBAB_RE as _KEBAB_RE,
)
from harness.config import (
    AGENTS_MD_MAX_LINES,
    MAKER_MD_MAX_LINES,
    PRINTER_PROFILE_MD_MAX_LINES,
    SKILL_MD_MAX_LINES,
    get_calibration_path,
    get_workshop_dir,
    resolve_repo_root,
)
from harness.contracts import CalibrationProfile

EXPECTED_SKILLS: Final[tuple[str, ...]] = (
    "intake-and-routing",
    "parametric-cad-build123d",
    "organic-and-hybrid-3d",
    "topology-optimization",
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
ALLOWED_LOGO_SUFFIXES: Final[frozenset[str]] = frozenset({".png", ".svg", ".jpg", ".jpeg", ".webp"})
AGENTS_MD_MAX_BYTES: Final[int] = 4_800
SKILL_DESC_MAX_CHARS: Final[int] = 180
SKILL_REF_POINTER_MAX_BODY_LINE: Final[int] = 15
PLUGIN_NAME: Final[str] = "3d-harness"

_READ_ONLY_MCP_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "list_projects",
        "get_project_state",
        "search_cad_library",
        "get_cad_component",
        "search_workshop_memory",
        "get_iteration_evidence",
    }
)
_CAD_MCP_TOOLS: Final[frozenset[str]] = _READ_ONLY_MCP_TOOLS | {
    "build_cad_iteration",
    "run_topology_optimization",
    "run_structural_fea",
    "run_geometry_qa",
    "run_slicer_qa",
    "generate_render_pack",
}
_CRITIC_MCP_TOOLS: Final[frozenset[str]] = frozenset(
    {"get_iteration_evidence", "log_critic_review"}
)
_READ_ONLY_CLAUDE_TOOLS: Final[frozenset[str]] = frozenset(
    {"Read", "Grep", "Glob", "WebSearch", "WebFetch"}
)
_READ_ONLY_ANTIGRAVITY_TOOLS: Final[frozenset[str]] = frozenset({"read_file", "search_web"})
# Mirrors all 15 ``APP_ONLY_TOOL_NAMES`` in ``harness.mcp.runtime`` without importing MCP stack.
_HUMAN_ONLY_TOOL_MARKERS: Final[tuple[str, ...]] = (
    "app_get_studio_state",
    "app_get_artifact_b64",
    "app_save_feedback_pin",
    "app_open_in_bambu_studio",
    "app_start_print",
    "app_start_ams_drying",
    "app_capture_bed_snapshot",
    "app_select_concept",
    "app_pause_print",
    "app_resume_print",
    "app_stop_print",
    "app_skip_objects",
    "app_set_chamber_light",
    "app_acknowledge_watchdog_alert",
    "app_waive_tier3_review",
)

_FRONTMATTER_RE: Final[re.Pattern[str]] = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL)
_MD_REF_LINK_RE: Final[re.Pattern[str]] = re.compile(r"\[[^\]]*\]\((?:\./)?(references/[^)#\s]+)\)")
_ANY_REF_PATH_RE: Final[re.Pattern[str]] = re.compile(r"(?:^|[\s(`\"'/])references/[^\s)`\"']+")
_HARDCODED_SKILL_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"\.agents/skills/[a-z0-9-]+/SKILL\.md"
)
_ROLE_UV_RUN_RE: Final[re.Pattern[str]] = re.compile(r"\buv\s+run\b", re.IGNORECASE)
_ENV_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(r"\$\{([^}]+)\}")
_ALLOWED_PLUGIN_PLACEHOLDERS: Final[frozenset[str]] = frozenset({"PLUGIN_ROOT", "PLUGIN_DATA"})
_PERSONAL_HOME_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:/Users/|/home/|C:\\Users\\)[A-Za-z0-9._-]+"
)
_PORTABLE_CONFIG_REL_PATHS: Final[tuple[str, ...]] = (
    ".mcp.json",
    ".codex/config.toml",
    "plugin/mcp_config.json",
    "plugin/hooks.json",
)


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


class PluginManifestSchema(BaseModel):
    """Strict schema enforcing the 10 allowed Antigravity ``plugin/plugin.json`` keys."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: Literal["3d-harness"]
    displayName: str
    description: str
    logo: str
    suggestedPrompts: list[str] = Field(min_length=1, max_length=3)
    version: str | None = None
    author: str | dict[str, Any] | None = None
    homepage: str | None = None
    repository: str | None = None
    disabled: Literal[False] = False

    @field_validator("displayName", "description")
    @classmethod
    def _check_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must be a non-empty string")
        return v

    @field_validator("logo")
    @classmethod
    def _check_logo(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must define relative 'logo' path")
        if v.startswith("/") or "://" in v or ".." in Path(v).parts:
            raise ValueError(f"'logo' ({v!r}) must be a safe relative path")
        if Path(v).suffix.lower() not in ALLOWED_LOGO_SUFFIXES:
            raise ValueError(f"'logo' ({v!r}) has unsupported extension")
        return v

    @field_validator("suggestedPrompts")
    @classmethod
    def _check_prompts(cls, v: list[str]) -> list[str]:
        if not all(p.strip() for p in v):
            raise ValueError("'suggestedPrompts' must contain non-empty strings")
        return v


class HookHandlerSchema(BaseModel):
    """Single command handler entry inside ``plugin/hooks.json``."""

    model_config = ConfigDict(extra="allow", strict=True)
    type: Literal["command"] = "command"
    command: str

    @field_validator("command")
    @classmethod
    def _check_command(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("hook missing 'command'")
        return v


class HookMatcherGroupSchema(BaseModel):
    """Matcher + handlers group under ``PreToolUse`` in ``plugin/hooks.json``."""

    model_config = ConfigDict(extra="allow", strict=True)
    matcher: str
    hooks: list[HookHandlerSchema] = Field(min_length=1)

    @field_validator("matcher")
    @classmethod
    def _check_matcher_regex(cls, v: str) -> str:
        if v != "*":
            try:
                re.compile(v)
            except re.error as exc:
                raise ValueError(f"has invalid regex matcher {v!r}: {exc}") from exc
        return v


class NamedHookSpecSchema(BaseModel):
    """Named hook block inside ``plugin/hooks.json``."""

    model_config = ConfigDict(extra="allow", strict=True)
    PreToolUse: list[HookMatcherGroupSchema] | None = Field(default=None, min_length=1)


class HooksFileSchema(RootModel[dict[str, NamedHookSpecSchema]]):
    """Root schema for ``plugin/hooks.json`` requiring at least one PreToolUse guard."""

    @model_validator(mode="after")
    def _check_has_pre_tool_use(self) -> HooksFileSchema:
        if not self.root:
            raise ValueError("plugin/hooks.json must be a non-empty JSON object of named hooks")
        has_pre = any(
            bool(spec.PreToolUse) and any(bool(g.hooks) for g in (spec.PreToolUse or []))
            for spec in self.root.values()
        )
        if not has_pre:
            raise ValueError("plugin/hooks.json must configure at least one PreToolUse guard")
        return self


class PluginMcpConfigSchema(BaseModel):
    """Schema for ``plugin/mcp_config.json`` forbidding ``variables`` and bad placeholders."""

    model_config = ConfigDict(extra="allow")
    mcpServers: dict[str, dict[str, Any]]

    @model_validator(mode="after")
    def _check_harness_server(self) -> PluginMcpConfigSchema:
        if PLUGIN_MCP_SERVER_KEY not in self.mcpServers:
            raise ValueError(
                f"plugin/mcp_config.json must define mcpServers.{PLUGIN_MCP_SERVER_KEY!r}"
            )
        srv = self.mcpServers[PLUGIN_MCP_SERVER_KEY]
        if "variables" in srv:
            raise ValueError(
                "plugin/mcp_config.json must not declare 'variables' "
                "(causes Antigravity plugin to start disabled)"
            )
        bad_vars = _find_disallowed_placeholders(srv)
        if bad_vars:
            raise ValueError(f"plugin/mcp_config.json has unexpanded placeholders: {bad_vars}")
        return self


class CodexRoleRegistration(BaseModel):
    description: str
    config_file: str


class CodexConfigSchema(BaseModel):
    """Verify the generated Codex registration and MCP server tables."""

    model_config = ConfigDict(extra="allow")
    mcp_servers: dict[str, Any]
    agents: dict[str, CodexRoleRegistration | int]

    @model_validator(mode="after")
    def _check_mcp_server_entry(self) -> CodexConfigSchema:
        if ROOT_MCP_SERVER_KEY not in self.mcp_servers:
            raise ValueError(
                f".codex/config.toml must define [mcp_servers.{ROOT_MCP_SERVER_KEY!r}]"
            )
        return self


def _parse_frontmatter(text: str) -> tuple[dict[str, Any] | None, str, str | None]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return None, text, None
    body = text[match.end() :]
    try:
        loaded = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        return None, body, f"Invalid YAML frontmatter: {exc}"
    if not isinstance(loaded, dict):
        return None, body, "YAML frontmatter must be a mapping"
    return loaded, body, None


def _find_disallowed_placeholders(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [
            m.group(0)
            for m in _ENV_PLACEHOLDER_RE.finditer(obj)
            if m.group(1) not in _ALLOWED_PLUGIN_PLACEHOLDERS
        ]
    if isinstance(obj, dict):
        return [v for val in obj.values() for v in _find_disallowed_placeholders(val)]
    if isinstance(obj, list):
        return [v for item in obj for v in _find_disallowed_placeholders(item)]
    return []


def _format_pydantic_errors(prefix: str, exc: ValidationError) -> list[str]:
    out: list[str] = []
    extras: list[str] = []
    for err in exc.errors():
        if err.get("type") == "extra_forbidden" and err.get("loc"):
            extras.append(str(err["loc"][-1]))
        else:
            loc = ".".join(str(p) for p in err.get("loc", ()))
            msg = str(err.get("msg", "validation error")).removeprefix("Value error, ")
            out.append(f"{prefix}{f'[{loc}]' if loc else ''}: {msg}")
    if extras:
        out.insert(0, f"{prefix} contains disallowed top-level key(s): {sorted(extras)}")
    return out


def _load_and_validate_json[SchemaT: BaseModel](
    path: Path, label: str, schema: type[SchemaT], errors: list[str]
) -> SchemaT | None:
    if not path.is_file():
        errors.append(f"Missing {label}")
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Invalid JSON in {label}: {exc}")
        return None
    if not isinstance(raw, dict):
        errors.append(f"{label} root must be a JSON object")
        return None
    try:
        return schema.model_validate(raw)
    except ValidationError as exc:
        errors.extend(_format_pydantic_errors(label, exc))
        return None


def _validate_plugin_and_client_configs(repo_root: Path, errors: list[str]) -> None:
    plugin_dir = repo_root / "plugin"
    manifest = _load_and_validate_json(
        plugin_dir / "plugin.json", "plugin/plugin.json", PluginManifestSchema, errors
    )
    if manifest is not None and not (plugin_dir / manifest.logo).is_file():
        errors.append(f"plugin/plugin.json 'logo' file missing: plugin/{manifest.logo}")
    _load_and_validate_json(plugin_dir / "hooks.json", "plugin/hooks.json", HooksFileSchema, errors)
    if not (plugin_dir / "hooks" / "pre_tool_guard.py").is_file():
        errors.append("Missing plugin/hooks/pre_tool_guard.py")
    _load_and_validate_json(
        plugin_dir / "mcp_config.json", "plugin/mcp_config.json", PluginMcpConfigSchema, errors
    )

    codex_cfg_path = repo_root / ".codex" / "config.toml"
    if not codex_cfg_path.is_file():
        errors.append("Missing .codex/config.toml")
    else:
        try:
            config = CodexConfigSchema.model_validate(
                tomllib.loads(codex_cfg_path.read_text(encoding="utf-8"))
            )
            for role in EXPECTED_ROLES:
                registration = config.agents.get(role)
                expected = repo_root / CODEX_ROLE_DIR / f"{role}.toml"
                config_file = expected.relative_to(codex_cfg_path.parent).as_posix()
                if (
                    not isinstance(registration, CodexRoleRegistration)
                    or registration.config_file != config_file
                    or not expected.is_file()
                ):
                    errors.append(f".codex/config.toml must register {role} at {config_file}")
        except (OSError, tomllib.TOMLDecodeError) as exc:
            errors.append(f"Invalid TOML in .codex/config.toml: {exc}")
        except ValidationError as exc:
            errors.extend(_format_pydantic_errors(".codex/config.toml", exc))

    for rel in _PORTABLE_CONFIG_REL_PATHS:
        cfg_path = repo_root / rel
        if cfg_path.is_file():
            match = _PERSONAL_HOME_PATH_RE.search(cfg_path.read_text(encoding="utf-8"))
            if match is not None:
                errors.append(
                    f"{rel} contains hardcoded personal home path {match.group(0)!r}; "
                    "use portable config without user-specific paths"
                )


def _validate_calibration_ssot(repo_root: Path, errors: list[str]) -> None:
    """Validate ``workshop/printer-calibration.json`` schema and ``xy_hole_compensation_mm``."""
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


def _validate_root_docs(root: Path, errors: list[str], line_counts: dict[str, int]) -> None:
    agents_path = root / "AGENTS.md"
    if not agents_path.is_file():
        errors.append("Missing root AGENTS.md")
    else:
        raw_bytes = agents_path.read_bytes()
        text = raw_bytes.decode("utf-8")
        lc = len(text.splitlines())
        line_counts["AGENTS.md"] = lc
        if lc > AGENTS_MD_MAX_LINES:
            errors.append(f"AGENTS.md exceeds {AGENTS_MD_MAX_LINES}-line budget ({lc} lines)")
        if len(raw_bytes) > AGENTS_MD_MAX_BYTES:
            errors.append(
                f"AGENTS.md exceeds {AGENTS_MD_MAX_BYTES}-byte size cap ({len(raw_bytes)} bytes)"
            )
        if _FRONTMATTER_RE.match(text):
            errors.append("AGENTS.md must be plain markdown without YAML frontmatter")
        if _ANY_REF_PATH_RE.search(text):
            errors.append("AGENTS.md must not link directly into references/ directories")
        if _HARDCODED_SKILL_PATH_RE.search(text):
            errors.append(
                "AGENTS.md must route skills by portable kebab-case name, "
                "not hardcoded '.agents/skills/<name>/SKILL.md' paths"
            )
        for skill in EXPECTED_SKILLS:
            if skill not in text:
                errors.append(f"AGENTS.md missing routing pointer for skill {skill!r}")
        for role in EXPECTED_ROLES:
            if role not in text:
                errors.append(f"AGENTS.md missing routing pointer for role {role!r}")

    claude_path = root / "CLAUDE.md"
    if not claude_path.is_file():
        errors.append("Missing root CLAUDE.md")
    else:
        claude_text = claude_path.read_text(encoding="utf-8")
        claude_lc = len(claude_text.splitlines())
        line_counts["CLAUDE.md"] = claude_lc
        if claude_text.strip() != "@AGENTS.md" or claude_lc != 1:
            errors.append("CLAUDE.md must be exactly 1 line containing '@AGENTS.md'")

    workshop_dir = get_workshop_dir(root)
    for fname, max_lines in (
        ("maker.md", MAKER_MD_MAX_LINES),
        ("printer-profile.md", PRINTER_PROFILE_MD_MAX_LINES),
    ):
        fpath = workshop_dir / fname
        if fpath.is_file():
            lc = len(fpath.read_text(encoding="utf-8").splitlines())
            line_counts[f"workshop/{fname}"] = lc
            if lc > max_lines:
                errors.append(f"workshop/{fname} exceeds {max_lines}-line budget ({lc} lines)")


def _validate_skills(root: Path, errors: list[str], line_counts: dict[str, int]) -> None:
    skills_dir = root / ".agents" / "skills"
    if not skills_dir.is_dir():
        errors.append("Missing .agents/skills directory")
        return

    found = sorted(
        d.name for d in skills_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
    )
    for expected in EXPECTED_SKILLS:
        if expected not in found:
            errors.append(f"Missing required skill directory: .agents/skills/{expected}")

    for skill_name in found:
        sdir = skills_dir / skill_name
        skill_md = sdir / "SKILL.md"
        if not skill_md.is_file():
            errors.append(f"Missing SKILL.md in .agents/skills/{skill_name}/")
            continue

        raw_text = skill_md.read_text(encoding="utf-8")
        lc = len(raw_text.splitlines())
        rel_skill = f".agents/skills/{skill_name}/SKILL.md"
        line_counts[rel_skill] = lc
        if lc >= SKILL_MD_MAX_LINES:
            errors.append(f"{rel_skill} must be strictly < {SKILL_MD_MAX_LINES} lines (got {lc})")

        fm, body, fm_err = _parse_frontmatter(raw_text)
        if fm_err is not None:
            errors.append(f"{rel_skill}: {fm_err}")
        elif fm is None:
            errors.append(f"{rel_skill} is missing required YAML frontmatter")
        else:
            if fm.get("name") != skill_name:
                errors.append(
                    f"{rel_skill} frontmatter name ({fm.get('name')!r}) must match {skill_name!r}"
                )
            if not _KEBAB_RE.fullmatch(skill_name):
                errors.append(f"Skill directory name {skill_name!r} must be kebab-case")
            desc = fm.get("description")
            if not isinstance(desc, str) or not desc.strip():
                errors.append(f"{rel_skill} requires non-empty 'description'")
            elif (norm_len := len(" ".join(desc.split()))) > SKILL_DESC_MAX_CHARS:
                errors.append(
                    f"{rel_skill} description exceeds {SKILL_DESC_MAX_CHARS}-char budget "
                    f"({norm_len} chars)"
                )

        for linked_rel in _MD_REF_LINK_RE.findall(body):
            target_ref = (sdir / linked_rel).resolve()
            if not target_ref.is_relative_to(sdir.resolve()) or not target_ref.is_file():
                errors.append(f"{rel_skill} references missing file {linked_rel!r}")

        refs_dir = sdir / "references"
        if refs_dir.is_dir():
            top_body = "\n".join(body.splitlines()[:SKILL_REF_POINTER_MAX_BODY_LINE])
            for ref_file in sorted(refs_dir.rglob("*")):
                if not ref_file.is_file() or ref_file.name in _IGNORED_MIRROR_NAMES:
                    continue
                rel_ref = ref_file.relative_to(sdir).as_posix()
                if rel_ref not in body:
                    errors.append(f"Orphan reference file not linked from {rel_skill}: {rel_ref}")
                elif rel_ref not in top_body:
                    errors.append(
                        f"{rel_skill} must place reference pointer {rel_ref!r} "
                        f"within the top {SKILL_REF_POINTER_MAX_BODY_LINE} body lines"
                    )


def _validate_roles(root: Path, errors: list[str]) -> None:
    roles, role_errors = load_canonical_roles(root)
    errors.extend(role_errors)
    role_map = {r.name: r for r in roles}
    for expected in EXPECTED_ROLES:
        if expected not in role_map:
            errors.append(f"Missing required canonical role: .agents/roles/{expected}.toml")

    for role in roles:
        rel_role = f".agents/roles/{role.name}.toml"
        if _HARDCODED_SKILL_PATH_RE.search(role.instructions):
            errors.append(
                f"{rel_role} must reference skills by portable kebab-case name, "
                "not hardcoded '.agents/skills/<name>/SKILL.md' paths"
            )
        for tool in (*role.claude_tools, *role.antigravity_tools):
            if any(marker in tool for marker in _HUMAN_ONLY_TOOL_MARKERS):
                errors.append(f"{rel_role} must not allow human-only tool {tool!r}")
        grants = set(role.mcp_tools)
        ceiling = _READ_ONLY_MCP_TOOLS
        if role.name == "cad-worker":
            ceiling = _CAD_MCP_TOOLS
        elif role.name == "critic-reviewer":
            ceiling = _CRITIC_MCP_TOOLS
        if not grants or grants - ceiling:
            errors.append(f"{rel_role} has invalid Harness MCP grants: {sorted(grants - ceiling)}")
        if blocked := set(role.claude_tools) & set(role.claude_disallowed_tools):
            errors.append(f"{rel_role} both grants and denies tools: {sorted(blocked)}")
        if role.antigravity_command_policy == "off" and _ROLE_UV_RUN_RE.search(role.instructions):
            errors.append(
                f"{rel_role} has antigravity_command_policy = 'off' "
                "and must not instruct itself to run 'uv run' CLI commands"
            )
        if role.name == "cad-worker":
            if role.access != "read-write":
                errors.append(f"{rel_role} must have access = 'read-write'")
        else:
            if role.access != "read-only" or role.antigravity_command_policy != "off":
                errors.append(f"{rel_role} must be read-only with command policy off")
            claude_native = {t for t in role.claude_tools if not t.startswith(MCP_TOOL_PREFIX)}
            if claude_native - _READ_ONLY_CLAUDE_TOOLS:
                errors.append(f"{rel_role} grants non-read-only Claude tools")
            if set(role.antigravity_tools) - _READ_ONLY_ANTIGRAVITY_TOOLS:
                errors.append(f"{rel_role} grants non-read-only Antigravity tools")

    critic = role_map.get("critic-reviewer")
    if critic is not None:
        if critic.fork_turns != "none":
            errors.append("critic-reviewer role must have fork_turns = 'none' (clean context)")
        if missing := _CRITIC_MCP_TOOLS - set(critic.mcp_tools):
            errors.append(f"critic-reviewer missing required MCP tools: {sorted(missing)}")
        if {"WebSearch", "WebFetch"}.intersection(critic.claude_tools) or (
            "search_web" in critic.antigravity_tools
        ):
            errors.append("critic-reviewer must judge local evidence in isolation")


def run_instruction_qa(repo_root: Path | None = None) -> InstructionQAReport:
    """Run all structural instruction, skill, role, plugin, parity, and calibration SSOT checks."""
    root = (repo_root or resolve_repo_root()).resolve()
    errors: list[str] = []
    line_counts: dict[str, int] = {}

    _validate_root_docs(root, errors, line_counts)
    _validate_skills(root, errors, line_counts)
    _validate_roles(root, errors)
    _validate_plugin_and_client_configs(root, errors)

    parity = sync_adapters(root, check=True)
    if not parity.ok:
        errors.extend(parity.errors)
        errors.extend(
            f"Adapter parity drift: {d} (run `make sync-adapters` to synchronize)"
            for d in parity.drifted
        )

    _validate_calibration_ssot(root, errors)
    return InstructionQAReport(ok=not errors, errors=errors, line_counts=line_counts)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m harness.validators.instruction_qa``."""
    parser = argparse.ArgumentParser(
        prog="instruction_qa",
        description="Validate AGENTS.md, skills, roles, plugin manifests, and adapter parity.",
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Optional repo root override.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_instruction_qa(args.repo_root)

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    elif report.ok:
        print("instruction_qa: OK")
        for rel, lc in sorted(report.line_counts.items()):
            print(f"  {rel}: {lc} lines")
    else:
        print(f"instruction_qa: FAILED ({len(report.errors)} error(s))", file=sys.stderr)
        for err in report.errors:
            print(f"  - {err}", file=sys.stderr)
    return 0 if report.ok else 1


__all__ = [
    "AGENTS_MD_MAX_BYTES",
    "ALLOWED_LOGO_SUFFIXES",
    "ALLOWED_PLUGIN_JSON_KEYS",
    "EXPECTED_ROLES",
    "EXPECTED_SKILLS",
    "PLUGIN_MCP_SERVER_KEY",
    "PLUGIN_NAME",
    "ROOT_MCP_SERVER_KEY",
    "SKILL_DESC_MAX_CHARS",
    "SKILL_REF_POINTER_MAX_BODY_LINE",
    "CodexConfigSchema",
    "HookHandlerSchema",
    "HookMatcherGroupSchema",
    "HooksFileSchema",
    "InstructionQAReport",
    "NamedHookSpecSchema",
    "PluginManifestSchema",
    "PluginMcpConfigSchema",
    "load_canonical_roles",
    "main",
    "run_instruction_qa",
    "sync_adapters",
]

if __name__ == "__main__":
    raise SystemExit(main())
