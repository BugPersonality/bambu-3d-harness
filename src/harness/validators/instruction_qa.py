"""Read-only instruction, skill, role, plugin manifest, and adapter parity validator.

CLI entry point: ``python -m harness.validators.instruction_qa [--repo-root PATH] [--json]``

Enforces:
- ``AGENTS.md <= 100`` lines (no YAML frontmatter, zero direct ``references/`` links,
  portable kebab-case skill routing without hardcoded ``.agents/skills/`` paths)
- ``CLAUDE.md`` strictly ``@AGENTS.md`` (1 line)
- Workshop markdown budgets (``maker.md <= 60L``, ``printer-profile.md <= 120L``)
- All 7 modular skills (``SKILL.md < 300L``, valid YAML frontmatter, concise descriptions
  ``<= 180`` chars, top-of-file ``references/`` pointers, zero orphan references)
- All 4 canonical roles (``.agents/roles/*.toml``) with least-privilege MCP allowlists,
  fresh-context read-only ``critic-reviewer``, and zero human-only ``app_*`` tools
- Valid Antigravity ``plugin/plugin.json`` (strictly 10 allowed top-level keys, zero unknowns),
  ``plugin/hooks.json``, ``plugin/mcp_config.json``, ``.mcp.json``, and ``.codex/config.toml``
- Byte-exact parity across ``.agents/``, ``.claude/``, and ``plugin/``
- Single-source calibration sanity, non-negotiable safety guardrails, and non-contradiction
  validation against ``workshop/printer-calibration.json`` and ``src/harness/config.py``.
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
    IGNORED_MIRROR_NAMES as _IGNORED_MIRROR_NAMES,
)
from harness.adapter_sync import (
    KEBAB_RE as _KEBAB_RE,
)
from harness.adapter_sync import (
    PLUGIN_MCP_SERVER_KEY,
    ROOT_MCP_SERVER_KEY,
    load_canonical_roles,
    sync_adapters,
)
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

ALLOWED_LOGO_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".png", ".svg", ".jpg", ".jpeg", ".webp"}
)

AGENTS_MD_MAX_BYTES: Final[int] = 24_000
SKILL_DESC_MAX_CHARS: Final[int] = 180
SKILL_REF_POINTER_MAX_BODY_LINE: Final[int] = 15
PLUGIN_NAME: Final[str] = "3d-harness"

_MCP_TOOL_PREFIX: Final[str] = f"mcp__{ROOT_MCP_SERVER_KEY}__"
_HUMAN_ONLY_TOOL_MARKERS: Final[tuple[str, ...]] = (
    "app_start_print",
    "app_start_ams_drying",
    "app_pause_print",
    "app_resume_print",
    "app_stop_print",
    "app_skip_objects",
)

_FRONTMATTER_RE: Final[re.Pattern[str]] = re.compile(
    r"\A---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL
)
_MD_REF_LINK_RE: Final[re.Pattern[str]] = re.compile(
    r"\[[^\]]*\]\((?:\./)?(references/[^)#\s]+)\)"
)
_ANY_REF_PATH_RE: Final[re.Pattern[str]] = re.compile(r"(?:^|[\s(`\"'/])references/[^\s)`\"']+")
_HARDCODED_SKILL_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"\.agents/skills/[a-z0-9-]+/SKILL\.md"
)
_ROLE_UV_RUN_RE: Final[re.Pattern[str]] = re.compile(r"\buv\s+run\b", re.IGNORECASE)
_ENV_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(r"\$\{([^}]+)\}")
_ALLOWED_PLUGIN_PLACEHOLDERS: Final[frozenset[str]] = frozenset({"PLUGIN_ROOT", "PLUGIN_DATA"})

# Context-scoping line patterns for calibration SSOT & non-contradiction verification
_DRYING_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:dry|drying|pla-melt|interlock)", re.IGNORECASE
)
_BUILD_VOLUME_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:build\s+volume|hard\s+volume|volume\s+limit|build\s+plate)", re.IGNORECASE
)
_SAFE_AMS_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"safe\s+ams\s+envelope", re.IGNORECASE
)
_CUTTER_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:cutter|keep-out|exclusion)", re.IGNORECASE
)
_WALL_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:wall|thin-wall|perimeter)", re.IGNORECASE
)
_OVERHANG_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(r"\boverhangs?\b", re.IGNORECASE)
_CHAMFER_OR_TEARDROP_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:chamfer|bevel|teardrop)", re.IGNORECASE
)
_FLUSH_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(r"(?:flush|purge)", re.IGNORECASE)
_INFILL_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(r"\binfill\b", re.IGNORECASE)
_ELEPHANT_FOOT_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:elefant_foot|elephant[- ]foot)", re.IGNORECASE
)
_CLEARANCE_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:clearance|press|snug|sliding)", re.IGNORECASE
)
_HUNYUAN_BAN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:forbidden|never|prohibited|ban|no\s+hunyuan3d|zero\s+hunyuan3d)", re.IGNORECASE
)

# Value extractors for non-contradiction checks (fire ONLY when prose explicitly cites a number)
_TRIPLE_MM_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_.-])([0-9]+(?:\.[0-9]+)?)\s*[×x]\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*[×x]\s*([0-9]+(?:\.[0-9]+)?)\s*mm(?![0-9])"
)
_PAIR_MM_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_.-])([0-9]+(?:\.[0-9]+)?)\s*[×x]\s*([0-9]+(?:\.[0-9]+)?)\s*mm(?![0-9])"
)
_ELEPHANT_FOOT_VAL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:elefant_foot_compensation_mm\s*(?:=|==)\s*([0-9]+(?:\.[0-9]+)?)|"
    r"elephant[- ]foot[^;.\n]*?(?<![A-Za-z0-9_.-])([0-9]+(?:\.[0-9]+)?)\s*mm)",
    re.IGNORECASE,
)
_FLUSH_PCT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_.-])([0-9]+(?:\.[0-9]+)?)\s*%"
)
_FIT_NAMED_VAL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(press|snug|sliding)\s*(?:=|:|\s)\s*([0-9]+(?:\.[0-9]+)?)(?:\s*mm)?\b",
    re.IGNORECASE,
)
_FIT_TRIPLE_VAL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_.-])([0-9]+(?:\.[0-9]+)?)\s*/\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*/\s*([0-9]+(?:\.[0-9]+)?)\s*mm(?![0-9])"
)
_WALL_FAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"<\s*([0-9]+(?:\.[0-9]+)?)\s*mm\s*(?:hard[- ]?)?fail", re.IGNORECASE
)
_WALL_WARN_RE: Final[re.Pattern[str]] = re.compile(
    r"<\s*([0-9]+(?:\.[0-9]+)?)\s*mm\s*warn", re.IGNORECASE
)
_WALL_TARGET_MM_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:≥|>=|target\s*(?:≥|>=)?)\s*([0-9]+(?:\.[0-9]+)?)\s*mm", re.IGNORECASE
)
_ANGLE_DEG_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_.-])([0-9]+(?:\.[0-9]+)?)\s*(?:°(?![CFcf]\b)|deg\b)", re.IGNORECASE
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


# ---------------------------------------------------------------------------
# Pydantic validation schemas for plugin/, hooks.json, mcp_config.json, codex
# ---------------------------------------------------------------------------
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


class CodexConfigSchema(BaseModel):
    """Minimal schema for ``.codex/config.toml`` verifying canonical MCP server table."""

    model_config = ConfigDict(extra="allow")

    mcp_servers: dict[str, Any]

    @model_validator(mode="after")
    def _check_mcp_server_entry(self) -> CodexConfigSchema:
        if ROOT_MCP_SERVER_KEY not in self.mcp_servers:
            raise ValueError(
                f".codex/config.toml must define [mcp_servers.{ROOT_MCP_SERVER_KEY!r}]"
            )
        return self


# ---------------------------------------------------------------------------
# Pure text / frontmatter / placeholder / scoped-number helpers
# ---------------------------------------------------------------------------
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


def _find_disallowed_placeholders(obj: Any) -> list[str]:
    """Recursively find ``${VAR}`` placeholders outside ``PLUGIN_ROOT`` / ``PLUGIN_DATA``."""
    found: list[str] = []
    if isinstance(obj, str):
        for match in _ENV_PLACEHOLDER_RE.finditer(obj):
            if match.group(1) not in _ALLOWED_PLUGIN_PLACEHOLDERS:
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
    """Match a calibrated numeric token without false-matching identifiers like ``SHA-256``."""
    candidates = {f"{val:.2f}", f"{val:.1f}", _format_num(val)}
    for cand in candidates:
        if abs(float(cand) - val) > 1e-6:
            continue
        pat = rf"(?<![A-Za-z0-9_.-]){re.escape(cand)}{suffix_pattern}(?![0-9])"
        if re.search(pat, text):
            return True
    return False


def _lines_matching(text: str, pattern: re.Pattern[str]) -> str:
    """Extract only lines matching ``pattern`` so numeric checks stay context-scoped."""
    return "\n".join(line for line in text.splitlines() if pattern.search(line))


def _is_pla_clause(clause: str) -> bool:
    low = clause.lower()
    return bool(re.search(r"\bpla\b", low)) and "petg" not in low


def _is_petg_cf_clause(clause: str) -> bool:
    return bool(re.search(r"petg[-_ ]?cf\b", clause.lower()))


def _close(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(a - b) <= tol


def _check_prose_non_contradiction(
    label: str,
    text: str,
    cal: CalibrationProfile,
    errors: list[str],
) -> None:
    """Reject stale/contradictory calibration numbers IF written in prose (SSOT-preserving)."""
    if not text:
        return

    nonzero_hole_re = re.compile(
        r"xy_hole_compensation_mm\s*(?:=|==)\s*(?!0(?:\.0+)?(?![0-9]|\.[0-9]))[0-9]+(?:\.[0-9]+)?"
    )
    if nonzero_hole_re.search(text):
        errors.append(f"{label} contradicts xy_hole_compensation_mm = 0.0")

    bx, by, bz = cal.build_volume_mm
    sx, sy, sz = cal.safe_ams_envelope_mm
    cx, cy = cal.cutter_exclusion_zone_mm
    ef_mm = cal.elefant_foot_compensation_mm
    flush_pct = round(cal.ams_flush_warn_ratio * 100.0)

    for line in text.splitlines():
        if _BUILD_VOLUME_CONTEXT_RE.search(line):
            for m in _TRIPLE_MM_RE.finditer(line):
                vals = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
                if not (_close(vals[0], bx) and _close(vals[1], by) and _close(vals[2], bz)):
                    errors.append(
                        f"{label} build volume {m.group(0)!r} contradicts "
                        f"workshop/printer-calibration.json "
                        f"({_format_num(bx)} × {_format_num(by)} × {_format_num(bz)} mm)"
                    )

        if _SAFE_AMS_CONTEXT_RE.search(line):
            for m in _TRIPLE_MM_RE.finditer(line):
                vals = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
                if not (_close(vals[0], sx) and _close(vals[1], sy) and _close(vals[2], sz)):
                    errors.append(
                        f"{label} safe AMS envelope {m.group(0)!r} contradicts "
                        f"workshop/printer-calibration.json "
                        f"({_format_num(sx)} × {_format_num(sy)} × {_format_num(sz)} mm)"
                    )

        if _CUTTER_CONTEXT_RE.search(line):
            for m in _PAIR_MM_RE.finditer(line):
                vals2 = (float(m.group(1)), float(m.group(2)))
                if not (_close(vals2[0], cx) and _close(vals2[1], cy)):
                    errors.append(
                        f"{label} cutter exclusion zone {m.group(0)!r} contradicts "
                        f"workshop/printer-calibration.json "
                        f"({_format_num(cx)} × {_format_num(cy)} mm)"
                    )

        if _ELEPHANT_FOOT_CONTEXT_RE.search(line):
            for seg in line.split(";"):
                if not _ELEPHANT_FOOT_CONTEXT_RE.search(seg):
                    continue
                for m in _ELEPHANT_FOOT_VAL_RE.finditer(seg):
                    raw_val = m.group(1) or m.group(2)
                    if raw_val and not _close(float(raw_val), ef_mm):
                        errors.append(
                            f"{label} elephant-foot compensation ({raw_val} mm) contradicts "
                            f"workshop/printer-calibration.json ({ef_mm:.2f} mm)"
                        )

        if _FLUSH_CONTEXT_RE.search(line):
            for m in _FLUSH_PCT_RE.finditer(line):
                cited_pct = float(m.group(1))
                if not _close(cited_pct, float(flush_pct), tol=0.5):
                    errors.append(
                        f"{label} AMS flush ratio ({_format_num(cited_pct)}%) contradicts "
                        f"workshop/printer-calibration.json ({flush_pct}%)"
                    )

        if _CLEARANCE_LINE_RE.search(line):
            for seg in line.split(";"):
                if _ELEPHANT_FOOT_CONTEXT_RE.search(seg):
                    continue
                mat_id = (
                    "pla_basic"
                    if _is_pla_clause(seg)
                    else ("petg_cf" if _is_petg_cf_clause(seg) else None)
                )
                if mat_id is None or mat_id not in cal.materials:
                    continue
                clearances = cal.materials[mat_id].clearances
                expected_by_fit = {
                    "press": clearances.press_mm,
                    "snug": clearances.snug_mm,
                    "sliding": clearances.sliding_mm,
                }
                for m in _FIT_NAMED_VAL_RE.finditer(seg):
                    fit_name = m.group(1).lower()
                    cited = float(m.group(2))
                    exp = expected_by_fit[fit_name]
                    if not _close(cited, exp):
                        errors.append(
                            f"{label} {mat_id} {fit_name} clearance ({cited:.2f} mm) contradicts "
                            f"workshop/printer-calibration.json ({exp:.2f} mm)"
                        )
                for m in _FIT_TRIPLE_VAL_RE.finditer(seg):
                    tri = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
                    exp_tri = (clearances.press_mm, clearances.snug_mm, clearances.sliding_mm)
                    if not all(_close(a, b) for a, b in zip(tri, exp_tri, strict=True)):
                        errors.append(
                            f"{label} {mat_id} clearance triple {m.group(0)!r} contradicts "
                            f"workshop/printer-calibration.json "
                            f"({exp_tri[0]:.2f} / {exp_tri[1]:.2f} / {exp_tri[2]:.2f} mm)"
                        )

        if _WALL_CONTEXT_RE.search(line):
            for m in _WALL_FAIL_RE.finditer(line):
                cited = float(m.group(1))
                if not _close(cited, WALL_HARD_FAIL_MM):
                    errors.append(
                        f"{label} thin-wall hard-fail ({cited:g} mm) contradicts "
                        f"config WALL_HARD_FAIL_MM ({WALL_HARD_FAIL_MM:g} mm)"
                    )
            for m in _WALL_WARN_RE.finditer(line):
                cited = float(m.group(1))
                if not _close(cited, WALL_WARN_MM):
                    errors.append(
                        f"{label} thin-wall warn ({cited:g} mm) contradicts "
                        f"config WALL_WARN_MM ({WALL_WARN_MM:g} mm)"
                    )
            for seg in line.split(";"):
                mat_id = (
                    "pla_basic"
                    if _is_pla_clause(seg)
                    else ("petg_cf" if _is_petg_cf_clause(seg) else None)
                )
                if mat_id is None or mat_id not in cal.materials:
                    continue
                exp_wall = cal.materials[mat_id].min_wall_target_mm
                for m in _WALL_TARGET_MM_RE.finditer(seg):
                    cited = float(m.group(1))
                    if not _close(cited, exp_wall):
                        errors.append(
                            f"{label} {mat_id} wall target ({cited:g} mm) contradicts "
                            f"workshop/printer-calibration.json ({exp_wall:g} mm)"
                        )

        if _OVERHANG_CONTEXT_RE.search(line):
            for seg in line.split(";"):
                if _CHAMFER_OR_TEARDROP_RE.search(seg):
                    continue
                mat_id = (
                    "pla_basic"
                    if _is_pla_clause(seg)
                    else ("petg_cf" if _is_petg_cf_clause(seg) else None)
                )
                if mat_id is None or mat_id not in cal.materials:
                    continue
                mat = cal.materials[mat_id]
                allowed_angles = (mat.overhang_safe_deg, mat.overhang_warn_max_deg)
                for m in _ANGLE_DEG_RE.finditer(seg):
                    cited = float(m.group(1))
                    if not any(_close(cited, a, tol=0.1) for a in allowed_angles):
                        errors.append(
                            f"{label} {mat_id} overhang angle ({cited:g}°) contradicts "
                            f"workshop/printer-calibration.json "
                            f"({_format_num(mat.overhang_safe_deg)}° / "
                            f"{_format_num(mat.overhang_warn_max_deg)}°)"
                        )


# ---------------------------------------------------------------------------
# Validation phases
# ---------------------------------------------------------------------------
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
    path: Path,
    label: str,
    schema: type[SchemaT],
    errors: list[str],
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


def _validate_plugin_files(repo_root: Path, errors: list[str]) -> None:
    plugin_dir = repo_root / "plugin"

    manifest = _load_and_validate_json(
        plugin_dir / "plugin.json", "plugin/plugin.json", PluginManifestSchema, errors
    )
    if manifest is not None and not (plugin_dir / manifest.logo).is_file():
        errors.append(f"plugin/plugin.json 'logo' file missing: plugin/{manifest.logo}")

    _load_and_validate_json(
        plugin_dir / "hooks.json", "plugin/hooks.json", HooksFileSchema, errors
    )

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
            raw_codex = tomllib.loads(codex_cfg_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            errors.append(f"Invalid TOML in .codex/config.toml: {exc}")
        else:
            try:
                CodexConfigSchema.model_validate(raw_codex)
            except ValidationError as exc:
                errors.extend(_format_pydantic_errors(".codex/config.toml", exc))


def _validate_calibration_consistency(
    repo_root: Path,
    agents_text: str,
    skill_texts: dict[str, str],
    errors: list[str],
    *,
    reference_texts: dict[str, str] | None = None,
) -> None:
    """Validate calibration SSOT sanity, single-owner safety guardrails, and non-contradiction."""
    cal_path = get_calibration_path(repo_root)
    if not cal_path.is_file():
        errors.append(f"Missing calibration profile: {cal_path}")
        return
    try:
        cal = CalibrationProfile.model_validate_json(cal_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        errors.append(f"Invalid workshop/printer-calibration.json: {exc}")
        return

    # 1. Calibration JSON sanity invariants
    if cal.xy_hole_compensation_mm != 0.0:
        errors.append(
            "workshop/printer-calibration.json xy_hole_compensation_mm must be 0.0 "
            f"(got {cal.xy_hole_compensation_mm})"
        )
    if cal.ams_pla_max_dry_temp_c > 50.0:
        errors.append(
            "workshop/printer-calibration.json ams_pla_max_dry_temp_c must be <= 50.0 °C "
            f"(got {cal.ams_pla_max_dry_temp_c})"
        )
    for axis, safe_v, vol_v in zip(
        ("X", "Y", "Z"), cal.safe_ams_envelope_mm, cal.build_volume_mm, strict=True
    ):
        if safe_v > vol_v:
            errors.append(
                f"workshop/printer-calibration.json safe_ams_envelope_mm[{axis}] ({safe_v}) "
                f"exceeds build_volume_mm[{axis}] ({vol_v})"
            )

    dfam_text = skill_texts.get("dfam-bambu-p2s", "")
    organic_text = skill_texts.get("organic-and-hybrid-3d", "")

    # 2. Single-owner safety guardrails & SSOT pointer presence
    for label, txt in (("AGENTS.md", agents_text), ("dfam-bambu-p2s/SKILL.md", dfam_text)):
        if not txt:
            continue
        if "printer-calibration.json" not in txt:
            errors.append(
                f"{label} must point to workshop/printer-calibration.json as numeric SSOT"
            )
        dry_lines = _lines_matching(txt, _DRYING_CONTEXT_RE)
        if not _contains_token_number(
            dry_lines, cal.ams_pla_max_dry_temp_c, suffix_pattern=r"\s*°C"
        ):
            errors.append(
                f"{label} missing PLA drying interlock limit "
                f"({_format_num(cal.ams_pla_max_dry_temp_c)} °C)"
            )

    zero_hole_re = re.compile(
        r"xy_hole_compensation_mm\s*(?:=|==)\s*0(?:\.0+)?(?![0-9]|\.[0-9])"
    )
    for label, txt in (
        ("AGENTS.md", agents_text),
        ("dfam-bambu-p2s/SKILL.md", dfam_text),
    ):
        if txt and not zero_hole_re.search(txt):
            errors.append(f"{label} must explicitly state xy_hole_compensation_mm = 0.0")

    if dfam_text:
        infill_lines = _lines_matching(dfam_text, _INFILL_CONTEXT_RE)
        if cal.default_infill_pattern.lower() not in infill_lines.lower():
            errors.append(
                f"dfam-bambu-p2s/SKILL.md must specify {cal.default_infill_pattern} infill default"
            )

    if organic_text:
        has_hunyuan_ban = any(
            "hunyuan3d" in line.lower() and _HUNYUAN_BAN_RE.search(line)
            for line in organic_text.splitlines()
        )
        if not has_hunyuan_ban:
            errors.append("organic-and-hybrid-3d/SKILL.md must explicitly forbid Hunyuan3D in EU")

    if agents_text:
        for app_tool in ("app_start_print", "app_start_ams_drying"):
            if app_tool not in agents_text:
                errors.append(
                    f"AGENTS.md must explicitly document human-only boundary for {app_tool}"
                )

    # 3. Non-contradiction check across AGENTS.md, all skills, and all references
    prose_docs: list[tuple[str, str]] = [("AGENTS.md", agents_text)]
    for sname, stext in sorted(skill_texts.items()):
        prose_docs.append((f"{sname}/SKILL.md", stext))
    for rlabel, rtext in sorted((reference_texts or {}).items()):
        prose_docs.append((rlabel, rtext))

    for label, txt in prose_docs:
        _check_prose_non_contradiction(label, txt, cal, errors)


def _validate_root_docs(
    root: Path,
    errors: list[str],
    line_counts: dict[str, int],
) -> str:
    """Validate ``AGENTS.md``, ``CLAUDE.md``, and ``workshop/*.md`` line/byte budgets."""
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
        if _HARDCODED_SKILL_PATH_RE.search(agents_text):
            errors.append(
                "AGENTS.md must route skills by portable kebab-case name, "
                "not hardcoded '.agents/skills/<name>/SKILL.md' paths"
            )
        for skill_name in EXPECTED_SKILLS:
            if skill_name not in agents_text:
                errors.append(f"AGENTS.md missing routing pointer for skill {skill_name!r}")
        for role_name in EXPECTED_ROLES:
            if role_name not in agents_text:
                errors.append(f"AGENTS.md missing routing pointer for role {role_name!r}")

    claude_path = root / "CLAUDE.md"
    if not claude_path.is_file():
        errors.append("Missing root CLAUDE.md")
    else:
        claude_text = claude_path.read_text(encoding="utf-8")
        line_counts["CLAUDE.md"] = _count_lines(claude_text)
        if claude_text.strip() != "@AGENTS.md" or _count_lines(claude_text) != 1:
            errors.append("CLAUDE.md must be exactly 1 line containing '@AGENTS.md'")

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

    return agents_text


def _validate_skills(
    root: Path,
    errors: list[str],
    line_counts: dict[str, int],
) -> tuple[dict[str, str], dict[str, str]]:
    """Validate ``.agents/skills/<name>/SKILL.md`` budgets, frontmatter, and reference pointers."""
    skills_dir = root / ".agents" / "skills"
    skill_texts: dict[str, str] = {}
    reference_texts: dict[str, str] = {}
    if not skills_dir.is_dir():
        errors.append("Missing .agents/skills directory")
        return skill_texts, reference_texts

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
            else:
                norm_desc = " ".join(desc.split())
                if len(norm_desc) > SKILL_DESC_MAX_CHARS:
                    errors.append(
                        f".agents/skills/{skill_name}/SKILL.md description exceeds "
                        f"{SKILL_DESC_MAX_CHARS}-char budget ({len(norm_desc)} chars)"
                    )

        for linked_rel in _MD_REF_LINK_RE.findall(body):
            target_ref = (sdir / linked_rel).resolve()
            if not target_ref.is_relative_to(sdir.resolve()) or not target_ref.is_file():
                errors.append(
                    f".agents/skills/{skill_name}/SKILL.md references missing file {linked_rel!r}"
                )

        refs_dir = sdir / "references"
        if refs_dir.is_dir():
            top_body = "\n".join(body.splitlines()[:SKILL_REF_POINTER_MAX_BODY_LINE])
            for ref_file in sorted(refs_dir.rglob("*")):
                if not ref_file.is_file() or ref_file.name in _IGNORED_MIRROR_NAMES:
                    continue
                rel_ref = ref_file.relative_to(sdir).as_posix()
                reference_texts[f"{skill_name}/{rel_ref}"] = ref_file.read_text(encoding="utf-8")
                if rel_ref not in body:
                    errors.append(
                        f"Orphan reference file not linked from "
                        f".agents/skills/{skill_name}/SKILL.md: {rel_ref}"
                    )
                elif rel_ref not in top_body:
                    errors.append(
                        f".agents/skills/{skill_name}/SKILL.md must place reference pointer "
                        f"{rel_ref!r} within the top {SKILL_REF_POINTER_MAX_BODY_LINE} body lines"
                    )

    return skill_texts, reference_texts


def _validate_roles(root: Path, errors: list[str]) -> None:
    """Validate the 4 canonical roles, least-privilege MCP allowlists, and critic isolation."""
    roles, role_errors = load_canonical_roles(root)
    errors.extend(role_errors)
    role_map = {r.name: r for r in roles}
    for expected_role in EXPECTED_ROLES:
        if expected_role not in role_map:
            errors.append(f"Missing required canonical role: .agents/roles/{expected_role}.toml")

    for role in roles:
        if _HARDCODED_SKILL_PATH_RE.search(role.instructions):
            errors.append(
                f".agents/roles/{role.name}.toml must reference skills by portable kebab-case "
                "name, not hardcoded '.agents/skills/<name>/SKILL.md' paths"
            )
        all_tools = (*role.claude_tools, *role.antigravity_tools)
        for tool in all_tools:
            if any(marker in tool for marker in _HUMAN_ONLY_TOOL_MARKERS):
                errors.append(
                    f".agents/roles/{role.name}.toml must not allow human-only tool {tool!r}"
                )
        if not any(t.startswith(_MCP_TOOL_PREFIX) for t in role.claude_tools):
            errors.append(
                f".agents/roles/{role.name}.toml claude_tools must include least-privilege "
                f"{_MCP_TOOL_PREFIX}* entries"
            )
        if role.antigravity_command_policy == "off" and _ROLE_UV_RUN_RE.search(role.instructions):
            errors.append(
                f".agents/roles/{role.name}.toml has antigravity_command_policy = 'off' "
                "and must not instruct itself to run 'uv run' CLI commands"
            )

    critic = role_map.get("critic-reviewer")
    if critic is not None:
        if critic.access != "read-only":
            errors.append("critic-reviewer role must have access = 'read-only'")
        if critic.fork_turns != "none":
            errors.append("critic-reviewer role must have fork_turns = 'none' (clean context)")
        if critic.antigravity_command_policy != "off":
            errors.append("critic-reviewer role must have antigravity_command_policy = 'off'")
        for req_mcp in (
            f"{_MCP_TOOL_PREFIX}get_iteration_evidence",
            f"{_MCP_TOOL_PREFIX}log_critic_review",
        ):
            if req_mcp not in critic.claude_tools:
                errors.append(f"critic-reviewer claude_tools missing required {req_mcp!r}")

    for ro_role in ("research-scout", "design-architect", "critic-reviewer"):
        role_obj = role_map.get(ro_role)
        if role_obj is not None and role_obj.access != "read-only":
            errors.append(f"{ro_role} role must be read-only")


def run_instruction_qa(repo_root: Path | None = None) -> InstructionQAReport:
    """Run all instruction, skill, role, plugin, parity, and calibration QA checks."""
    root = (repo_root or resolve_repo_root()).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    line_counts: dict[str, int] = {}

    agents_text = _validate_root_docs(root, errors, line_counts)
    skill_texts, reference_texts = _validate_skills(root, errors, line_counts)
    _validate_roles(root, errors)
    _validate_plugin_files(root, errors)

    parity = sync_adapters(root, check=True)
    if not parity.ok:
        errors.extend(parity.errors)
        for drift in parity.drifted:
            errors.append(
                f"Adapter parity drift: {drift} (run `make sync-adapters` to synchronize)"
            )

    _validate_calibration_consistency(
        root, agents_text, skill_texts, errors, reference_texts=reference_texts
    )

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
