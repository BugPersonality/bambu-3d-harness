"""Path canonicalization, LOCKED-iteration, and protected-config policy for PreToolUse."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final
from urllib.parse import unquote, urlparse

from harness.config import get_workshop_dir
from harness.guards.lock_guard import check_path_lock

PATH_ARG_KEYS: Final[tuple[str, ...]] = (
    "Path",
    "TargetFile",
    "AbsolutePath",
    "FilePath",
    "Directory",
    "TargetDirectory",
    "path",
    "file_path",
    "destination",
    "target_path",
    "old_path",
    "new_path",
    "src",
    "dst",
)

CWD_ARG_KEYS: Final[tuple[str, ...]] = (
    "Cwd",
    "cwd",
    "WorkingDirectory",
    "working_directory",
    "workdir",
)

FILE_MUTATION_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "write_file",
        "edit_file",
        "write_to_file",
        "replace_file_content",
        "multi_replace_file_content",
        "delete_file",
        "remove_file",
        "move_file",
        "rename_file",
        "apply_patch",
        "write",
        "edit",
        "multiedit",
    }
)

DELETE_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "delete_file",
        "remove_file",
        "move_file",
        "rename_file",
    }
)

SHELL_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "run_command",
        "execute_command",
        "shell_command",
        "bash",
        "shell",
    }
)

READ_ONLY_TOOLS: Final[frozenset[str]] = frozenset({"read_file", "view_file", "read"})

PATCH_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"^\*\*\*\s+(?:Update File|Delete File|Add File|Move to):\s*(.+?)\s*$",
    re.MULTILINE,
)

_PATCH_ARG_KEYS: Final[tuple[str, ...]] = ("patch", "Patch", "input", "diff")


_WORKSHOP_SENTINELS: Final[tuple[str, ...]] = (
    "printer-calibration.json",
    "printer-profile.md",
    "maker.md",
    "evolution-log.md",
)


def _norm_parts(path: Path) -> tuple[str, ...]:
    """Normalize path components case-insensitively across all OS/filesystems (fail-closed)."""
    return tuple(part.casefold() for part in path.parts)


def _is_same_path(a: Path, b: Path) -> bool:
    return _norm_parts(a) == _norm_parts(b)


def _is_same_or_within(candidate: Path, ancestor: Path) -> bool:
    cand_parts = _norm_parts(candidate)
    anc_parts = _norm_parts(ancestor)
    return len(cand_parts) >= len(anc_parts) and cand_parts[: len(anc_parts)] == anc_parts


def _gemini_config_path() -> Path:
    return Path(os.path.realpath(os.path.expanduser("~/.gemini/config/config.json")))


def _probe_paths_for_target(path_str: str) -> list[Path]:
    """Return both realpath-resolved and parent-resolved probes (catches outbound symlinks)."""
    expanded = os.path.expanduser(uri_or_path_to_str(path_str))
    abs_path = Path(os.path.abspath(expanded))
    probes: list[Path] = []
    seen: set[Path] = set()
    for cand in (
        Path(os.path.realpath(expanded)),
        Path(os.path.realpath(str(abs_path.parent))) / abs_path.name,
    ):
        if cand not in seen:
            seen.add(cand)
            probes.append(cand)
    return probes


def uri_or_path_to_str(raw: str) -> str:
    """Convert ``file://`` URIs or raw strings to a stripped filesystem path string."""
    cleaned = raw.strip()
    if cleaned.startswith("file://"):
        parsed = urlparse(cleaned)
        return unquote(parsed.path)
    return cleaned


def resolve_agent_cwd(payload: Mapping[str, Any]) -> str | None:
    """Resolve agent working directory from ``cwd`` with fallback to ``workspacePaths[0]``."""
    raw_cwd = payload.get("cwd")
    if isinstance(raw_cwd, str) and raw_cwd.strip():
        return uri_or_path_to_str(raw_cwd)

    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list):
        for entry in ws_paths:
            if isinstance(entry, str) and entry.strip():
                return uri_or_path_to_str(entry)
    return None


def normalize_target_path(raw_path: str, agent_cwd: str | None) -> str:
    """Resolve relative ``raw_path`` against ``agent_cwd`` WITHOUT collapsing symlinks."""
    expanded = os.path.expanduser(uri_or_path_to_str(raw_path))
    if os.path.isabs(expanded):
        return expanded
    if agent_cwd and agent_cwd.strip():
        return os.path.join(os.path.expanduser(agent_cwd.strip()), expanded)
    return expanded


def is_gemini_config_json(path_str: str, *, for_delete: bool = False) -> bool:
    """Return True iff ``path_str`` targets or deletes ``~/.gemini/config/config.json``.

    Handles ``~`` expansion, ``file://`` URIs, symlinks, macOS APFS case-insensitivity
    (e.g. ``~/.GEMINI/config/CONFIG.JSON``), and parent deletions when ``for_delete=True``.
    """
    try:
        probes = _probe_paths_for_target(path_str)
    except (OSError, ValueError):
        return False
    cfg_path = _gemini_config_path()
    for probe in probes:
        if _is_same_path(probe, cfg_path):
            return True
        if for_delete and _is_same_or_within(cfg_path, probe):
            return True
    return False


def _safe_is_dir(path: Path) -> bool:
    """Return ``path.is_dir()``, returning ``False`` on ``OSError`` (e.g. ``ENAMETOOLONG``)."""
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    """Return ``path.is_file()``, returning ``False`` on ``OSError`` (e.g. ``ENAMETOOLONG``)."""
    try:
        return path.is_file()
    except OSError:
        return False


def _is_harness_workshop_dir(directory: Path) -> bool:
    if not _safe_is_dir(directory):
        return False
    return any(_safe_is_file(directory / sentinel) for sentinel in _WORKSHOP_SENTINELS)


def is_protected_workshop_path(path_str: str, *, for_delete: bool = False) -> bool:
    """Return True iff ``path_str`` writes to or deletes a protected ``workshop/`` tree.

    Protects both the active repository's ``workshop/`` directory (honoring
    ``HARNESS_REPO_ROOT``) and any workspace ``workshop/`` directory containing
    canonical calibration/profile sentinels (e.g. ``printer-calibration.json``).
    """
    try:
        probes = _probe_paths_for_target(path_str)
    except (OSError, ValueError):
        return False

    workshop_roots: list[Path] = []
    try:
        repo_ws = Path(os.path.realpath(get_workshop_dir()))
        workshop_roots.append(repo_ws)
    except (OSError, ValueError):
        pass

    for probe in probes:
        for ancestor in (probe, *probe.parents):
            if ancestor.name.casefold() == "workshop" and _is_harness_workshop_dir(ancestor):
                try:
                    real_anc = Path(os.path.realpath(ancestor))
                except OSError:
                    real_anc = ancestor
                if real_anc not in workshop_roots:
                    workshop_roots.append(real_anc)
        if for_delete and _safe_is_dir(probe):
            child_ws = probe / "workshop"
            if _is_harness_workshop_dir(child_ws):
                try:
                    real_child = Path(os.path.realpath(child_ws))
                except OSError:
                    real_child = child_ws
                if real_child not in workshop_roots:
                    workshop_roots.append(real_child)

    for probe in probes:
        for ws_root in workshop_roots:
            if _is_same_or_within(probe, ws_root):
                return True
            if for_delete and _is_same_or_within(ws_root, probe):
                return True
    return False


def check_single_path(
    raw_path: str,
    *,
    agent_cwd: str | None,
    for_delete: bool,
) -> dict[str, str] | None:
    """Return a camelCase deny response if ``raw_path`` is forbidden, else ``None``."""
    if "\x00" in raw_path:
        return {
            "decision": "deny",
            "reason": "Blocked path containing NUL byte (fail-closed).",
        }
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    candidate = normalize_target_path(cleaned, agent_cwd)
    if is_gemini_config_json(candidate, for_delete=for_delete):
        return {
            "decision": "deny",
            "reason": (
                "Blocked direct modification or deletion of ~/.gemini/config/config.json "
                "(forbidden by Antigravity safety policy)."
            ),
        }

    if is_protected_workshop_path(candidate, for_delete=for_delete):
        return {
            "decision": "deny",
            "reason": (
                f"Blocked agent write/delete targeting protected workshop/ path {raw_path!r}. "
                "Workshop truth files require explicit human approval and green `make check`."
            ),
        }

    lock_res = check_path_lock(candidate, for_delete=for_delete)
    if not lock_res.allowed:
        return {"decision": "deny", "reason": lock_res.reason}
    return None


def evaluate_file_tool_args(
    tool_args: Mapping[str, Any],
    *,
    agent_cwd: str | None = None,
    for_delete: bool = False,
    check_patches: bool = True,
) -> dict[str, str] | None:
    """Inspect file-mutation tool arguments (path keys and ``apply_patch`` diffs).

    Returns a camelCase ``{"decision": "deny", "reason": ...}`` dict on violation,
    or ``None`` if all inspected paths are permitted.
    """
    for key in PATH_ARG_KEYS:
        val = tool_args.get(key)
        if isinstance(val, str) and ("\x00" in val or val.strip()):
            deny = check_single_path(val, agent_cwd=agent_cwd, for_delete=for_delete)
            if deny is not None:
                return deny

    if check_patches:
        for patch_key in _PATCH_ARG_KEYS:
            patch_val = tool_args.get(patch_key)
            if isinstance(patch_val, str) and "*** " in patch_val:
                is_del_patch = "Delete File" in patch_val or "Move to" in patch_val
                for path_match in PATCH_PATH_RE.findall(patch_val):
                    deny = check_single_path(
                        path_match,
                        agent_cwd=agent_cwd,
                        for_delete=is_del_patch,
                    )
                    if deny is not None:
                        return deny

    return None


__all__ = [
    "CWD_ARG_KEYS",
    "DELETE_TOOLS",
    "FILE_MUTATION_TOOLS",
    "PATCH_PATH_RE",
    "PATH_ARG_KEYS",
    "READ_ONLY_TOOLS",
    "SHELL_TOOLS",
    "check_single_path",
    "evaluate_file_tool_args",
    "is_gemini_config_json",
    "is_protected_workshop_path",
    "normalize_target_path",
    "resolve_agent_cwd",
    "uri_or_path_to_str",
]
