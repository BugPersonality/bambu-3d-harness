"""Immutable LOCKED-iteration guard with symlink and path-traversal canonicalization.

Used both inside the Python API (e.g., ``review_guard.py`` and CAD workers) and
by the CLI ``harness check-lock <path>`` / Antigravity ``PreToolUse`` hook.
Fails closed on corrupt ``state.json`` or malformed paths.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from harness.config import ProjectFiles
from harness.contracts import HarnessModel, LockedItem, ProjectState


class LockCheckResult(HarnessModel):
    """Structured result from evaluating whether a path falls inside a LOCKED item."""

    allowed: bool
    locked: bool
    target_path: str
    resolved_path: str
    project_dir: str | None = None
    matched_lock: LockedItem | None = None
    reason: str = ""


class LockViolationError(PermissionError):
    """Raised when an operation attempts to modify a LOCKED iteration or artifact."""

    def __init__(self, result: LockCheckResult) -> None:
        self.result = result
        super().__init__(result.reason or f"Write denied: locked path {result.target_path}")


def _canonicalize_path(path: Path | str) -> Path:
    """Resolve symlinks (including dangling symlinks) and normalize ``..`` components."""
    raw = str(path)
    if "\x00" in raw:
        raise ValueError("Path contains NUL byte")
    # os.path.realpath resolves intermediate AND leaf symlinks even if target does not exist yet
    return Path(os.path.realpath(os.path.expanduser(raw)))


def _norm_parts(path: Path) -> tuple[str, ...]:
    """Normalize path components case-insensitively across all OS/filesystems (fail-closed)."""
    return tuple(part.casefold() for part in path.parts)


def _collect_prefix_probes(syntactic_path: Path) -> list[Path]:
    """Build canonicalized probes for a syntactic path AND every ancestor prefix.

    Catches symlinks stored INSIDE a locked directory that point outside the project
    (both leaf symlinks like ``v001/escape.py -> /tmp/out`` and intermediate directory
    symlinks like ``v001/sub/child.py`` where ``v001/sub -> /tmp/outside_dir``).
    """
    probes: list[Path] = []
    seen: set[Path] = set()
    cur = syntactic_path
    while True:
        parent_resolved = _canonicalize_path(cur.parent)
        candidate = parent_resolved / cur.name
        if candidate not in seen:
            seen.add(candidate)
            probes.append(candidate)
        resolved = _canonicalize_path(cur)
        if resolved not in seen:
            seen.add(resolved)
            probes.append(resolved)
        if cur.parent == cur:
            break
        cur = cur.parent
    return probes


def _is_same_or_within(candidate: Path, ancestor: Path) -> bool:
    """Return True if ``candidate`` equals or is inside ``ancestor`` (case-insensitive)."""
    cand_parts = _norm_parts(candidate)
    anc_parts = _norm_parts(ancestor)
    return len(cand_parts) >= len(anc_parts) and cand_parts[: len(anc_parts)] == anc_parts


_DESCENDANT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)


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


def _find_descendant_project_dirs(
    root: Path,
    *,
    max_depth: int = 4,
    max_dirs: int = 500,
) -> list[Path]:
    """Walk downward from ``root`` to find tracked projects (used when ``for_delete=True``).

    Prevents ``rm -rf projects/`` or ``delete_file`` on an ancestor above projects
    from wiping projects containing LOCKED iterations.
    """
    if not _safe_is_dir(root):
        return []
    found: list[Path] = []
    visited = 0
    root_depth = len(root.parts)
    try:
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            visited += 1
            cur = Path(dirpath)
            if ProjectFiles.STATE in filenames:
                found.append(_canonicalize_path(cur))
                dirnames.clear()
                continue
            if visited >= max_dirs or (len(cur.parts) - root_depth) >= max_depth:
                dirnames.clear()
                continue
            # Prune noisy dirs and prioritize `projects` first so deep repos find projects fast
            kept = [d for d in dirnames if d not in _DESCENDANT_SKIP_DIRS]
            kept.sort(key=lambda d: (0 if d.casefold() == "projects" else 1, d))
            dirnames[:] = kept
    except OSError:
        return found
    return found


def find_enclosing_project_dir(resolved_path: Path) -> Path | None:
    """Walk upward from ``resolved_path`` to locate a project dir containing ``state.json``."""
    probe = resolved_path if _safe_is_dir(resolved_path) else resolved_path.parent
    for candidate in (probe, *probe.parents):
        if _safe_is_file(candidate / ProjectFiles.STATE):
            return candidate
    return None


def _collect_locked_items(state: ProjectState) -> list[LockedItem]:
    """Combine explicit ``state.locked`` records with any ``is_locked`` iteration refs."""
    items: list[LockedItem] = list(state.locked)
    covered_targets = {(item.kind, item.target) for item in items}
    for ref in state.iterations:
        if ref.is_locked and ("iteration", ref.version) not in covered_targets:
            items.append(
                LockedItem(
                    kind="iteration",
                    target=ref.version,
                    rel_path=f"{ProjectFiles.ITERATIONS_DIR}/{ref.version}",
                    locked_at=ref.locked_at or state.updated_at,
                    locked_by="state",
                    reason="Iteration marked is_locked=True in state.json",
                    artifact_sha256=ref.model_sha256,
                )
            )
    return items


def check_path_lock(
    target_path: Path | str,
    *,
    project_dir: Path | str | None = None,
    for_delete: bool = False,
) -> LockCheckResult:
    """Check whether writing to (or deleting) ``target_path`` violates any LOCKED record.

    Defends against:
    - Relative ``..`` path traversal (e.g., ``iterations/v002/../v001/model.py``)
    - Symlinks outside or inside the project pointing into a LOCKED iteration
    - Dangling symlinks whose resolved target lies inside a LOCKED iteration
    - Corrupt/unparseable ``state.json`` (fails closed)
    """
    raw_str = str(target_path)
    try:
        resolved_target = _canonicalize_path(target_path)
    except ValueError as exc:
        return LockCheckResult(
            allowed=False,
            locked=True,
            target_path=raw_str,
            resolved_path="",
            reason=f"Invalid path rejected (fail-closed): {exc}",
        )

    candidate_projects: list[Path] = []
    explicit_proj: Path | None = None
    if project_dir is not None:
        try:
            explicit_proj = _canonicalize_path(project_dir)
            candidate_projects.append(explicit_proj)
        except ValueError as exc:
            return LockCheckResult(
                allowed=False,
                locked=True,
                target_path=raw_str,
                resolved_path=str(resolved_target),
                reason=f"Invalid project_dir rejected (fail-closed): {exc}",
            )

    # Build syntactic candidates (both cwd-relative and project-relative if explicit_proj given)
    raw_expanded = Path(os.path.expanduser(raw_str))
    syntactic_candidates: list[Path] = [Path(os.path.abspath(str(raw_expanded)))]
    if explicit_proj is not None and not raw_expanded.is_absolute():
        proj_rel_syn = Path(os.path.abspath(str(explicit_proj / raw_expanded)))
        if proj_rel_syn not in syntactic_candidates:
            syntactic_candidates.append(proj_rel_syn)

    all_probes: list[Path] = []
    seen_probes: set[Path] = set()
    for syn_cand in syntactic_candidates:
        for p in _collect_prefix_probes(syn_cand):
            if p not in seen_probes:
                seen_probes.add(p)
                all_probes.append(p)

    # Direct leaf target probes (used for `for_delete` parent-deletion checks)
    leaf_targets: list[Path] = [resolved_target]
    for syn_cand in syntactic_candidates:
        leaf_resolved = _canonicalize_path(syn_cand)
        if leaf_resolved not in leaf_targets:
            leaf_targets.append(leaf_resolved)
        leaf_parent_probe = _canonicalize_path(syn_cand.parent) / syn_cand.name
        if leaf_parent_probe not in leaf_targets:
            leaf_targets.append(leaf_parent_probe)

    # Also locate enclosing project(s) from all probes and syntactic candidates
    for probe_root in (resolved_target, *syntactic_candidates, *all_probes):
        enc = find_enclosing_project_dir(probe_root)
        if enc is not None:
            resolved_enc = _canonicalize_path(enc)
            if resolved_enc not in candidate_projects:
                candidate_projects.append(resolved_enc)

    # When deleting a directory above projects/ (e.g. `rm -rf projects` or repo root),
    # scan downward for descendant projects so LOCKED iterations cannot be wiped.
    if for_delete:
        for leaf in leaf_targets:
            for desc_proj in _find_descendant_project_dirs(leaf):
                if desc_proj not in candidate_projects:
                    candidate_projects.append(desc_proj)

    if not candidate_projects:
        return LockCheckResult(
            allowed=True,
            locked=False,
            target_path=raw_str,
            resolved_path=str(resolved_target),
            reason="Path is outside any tracked project",
        )

    for proj in candidate_projects:
        state_path = proj / ProjectFiles.STATE
        if not _safe_is_file(state_path):
            continue
        try:
            state = ProjectState.model_validate_json(state_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            return LockCheckResult(
                allowed=False,
                locked=True,
                target_path=raw_str,
                resolved_path=str(resolved_target),
                project_dir=str(proj),
                reason=f"Corrupt or unreadable {ProjectFiles.STATE} (fail-closed): {exc}",
            )

        for lock_item in _collect_locked_items(state):
            locked_abs = _canonicalize_path(proj / lock_item.rel_path)
            # Only enforce locks that stay within this project tree
            if not _is_same_or_within(locked_abs, proj):
                return LockCheckResult(
                    allowed=False,
                    locked=True,
                    target_path=raw_str,
                    resolved_path=str(resolved_target),
                    project_dir=str(proj),
                    matched_lock=lock_item,
                    reason=(
                        f"Suspicious lock rel_path {lock_item.rel_path!r} escapes project "
                        f"root (fail-closed)"
                    ),
                )

            # Deny if resolved target OR any syntactic prefix traverses into/through locked_abs
            for probe in all_probes:
                if _is_same_or_within(probe, locked_abs):
                    return LockCheckResult(
                        allowed=False,
                        locked=True,
                        target_path=raw_str,
                        resolved_path=str(resolved_target),
                        project_dir=str(proj),
                        matched_lock=lock_item,
                        reason=(
                            f"Path {raw_str!r} (resolved: {resolved_target}) targets LOCKED "
                            f"{lock_item.kind} {lock_item.target!r} ({lock_item.rel_path}). "
                            "Create a new iteration via next_iteration() instead."
                        ),
                    )
            if for_delete:
                for leaf in leaf_targets:
                    if _is_same_or_within(locked_abs, leaf):
                        return LockCheckResult(
                            allowed=False,
                            locked=True,
                            target_path=raw_str,
                            resolved_path=str(resolved_target),
                            project_dir=str(proj),
                            matched_lock=lock_item,
                            reason=(
                                f"Deleting {raw_str!r} would remove LOCKED {lock_item.kind} "
                                f"{lock_item.target!r} ({lock_item.rel_path})."
                            ),
                        )

    return LockCheckResult(
        allowed=True,
        locked=False,
        target_path=raw_str,
        resolved_path=str(resolved_target),
        project_dir=str(candidate_projects[0]),
        reason="Path is unlocked",
    )


def assert_path_unlocked(
    target_path: Path | str,
    *,
    project_dir: Path | str | None = None,
    for_delete: bool = False,
) -> LockCheckResult:
    """Assert that ``target_path`` is writable, raising ``LockViolationError`` if LOCKED."""
    result = check_path_lock(target_path, project_dir=project_dir, for_delete=for_delete)
    if not result.allowed:
        raise LockViolationError(result)
    return result


def evaluate_pre_tool_lock(
    tool_args: dict[str, Any],
    *,
    for_delete: bool = False,
    agent_cwd: str | None = None,
) -> dict[str, Any]:
    """Evaluate tool arguments for an Antigravity ``PreToolUse`` hook.

    Delegates directly to ``harness.guards.pre_tool.path_policy.evaluate_file_tool_args``
    so path-key handling, ``file://`` URI normalization, ``~/.gemini/config/config.json``
    protection, and ``apply_patch`` checks share a single source of truth.
    """
    from harness.guards.pre_tool.path_policy import evaluate_file_tool_args

    deny = evaluate_file_tool_args(
        tool_args,
        agent_cwd=agent_cwd,
        for_delete=for_delete,
        check_patches=True,
    )
    if deny is not None:
        return deny
    return {"decision": "allow", "reason": "No locked iteration paths affected"}


__all__ = [
    "LockCheckResult",
    "LockViolationError",
    "assert_path_unlocked",
    "check_path_lock",
    "evaluate_pre_tool_lock",
    "find_enclosing_project_dir",
]
