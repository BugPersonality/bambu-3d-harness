"""Durable Project Ledger & State Machine (``projects/<YYYY-MM-DD>-<slug>/``).

Provides:
- ``create_project``: scaffolds canonical files & directories
- ``next_iteration``: allocates immutable ``iterations/vNNN/`` folders
- ``lock_iteration``: records permanent iteration locks (strictly NO ``--force-unlock``!)
- ``append_decision`` & ``append_ledger``: ``fcntl.flock``-serialized JSONL appends
- ``list_projects`` & ``get_project_snapshot``: structured summaries for CLI/MCP/Studio
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from pydantic import Field

from harness.config import (
    VERSION_RE,
    IterationFiles,
    PrintFiles,
    ProjectFiles,
    get_calibration_path,
    get_projects_dir,
)
from harness.contracts import (
    CeremonyTier,
    CriticReviewRecord,
    DecisionCard,
    GeometryQAReport,
    HarnessModel,
    IterationParams,
    IterationRef,
    LedgerEntry,
    LockedItem,
    MaterialId,
    ProjectPhase,
    ProjectState,
    SlicerQAReport,
    StagedPrintTicket,
    TrackType,
    VersionTag,
    utc_now,
)
from harness.io_atomic import (
    append_jsonl_flocked,
    atomic_write_text,
    flock_directory,
    sha256_bytes,
    sha256_file,
)
from harness.memory.design_compile import compile_design_log, verify_design_active_sync

_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}[a-z0-9]?$")
_VERSION_RE: Final[re.Pattern[str]] = VERSION_RE


class ProjectError(ValueError):
    """Domain error for project ledger operations."""


class ProjectSummary(HarnessModel):
    """Lightweight project listing entry for ``list_projects`` and CLI/MCP."""

    project_id: str
    slug: str
    title: str
    goal: str = ""
    track: TrackType
    tier: CeremonyTier
    phase: ProjectPhase
    active_version: VersionTag | None = None
    iteration_count: int = Field(default=0, ge=0)
    locked_count: int = Field(default=0, ge=0)
    updated_at: datetime
    project_dir: str


class ProjectSnapshot(HarnessModel):
    """Aggregated read snapshot of a project for MCP tools and 3D Studio UI."""

    project_dir: str
    state: ProjectState
    brief_text: str = ""
    design_active_text: str = ""
    design_active_in_sync: bool = True
    decisions: list[DecisionCard] = Field(default_factory=list)
    recent_ledger: list[LedgerEntry] = Field(default_factory=list)
    latest_geometry_qa: GeometryQAReport | None = None
    latest_slicer_qa: SlicerQAReport | None = None
    latest_review: CriticReviewRecord | None = None
    available_artifacts: dict[str, str] = Field(default_factory=dict)
    staged_prints: list[StagedPrintTicket] = Field(default_factory=list)


def normalize_slug(slug: str) -> str:
    """Validate and normalize a project slug (lowercase ASCII letters, digits, hyphens)."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", slug.strip().lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    if not cleaned or not _SLUG_RE.match(cleaned):
        raise ProjectError(
            f"Invalid project slug {slug!r}: must contain lowercase letters, digits, or hyphens"
        )
    if ".." in slug or "/" in slug or "\\" in slug:
        raise ProjectError(f"Project slug must not contain path separators or traversal: {slug!r}")
    return cleaned


def resolve_project_dir(
    project_id_or_path: str | Path,
    *,
    projects_dir: Path | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Resolve either an explicit directory path or a project ID under ``projects/``."""
    candidate = Path(project_id_or_path)
    if candidate.is_dir() and (candidate / ProjectFiles.STATE).is_file():
        return candidate.resolve()

    base = (projects_dir or get_projects_dir(repo_root)).resolve()
    by_id = (base / str(project_id_or_path)).resolve()
    if by_id.is_relative_to(base) and by_id.is_dir() and (by_id / ProjectFiles.STATE).is_file():
        return by_id

    raise FileNotFoundError(
        f"Project not found: {project_id_or_path!r} (checked direct path and {base})"
    )


def get_iteration_dir(project_dir: Path, version: str) -> Path:
    """Return ``<project_dir>/iterations/<version>`` after validating version syntax."""
    if not _VERSION_RE.fullmatch(version):
        raise ProjectError(f"Invalid iteration version {version!r}; expected vNNN (e.g. v001)")
    directory = project_dir / ProjectFiles.ITERATIONS_DIR / version
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ProjectError("Linked iteration directories are not supported")
    return directory


def load_project_state(project_dir: Path) -> ProjectState:
    """Load and validate ``state.json`` from ``project_dir``."""
    state_path = project_dir / ProjectFiles.STATE
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing {ProjectFiles.STATE} in {project_dir}")
    if state_path.is_symlink():
        raise ProjectError("Linked project state is not supported")
    state = ProjectState.model_validate_json(state_path.read_text(encoding="utf-8"))
    if state.project_id != project_dir.name:
        raise ProjectError("Project identity does not match directory")
    return state


def _assert_lock_immutability(existing: ProjectState, state: ProjectState) -> None:
    """Reject removing/altering existing ``LockedItem`` entries or reverting locked iterations."""
    new_locks_by_key = {(item.kind, item.target): item for item in state.locked}
    for old_lock in existing.locked:
        key = (old_lock.kind, old_lock.target)
        candidate = new_locks_by_key.get(key)
        if candidate is None:
            raise ProjectError(
                f"Cannot remove existing lock on {old_lock.kind} {old_lock.target!r}; "
                "locks are immutable (allocate a new iteration via next_iteration())."
            )
        if candidate != old_lock:
            raise ProjectError(
                f"Cannot modify existing lock metadata on {old_lock.kind} {old_lock.target!r}."
            )

    new_iters_by_ver = {ref.version: ref for ref in state.iterations}
    for old_ref in existing.iterations:
        if old_ref.is_locked:
            new_ref = new_iters_by_ver.get(old_ref.version)
            if new_ref is None or not new_ref.is_locked:
                raise ProjectError(f"Cannot unlock or delete locked iteration {old_ref.version!r}.")
            if new_ref != old_ref:
                raise ProjectError(
                    f"Cannot modify locked iteration {old_ref.version!r}; "
                    "allocate a new iteration via next_iteration()."
                )


def save_project_state(project_dir: Path, state: ProjectState) -> ProjectState:
    """Atomically persist ``state.json`` under an exclusive project directory lock.

    Enforces lock immutability: rejects any attempt to remove or alter an existing
    ``LockedItem`` or flip a locked ``IterationRef.is_locked`` from ``True`` to ``False``.
    """
    state_path = project_dir / ProjectFiles.STATE
    with flock_directory(project_dir):
        if state_path.is_file():
            existing = ProjectState.model_validate_json(state_path.read_text(encoding="utf-8"))
            _assert_lock_immutability(existing, state)

        updated = state.model_copy(update={"updated_at": utc_now()})
        atomic_write_text(state_path, updated.model_dump_json(indent=2) + "\n")
    return updated


def update_project_state(
    project_dir: Path,
    mutator: Callable[[ProjectState], ProjectState],
    *,
    after_save: Callable[[], None] | None = None,
) -> ProjectState:
    """Atomically load, transform, lock-verify, and persist ``state.json`` under flock."""
    state_path = project_dir / ProjectFiles.STATE
    with flock_directory(project_dir):
        existing = load_project_state(project_dir)
        candidate = mutator(existing)
        _assert_lock_immutability(existing, candidate)
        updated = candidate.model_copy(update={"updated_at": utc_now()})
        atomic_write_text(state_path, updated.model_dump_json(indent=2) + "\n")
        if after_save is not None:
            after_save()
    return updated


def create_project(
    slug: str,
    goal: str,
    track: TrackType | str = TrackType.PARAMETRIC_CAD,
    tier: CeremonyTier | str = CeremonyTier.T1_EXPRESS,
    *,
    title: str | None = None,
    original_request: str | None = None,
    projects_dir: Path | None = None,
    repo_root: Path | None = None,
    date_str: str | None = None,
    actor: str = "harness",
) -> Path:
    """Create a canonical durable project directory under ``projects/<YYYY-MM-DD>-<slug>/``."""
    clean_slug = normalize_slug(slug)
    clean_goal = goal.strip()
    if not clean_goal:
        raise ProjectError("Project goal must not be empty")

    track_enum = TrackType(track)
    tier_enum = CeremonyTier(tier)
    prefix = date_str or datetime.now(UTC).strftime("%Y-%m-%d")
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", prefix):
        raise ProjectError(f"Invalid date_str {prefix!r}; expected YYYY-MM-DD")

    project_id = f"{prefix}-{clean_slug}"
    root_projects = (projects_dir or get_projects_dir(repo_root)).resolve()
    root_projects.mkdir(parents=True, exist_ok=True)
    project_dir = root_projects / project_id

    if project_dir.exists():
        raise FileExistsError(f"Project directory already exists: {project_dir}")

    project_title = (title or clean_slug.replace("-", " ").title()).strip()
    clean_original_request = (
        original_request.strip()
        if original_request is not None and original_request.strip()
        else clean_goal
    )

    project_dir.mkdir(parents=True, exist_ok=False)
    for subdir in (
        ProjectFiles.CONCEPTS_DIR,
        ProjectFiles.INTERVENTIONS_DIR,
        ProjectFiles.ITERATIONS_DIR,
        ProjectFiles.PRINTS_DIR,
    ):
        (project_dir / subdir).mkdir(parents=True, exist_ok=True)

    brief_content = (
        f"# {project_title}\n\n"
        f"- **Project ID:** `{project_id}`\n"
        f"- **Track:** `{track_enum.value}`\n"
        f"- **Ceremony Tier:** `{tier_enum.value}`\n"
        f"- **Default Material:** `pla_basic` (15 m² home office low-emission default)\n\n"
        f"## Original User Request\n\n"
        f"> Immutable reference preserved verbatim for Tier 3 critic completeness checks.\n\n"
        f"{clean_original_request}\n\n"
        f"## Goal\n\n"
        f"{clean_goal}\n\n"
        f"## Key Dimensions & Fit Requirements\n\n"
        f"- Tag every requirement with its provenance: `[user-stated]`, `[measured]`, "
        f"or `[assumed]`.\n"
        f"- _Record physical measurements, mating objects, and clearance classes here._\n\n"
        f"## Constraints & Notes\n\n"
        f"- Bambu Lab P2S Combo (0.4 mm hardened steel nozzle, Textured PEI, AMS 2 Pro).\n"
    )
    atomic_write_text(project_dir / ProjectFiles.BRIEF, brief_content)

    design_log_content = (
        f"# Design Log — {project_title}\n\n"
        "> Append-only user steers and locked constraints. Format entries as `## [DL-01] Title` "
        "with optional `Category:`, `Date:`, and `Supersedes: DL-NN` lines.\n"
    )
    atomic_write_text(project_dir / ProjectFiles.DESIGN_LOG, design_log_content)
    compile_result = compile_design_log(project_dir, write=True, update_state=False)

    (project_dir / ProjectFiles.DECISIONS).touch()
    (project_dir / ProjectFiles.LEDGER).touch()

    initial_state = ProjectState(
        project_id=project_id,
        slug=clean_slug,
        title=project_title,
        goal=clean_goal,
        track=track_enum,
        tier=tier_enum,
        phase=ProjectPhase.INTAKE,
        design_active_source_hash=compile_result.source_hash,
    )
    atomic_write_text(
        project_dir / ProjectFiles.STATE, initial_state.model_dump_json(indent=2) + "\n"
    )

    append_ledger(
        project_dir,
        LedgerEntry(
            event_type="project_created",
            project_id=project_id,
            actor=actor,
            status="ok",
            summary=f"Created project {project_id} ({track_enum.value}, {tier_enum.value})",
            details={"track": track_enum.value, "tier": tier_enum.value, "slug": clean_slug},
        ),
    )

    return project_dir


def next_iteration(
    project_dir: Path,
    *,
    summary: str = "",
    material: MaterialId | str = MaterialId.PLA_BASIC,
    parameters: dict[str, Any] | None = None,
    part_materials: list[str] | None = None,
    repo_root: Path | None = None,
    actor: str = "harness",
) -> Path:
    """Create the next immutable ``iterations/vNNN/`` directory and register it in ``state.json``.

    Previous iterations are never modified. Serialized with ``fcntl.flock`` on
    the project directory so concurrent calls cannot allocate duplicate versions.
    """
    iterations_root = project_dir / ProjectFiles.ITERATIONS_DIR
    material_str = str(material)

    cal_hash: str | None = None
    cal_path = get_calibration_path(repo_root)
    if cal_path.is_file():
        cal_hash = sha256_file(cal_path)

    with flock_directory(project_dir):
        state = load_project_state(project_dir)

        if iterations_root.is_symlink():
            raise ProjectError("Linked iteration directories are not supported")
        iterations_root.mkdir(exist_ok=True)
        max_num = 0
        for ref in state.iterations:
            match = _VERSION_RE.match(ref.version)
            if match:
                max_num = max(max_num, int(match.group(1)))
        for child in iterations_root.iterdir():
            if child.is_dir():
                match = _VERSION_RE.match(child.name)
                if match:
                    max_num = max(max_num, int(match.group(1)))

        next_num = max_num + 1
        if next_num > 999:
            raise ProjectError(
                f"Iteration ceiling exceeded ({next_num} > 999); max supported tag is v999"
            )
        version = f"v{next_num:03d}"
        iter_dir = get_iteration_dir(project_dir, version)
        iter_dir.mkdir(parents=True, exist_ok=False)
        (iter_dir / IterationFiles.RENDERS_DIR).mkdir(parents=True, exist_ok=True)

        params_obj = IterationParams(
            version=version,
            material=material_str,
            part_materials=list(part_materials) if part_materials else [material_str],
            calibration_profile_sha256=cal_hash,
            parameters=dict(parameters) if parameters else {},
            notes=summary,
        )
        atomic_write_text(
            iter_dir / IterationFiles.PARAMS_JSON,
            params_obj.model_dump_json(indent=2) + "\n",
        )

        new_ref = IterationRef(
            version=version,
            parent_version=state.active_version,
            summary=summary,
            material=material_str,
        )
        updated_state = state.model_copy(
            update={
                "active_version": version,
                "iterations": [*state.iterations, new_ref],
                "updated_at": utc_now(),
            }
        )
        atomic_write_text(
            project_dir / ProjectFiles.STATE,
            updated_state.model_dump_json(indent=2) + "\n",
        )
        project_id = updated_state.project_id

    append_ledger(
        project_dir,
        LedgerEntry(
            event_type="iteration_created",
            project_id=project_id,
            actor=actor,
            iteration=version,
            status="ok",
            summary=summary or f"Created iteration {version}",
            details={"material": material_str, "parent_version": new_ref.parent_version},
        ),
    )

    return iter_dir


_LOCKED_FILE_MODE: Final[int] = 0o444
_LOCKED_DIR_MODE: Final[int] = 0o555


def _apply_readonly_permissions(root: Path) -> None:
    """Recursively enforce OS read-only modes (``0o444`` files / ``0o555`` dirs) bottom-up.

    Strictly skips symlinks (``followlinks=False`` + ``is_symlink()`` guard) so OS
    permission hardening can never alter targets outside the locked iteration directory.
    """
    if not root.exists() or root.is_symlink():
        return
    for dirpath, _dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
        dp = Path(dirpath)
        for fname in filenames:
            fp = dp / fname
            if not fp.is_symlink():
                os.chmod(fp, _LOCKED_FILE_MODE)
        if not dp.is_symlink():
            os.chmod(dp, _LOCKED_DIR_MODE)


def rmtree_readonly(path: Path) -> None:
    """Remove a directory tree that may contain OS read-only (``0o444``/``0o555``) entries.

    Intended strictly for temporary workspace / test teardown (never mutates ``state.json``).
    """
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
        return
    for dirpath, _dirnames, filenames in os.walk(path, topdown=True, followlinks=False):
        dp = Path(dirpath)
        if not dp.is_symlink():
            os.chmod(dp, 0o755)
        for fname in filenames:
            fp = dp / fname
            if not fp.is_symlink():
                os.chmod(fp, 0o644)
    shutil.rmtree(path)


def lock_iteration(
    project_dir: Path,
    version: str,
    *,
    locked_by: str = "user",
    reason: str = "",
    actor: str = "harness",
) -> LockedItem:
    """Permanently mark ``iterations/<version>`` as LOCKED in ``state.json``.

    There is intentionally NO ``--force-unlock`` flag or unlock API. Surgical
    edits must always allocate a new iteration via ``next_iteration()``.
    """
    with flock_directory(project_dir):
        return lock_iteration_under_flock(
            project_dir, version, locked_by=locked_by, reason=reason, actor=actor
        )


def lock_iteration_under_flock(
    project_dir: Path,
    version: str,
    *,
    locked_by: str = "user",
    reason: str = "",
    actor: str = "harness",
) -> LockedItem:
    """Freeze the verified version while the caller still owns the project lock."""
    iter_dir = get_iteration_dir(project_dir, version)
    if not iter_dir.is_dir():
        raise FileNotFoundError(f"Iteration directory does not exist: {iter_dir}")
    if (iter_dir / ".build-incomplete").exists():
        raise ProjectError(f"Cannot lock an incomplete build of {version}")
    rel_path = f"{ProjectFiles.ITERATIONS_DIR}/{version}"
    artifact_hash: str | None = None
    state = load_project_state(project_dir)
    ref_index = next(
        (idx for idx, ref in enumerate(state.iterations) if ref.version == version), None
    )
    if ref_index is None:
        raise ProjectError(f"Iteration {version} is not registered in {ProjectFiles.STATE}")

    existing_lock = next(
        (
            item
            for item in state.locked
            if item.kind == "iteration" and item.target == version
        ),
        None,
    )
    if existing_lock is not None:
        _apply_readonly_permissions(iter_dir)
        return existing_lock

    for candidate_name in (
        IterationFiles.MODEL_3MF,
        IterationFiles.MODEL_STEP,
        IterationFiles.MODEL_PY,
        IterationFiles.PARAMS_JSON,
    ):
        candidate = iter_dir / candidate_name
        if candidate.is_file():
            artifact_hash = sha256_file(candidate)
            break

    now = utc_now()
    lock_item = LockedItem(
        kind="iteration",
        target=version,
        rel_path=rel_path,
        locked_at=now,
        locked_by=locked_by,
        reason=reason,
        artifact_sha256=artifact_hash,
    )

    updated_iterations = list(state.iterations)
    updated_iterations[ref_index] = updated_iterations[ref_index].model_copy(
        update={"is_locked": True, "locked_at": now}
    )
    updated_state = state.model_copy(
        update={
            "iterations": updated_iterations,
            "locked": [*state.locked, lock_item],
            "updated_at": now,
        }
    )
    atomic_write_text(
        project_dir / ProjectFiles.STATE,
        updated_state.model_dump_json(indent=2) + "\n",
    )
    _apply_readonly_permissions(iter_dir)
    project_id = updated_state.project_id
    append_ledger(
        project_dir,
        LedgerEntry(
            event_type="iteration_locked",
            project_id=project_id,
            actor=actor,
            iteration=version,
            status="ok",
            artifact_sha256=artifact_hash,
            summary=reason or f"Locked iteration {version}",
            details={"locked_by": locked_by, "rel_path": rel_path},
        ),
    )

    return lock_item


def set_project_phase(
    project_dir: Path,
    phase: ProjectPhase | str,
    *,
    actor: str = "harness",
    summary: str = "",
) -> ProjectState:
    """Update ``state.phase`` atomically and record a ``phase_changed`` ledger event."""
    new_phase = ProjectPhase(phase)
    with flock_directory(project_dir):
        state = load_project_state(project_dir)
        old_phase = state.phase
        updated = state.model_copy(update={"phase": new_phase, "updated_at": utc_now()})
        atomic_write_text(
            project_dir / ProjectFiles.STATE,
            updated.model_dump_json(indent=2) + "\n",
        )

    append_ledger(
        project_dir,
        LedgerEntry(
            event_type="phase_changed",
            project_id=updated.project_id,
            actor=actor,
            iteration=updated.active_version,
            status="ok",
            summary=summary or f"Phase changed {old_phase.value} -> {new_phase.value}",
            details={"from": old_phase.value, "to": new_phase.value},
        ),
    )
    return updated


def append_decision(
    project_dir: Path,
    card: DecisionCard | dict[str, Any],
    *,
    actor: str | None = None,
    record_ledger: bool = True,
) -> DecisionCard:
    """Append a ``DecisionCard`` to ``decisions.jsonl`` serialized via ``fcntl.flock``."""
    validated = card if isinstance(card, DecisionCard) else DecisionCard.model_validate(card)
    resolved_actor = (
        actor if actor is not None else ("user" if validated.author == "human" else "harness")
    )
    decisions_path = project_dir / ProjectFiles.DECISIONS
    append_jsonl_flocked(decisions_path, validated.model_dump_json())

    if record_ledger and (project_dir / ProjectFiles.STATE).is_file():
        state = load_project_state(project_dir)
        append_ledger(
            project_dir,
            LedgerEntry(
                event_type="decision_logged",
                project_id=state.project_id,
                actor=resolved_actor,
                iteration=validated.iteration,
                status="ok",
                summary=f"[{validated.id}] {validated.title}",
                details={
                    "decision_id": validated.id,
                    "category": validated.category,
                    "author": validated.author,
                },
            ),
        )
    return validated


def append_ledger(
    project_dir: Path,
    entry: LedgerEntry | dict[str, Any],
) -> LedgerEntry:
    """Append a ``LedgerEntry`` to ``ledger.jsonl`` serialized via ``fcntl.flock``."""
    validated = entry if isinstance(entry, LedgerEntry) else LedgerEntry.model_validate(entry)
    ledger_path = project_dir / ProjectFiles.LEDGER
    append_jsonl_flocked(ledger_path, validated.model_dump_json())
    return validated


def read_decisions(project_dir: Path) -> list[DecisionCard]:
    """Read all ``DecisionCard`` records from ``decisions.jsonl``."""
    path = project_dir / ProjectFiles.DECISIONS
    if not path.is_file():
        return []
    cards: list[DecisionCard] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cards.append(DecisionCard.model_validate_json(stripped))
    return cards


def read_ledger(project_dir: Path, *, limit: int | None = None) -> list[LedgerEntry]:
    """Read ``LedgerEntry`` records from ``ledger.jsonl`` (optionally tail ``limit``)."""
    path = project_dir / ProjectFiles.LEDGER
    if not path.is_file():
        return []
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit is not None and limit >= 0:
        lines = lines[-limit:] if limit > 0 else []
    return [LedgerEntry.model_validate_json(ln) for ln in lines]


def list_projects(
    projects_dir: Path | None = None,
    *,
    repo_root: Path | None = None,
    unavailable: list[str] | None = None,
) -> list[ProjectSummary]:
    """List all valid projects under ``projects/`` sorted by most recently updated."""
    base = (projects_dir or get_projects_dir(repo_root)).resolve()
    if not base.is_dir():
        return []

    summaries: list[ProjectSummary] = []
    for child in sorted(base.iterdir()):
        if not child.is_dir():
            continue
        state_path = child / ProjectFiles.STATE
        if not state_path.is_file():
            continue
        try:
            if child.is_symlink():
                raise ValueError("Linked project or state")
            state = load_project_state(child)
        except (ValueError, OSError):
            if unavailable is not None:
                unavailable.append(child.name)
            continue
        summaries.append(
            ProjectSummary(
                project_id=state.project_id,
                slug=state.slug,
                title=state.title,
                goal=state.goal,
                track=state.track,
                tier=state.tier,
                phase=state.phase,
                active_version=state.active_version,
                iteration_count=len(state.iterations),
                locked_count=len(state.locked),
                updated_at=(
                    state.updated_at
                    if state.updated_at.tzinfo else state.updated_at.replace(tzinfo=UTC)
                ),
                project_dir=str(child),
            )
        )

    summaries.sort(key=lambda item: (item.updated_at, item.project_id), reverse=True)
    return summaries


def read_print_history(project_dir: Path) -> list[StagedPrintTicket]:
    """Return only well-formed tickets for this project, never following symlinks."""
    root = project_dir / ProjectFiles.PRINTS_DIR
    if root.is_symlink() or not root.is_dir():
        return []
    tickets = []
    for folder in sorted(root.iterdir()):
        path = folder / PrintFiles.STAGED_JSON
        if folder.is_symlink() or path.is_symlink() or not path.is_file():
            continue
        try:
            ticket = StagedPrintTicket.model_validate_json(path.read_bytes())
        except (ValueError, OSError):
            continue
        if ticket.project_id == project_dir.name and ticket.ticket_id == folder.name:
            tickets.append(ticket)
    return tickets


def get_project_snapshot(
    project_dir: Path,
    *,
    ledger_limit: int = 50,
) -> ProjectSnapshot:
    """Return a rich snapshot of project state, active memory, QA, and artifacts."""
    resolved_dir = project_dir.resolve()
    with flock_directory(resolved_dir):
        return _snapshot_under_lock(resolved_dir, ledger_limit)


def _snapshot_under_lock(resolved_dir: Path, ledger_limit: int) -> ProjectSnapshot:
    from harness.selection import current_reports

    state = load_project_state(resolved_dir)

    brief_path = resolved_dir / ProjectFiles.BRIEF
    brief_text = brief_path.read_text(encoding="utf-8") if brief_path.is_file() else ""

    active_path = resolved_dir / ProjectFiles.DESIGN_ACTIVE
    design_active_text = active_path.read_text(encoding="utf-8") if active_path.is_file() else ""
    in_sync, _ = verify_design_active_sync(resolved_dir)

    decisions = read_decisions(resolved_dir)
    recent_ledger = read_ledger(resolved_dir, limit=ledger_limit)

    latest_geometry_qa: GeometryQAReport | None = None
    latest_slicer_qa: SlicerQAReport | None = None
    latest_review: CriticReviewRecord | None = None
    available_artifacts: dict[str, str] = {}

    if state.active_version is not None:
        iter_dir = get_iteration_dir(resolved_dir, state.active_version)
        if iter_dir.is_dir() and not (iter_dir / ".build-incomplete").exists():
            for name in (
                IterationFiles.MODEL_PY,
                IterationFiles.PARAMS_JSON,
                IterationFiles.MODEL_STEP,
                IterationFiles.MODEL_3MF,
                IterationFiles.MODEL_STL,
                IterationFiles.PREVIEW_GLB,
                IterationFiles.QA_GEOMETRY,
                IterationFiles.QA_SLICE,
                IterationFiles.PLATE_GCODE_3MF,
                IterationFiles.REVIEW_JSON,
            ):
                candidate = iter_dir / name
                if candidate.is_file() and not candidate.is_symlink():
                    available_artifacts[name] = str(candidate.relative_to(resolved_dir))

            renders_dir = iter_dir / IterationFiles.RENDERS_DIR
            if renders_dir.is_dir() and not renders_dir.is_symlink():
                for png in sorted(renders_dir.glob("*.png")):
                    if png.is_symlink() or not png.is_file():
                        continue
                    available_artifacts[f"renders/{png.name}"] = str(png.relative_to(resolved_dir))

            latest_geometry_qa, latest_slicer_qa, latest_review = current_reports(
                resolved_dir, iter_dir, state
            )
            if not latest_slicer_qa or not latest_slicer_qa.ok:
                available_artifacts.pop(IterationFiles.PLATE_GCODE_3MF, None)

    return ProjectSnapshot(
        project_dir=str(resolved_dir),
        state=state,
        brief_text=brief_text,
        design_active_text=design_active_text,
        design_active_in_sync=in_sync,
        decisions=decisions,
        recent_ledger=recent_ledger,
        latest_geometry_qa=latest_geometry_qa,
        latest_slicer_qa=latest_slicer_qa,
        latest_review=latest_review,
        available_artifacts=available_artifacts,
        staged_prints=read_print_history(resolved_dir),
    )


__all__ = [
    "ProjectError",
    "ProjectSnapshot",
    "ProjectSummary",
    "append_decision",
    "append_ledger",
    "create_project",
    "get_iteration_dir",
    "get_project_snapshot",
    "list_projects",
    "load_project_state",
    "lock_iteration",
    "next_iteration",
    "normalize_slug",
    "read_decisions",
    "read_ledger",
    "resolve_project_dir",
    "rmtree_readonly",
    "save_project_state",
    "set_project_phase",
    "sha256_bytes",
    "sha256_file",
    "update_project_state",
]
