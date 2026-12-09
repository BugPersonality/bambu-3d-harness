"""Zero-token deterministic compiler from ``design-log.md`` to ``design-active.md``.

Adapted from ``higgsfield-video-harness``'s ``memory_compile.py`` pattern:
resolves ``Supersedes: DL-NN`` chains, detects duplicate IDs, orphan/dangling
references, and cycles, and embeds ``source_hash: sha256:<hex>`` for instant
staleness verification without spending LLM tokens.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Final

from pydantic import Field

from harness.config import ProjectFiles
from harness.contracts import HarnessModel, ProjectState, Sha256Hex, utc_now

_HEADING_RE: Final[re.Pattern[str]] = re.compile(
    r"^#{2,3}\s+(?:\[(?P<id_br>DL-\d+)\]|(?P<id_plain>DL-\d+))(?:\s*[:\-–—]?\s*(?P<rest>.*))?$"
)
_META_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:-\s*)?(?:\*\*)?(?P<key>Category|Date|Supersedes)(?:\*\*)?\s*:\s*(?:\*\*)?(?P<val>.*?)(?:\*\*)?\s*$",
    re.IGNORECASE,
)
_INLINE_CATEGORY_RE: Final[re.Pattern[str]] = re.compile(r"^\((?P<cat>[^)]+)\)\s*(?P<title>.*)$")
_DL_ID_RE: Final[re.Pattern[str]] = re.compile(r"\bDL-\d+\b")
_SOURCE_HASH_RE: Final[re.Pattern[str]] = re.compile(
    r"<!--\s*source_hash\s*:\s*sha256:([0-9a-fA-F]{64})\s*-->"
)

_CANONICAL_CATEGORY_ORDER: Final[tuple[str, ...]] = (
    "Approved / LOCKED",
    "Never",
    "Change / Steer",
    "More of",
    "Constraint",
    "General",
)

_CATEGORY_ALIASES: Final[dict[str, str]] = {
    "approved": "Approved / LOCKED",
    "locked": "Approved / LOCKED",
    "approved / locked": "Approved / LOCKED",
    "approved/locked": "Approved / LOCKED",
    "never": "Never",
    "avoid": "Never",
    "change": "Change / Steer",
    "steer": "Change / Steer",
    "change / steer": "Change / Steer",
    "change/steer": "Change / Steer",
    "more of": "More of",
    "more": "More of",
    "constraint": "Constraint",
    "constraints": "Constraint",
    "general": "General",
}


class DesignCompileError(ValueError):
    """Raised when ``design-log.md`` contains duplicate IDs, cycles, or orphan links."""


class DesignLogEntry(HarnessModel):
    """Single parsed ``DL-NN`` entry from ``design-log.md``."""

    entry_id: str = Field(pattern=r"^DL-\d+$")
    category: str = "General"
    date: str | None = None
    supersedes: list[str] = Field(default_factory=list)
    title: str = ""
    body: str = ""
    line_number: int = Field(default=1, ge=1)


class DesignCompileResult(HarnessModel):
    """Deterministic compilation output for ``design-active.md``."""

    source_hash: Sha256Hex
    total_entries: int = Field(ge=0)
    active_entries: list[DesignLogEntry] = Field(default_factory=list)
    superseded_ids: list[str] = Field(default_factory=list)
    superseded_by: dict[str, list[str]] = Field(default_factory=dict)
    markdown: str
    output_path: str | None = None


def _normalize_category(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        return "General"
    return _CATEGORY_ALIASES.get(cleaned.lower(), cleaned)


def _parse_supersedes(raw_value: str) -> list[str]:
    cleaned = raw_value.strip()
    if not cleaned or cleaned.lower() in {"none", "n/a", "-", "null"}:
        return []
    found = _DL_ID_RE.findall(cleaned)
    if not found:
        raise DesignCompileError(
            f"Malformed Supersedes field {raw_value!r}: expected one or more DL-NN identifiers"
        )
    # Deduplicate preserving order
    unique: list[str] = []
    for item in found:
        if item not in unique:
            unique.append(item)
    return unique


def parse_design_log(raw_text: str) -> list[DesignLogEntry]:
    """Parse ``DL-NN`` entries from ``design-log.md`` content."""
    entries: list[DesignLogEntry] = []
    current_id: str | None = None
    current_title = ""
    current_category = "General"
    current_date: str | None = None
    current_supersedes: list[str] = []
    current_line = 1
    body_lines: list[str] = []
    in_body = False

    def _flush() -> None:
        nonlocal current_id, current_title, current_category, current_date
        nonlocal current_supersedes, body_lines, in_body
        if current_id is None:
            return
        body_text = "\n".join(body_lines).strip()
        entries.append(
            DesignLogEntry(
                entry_id=current_id,
                category=_normalize_category(current_category),
                date=current_date,
                supersedes=list(current_supersedes),
                title=current_title.strip(),
                body=body_text,
                line_number=current_line,
            )
        )
        current_id = None
        current_title = ""
        current_category = "General"
        current_date = None
        current_supersedes = []
        body_lines = []
        in_body = False

    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        heading_match = _HEADING_RE.match(line.strip())
        if heading_match:
            _flush()
            current_id = heading_match.group("id_br") or heading_match.group("id_plain")
            current_line = lineno
            rest = (heading_match.group("rest") or "").strip()
            inline_cat = _INLINE_CATEGORY_RE.match(rest)
            if inline_cat:
                current_category = _normalize_category(inline_cat.group("cat"))
                current_title = inline_cat.group("title").strip()
            else:
                current_title = rest
            continue

        if current_id is None:
            continue

        if not in_body:
            meta_match = _META_LINE_RE.match(line.strip())
            if meta_match:
                key = meta_match.group("key").lower()
                val = meta_match.group("val").strip()
                if key == "category":
                    current_category = _normalize_category(val)
                elif key == "date":
                    current_date = val or None
                elif key == "supersedes":
                    for target_id in _parse_supersedes(val):
                        if target_id not in current_supersedes:
                            current_supersedes.append(target_id)
                continue
            if line.strip():
                in_body = True

        body_lines.append(line)

    _flush()
    return entries


def _validate_graph(entries: list[DesignLogEntry]) -> dict[str, list[str]]:
    """Check duplicate IDs, orphan Supersedes links, and cycles.

    Returns a mapping ``target_id -> [superseding_ids...]``.
    """
    by_id: dict[str, DesignLogEntry] = {}
    for entry in entries:
        if entry.entry_id in by_id:
            prev_line = by_id[entry.entry_id].line_number
            raise DesignCompileError(
                f"Duplicate design-log ID {entry.entry_id} at lines {prev_line} and "
                f"{entry.line_number}"
            )
        by_id[entry.entry_id] = entry

    superseded_by: dict[str, list[str]] = {}
    for entry in entries:
        for target in entry.supersedes:
            if target == entry.entry_id:
                raise DesignCompileError(
                    f"Self-superseding cycle detected: {entry.entry_id} supersedes itself"
                )
            if target not in by_id:
                raise DesignCompileError(
                    f"Orphan Supersedes reference in {entry.entry_id}: "
                    f"target {target} does not exist in design-log.md"
                )
            superseded_by.setdefault(target, []).append(entry.entry_id)

    # DFS cycle detection across entry -> entry.supersedes edges
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []

    def _dfs(node_id: str) -> None:
        state[node_id] = 1
        stack.append(node_id)
        for nxt in by_id[node_id].supersedes:
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                cycle_start = stack.index(nxt)
                cycle_path = " -> ".join([*stack[cycle_start:], nxt])
                raise DesignCompileError(f"Supersedes cycle detected: {cycle_path}")
            if nxt_state == 0:
                _dfs(nxt)
        stack.pop()
        state[node_id] = 2

    for entry in entries:
        if state.get(entry.entry_id, 0) == 0:
            _dfs(entry.entry_id)

    return superseded_by


def _render_active_markdown(
    source_hash: str,
    active_entries: list[DesignLogEntry],
    superseded_by: dict[str, list[str]],
) -> str:
    lines: list[str] = [
        "# Active Design Rules (Compiled)",
        "",
        f"<!-- source_hash: sha256:{source_hash} -->",
        "> Auto-generated deterministically from `design-log.md` (0 LLM tokens). "
        "Do not edit manually; append to `design-log.md` and re-compile.",
        "",
    ]

    if not active_entries:
        lines.append("_No active design log entries yet._")
        lines.append("")
    else:
        grouped: dict[str, list[DesignLogEntry]] = {}
        for entry in active_entries:
            grouped.setdefault(entry.category, []).append(entry)

        ordered_categories: list[str] = [
            cat for cat in _CANONICAL_CATEGORY_ORDER if cat in grouped
        ]
        extra_categories = sorted(cat for cat in grouped if cat not in _CANONICAL_CATEGORY_ORDER)
        ordered_categories.extend(extra_categories)

        for cat in ordered_categories:
            lines.append(f"## {cat}")
            lines.append("")
            for entry in grouped[cat]:
                heading = f"### [{entry.entry_id}]"
                if entry.title:
                    heading = f"{heading} {entry.title}"
                lines.append(heading)
                meta_parts: list[str] = []
                if entry.date:
                    meta_parts.append(f"Date: `{entry.date}`")
                if entry.supersedes:
                    meta_parts.append(f"Supersedes: `{', '.join(entry.supersedes)}`")
                if meta_parts:
                    lines.append(f"_{' | '.join(meta_parts)}_")
                if entry.body:
                    lines.append(entry.body)
                lines.append("")

    if superseded_by:
        lines.append("## Superseded History")
        lines.append("")
        for old_id in sorted(superseded_by):
            replacers = ", ".join(superseded_by[old_id])
            lines.append(f"- `{old_id}` superseded by `{replacers}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def compile_design_log_text(raw_text: str) -> DesignCompileResult:
    """Compile raw ``design-log.md`` text into conflict-free active rules."""
    source_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    entries = parse_design_log(raw_text)
    superseded_by = _validate_graph(entries)

    superseded_set = set(superseded_by.keys())
    active_entries = [entry for entry in entries if entry.entry_id not in superseded_set]
    superseded_ids = [entry.entry_id for entry in entries if entry.entry_id in superseded_set]

    markdown = _render_active_markdown(source_hash, active_entries, superseded_by)
    return DesignCompileResult(
        source_hash=source_hash,
        total_entries=len(entries),
        active_entries=active_entries,
        superseded_ids=superseded_ids,
        superseded_by=superseded_by,
        markdown=markdown,
    )


def extract_source_hash(design_active_text: str) -> str | None:
    """Extract the embedded lowercase SHA-256 ``source_hash`` from ``design-active.md``."""
    match = _SOURCE_HASH_RE.search(design_active_text)
    if not match:
        return None
    return match.group(1).lower()


def verify_design_active_sync(project_dir: Path) -> tuple[bool, str]:
    """Verify that ``design-active.md`` matches the SHA-256 hash of ``design-log.md``."""
    log_path = project_dir / ProjectFiles.DESIGN_LOG
    active_path = project_dir / ProjectFiles.DESIGN_ACTIVE

    if not log_path.is_file():
        return False, f"Missing {ProjectFiles.DESIGN_LOG} in {project_dir}"
    if not active_path.is_file():
        return False, f"Missing {ProjectFiles.DESIGN_ACTIVE} in {project_dir}"

    expected_hash = hashlib.sha256(log_path.read_bytes()).hexdigest()
    embedded_hash = extract_source_hash(active_path.read_text(encoding="utf-8"))
    if embedded_hash is None:
        return False, f"{ProjectFiles.DESIGN_ACTIVE} is missing source_hash metadata comment"
    if embedded_hash != expected_hash:
        return (
            False,
            f"Stale {ProjectFiles.DESIGN_ACTIVE}: embedded source_hash {embedded_hash[:12]}... "
            f"!= {ProjectFiles.DESIGN_LOG} hash {expected_hash[:12]}...",
        )
    return True, "in_sync"


def compile_design_log(
    project_dir: Path,
    *,
    write: bool = True,
    update_state: bool = True,
) -> DesignCompileResult:
    """Compile ``<project_dir>/design-log.md`` into ``<project_dir>/design-active.md``.

    When ``update_state`` is True and ``state.json`` exists, updates
    ``ProjectState.design_active_source_hash`` atomically.
    """
    log_path = project_dir / ProjectFiles.DESIGN_LOG
    if not log_path.is_file():
        raise FileNotFoundError(f"Design log not found: {log_path}")

    raw_bytes = log_path.read_bytes()
    raw_text = raw_bytes.decode("utf-8")
    result = compile_design_log_text(raw_text)
    # Guarantee exact byte hash alignment with raw_bytes
    exact_hash = hashlib.sha256(raw_bytes).hexdigest()
    if exact_hash != result.source_hash:
        markdown = _render_active_markdown(exact_hash, result.active_entries, result.superseded_by)
        result = result.model_copy(update={"source_hash": exact_hash, "markdown": markdown})

    active_path = project_dir / ProjectFiles.DESIGN_ACTIVE
    if write:
        state_path = project_dir / ProjectFiles.STATE
        dir_fd = os.open(str(project_dir), os.O_RDONLY)
        try:
            fcntl.flock(dir_fd, fcntl.LOCK_EX)
            try:
                _atomic_write_text(active_path, result.markdown)
                if update_state and state_path.is_file():
                    state = ProjectState.model_validate_json(state_path.read_text(encoding="utf-8"))
                    updated = state.model_copy(
                        update={
                            "design_active_source_hash": exact_hash,
                            "updated_at": utc_now(),
                        }
                    )
                    _atomic_write_text(state_path, updated.model_dump_json(indent=2) + "\n")
            finally:
                fcntl.flock(dir_fd, fcntl.LOCK_UN)
        finally:
            os.close(dir_fd)
        result = result.model_copy(update={"output_path": str(active_path)})

    return result


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


__all__ = [
    "DesignCompileError",
    "DesignCompileResult",
    "DesignLogEntry",
    "compile_design_log",
    "compile_design_log_text",
    "extract_source_hash",
    "parse_design_log",
    "verify_design_active_sync",
]
