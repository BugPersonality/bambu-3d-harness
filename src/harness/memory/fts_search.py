"""Zero-dependency SQLite FTS5 (BM25) search across 3d-harness memory layers.

Indexes:
- ``workshop/*.md``
- ``projects/*/brief.md``
- ``projects/*/design-active.md``
- ``projects/*/decisions.jsonl``
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Literal

from pydantic import Field

from harness.config import ProjectFiles, get_cache_dir, get_projects_dir, get_workshop_dir
from harness.contracts import HarnessModel

_TOKEN_RE = re.compile(r"[\w\-\.\+]+", re.UNICODE)


class MemorySearchHit(HarnessModel):
    """Single BM25-ranked search match returned by SQLite FTS5."""

    doc_id: str
    source_type: Literal["workshop", "brief", "design_active", "decision"]
    project_id: str | None = None
    path: str
    title: str
    snippet: str
    bm25_score: float = Field(
        description="SQLite FTS5 bm25() score (more negative indicates a stronger match)."
    )


def _sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 MATCH expression.

    Quoting individual tokens prevents characters like ``-`` (e.g. ``PETG-CF``)
    or ``.`` (e.g. ``0.4mm``) from triggering FTS5 operator syntax errors, while
    dropping standalone punctuation tokens (e.g. ``+`` in ``PLA + PETG-CF``).
    """
    tokens = [t for t in _TOKEN_RE.findall(query.strip()) if any(c.isalnum() for c in t)]
    if not tokens:
        return ""
    quoted = [f'"{tok.replace(chr(34), chr(34) * 2)}"' for tok in tokens]
    return " AND ".join(quoted)


def _extract_markdown_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
    return fallback


class MemorySearchIndex:
    """SQLite FTS5 BM25 index over workshop and project memory documents."""

    def __init__(self, db_path: Path | str | None = None, *, repo_root: Path | None = None) -> None:
        if db_path is None:
            cache_dir = get_cache_dir(repo_root)
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._db_target: str = str(cache_dir / "memory_fts5.sqlite")
        elif isinstance(db_path, Path):
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._db_target = str(db_path)
        else:
            self._db_target = db_path

        self._conn = sqlite3.connect(self._db_target)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'docs_fts'"
        ).fetchone()
        if row is not None and "porter unicode61" not in str(row["sql"] or "").lower():
            self._conn.execute("DROP TABLE IF EXISTS docs_fts")
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                doc_id UNINDEXED,
                source_type UNINDEXED,
                project_id UNINDEXED,
                path UNINDEXED,
                title,
                body,
                tokenize = 'porter unicode61'
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> MemorySearchIndex:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def rebuild(
        self,
        *,
        repo_root: Path | None = None,
        workshop_dir: Path | None = None,
        projects_dir: Path | None = None,
    ) -> int:
        """Rebuild the FTS5 index from workshop and project files on disk."""
        ws_dir = (workshop_dir or get_workshop_dir(repo_root)).resolve()
        proj_dir = (projects_dir or get_projects_dir(repo_root)).resolve()

        rows: list[tuple[str, str, str, str, str, str]] = []

        # 1. workshop/*.md
        if ws_dir.is_dir():
            for md_file in sorted(ws_dir.glob("*.md")):
                if not md_file.is_file():
                    continue
                body = md_file.read_text(encoding="utf-8")
                title = _extract_markdown_title(body, md_file.name)
                rows.append(
                    (f"workshop:{md_file.name}", "workshop", "", str(md_file), title, body)
                )

        # 2. projects/*/{brief.md, design-active.md, decisions.jsonl}
        if proj_dir.is_dir():
            for pdir in sorted(proj_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                project_id = pdir.name

                brief_path = pdir / ProjectFiles.BRIEF
                if brief_path.is_file():
                    body = brief_path.read_text(encoding="utf-8")
                    title = _extract_markdown_title(body, f"{project_id} brief")
                    rows.append(
                        (
                            f"brief:{project_id}",
                            "brief",
                            project_id,
                            str(brief_path),
                            title,
                            body,
                        )
                    )

                active_path = pdir / ProjectFiles.DESIGN_ACTIVE
                if active_path.is_file():
                    body = active_path.read_text(encoding="utf-8")
                    title = _extract_markdown_title(body, f"{project_id} active design")
                    rows.append(
                        (
                            f"design_active:{project_id}",
                            "design_active",
                            project_id,
                            str(active_path),
                            title,
                            body,
                        )
                    )

                decisions_path = pdir / ProjectFiles.DECISIONS
                if decisions_path.is_file():
                    for line_idx, raw_line in enumerate(
                        decisions_path.read_text(encoding="utf-8").splitlines(), start=1
                    ):
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        try:
                            payload = json.loads(stripped)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(payload, dict):
                            continue
                        dec_id = str(payload.get("id", f"line-{line_idx}"))
                        dec_title = str(payload.get("title", dec_id))
                        rationale = str(payload.get("rationale", ""))
                        category = str(payload.get("category", ""))
                        alternatives = payload.get("alternatives", [])
                        alt_text = (
                            " ".join(str(a) for a in alternatives)
                            if isinstance(alternatives, list)
                            else ""
                        )
                        body_parts = [
                            f"[{dec_id}] ({category}) {dec_title}",
                            rationale,
                            f"Alternatives: {alt_text}" if alt_text else "",
                        ]
                        body = "\n".join(part for part in body_parts if part)
                        rows.append(
                            (
                                f"decision:{project_id}:{dec_id}:{line_idx}",
                                "decision",
                                project_id,
                                str(decisions_path),
                                f"[{dec_id}] {dec_title}",
                                body,
                            )
                        )

        with self._conn:
            self._conn.execute("DELETE FROM docs_fts")
            self._conn.executemany(
                """
                INSERT INTO docs_fts (doc_id, source_type, project_id, path, title, body)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        return len(rows)

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        source_types: list[str] | None = None,
        project_id: str | None = None,
    ) -> list[MemorySearchHit]:
        """Execute a BM25-ranked FTS5 query across indexed memory documents."""
        if limit <= 0:
            return []
        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []

        where_clauses = ["docs_fts MATCH ?"]
        params: list[object] = [fts_query]

        if source_types:
            placeholders = ", ".join("?" for _ in source_types)
            where_clauses.append(f"source_type IN ({placeholders})")
            params.extend(source_types)

        if project_id is not None:
            where_clauses.append("project_id = ?")
            params.append(project_id)

        params.append(limit)
        sql = f"""
            SELECT
                doc_id,
                source_type,
                project_id,
                path,
                title,
                snippet(docs_fts, 5, '[', ']', '...', 24) AS snippet,
                bm25(docs_fts, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0) AS score
            FROM docs_fts
            WHERE {' AND '.join(where_clauses)}
            ORDER BY score ASC
            LIMIT ?
        """
        cursor = self._conn.execute(sql, params)
        hits: list[MemorySearchHit] = []
        for row in cursor.fetchall():
            proj_val = str(row["project_id"])
            hits.append(
                MemorySearchHit(
                    doc_id=str(row["doc_id"]),
                    source_type=row["source_type"],
                    project_id=proj_val or None,
                    path=str(row["path"]),
                    title=str(row["title"]),
                    snippet=str(row["snippet"] or ""),
                    bm25_score=float(row["score"]),
                )
            )
        return hits


def search_memory(
    query: str,
    *,
    repo_root: Path | None = None,
    workshop_dir: Path | None = None,
    projects_dir: Path | None = None,
    db_path: Path | str | None = None,
    limit: int = 10,
    source_types: list[str] | None = None,
    project_id: str | None = None,
    rebuild: bool = True,
) -> list[MemorySearchHit]:
    """Convenience wrapper: build/open FTS5 index and return BM25 search hits."""
    with MemorySearchIndex(db_path=db_path, repo_root=repo_root) as index:
        if rebuild:
            index.rebuild(
                repo_root=repo_root,
                workshop_dir=workshop_dir,
                projects_dir=projects_dir,
            )
        return index.search(
            query,
            limit=limit,
            source_types=source_types,
            project_id=project_id,
        )


__all__ = [
    "MemorySearchHit",
    "MemorySearchIndex",
    "search_memory",
]
