"""Read-only CAD component library and workshop memory search MCP tool handlers.

Exposes three zero-OCCT read-only discovery tools ready for registration in
``harness.mcp.runtime``:

- ``search_cad_library``: Bilingual (RU+EN) SQLite FTS5 BM25 search over ``harness.cad_lib``.
- ``get_cad_component``: Full signature, parameters, DfAM notes, calibration rules, and
  runnable ``usage_snippet`` for one CAD library component.
- ``search_workshop_memory``: BM25 SQLite FTS5 search over ``workshop/*.md`` and durable
  project briefs, compiled active constraints, and Mini-ADR decisions.
"""

from __future__ import annotations

from typing import Annotated, Any, Final

from mcp import types
from pydantic import Field

from harness.cad_lib.catalog import (
    get_cad_component,
    list_cad_categories,
    search_cad_library,
)
from harness.mcp.runtime import (
    HarnessFastMCP,
    error_result,
    format_compact_json_block,
    tool_result,
)
from harness.memory.fts_search import search_memory

VALID_MEMORY_SOURCE_TYPES: Final[frozenset[str]] = frozenset(
    {"workshop", "brief", "design_active", "decision"}
)


def handle_search_cad_library(
    server: HarnessFastMCP,
    query: str,
    category: str | None = None,
    limit: int = 10,
) -> types.CallToolResult:
    """Search the bilingual RU+EN CAD library catalog and return compact ranked matches."""
    _ = server
    clamped_limit = max(1, min(int(limit), 50))
    available_categories = list_cad_categories()

    cat_clean = category.strip().lower() if category and category.strip() else None
    if cat_clean is not None and cat_clean not in available_categories:
        cats_str = ", ".join(available_categories)
        return error_result(
            f"Unknown CAD library category {category!r}; available: {cats_str}",
            error_code="unknown_category",
            details={"available_categories": available_categories},
        )

    hits = search_cad_library(query, category=cat_clean, limit=clamped_limit)
    items = [h.to_dict() for h in hits]
    payload: dict[str, Any] = {
        "ok": True,
        "query": query,
        "category": cat_clean,
        "count": len(items),
        "available_categories": available_categories,
        "results": items,
    }

    if not hits:
        text = (
            f"No CAD library components matched {query!r}"
            + (f" in category={cat_clean!r}." if cat_clean else ".")
            + f" Available categories: {', '.join(available_categories)}."
        )
        return tool_result(text, payload)

    lines = [
        f"Found {len(hits)} CAD library component(s) for {query!r}"
        + (f" [category={cat_clean}]" if cat_clean else "")
        + ":"
    ]
    for idx, hit in enumerate(hits, start=1):
        spec = hit.spec
        lines.append(
            f"{idx}. {spec.name} [{spec.category}/{spec.kind}] — {spec.summary_en} "
            f"| sig: {spec.signature}"
        )
    compact_meta = format_compact_json_block(
        "cad_library_hits",
        {
            "count": len(items),
            "matches": [
                {"name": h.spec.name, "category": h.spec.category, "module": h.spec.module}
                for h in hits
            ],
        },
        max_bytes=2048,
    )
    lines.append(compact_meta)
    return tool_result("\n".join(lines), payload)


def handle_get_cad_component(
    server: HarnessFastMCP,
    name: str,
) -> types.CallToolResult:
    """Return full signature, parameters, DfAM notes, calibration rules, and runnable snippet."""
    _ = server
    cleaned = name.strip()
    if not cleaned:
        return error_result(
            "Component name must be non-empty.",
            error_code="invalid_component_name",
        )

    spec = get_cad_component(cleaned)
    if spec is None:
        suggestions = [h.spec.name for h in search_cad_library(cleaned, limit=5)]
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        return error_result(
            f"CAD library component {cleaned!r} not found.{hint}",
            error_code="component_not_found",
            details={"requested": cleaned, "suggestions": suggestions},
        )

    comp_dict = spec.to_dict()
    lines = [
        f"{spec.name} [{spec.category}/{spec.kind}] ({spec.module})",
        f"EN: {spec.summary_en}",
        f"RU: {spec.summary_ru}",
        f"Signature: {spec.signature}",
    ]
    if spec.parameters:
        lines.append("Parameters:")
        for param in spec.parameters:
            default_part = f" = {param.default}" if param.default is not None else ""
            lines.append(
                f"  - {param.name}: {param.type_hint}{default_part} — {param.description}"
            )
    if spec.dfam_notes:
        lines.append("DfAM notes:")
        for note in spec.dfam_notes:
            lines.append(f"  - {note}")
    if spec.calibration_rules:
        lines.append("Calibration rules:")
        for rule in spec.calibration_rules:
            lines.append(f"  - {rule}")
    lines.append("Usage snippet:")
    lines.append(f"```python\n{spec.usage_snippet}\n```")

    return tool_result(
        "\n".join(lines),
        {
            "ok": True,
            "component": comp_dict,
        },
    )


def handle_search_workshop_memory(
    server: HarnessFastMCP,
    query: str,
    limit: int = 10,
    source_types: list[str] | None = None,
    project_id: str | None = None,
) -> types.CallToolResult:
    """Search 5-layer workshop & project memory (``workshop/*.md``, briefs, decisions)."""
    clamped_limit = max(1, min(int(limit), 50))
    normalized_sources: list[str] | None = None
    if source_types is not None:
        normalized_sources = [str(s).strip().lower() for s in source_types if str(s).strip()]
        invalid = [s for s in normalized_sources if s not in VALID_MEMORY_SOURCE_TYPES]
        if invalid:
            return error_result(
                f"Invalid source_types {invalid!r}; expected subset of "
                f"{sorted(VALID_MEMORY_SOURCE_TYPES)}",
                error_code="invalid_source_types",
                details={"valid_source_types": sorted(VALID_MEMORY_SOURCE_TYPES)},
            )
        if not normalized_sources:
            normalized_sources = None

    pid_clean = project_id.strip() if project_id and project_id.strip() else None

    hits = search_memory(
        query,
        repo_root=server.repo_root,
        limit=clamped_limit,
        source_types=normalized_sources,
        project_id=pid_clean,
    )
    items = [h.model_dump(mode="json") for h in hits]
    payload: dict[str, Any] = {
        "ok": True,
        "query": query,
        "project_id": pid_clean,
        "source_types": normalized_sources,
        "count": len(items),
        "hits": items,
    }

    if not hits:
        return tool_result(
            f"No workshop/project memory hits matched {query!r}.",
            payload,
        )

    lines = [f"Found {len(hits)} workshop/project memory hit(s) for {query!r}:"]
    for idx, hit in enumerate(hits, start=1):
        scope = hit.project_id or "workshop"
        snippet_clean = " ".join(hit.snippet.split())
        lines.append(
            f"{idx}. [{hit.source_type}] {hit.title} ({scope}, score={hit.bm25_score:.2f}): "
            f"{snippet_clean}"
        )
    compact_meta = format_compact_json_block(
        "memory_hits",
        {
            "count": len(items),
            "hits": [
                {
                    "doc_id": h.doc_id,
                    "source_type": h.source_type,
                    "project_id": h.project_id,
                    "title": h.title,
                }
                for h in hits
            ],
        },
        max_bytes=2048,
    )
    lines.append(compact_meta)
    return tool_result("\n".join(lines), payload)


def register_library_tools(server: HarnessFastMCP) -> None:
    """Register read-only CAD component library and workshop memory MCP tools."""

    @server.tool(
        name="search_cad_library",
        title="Search CAD Library",
        description=(
            "Search the P2S-calibrated reusable CAD component catalog (fasteners, hinges, "
            "brackets, closures, joints, inserts, magnets, mounts, coupons, plate, profiles) "
            "in English or Russian BEFORE inventing geometry from scratch."
        ),
    )
    def tool_search_cad_library(
        query: Annotated[
            str,
            Field(
                description=(
                    "Bilingual EN or RU keyword query (e.g. 'visor pivot', 'визор', "
                    "'cable ear', 'квадратная гайка', '608 bearing', 'bayonet')."
                )
            ),
        ],
        category: Annotated[
            str | None,
            Field(
                description=(
                    "Optional category filter (fasteners, hinges, brackets, joints, inserts, "
                    "magnets, closures, mounts, coupons, plate, profiles)."
                )
            ),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Maximum ranked components to return (1-50)."),
        ] = 10,
    ) -> types.CallToolResult:
        return handle_search_cad_library(
            server,
            query=query,
            category=category,
            limit=limit,
        )

    @server.tool(
        name="get_cad_component",
        title="Get CAD Component Spec",
        description=(
            "Fetch full signature, parameters, P2S DfAM notes, calibration rules, and a "
            "runnable build123d usage snippet for one reusable CAD library component."
        ),
    )
    def tool_get_cad_component(
        name: Annotated[
            str,
            Field(
                description=(
                    "Exact component name from search_cad_library "
                    "(e.g. 'detent_visor_pivot', 'cable_winding_ear', 'captive_square_nut_trap')."
                )
            ),
        ],
    ) -> types.CallToolResult:
        return handle_get_cad_component(server, name=name)

    @server.tool(
        name="search_workshop_memory",
        title="Search Workshop Memory",
        description=(
            "BM25 SQLite FTS5 search across workshop/*.md truth files and durable project "
            "briefs, compiled design-active constraints, and Mini-ADR decisions."
        ),
    )
    def tool_search_workshop_memory(
        query: Annotated[str, Field(description="Search query text (EN or RU).")],
        limit: Annotated[int, Field(description="Maximum hits to return (1-50).")] = 10,
        source_types: Annotated[
            list[str] | None,
            Field(
                description=(
                    "Optional subset of ['workshop', 'brief', 'design_active', 'decision']."
                )
            ),
        ] = None,
        project_id: Annotated[
            str | None,
            Field(description="Optional project directory ID (YYYY-MM-DD-slug) filter."),
        ] = None,
    ) -> types.CallToolResult:
        return handle_search_workshop_memory(
            server,
            query=query,
            limit=limit,
            source_types=source_types,
            project_id=project_id,
        )


__all__ = [
    "VALID_MEMORY_SOURCE_TYPES",
    "handle_get_cad_component",
    "handle_search_cad_library",
    "handle_search_workshop_memory",
    "register_library_tools",
]
