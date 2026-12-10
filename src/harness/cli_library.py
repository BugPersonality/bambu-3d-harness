"""CLI helper for searching and inspecting the P2S reusable CAD component library.

Provides ``register_library_subparsers`` and ``handle_library_command`` for clean
wiring into ``harness.cli`` (``harness library search|show|list``), plus a standalone
parser builder for isolated unit testing.

Zero-OCCT invariant: importing and running this module never loads ``OCP`` or
``build123d``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from harness.cad_lib.catalog import (
    get_cad_component,
    list_cad_categories,
    list_cad_components,
    search_cad_library,
)


def _emit(payload: Any, *, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str), flush=True)
    else:
        print(text, flush=True)


def register_library_subparsers(sub: Any) -> None:
    """Register ``harness library search|show|list`` on the top-level CLI parser."""
    p_lib = sub.add_parser(
        "library",
        help="Search and inspect P2S-calibrated reusable CAD components (EN + RU).",
    )
    p_lib_sub = p_lib.add_subparsers(dest="library_cmd", required=True)

    p_search = p_lib_sub.add_parser(
        "search",
        help="Search CAD library components in English or Russian via SQLite FTS5.",
    )
    p_search.add_argument(
        "query",
        help="Search query text (e.g. 'visor', 'визор', 'cable ear', 'квадратная гайка').",
    )
    p_search.add_argument(
        "--category",
        default=None,
        help="Filter results to a single category (e.g. fasteners, hinges, brackets).",
    )
    p_search.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum components to return (default: 10).",
    )
    p_search.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output.",
    )

    p_show = p_lib_sub.add_parser(
        "show",
        help="Show full signature, parameters, DfAM notes, and runnable snippet for a component.",
    )
    p_show.add_argument(
        "name",
        help="Exact component name (e.g. detent_visor_pivot, cable_winding_ear).",
    )
    p_show.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output.",
    )

    p_list = p_lib_sub.add_parser(
        "list",
        help="List all registered CAD library components (optionally by category).",
    )
    p_list.add_argument(
        "--category",
        default=None,
        help="Optional category filter.",
    )
    p_list.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output.",
    )


def handle_library_command(args: argparse.Namespace, repo_root: Path | None = None) -> int:
    """Execute ``harness library search|show|list`` and return an integer exit code."""
    _ = repo_root
    cmd = getattr(args, "library_cmd", None)

    if cmd == "search":
        available = list_cad_categories()
        cat = args.category.strip().lower() if args.category else None
        if cat is not None and cat not in available:
            print(
                f"error: unknown category {args.category!r}; available: {', '.join(available)}",
                file=sys.stderr,
            )
            return 1

        limit = max(1, min(int(args.limit), 100))
        hits = search_cad_library(args.query, category=cat, limit=limit)
        payload = {
            "query": args.query,
            "category": cat,
            "count": len(hits),
            "results": [h.to_dict() for h in hits],
        }
        if not hits:
            text = f"No CAD library components matched {args.query!r}."
        else:
            lines = [
                f"{h.spec.name} [{h.spec.category}/{h.spec.kind}] (score={h.bm25_score:.2f})\n"
                f"  EN: {h.spec.summary_en}\n"
                f"  RU: {h.spec.summary_ru}\n"
                f"  sig: {h.spec.signature}"
                for h in hits
            ]
            text = "\n".join(lines)
        _emit(payload, as_json=bool(args.as_json), text=text)
        return 0

    if cmd == "show":
        spec = get_cad_component(args.name)
        if spec is None:
            suggestions = [h.spec.name for h in search_cad_library(args.name, limit=5)]
            hint = f" (did you mean: {', '.join(suggestions)}?)" if suggestions else ""
            print(f"error: component {args.name!r} not found{hint}", file=sys.stderr)
            return 1

        lines = [
            f"{spec.name} [{spec.category}/{spec.kind}] — {spec.module}",
            f"EN: {spec.summary_en}",
            f"RU: {spec.summary_ru}",
            f"Signature:\n  {spec.signature}",
        ]
        if spec.parameters:
            lines.append("Parameters:")
            for p in spec.parameters:
                default_part = f" = {p.default}" if p.default is not None else ""
                lines.append(f"  - {p.name}: {p.type_hint}{default_part} — {p.description}")
        if spec.dfam_notes:
            lines.append("DfAM notes:")
            for note in spec.dfam_notes:
                lines.append(f"  - {note}")
        if spec.calibration_rules:
            lines.append("Calibration rules:")
            for rule in spec.calibration_rules:
                lines.append(f"  - {rule}")
        lines.append("Usage snippet:")
        for snip_line in spec.usage_snippet.splitlines():
            lines.append(f"  {snip_line}")

        _emit(spec.to_dict(), as_json=bool(args.as_json), text="\n".join(lines))
        return 0

    if cmd == "list":
        available = list_cad_categories()
        cat = args.category.strip().lower() if args.category else None
        if cat is not None and cat not in available:
            print(
                f"error: unknown category {args.category!r}; available: {', '.join(available)}",
                file=sys.stderr,
            )
            return 1

        specs = list_cad_components(category=cat)
        payload = {
            "category": cat,
            "count": len(specs),
            "categories": available,
            "components": [s.to_dict() for s in specs],
        }
        lines = [f"{s.category:10s}  {s.name:34s}  {s.summary_en}" for s in specs]
        _emit(payload, as_json=bool(args.as_json), text="\n".join(lines))
        return 0

    print(f"error: unknown library subcommand {cmd!r}", file=sys.stderr)
    return 1


def build_library_parser() -> argparse.ArgumentParser:
    """Build a standalone parser hosting ``library search|show|list``."""
    parser = argparse.ArgumentParser(
        prog="harness",
        description="3d-harness CAD component library CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    register_library_subparsers(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone entrypoint for ``harness library ...`` invocation."""
    parser = build_library_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return handle_library_command(args)


__all__ = [
    "build_library_parser",
    "handle_library_command",
    "main",
    "register_library_subparsers",
]
