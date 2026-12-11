"""Deterministic adapter synchronizer for Antigravity, Claude Code, and Codex.

Synchronizes:
- ``AGENTS.md`` -> ``plugin/rules/AGENTS.md`` and ``CLAUDE.md`` (``@AGENTS.md``)
- ``.agents/skills/**`` -> ``.claude/skills/**`` and ``plugin/skills/**``
- ``.agents/roles/*.toml`` -> ``plugin/agents/*.md``, ``.claude/agents/*.md``
  and ``.codex/generated-agents/*.toml``
- ``.mcp.json`` -> ``plugin/mcp_config.json`` and ``.codex/config.toml``

Usage:
    uv run python scripts/sync_adapters.py
    uv run python scripts/sync_adapters.py --check
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from harness.adapter_sync import sync_adapters


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sync_adapters.py",
        description="Synchronize canonical .agents/ and .mcp.json across Antigravity, Claude, "
        "and Codex.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify byte-exact parity without writing files (exits non-zero on drift).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional repository root override.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = sync_adapters(repo_root=args.repo_root, check=args.check)

    if report.errors:
        for err in report.errors:
            print(f"error: {err}", file=sys.stderr)
        return 1

    if args.check:
        if report.ok:
            print("sync_adapters --check: OK (all adapters in byte-exact parity)")
            return 0
        print(f"sync_adapters --check: DRIFT ({len(report.drifted)} path(s))", file=sys.stderr)
        for rel in report.drifted:
            print(f"  - {rel}", file=sys.stderr)
        return 1

    if not report.written and not report.removed:
        print("sync_adapters: already up to date")
    else:
        for rel in report.written:
            print(f"  [write]  {rel}")
        for rel in report.removed:
            print(f"  [remove] {rel}")
        print(
            f"sync_adapters: synced ({len(report.written)} written, {len(report.removed)} removed)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
