#!/usr/bin/env python3
"""Thin Antigravity PreToolUse safety hook delegating to ``harness.guards.pre_tool``."""

from __future__ import annotations

from harness.guards.pre_tool.hook import evaluate_hook_payload
from harness.guards.pre_tool.hook import main as _hook_main


def main() -> int:
    """Run the PreToolUse stdin/stdout JSON guard using module-level ``evaluate_hook_payload``."""
    return _hook_main(evaluator=evaluate_hook_payload)


__all__ = ["evaluate_hook_payload", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
