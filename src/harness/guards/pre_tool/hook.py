"""Antigravity ``PreToolUse`` payload evaluator and stdin/stdout CLI entrypoint."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any, Final

from harness.guards.pre_tool.path_policy import (
    CWD_ARG_KEYS,
    DELETE_TOOLS,
    FILE_MUTATION_TOOLS,
    PATH_ARG_KEYS,
    READ_ONLY_TOOLS,
    SHELL_TOOLS,
    evaluate_file_tool_args,
    normalize_target_path,
    resolve_agent_cwd,
)
from harness.guards.pre_tool.shell_policy import evaluate_shell_command

_SHELL_CMD_ARG_KEYS: Final[tuple[str, ...]] = ("CommandLine", "command", "cmd", "script")


def evaluate_hook_payload(payload: Any) -> dict[str, str]:
    """Evaluate a parsed Antigravity ``PreToolUse`` payload -> camelCase decision dict."""
    if not isinstance(payload, dict):
        return {
            "decision": "allow",
            "reason": "Non-object hook payload ignored safely.",
        }

    agent_cwd = resolve_agent_cwd(payload)

    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        tool_name = str(tool_call.get("name", "")).strip()
        tool_args = tool_call.get("args")
    else:
        # Defensive fallback for snake_case hook payloads
        tool_name = str(payload.get("tool_name", "")).strip()
        tool_args = payload.get("tool_input")

    if not isinstance(tool_args, dict):
        return {"decision": "allow", "reason": "No actionable tool arguments."}

    norm_tool = tool_name.lower()

    # 1. File mutation / delete / patch tools
    has_non_read_path_arg = (
        any(k in tool_args for k in PATH_ARG_KEYS)
        and norm_tool not in SHELL_TOOLS
        and norm_tool not in READ_ONLY_TOOLS
    )
    if norm_tool in FILE_MUTATION_TOOLS or has_non_read_path_arg:
        deny_file = evaluate_file_tool_args(
            tool_args,
            agent_cwd=agent_cwd,
            for_delete=norm_tool in DELETE_TOOLS,
            check_patches=True,
        )
        if deny_file is not None:
            return deny_file

    # 2. Shell execution tools
    if norm_tool in SHELL_TOOLS:
        shell_cwd = agent_cwd
        for cwd_key in CWD_ARG_KEYS:
            raw_arg_cwd = tool_args.get(cwd_key)
            if isinstance(raw_arg_cwd, str) and raw_arg_cwd.strip():
                shell_cwd = normalize_target_path(raw_arg_cwd, agent_cwd)
                break

        cmd_str = ""
        for cmd_key in _SHELL_CMD_ARG_KEYS:
            raw_cmd = tool_args.get(cmd_key)
            if isinstance(raw_cmd, str) and raw_cmd.strip():
                cmd_str = raw_cmd
                break

        if cmd_str:
            deny_shell = evaluate_shell_command(cmd_str, initial_cwd=shell_cwd)
            if deny_shell is not None:
                return deny_shell

    return {"decision": "allow", "reason": "Safe operation permitted by 3d-harness guard."}


def main(evaluator: Callable[[Any], dict[str, str]] | None = None) -> int:
    """Read a PreToolUse JSON payload from stdin and emit a camelCase decision JSON line."""
    eval_fn = evaluate_hook_payload if evaluator is None else evaluator
    raw_stdin = sys.stdin.read()
    if not raw_stdin.strip():
        result = {"decision": "allow", "reason": "Empty hook payload ignored safely."}
    else:
        try:
            payload = json.loads(raw_stdin)
        except json.JSONDecodeError:
            result = {
                "decision": "allow",
                "reason": "Malformed JSON hook payload ignored safely.",
            }
        else:
            try:
                result = eval_fn(payload)
            except Exception as exc:  # pragma: no cover - defensive fail-closed fallback
                result = {
                    "decision": "deny",
                    "reason": (
                        f"Hook guard failed closed on unexpected error: {type(exc).__name__}"
                    ),
                }

    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


__all__ = [
    "evaluate_hook_payload",
    "main",
]
